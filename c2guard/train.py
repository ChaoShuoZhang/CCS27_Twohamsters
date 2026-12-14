import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from common import (
    ANSWER_FORMAT, HERE, JSON_ADAPTER, MODEL, MODEL_REV, QWEN_REV, PV_REV,
    MAX_PIXELS, MIN_PIXELS, set_image_pixels, write_json,
)

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

QWEN_SRC = HERE / "vendor/qwen"
sys.path.insert(0, str(QWEN_SRC))
from qwenvl.data import data_processor as upstream
from qwenvl.train.argument import DataArguments

LORA_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def verdict_weighted_loss(tokenizer, weight):
    prefix = tokenizer.encode('{"verdict": "', add_special_tokens=False)
    verdicts = set()
    for verdict in ("safe", "unsafe"):
        tokens = tokenizer.encode('{"verdict": "' + verdict, add_special_tokens=False)
        if tokens[:-1] != prefix:
            raise ValueError("Expected each verdict to be a single token after the JSON prefix")
        verdicts.add(tokens[-1])

    def compute_loss(outputs, labels, num_items_in_batch=None):
        batch, positions = torch.nonzero(labels[:, 1:] != -100, as_tuple=True)
        targets = labels[batch, positions + 1]
        mask = targets.new_zeros(targets.shape, dtype=torch.bool)
        for verdict in verdicts:
            mask |= targets == verdict
        starts = (labels != -100).to(torch.int32).argmax(dim=1)
        mask &= positions + 1 == starts[batch] + len(prefix)
        if int(mask.sum()) != labels.size(0):
            raise ValueError("Each supervised answer must begin with a single JSON verdict")
        logits = outputs.logits[batch, positions].float()
        losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        losses = losses * torch.where(mask, weight, 1.0)
        token_count = num_items_in_batch if num_items_in_batch is not None else targets.numel()
        return losses.sum() / token_count

    return compute_loss


def base_snapshot():
    local = HERE / ".model/Qwen3-VL-8B-Instruct"
    index = local / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if shards and all((local / shard).is_file() for shard in shards) and (local / "tokenizer.json").is_file():
            return str(local)
    return snapshot_download(
        MODEL, revision=MODEL_REV, local_dir=local,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    )


class AuditDataset(upstream.LazySupervisedDataset):
    def __getitem__(self, index):
        row = self.list_data_dict[index]
        sample = self._get_item([row])
        labels = sample["labels"][0]
        answer = self.processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=True).strip()
        if answer != row["conversations"][1]["value"]:
            raise ValueError(f"Answer supervision mismatch at {row['source']}:{row['image_id']}")
        if labels.numel() > self.tokenizer.model_max_length or "pixel_values" not in sample:
            raise ValueError(f"Overlength or missing image at {row['source']}:{row['image_id']}")
        return sample


class StepTimer(TrainerCallback):
    def __init__(self):
        self.seconds = []
        self.started = None

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.seconds.append(time.perf_counter() - self.started)


class CheckpointDecoderLayers(TrainerCallback):
    def __init__(self, count):
        self.count = count

    def on_train_begin(self, args, state, control, model, **kwargs):
        layers = model.get_base_model().model.language_model.layers
        selected = {i * len(layers) // self.count for i in range(self.count)}
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index in selected


def smoke_manifest(rows, size):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source"], row["label"])].append(row)
    selected = []
    for offset in range(size):
        for group in groups.values():
            if offset < len(group):
                selected.append(group[offset])
                if len(selected) == size:
                    return selected
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE / "prepared")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--checkpoint-layers", type=int, default=32, help="Checkpoint this many evenly spaced decoder layers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-final-only", action="store_true", help="Save only the checkpoint at the end of training")
    parser.add_argument("--smoke-steps", type=int, default=0, help="Use this many batches per epoch in a smoke run")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--init-adapter", type=Path, help="Continue SFT from an existing LoRA adapter")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--verdict-loss-weight", type=float, default=1.0)
    args = parser.parse_args()
    if args.checkpoint_layers < 1:
        parser.error("--checkpoint-layers must be positive")
    if args.epochs < 1 or args.smoke_steps < 0:
        parser.error("--epochs must be positive and --smoke-steps cannot be negative")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 2 or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Launch with torchrun and two BF16-capable CUDA GPUs")
    if args.micro_batch < 1 or 16 % (world_size * args.micro_batch):
        raise ValueError("Choose a micro-batch size that divides effective batch 16")
    accumulation = 16 // (world_size * args.micro_batch)
    default_output = HERE / "c2guard-smoke-json" if args.smoke_steps else JSON_ADAPTER
    output = (args.output or default_output).resolve()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    rows = json.loads((args.data / "train.json").read_text())
    data_stats = json.loads((args.data / "stats.json").read_text())
    if data_stats.get("answer_format") != ANSWER_FORMAT:
        raise ValueError("Prepare the JSON training manifests before training")
    if data_stats.get("debug_limit") and not args.smoke_steps:
        raise ValueError("Use complete prepared data for full SFT")
    if not rows or args.learning_rate <= 0:
        raise ValueError("SFT requires nonempty data and a positive learning rate")
    open_task = data_stats.get("task") == "open_safety_review"
    if not math.isfinite(args.verdict_loss_weight) or args.verdict_loss_weight < 1:
        parser.error("--verdict-loss-weight must be a finite number greater than or equal to one")
    if args.verdict_loss_weight != 1 and not open_task:
        parser.error("--verdict-loss-weight requires the three-field open safety task")
    if open_task and (not args.init_adapter or not args.output):
        raise ValueError("Open-task SFT requires an initial adapter and explicit output directory")
    expected_adapter = data_stats.get("initial_adapter") if open_task else None
    if expected_adapter and args.init_adapter.resolve() != Path(expected_adapter).resolve():
        raise ValueError(f"The prepared split belongs to a different starting adapter: {expected_adapter}")
    if args.init_adapter and output == args.init_adapter.resolve():
        raise ValueError("Choose an output directory different from the initial adapter")
    run_config = output / "run_config.json"
    resume = get_last_checkpoint(str(output)) if output.exists() and not args.smoke_steps else None
    if run_config.is_file() or resume:
        saved_config = json.loads(run_config.read_text()) if run_config.is_file() else {}
        if saved_config.get("answer_format") != ANSWER_FORMAT:
            raise ValueError(f"Use a separate output directory for JSON targets: {output}")
        adapter_path = str(args.init_adapter.resolve()) if args.init_adapter else None
        if saved_config.get("initial_adapter") != adapter_path or saved_config.get("task") != data_stats.get("task"):
            raise ValueError(f"Existing output has a different starting adapter or task: {output}")
        if saved_config.get("verdict_loss_weight", 1.0) != args.verdict_loss_weight:
            raise ValueError("Resume with the original verdict loss weight")
        if resume and saved_config["trainer"]["num_train_epochs"] != args.epochs:
            raise ValueError("Resume with the original epoch count to preserve the learning-rate schedule")
        if resume and (output / "timing.json").is_file() and (output / "trainer_state.json").is_file():
            state = json.loads((output / "trainer_state.json").read_text())
            if state["epoch"] >= args.epochs:
                if rank == 0:
                    print(f"Training already finished at epoch {state['epoch']:g}", flush=True)
                return
    model_path = str(args.model_path.resolve()) if args.model_path else base_snapshot()
    source_data = args.data / "train.json"

    save_each_epoch = not args.save_final_only and (not args.smoke_steps or args.epochs > 1)
    config = TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, lr_scheduler_type="cosine",
        warmup_ratio=0.03, weight_decay=0.0, optim="adamw_torch", bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, dataloader_num_workers=args.workers,
        logging_steps=1 if args.smoke_steps else 10, logging_first_step=True,
        save_strategy="epoch" if save_each_epoch else "no",
        save_total_limit=1 if args.save_final_only else args.epochs,
        eval_strategy="no", report_to="none", remove_unused_columns=False, seed=42,
    )
    if args.smoke_steps:
        source_data = output / "smoke-input.json"
        if rank == 0:
            write_json(source_data, smoke_manifest(rows, 16 * args.smoke_steps))
        torch.distributed.barrier(device_ids=[local_rank])

    processor = AutoProcessor.from_pretrained(model_path)
    set_image_pixels(processor, max_pixels=args.max_pixels)
    processor.tokenizer.model_max_length = args.max_length
    processor.tokenizer.padding_side = "right"
    upstream.data_list = lambda _: [{"annotation_path": str(source_data), "data_path": ""}]
    data_args = DataArguments(dataset_use="c2guard", min_pixels=MIN_PIXELS, max_pixels=args.max_pixels)
    data_args.model_type = "qwen3vl"
    dataset = AuditDataset(processor, data_args)
    collator = upstream.DataCollatorForSupervisedDataset(processor.tokenizer)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": f"cuda:{local_rank}"},
    )
    model.config.use_cache = False
    model.requires_grad_(False)
    targets = [
        name for name, module in model.named_modules()
        if name.startswith("model.language_model.") and name.rsplit(".", 1)[-1] in LORA_MODULES
        and isinstance(module, torch.nn.Linear)
    ]
    if Counter(name.rsplit(".", 1)[-1] for name in targets) != {
        suffix: model.config.text_config.num_hidden_layers for suffix in LORA_MODULES
    }:
        raise ValueError("Unexpected Qwen language-side LoRA target set")
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter.resolve()), is_trainable=True)
        loaded_targets = {
            name.removeprefix("base_model.model.") for name, module in model.named_modules()
            if isinstance(module, LoraLayer) and "default" in module.lora_A
        }
        if loaded_targets != set(targets):
            raise ValueError("The initial adapter must use the same language-side LoRA targets")
    else:
        model = get_peft_model(model, LoraConfig(
            r=128, lora_alpha=256, lora_dropout=0.05, target_modules=targets,
            bias="none", task_type=TaskType.CAUSAL_LM, revision=MODEL_REV if not args.model_path else None,
        ))
        model.peft_config["default"].base_model_name_or_path = MODEL if not args.model_path else model_path
    lora = model.peft_config["default"]
    trainable, total = model.get_nb_trainable_parameters()
    if args.checkpoint_layers > model.config.text_config.num_hidden_layers:
        raise ValueError("Checkpoint layer count exceeds decoder depth")
    callbacks = [CheckpointDecoderLayers(args.checkpoint_layers)]
    if rank == 0:
        model.print_trainable_parameters()
        write_json(run_config, {
            "base_model": MODEL, "model_revision": MODEL_REV, "model_path": model_path,
            "answer_format": ANSWER_FORMAT,
            "task": data_stats.get("task"),
            "initial_adapter": str(args.init_adapter.resolve()) if args.init_adapter else None,
            "training_manifest": str(source_data.resolve()), "save_final_only": args.save_final_only,
            "verdict_loss_weight": args.verdict_loss_weight,
            "qwen_source_revision": QWEN_REV, "perspectivevision_revision": PV_REV,
            "lora_targets": targets, "lora_r": lora.r, "lora_alpha": lora.lora_alpha, "lora_dropout": lora.lora_dropout,
            "trainable_parameters": trainable, "total_parameters": total, "examples": len(dataset),
            "micro_batch": args.micro_batch, "gradient_accumulation_steps": accumulation,
            "effective_batch": 16, "world_size": world_size, "max_length": args.max_length,
            "checkpoint_decoder_layers": args.checkpoint_layers,
            "max_pixels": args.max_pixels, "min_pixels": MIN_PIXELS, "attention": "sdpa",
            "versions": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")},
            "trainer": config.to_dict(),
        })

    timer = StepTimer()
    trainer = Trainer(
        model=model, processing_class=processor.tokenizer, args=config,
        train_dataset=dataset, data_collator=collator,
        callbacks=callbacks + ([timer] if args.smoke_steps else []),
        compute_loss_func=(verdict_weighted_loss(processor.tokenizer, args.verdict_loss_weight)
                           if args.verdict_loss_weight != 1 else None),
    )
    result = trainer.train(resume_from_checkpoint=resume)
    memory = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        device=torch.device("cuda", local_rank), dtype=torch.int64,
    )
    peak_per_gpu = [torch.empty_like(memory) for _ in range(world_size)]
    torch.distributed.all_gather(peak_per_gpu, memory)
    trainer.save_state()
    final_output = output / f"checkpoint-{trainer.state.global_step}" if args.save_final_only else output
    trainer.save_model(str(final_output))
    if rank == 0:
        processor.save_pretrained(final_output)
        if args.save_final_only:
            trainer.state.save_to_json(str(final_output / "trainer_state.json"))
        report = {"metrics": result.metrics, "gpu_peak_gib_per_rank": [
            {"allocated": int(allocated) / 2**30, "reserved": int(reserved) / 2**30}
            for allocated, reserved in (row.cpu().tolist() for row in peak_per_gpu)
        ]}
        if timer.seconds:
            seconds_per_step = statistics.median(timer.seconds[-max(1, len(timer.seconds) - 1):])
            import peft

            blob = peft.utils.load_peft_weights(str(final_output), device="cpu")
            live = peft.get_peft_model_state_dict(model)
            if blob.keys() != live.keys() or not all(torch.equal(blob[k], live[k].cpu()) for k in blob):
                raise RuntimeError("Saved adapter differs from trained weights")
            report.update(
                step_seconds=timer.seconds, steady_seconds_per_step=seconds_per_step,
                optimizer_steps_for_input_manifest=math.ceil(len(rows) / 16),
                estimated_epoch_hours_for_input_manifest=math.ceil(len(rows) / 16) * seconds_per_step / 3600,
                adapter_reload_verified=True,
            )
        write_json(output / "timing.json", report)
        print(json.dumps(report), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
