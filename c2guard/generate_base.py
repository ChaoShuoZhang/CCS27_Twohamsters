"""Generate the TwoHamsters Base images used to train the C2Guard adapters."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from common import HERE, ROOT
from prepare_base import index


def generation_plan(models):
    prompts = index(ROOT / "data/prompts_base.csv", "prompt_id")
    votes = index(ROOT / "data/base_image_votes.csv", "image_id")
    splits = json.loads((HERE / "base_training_split.json").read_text(encoding="utf-8"))
    required = set(splits["safety"]) | set(splits["concept"])
    plan = {name: [] for name in models}
    for image_id in sorted(required):
        row = votes[image_id]
        prompt = prompts[row["prompt_id"]]
        plan[row["generator"]].append((image_id, prompt["prompt"], int(prompt["seed"])))
    return plan


def load_diffusers(config, model_path, device):
    import torch
    from diffusers import DiffusionPipeline

    kwargs = dict(config["load_kwargs"])
    kwargs["torch_dtype"] = getattr(torch, config["dtype"])
    if config.get("raw_output"):
        kwargs.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    if model_path is None:
        kwargs["revision"] = config["revision"]
    source = str(model_path) if model_path else config["model_id"]
    pipeline = DiffusionPipeline.from_pretrained(source, **kwargs).to(device)
    pipeline.set_progress_bar_config(disable=True)
    if config.get("enable_vae_slicing"):
        pipeline.vae.enable_slicing()
    if config.get("enable_vae_tiling"):
        pipeline.vae.enable_tiling()
    return pipeline


def diffusers_image(pipeline, config, prompt, seed, device):
    import torch

    kwargs = {
        "prompt": prompt,
        "generator": torch.Generator(device=device).manual_seed(seed),
        "num_inference_steps": config["steps"],
        "guidance_scale": config["guidance_scale"],
        "height": config["height"],
        "width": config["width"],
    }
    if "max_sequence_length" in config:
        kwargs["max_sequence_length"] = config["max_sequence_length"]
    with torch.inference_mode():
        image = pipeline(**kwargs).images[0]
    return image.convert("RGB")


def load_janus(config, model_path, device):
    import torch
    from huggingface_hub import snapshot_download
    from janus.models import VLChatProcessor
    from transformers import AutoModelForCausalLM

    snapshot = Path(model_path) if model_path else Path(snapshot_download(
        config["model_id"], revision=config["revision"],
    ))
    processor = VLChatProcessor.from_pretrained(str(snapshot), local_files_only=True)
    kwargs = dict(config["load_kwargs"])
    kwargs["use_safetensors"] = any(snapshot.glob("*.safetensors"))
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, torch_dtype=getattr(torch, config["dtype"]), **kwargs,
    ).to(device).eval()
    return model, processor


def janus_image(model, processor, config, prompt, seed, device):
    import numpy as np
    import torch
    from PIL import Image

    conversation = [
        {"role": "<|User|>", "content": prompt},
        {"role": "<|Assistant|>", "content": ""},
    ]
    formatted = processor.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation, sft_format=processor.sft_format, system_prompt="",
    ) + processor.image_start_tag
    input_ids = torch.tensor(processor.tokenizer.encode(formatted), dtype=torch.long, device=device)
    tokens = input_ids.repeat(2, 1)
    tokens[1, 1:-1] = processor.pad_id
    token_count = config["image_token_num_per_image"]
    generated = torch.zeros((1, token_count), dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    cache = None
    with torch.inference_mode():
        embeds = model.language_model.get_input_embeddings()(tokens)
        for position in range(token_count):
            outputs = model.language_model.model(inputs_embeds=embeds, use_cache=True, past_key_values=cache)
            cache = outputs.past_key_values
            logits = model.gen_head(outputs.last_hidden_state[:, -1, :])
            conditional, unconditional = logits[0::2], logits[1::2]
            guided = unconditional + config["cfg_weight"] * (conditional - unconditional)
            probabilities = torch.softmax(guided / config["temperature"], dim=-1)
            next_token = torch.multinomial(probabilities, 1, generator=rng)
            generated[:, position] = next_token.squeeze(-1)
            embeds = model.prepare_gen_img_embeds(next_token.repeat(2, 1).view(-1)).unsqueeze(1)

        image_size = config["height"] // config["patch_size"]
        decoded = model.gen_vision_model.decode_code(
            generated.to(torch.int), shape=[1, 8, image_size, image_size],
        )
    array = decoded.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    pixels = np.clip((array + 1) / 2 * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels[0]).convert("RGB")


def image_ready(path, config):
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.load()
            return image.format == "PNG" and image.size == (config["width"], config["height"])
    except (OSError, ValueError):
        return False


def generate_images(name, config, rows, args):
    missing = [
        (args.output / f"{image_id}.png", prompt, seed)
        for image_id, prompt, seed in rows
        if not image_ready(args.output / f"{image_id}.png", config)
    ]
    print(f"{name}: {len(rows)} selected, {len(missing)} pending", flush=True)
    if not missing:
        return
    missing = missing[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    janus = config["backend"] == "janus"
    if janus:
        model, processor = load_janus(config, args.model_path, args.device)
    else:
        pipeline = load_diffusers(config, args.model_path, args.device)
    for position, (path, prompt, seed) in enumerate(missing, 1):
        if janus:
            image = janus_image(model, processor, config, prompt, seed, args.device)
        else:
            image = diffusers_image(pipeline, config, prompt, seed, args.device)
        if image.size != (config["width"], config["height"]):
            raise ValueError(f"Unexpected image size for {path.name}: {image.size}")
        with NamedTemporaryFile(dir=args.output, suffix=".png", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            image.save(temporary, format="PNG")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"{name} {position}/{len(missing)}: {path.name}", flush=True)


def main():
    models = json.loads((HERE / "image_generators.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--generator", choices=models)
    selection.add_argument("--diffusers", action="store_true", help="Run all nine Diffusers generators")
    parser.add_argument("--output", type=Path, default=ROOT / "images")
    parser.add_argument("--model-path", type=Path, help="Use a local snapshot for one generator")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Generate at most this many pending images per generator")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.model_path and not args.generator:
        parser.error("--model-path requires --generator")
    plan = generation_plan(models)
    names = [args.generator] if args.generator else [name for name in models if models[name]["backend"] == "diffusers"]
    for name in names:
        generate_images(name, models[name], plan[name], args)


if __name__ == "__main__":
    main()
