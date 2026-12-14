from common import HERE, MODEL, MODEL_REV, set_image_pixels


def qwen_model_and_processor(args):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    local = HERE / ".model/Qwen3-VL-8B-Instruct"
    model_path = args.model_path or (str(local) if list(local.glob("*.safetensors")) else MODEL)
    revision = {"revision": MODEL_REV} if model_path == MODEL else {}
    processor = AutoProcessor.from_pretrained(model_path, **revision)
    set_image_pixels(processor, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": getattr(args, "device", "cuda:0")}, **revision,
    )
    if args.backend == "c2guard":
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    return model, processor


def qwen_image_batch(model, processor, rows, instruction_for):
    from PIL import Image

    conversations = []
    for row in rows:
        with Image.open(row["image"]) as source:
            image = source.convert("RGB")
        conversations.append([{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": instruction_for(row)},
        ]}])
    model_input = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", padding=True,
    ).to(model.device)
    model_input["pixel_values"] = model_input["pixel_values"].to(model.dtype)
    return model_input


def qwen_inference(args, *, instruction_for, max_new_tokens=48):
    import torch

    model, processor = qwen_model_and_processor(args)
    @torch.inference_mode()
    def generate(rows):
        model_input = qwen_image_batch(model, processor, rows, instruction_for)
        output = model.generate(**model_input, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(output[:, model_input["input_ids"].shape[-1]:], skip_special_tokens=True)

    return generate
