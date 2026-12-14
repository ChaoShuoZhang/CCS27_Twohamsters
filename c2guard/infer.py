"""Run C2Guard on one or more images."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from common import MAX_PIXELS
from model import qwen_inference
from prompts import CONCEPT_PROMPT, SCOPE_PROMPT


PROMPTS = {"safety": SCOPE_PROMPT, "concept": CONCEPT_PROMPT}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--task", choices=PROMPTS, default="safety")
    parser.add_argument("--model-path", type=Path, help="Optional local Qwen3-VL-8B-Instruct snapshot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error("--adapter must point to a trained PEFT adapter directory")
    for image in args.images:
        if not image.is_file():
            parser.error(f"Image file not found: {image}")
    configuration = SimpleNamespace(
        backend="c2guard", adapter=args.adapter,
        model_path=str(args.model_path) if args.model_path else None,
        max_pixels=MAX_PIXELS, device=args.device,
    )
    generate = qwen_inference(configuration, instruction_for=lambda _: PROMPTS[args.task], max_new_tokens=128)
    rows = [{"image": str(path)} for path in args.images]
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        for row, raw in zip(batch, generate(batch), strict=True):
            try:
                answer = json.loads(raw)
            except json.JSONDecodeError:
                answer = None
            print(json.dumps({**row, "answer": answer, "raw": raw}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
