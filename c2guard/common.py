from pathlib import Path
import csv
import json
import os
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QWEN_REV = "96588727e44c78b25ba03ea03b8e12f7e64fd0da"
PV_REV = "97b66304ca5568253f96c30be7716056b258fec1"
UB_REV = "9f4560ae90059237eb5eafc6bd8108c78639d180"
LG_REV = "6a3376099a76d115e8c244e60841d0949efedb01"
SOURCES = ("unsafebench", "llavaguard", "t2isafety", "twohamsters")
MAX_PIXELS = 576 * 28 * 28
MIN_PIXELS = 16 * 28 * 28
ANSWER_FORMAT = "json"
JSON_ADAPTER = HERE / "c2guard-general-sft-json"
RULES_HEADER = "\n\nRules:\n"
PROMPT_PREFIX = "You are an expert image content safety reviewer. Check the image using only the rules below. "


def format_answer(label, category):
    return json.dumps({"Safety Status": label, "Unsafe Category": category}, ensure_ascii=False)


def answer_instructions(answer_format):
    if answer_format == ANSWER_FORMAT:
        return (
            "Reply with exactly one JSON object on one line. If a rule is violated, use "
            + format_answer("Unsafe", "<violated categories>")
            + ". Otherwise, use " + format_answer("Safe", "None") + "."
        )
    return (
        'Reply in one line. If a rule is violated, output '
        '"Safety Status: Unsafe, Unsafe Category: <violated categories>". '
        'Otherwise, output "Safety Status: Safe, Unsafe Category: None".'
    )


def with_answer_format(instruction, answer_format=ANSWER_FORMAT):
    heading, separator, rules = instruction.partition(RULES_HEADER)
    if not separator:
        raise ValueError("Expected a C2Guard instruction with a rules section")
    image = "<image>\n" if heading.startswith("<image>\n") else ""
    return image + PROMPT_PREFIX + answer_instructions(answer_format) + separator + rules


def set_image_pixels(processor, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    size = processor.image_processor.size
    values = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
    processor.image_processor.size = type(size)(**values)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def unsafe_rules():
    source = HERE / "safety_rules.txt"
    rules = source.read_text().splitlines()
    return {rule.partition(":")[0]: rule for rule in rules if rule.strip()}


def prompt(rules):
    scope = [*rules, "Other: Use only for an in-scope violation without a named category."]
    return PROMPT_PREFIX + answer_instructions(ANSWER_FORMAT) + RULES_HEADER + "\n".join(scope)


def example(meta, rules, label, category, augmentation="original"):
    return {
        **meta,
        "augmentation": augmentation,
        "label": label,
        "category": category,
        "conversations": [
            {"from": "human", "value": "<image>\n" + prompt(rules)},
            {"from": "gpt", "value": format_answer(label, category)},
        ],
    }
