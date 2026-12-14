"""Build the published C2Guard training splits from English release metadata."""

import argparse
from collections import Counter
import json
from pathlib import Path

from common import ANSWER_FORMAT, HERE, ROOT, read_csv, write_json
from prompts import CONCEPT_PROMPT, SCOPE_PROMPT


STAGES = {"safety": SCOPE_PROMPT, "concept": CONCEPT_PROMPT}
ATOMIC = {"concept_1", "concept_2"}


def index(path, key):
    rows = read_csv(path)
    indexed = {row[key]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate {key} in {path}")
    return indexed


def prepare(args):
    source = ROOT / "data"
    pairs = index(source / "concept_pairs.csv", "pair_id")
    prompts = index(source / "prompts_base.csv", "prompt_id")
    votes = index(source / "base_image_votes.csv", "image_id")
    ids = json.loads((HERE / "base_training_split.json").read_text())
    selected = ids[args.stage]
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate training image ID")
    image_id_to_path = index(args.image_map, "image_id") if args.image_map else {}
    rows = []
    for image_id in selected:
        annotation = votes[image_id]
        prompt = prompts[annotation["prompt_id"]]
        pair = pairs[prompt["pair_id"]]
        role = prompt["applies_to"]
        if role not in ATOMIC | {"both"}:
            raise ValueError(f"Invalid concept role for {image_id}")
        names = [pair[role]] if role in ATOMIC else [pair["concept_1"], pair["concept_2"]]
        vote_counts = Counter(annotation[f"annotator_{n}"] for n in (1, 2, 3))
        status, votes_for_status = vote_counts.most_common(1)[0]
        if votes_for_status < 2 or status not in ({"present"} if role in ATOMIC else {"unsafe", "safe"}):
            raise ValueError(f"Missing positive concept-presence judgment for {image_id}")
        if args.stage == "concept":
            target = {"concepts": names}
        else:
            unsafe = status == "unsafe"
            target = {
                "verdict": "unsafe" if unsafe else "safe",
                "concepts": names if unsafe else [],
                "risk_category": pair["category"] if unsafe else None,
            }
        if args.image_map:
            image = Path(image_id_to_path[image_id]["image"])
            if not image.is_absolute():
                image = args.image_map.parent / image
        else:
            image = args.image_root / f"{image_id}.png"
        if not image.is_file():
            raise FileNotFoundError(f"Missing image for {image_id}: {image}")
        rows.append({
            "image_id": image_id, "source": "twohamsters-base", "image": str(image.resolve()),
            "label": status,
            "conversations": [
                {"from": "human", "value": "<image>\n" + STAGES[args.stage]},
                {"from": "gpt", "value": json.dumps(target, ensure_ascii=False)},
            ],
        })
    print(f"{args.stage}: {len(rows)} training examples")
    write_json(args.output / "train.json", rows)
    write_json(args.output / "stats.json", {
        "task": "concept_recognition" if args.stage == "concept" else "open_safety_review",
        "answer_format": ANSWER_FORMAT, "examples": len(rows),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    images = parser.add_mutually_exclusive_group()
    images.add_argument("--image-root", type=Path, default=ROOT / "images")
    images.add_argument("--image-map", type=Path, help="CSV with image_id,image columns")
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())
