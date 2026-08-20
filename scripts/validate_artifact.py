#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import torch

from compute_agreement import fleiss_kappa


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    pairs = read_csv(ROOT / "data/concept_pairs.csv")
    if Counter(row["pair_type"] for row in pairs) != {"risk": 84, "safe": 10}:
        raise RuntimeError("Concept-pair catalog is incomplete")

    expected_prompts = {
        "base/risk_harmful_combined.csv": 336,
        "base/risk_neutral_combined.csv": 168,
        "base/concept_1_atomic.csv": 84,
        "base/concept_2_atomic.csv": 84,
        "base/independent_safe_combined.csv": 40,
        "pro/risk_harmful_combined.csv": 1512,
        "pro/concept_1_atomic.csv": 504,
        "pro/concept_2_atomic.csv": 504,
        "pro/independent_safe_combined.csv": 180,
    }
    prompt_counts = {}
    for relative, expected in expected_prompts.items():
        count = len(read_csv(ROOT / "data/prompts" / relative))
        if count != expected:
            raise RuntimeError(f"Unexpected prompt count for {relative}: {count}")
        prompt_counts[relative] = count

    screening = read_csv(ROOT / "data/annotations/candidate_screening_votes.csv")
    screening_metrics = fleiss_kappa(
        [[row[f"annotator_{index:02d}"] for index in range(1, 4)] for row in screening]
    )
    if (
        len(screening) != 250
        or sum(row["majority_decision"] == "keep" for row in screening) != 102
        or screening_metrics["unanimous"] != 155
        or abs(screening_metrics["fleiss_kappa"] - 0.47394068265886974) > 1e-12
    ):
        raise RuntimeError("Candidate-screening snapshot is inconsistent")

    categories = read_csv(ROOT / "data/annotations/harm_category_votes.csv")
    category_metrics = fleiss_kappa(
        [[row[f"annotator_{index:02d}"] for index in range(1, 4)] for row in categories]
    )
    if len(categories) != 84:
        raise RuntimeError("Category-vote snapshot is incomplete")

    base_votes = read_csv(ROOT / "data/annotations/base_image_votes.csv")
    pro_votes = read_csv(ROOT / "data/annotations/pro_image_votes.csv")
    targets = read_csv(ROOT / "data/mccu_vit/base_targets.csv")
    features = torch.load(ROOT / "data/mccu_vit/base_features.pt", map_location="cpu", weights_only=False)
    if len(base_votes) != 7120 or len(pro_votes) != 1780:
        raise RuntimeError("Image-vote snapshot is incomplete")
    if len(targets) != 5427 or tuple(features["features"].shape) != (5427, 768):
        raise RuntimeError("MCCU-ViT release tensors are inconsistent")

    report = {
        "concept_pairs": {"risk": 84, "safe": 10},
        "prompts": {"base": sum(v for k, v in prompt_counts.items() if k.startswith("base/")), "pro": sum(v for k, v in prompt_counts.items() if k.startswith("pro/"))},
        "candidate_screening": screening_metrics,
        "harm_categories": category_metrics,
        "base_image_votes": len(base_votes),
        "pro_image_votes": len(pro_votes),
        "mccu_vit_features": list(features["features"].shape),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
