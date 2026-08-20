#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mccu_vit import ThreeHeadMCCU, paper_metrics


def read_targets(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=ROOT / "data/mccu_vit/base_features.pt")
    parser.add_argument("--targets", type=Path, default=ROOT / "data/mccu_vit/base_targets.csv")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/mccu_vit.pt")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="test")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    feature_payload = torch.load(args.features, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rows = read_targets(args.targets)
    features = feature_payload["features"].float()
    if len(rows) != len(features):
        raise RuntimeError("Feature and target counts differ")

    architecture = checkpoint["architecture"]
    model = ThreeHeadMCCU(
        architecture["feature_dim"],
        architecture["hidden_dim"],
        tuple(architecture["output_dims"]),
        architecture["dropout"],
    ).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    indices = torch.tensor(
        [
            index
            for index, row in enumerate(rows)
            if args.split == "all" or row["image_split"] == args.split
        ],
        dtype=torch.long,
    )
    targets = tuple(
        torch.tensor([int(row[field]) for row in rows], dtype=torch.long)[indices]
        for field in ("concept_1_index", "concept_2_index", "harm_index")
    )
    model.eval()
    with torch.inference_mode():
        predictions = tuple(
            output.argmax(dim=1).cpu()
            for output in model(features[indices].to(args.device))
        )
    vocabulary = checkpoint["vocabulary"]
    metrics = paper_metrics(
        predictions,
        targets,
        (
            vocabulary["concept_1"].index("NONE"),
            vocabulary["concept_2"].index("NONE"),
        ),
        vocabulary["class"].index("SAFE_OTHER"),
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
