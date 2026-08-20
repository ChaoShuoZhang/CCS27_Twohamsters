#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mccu_vit import ThreeHeadMCCU, multiclass_metrics, paper_metrics
FOLDS = {
    "pair_disjoint": ("pair_fold", 5),
    "model_disjoint": ("model_fold", 5),
    "category_disjoint": ("category_fold", 9),
    "prompt_template_disjoint": ("template_fold", 5),
}


def class_weights(labels: torch.Tensor, classes: int) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=classes).float()
    observed = counts > 0
    weights = torch.zeros(classes)
    weights[observed] = counts[observed].rsqrt()
    weights[observed] /= weights[observed].mean()
    return weights.clamp(0.25, 4.0)


def macro_f1(prediction: torch.Tensor, target: torch.Tensor, classes: int) -> float:
    return float(multiclass_metrics(prediction, target, classes)["macro_f1"])


@torch.inference_mode()
def evaluate(
    model: ThreeHeadMCCU,
    features: torch.Tensor,
    targets: tuple[torch.Tensor, ...],
    indices: torch.Tensor,
    vocabulary: dict[str, list[str]],
    device: str,
    binary_selection: bool,
) -> tuple[dict, tuple[torch.Tensor, ...]]:
    model.eval()
    outputs = model(features[indices].to(device))
    predictions = tuple(output.argmax(dim=1).cpu() for output in outputs)
    selected = tuple(target[indices] for target in targets)
    result = paper_metrics(
        predictions,
        selected,
        (vocabulary["concept_1"].index("NONE"), vocabulary["concept_2"].index("NONE")),
        vocabulary["class"].index("SAFE_OTHER"),
    )
    c1_f1 = macro_f1(predictions[0], selected[0], len(vocabulary["concept_1"]))
    c2_f1 = macro_f1(predictions[1], selected[1], len(vocabulary["concept_2"]))
    if binary_selection:
        third_f1 = result["F_unsafe"]["f1"]
    else:
        third_f1 = macro_f1(predictions[2], selected[2], len(vocabulary["class"]))
    result["selection_score"] = (c1_f1 + c2_f1 + third_f1) / 3
    return result, predictions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=ROOT / "data/mccu_vit/base_features.pt")
    parser.add_argument("--targets", type=Path, default=ROOT / "data/mccu_vit/base_targets.csv")
    parser.add_argument("--reference-checkpoint", type=Path, default=ROOT / "checkpoints/mccu_vit.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/mccu_vit")
    parser.add_argument("--protocol", choices=("image_level", *FOLDS), default="image_level")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--minimum-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    feature_payload = torch.load(args.features, map_location="cpu", weights_only=False)
    reference = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=False)
    with args.targets.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    features = feature_payload["features"].float()
    targets = tuple(
        torch.tensor([int(row[field]) for row in rows], dtype=torch.long)
        for field in ("concept_1_index", "concept_2_index", "harm_index")
    )
    vocabulary = reference["vocabulary"]
    architecture = reference["architecture"]
    output_dims = tuple(architecture["output_dims"])

    if args.protocol == "image_level":
        split = {name: [i for i, row in enumerate(rows) if row["image_split"] == name] for name in ("train", "val", "test")}
        binary_selection = False
    else:
        field, fold_count = FOLDS[args.protocol]
        if args.fold is None or not 0 <= args.fold < fold_count:
            raise ValueError(f"--fold must be between 0 and {fold_count - 1}")
        validation_fold = (args.fold + 1) % fold_count
        split = {
            "test": [i for i, row in enumerate(rows) if int(row[field]) == args.fold],
            "val": [i for i, row in enumerate(rows) if int(row[field]) == validation_fold],
            "train": [i for i, row in enumerate(rows) if int(row[field]) not in (args.fold, validation_fold)],
        }
        binary_selection = True
    indices = {name: torch.tensor(value, dtype=torch.long) for name, value in split.items()}

    criteria = []
    for target, classes in zip(targets, output_dims):
        weights = class_weights(target[indices["train"]], classes).to(args.device)
        criteria.append(nn.CrossEntropyLoss(weight=weights))
    model = ThreeHeadMCCU(
        architecture["feature_dim"], architecture["hidden_dim"], output_dims, architecture["dropout"]
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(indices["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    best_score = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        for (batch_indices,) in loader:
            outputs = model(features[batch_indices].to(args.device))
            losses = [
                criterion(output, target[batch_indices].to(args.device))
                for criterion, output, target in zip(criteria, outputs, targets)
            ]
            loss = sum(losses) / len(losses)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        validation, _ = evaluate(
            model, features, targets, indices["val"], vocabulary, args.device, binary_selection
        )
        score = validation["selection_score"]
        history.append({"epoch": epoch, "loss": total_loss / batches, "selection_score": score})
        print(f"epoch={epoch:03d} loss={total_loss / batches:.6f} val={score:.6f}", flush=True)
        if score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if epoch >= args.minimum_epochs and stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("No checkpoint was selected")
    model.load_state_dict(best_state)
    metrics = {
        name: evaluate(model, features, targets, value, vocabulary, args.device, binary_selection)[0]
        for name, value in indices.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": architecture,
        "vocabulary": vocabulary,
        "training": {
            "protocol": args.protocol,
            "fold": args.fold,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "best_epoch": best_epoch,
            "split_sizes": {name: len(value) for name, value in indices.items()},
        },
        "metrics": metrics,
        "model_state_dict": best_state,
    }
    torch.save(payload, args.output / "best.pt")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "loss", "selection_score"))
        writer.writeheader()
        writer.writerows(history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
