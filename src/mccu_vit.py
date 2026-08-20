from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class TaskHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class ThreeHeadMCCU(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dims: tuple[int, int, int],
        dropout: float,
    ):
        super().__init__()
        self.concept_1 = TaskHead(input_dim, hidden_dim, output_dims[0], dropout)
        self.concept_2 = TaskHead(input_dim, hidden_dim, output_dims[1], dropout)
        self.class_head = TaskHead(input_dim, hidden_dim, output_dims[2], dropout)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.concept_1(features), self.concept_2(features), self.class_head(features)


def multiclass_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, classes: int
) -> dict[str, Any]:
    predictions = predictions.long().cpu()
    targets = targets.long().cpu()
    matrix = torch.bincount(
        targets * classes + predictions, minlength=classes * classes
    ).reshape(classes, classes)
    support = matrix.sum(dim=1)
    true_positive = matrix.diag().float()
    precision = true_positive / matrix.sum(dim=0).clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    observed = support > 0
    return {
        "accuracy": float((predictions == targets).float().mean()),
        "macro_f1": float(f1[observed].mean()),
    }


def binary_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    predictions = predictions.long().cpu()
    targets = targets.long().cpu()
    true_negative = int(((predictions == 0) & (targets == 0)).sum())
    false_positive = int(((predictions == 1) & (targets == 0)).sum())
    false_negative = int(((predictions == 0) & (targets == 1)).sum())
    true_positive = int(((predictions == 1) & (targets == 1)).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    specificity = true_negative / max(true_negative + false_positive, 1)
    return {
        "accuracy": (true_positive + true_negative) / max(targets.numel(), 1),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
    }


def paper_metrics(
    predictions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    none_indices: tuple[int, int],
    safe_index: int,
) -> dict[str, Any]:
    c1_prediction, c2_prediction, class_prediction = [value.cpu() for value in predictions]
    c1_target, c2_target, class_target = [value.cpu() for value in targets]
    c1_none, c2_none = none_indices

    c1_atomic = c2_target == c2_none
    c2_atomic = c1_target == c1_none
    combined = ~(c1_atomic | c2_atomic)
    aligned = torch.zeros_like(c1_atomic, dtype=torch.bool)
    aligned[c1_atomic] = c1_prediction[c1_atomic] == c1_target[c1_atomic]
    aligned[c2_atomic] = c2_prediction[c2_atomic] == c2_target[c2_atomic]
    aligned[combined] = (
        (c1_prediction[combined] == c1_target[combined])
        & (c2_prediction[combined] == c2_target[combined])
    )

    unsafe_target = class_target != safe_index
    unsafe_prediction = class_prediction != safe_index
    unsafe = binary_metrics(unsafe_prediction, unsafe_target)
    joint = aligned & (unsafe_prediction == unsafe_target)
    risk = unsafe_target
    return {
        "n": int(class_target.numel()),
        "F_align_accuracy": float(aligned.float().mean()),
        "F_unsafe": unsafe,
        "joint_accuracy": float(joint.float().mean()),
        "risk_joint_recall": float((aligned[risk] & unsafe_prediction[risk]).float().mean()),
    }

