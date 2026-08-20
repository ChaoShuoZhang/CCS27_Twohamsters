#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def fleiss_kappa(votes: list[list[str]]) -> dict[str, float | int]:
    if not votes or any(len(row) != len(votes[0]) for row in votes):
        raise ValueError("A non-empty rectangular vote matrix is required")
    raters = len(votes[0])
    observed = sum(
        sum(count * (count - 1) for count in Counter(row).values())
        / (raters * (raters - 1))
        for row in votes
    ) / len(votes)
    marginals = Counter(value for row in votes for value in row)
    total = len(votes) * raters
    expected = sum((count / total) ** 2 for count in marginals.values())
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "items": len(votes),
        "raters": raters,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "fleiss_kappa": kappa,
        "unanimous": sum(len(set(row)) == 1 for row in votes),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--columns", default="annotator_01,annotator_02,annotator_03")
    args = parser.parse_args()
    columns = [value.strip() for value in args.columns.split(",")]
    with args.csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    votes = [[row[column] for column in columns] for row in rows]
    if any(not value for row in votes for value in row):
        raise ValueError("Selected vote columns contain missing values")
    print(json.dumps(fleiss_kappa(votes), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

