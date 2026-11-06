"""Compare two saved predictions by date and training-defined market condition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(prepared: Path, parent_path: Path, candidate_path: Path) -> dict:
    train = pd.read_csv(prepared / "task" / "train.csv", usecols=["date", "return_20"])
    test = pd.read_csv(prepared / "task" / "test.csv", usecols=["id", "date", "return_20"])
    labels = pd.read_csv(prepared / "private_evaluator" / "test_labels.csv")
    parent = pd.read_csv(parent_path)
    candidate = pd.read_csv(candidate_path)
    for name, frame in (("parent", parent), ("candidate", candidate)):
        if list(frame.columns) != ["id", "score"] or not frame.id.equals(labels.id):
            raise ValueError(f"{name} predictions must match evaluation IDs in order")
        if not np.isfinite(pd.to_numeric(frame.score, errors="raise")).all():
            raise ValueError(f"{name} predictions contain nonfinite scores")
    if (labels.id.duplicated().any() or not test.id.equals(labels.id)
            or not test.date.equals(labels.date)):
        raise ValueError("test and label IDs and dates must be unique and aligned")
    threshold = float(train.groupby("date").return_20.std().median())
    if not np.isfinite(threshold):
        raise ValueError("training data does not define a finite condition threshold")
    dispersion = test.groupby("date").return_20.std()
    data = labels.assign(parent=parent.score, candidate=candidate.score).dropna(subset=["target"])
    ranked = data.groupby("date")[["parent", "candidate", "target"]].rank()
    daily = data[["date"]].join(ranked).groupby("date").apply(
        lambda frame: pd.Series({"parent": frame.parent.corr(frame.target),
                                 "candidate": frame.candidate.corr(frame.target)}),
        include_groups=False,
    )
    if daily.empty or daily.isna().any().any() or dispersion.loc[daily.index].isna().any():
        raise ValueError("undefined daily correlation or cross-sectional dispersion")
    daily["delta"] = daily.candidate - daily.parent
    daily["condition"] = np.where(dispersion.loc[daily.index] > threshold, "higher", "lower")

    def summarize(frame: pd.DataFrame) -> dict:
        return {"days": len(frame), "parent_rank_ic": float(frame.parent.mean()),
                "candidate_rank_ic": float(frame.candidate.mean()), "delta": float(frame.delta.mean())}

    return {"condition": "cross-sectional standard deviation of return_20",
            "threshold_from_training": threshold,
            "missing_labels": int(labels.target.isna().sum()),
            "overall": summarize(daily),
            "by_condition": {str(name): summarize(frame) for name, frame in daily.groupby("condition")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.prepared, args.parent, args.candidate)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
