"""Independently score daily cross-sectional rank correlation on held-out labels."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    root = Path.cwd()
    predictions = pd.read_csv(root / "predictions.csv")
    labels = pd.read_csv(root / "test_labels.csv")
    if list(predictions.columns) != ["id", "score"]:
        raise ValueError("predictions.csv must contain id,score")
    if predictions.id.duplicated().any() or labels.id.duplicated().any():
        raise ValueError("duplicate row IDs")
    if not predictions.id.equals(labels.id):
        raise ValueError("prediction IDs must match the evaluation rows in order")
    values = pd.to_numeric(predictions.score, errors="raise")
    if not np.isfinite(values).all():
        raise ValueError("all scores must be finite")
    data = labels.assign(score=values)
    missing_labels = int(data.target.isna().sum())
    # Score only observed targets but keep missing rows in the public input so
    # future availability cannot leak into the model's cross-sectional ranks.
    data = data.dropna(subset=["target"])
    if data.empty:
        raise ValueError("no observed targets to evaluate")
    daily = data.groupby("date").apply(
        lambda frame: frame.score.rank().corr(frame.target.rank()), include_groups=False
    )
    # Reject degenerate or partial predictions instead of silently omitting days.
    if daily.isna().any():
        raise ValueError("rank correlation undefined for at least one date")
    result = {"rank_ic": float(daily.mean()), "scored_dates": len(daily),
              "unobserved_labels": missing_labels, "total_rows": len(labels)}
    output = Path(os.environ.get("GRAPHEVOLVE_METRIC_FILE", "metrics.json"))
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
