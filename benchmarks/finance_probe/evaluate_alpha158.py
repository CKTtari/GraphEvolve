"""Evaluate one signal using daily IC and Rank IC with fixed row alignment."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    predictions = pd.read_csv("predictions.csv")
    labels = pd.read_csv("test_labels.csv")
    if (list(predictions.columns) != ["id", "score"] or labels.id.duplicated().any()
            or not predictions.id.equals(labels.id)):
        raise ValueError("predictions must contain id,score in the evaluation row order")
    score = pd.to_numeric(predictions.score, errors="raise")
    if not np.isfinite(score).all():
        raise ValueError("all prediction scores must be finite")
    data = labels.assign(score=score).dropna(subset=["target"])
    daily = data.groupby("date").apply(
        lambda frame: pd.Series({"ic": frame.score.corr(frame.target),
                                 "rank_ic": frame.score.rank().corr(frame.target.rank())}),
        include_groups=False,
    )
    if daily.empty or daily.isna().any().any():
        raise ValueError("daily correlation is undefined")
    rank_sd = float(daily.rank_ic.std(ddof=1))
    metrics = {"rank_ic": float(daily.rank_ic.mean()), "ic": float(daily.ic.mean()),
               "rank_icir": float(daily.rank_ic.mean() / rank_sd) if rank_sd > 0 else 0.0,
               "scored_dates": len(daily), "unobserved_labels": int(labels.target.isna().sum()),
               "total_rows": len(labels)}
    context_path = Path('evidence_context.json')
    if context_path.is_file():
        context = json.loads(context_path.read_text(encoding='utf8'))
        metrics['_evidence'] = {'context': context, 'metric_name': 'rank_ic', 'aggregation': 'mean',
                                'units': [{'unit_id': str(date), 'value': float(row.rank_ic),
                                           'block': f'{pd.Timestamp(date).year}-Q{pd.Timestamp(date).quarter}'}
                                          for date, row in daily.iterrows()]}
    Path(os.environ.get("GRAPHEVOLVE_METRIC_FILE", "metrics.json")).write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != '_evidence'}), flush=True)


if __name__ == "__main__":
    main()
