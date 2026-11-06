"""Run transparent, inexpensive baselines on the retrospective pilot validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    train = pd.read_csv(args.data / "train.csv.gz")
    valid = pd.read_csv(args.data / "validation.csv.gz")
    features = ["return_5", "return_20"]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[features], train.target)
    valid["ridge"] = model.predict(valid[features])
    valid["momentum"] = valid.return_5
    valid["reversal"] = -valid.return_5
    results = {}
    for name in ("ridge", "momentum", "reversal"):
        daily = valid.groupby("date").apply(
            lambda g, column=name: g[column].rank().corr(g.target.rank()), include_groups=False
        ).dropna()
        results[name] = {"mean_daily_rank_ic": float(daily.mean()), "days": len(daily)}
    print(json.dumps({"results": results, "train_rows": len(train), "validation_rows": len(valid),
                      "wall_seconds": round(perf_counter() - started, 2)}, indent=2))


if __name__ == "__main__":
    main()
