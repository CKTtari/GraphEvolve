"""Fit and retain a fixed LightGBM reference on the common Alpha158 training split."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", choices=["standardized", "raw"], default="standardized")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    train = pd.read_parquet(args.prepared / "task" / "train.parquet")
    test = pd.read_parquet(args.prepared / "task" / "test.parquet")
    features = [column for column in train.columns if column not in {"date", "symbol", "target"}]
    if not features or any(column not in test for column in features):
        raise ValueError("training and prediction feature columns do not match")
    groups = train.groupby("date").target
    target = ((train.target - groups.transform("mean")) / groups.transform("std")
              if args.target == "standardized" else train.target)
    valid = np.isfinite(target)
    model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          max_depth=8, subsample=0.9, colsample_bytree=0.9,
                          random_state=args.seed, n_jobs=args.threads, verbosity=-1)
    model.fit(train.loc[valid, features], target.loc[valid])
    predictions = model.predict(test[features])
    pd.DataFrame({"id": test.id, "score": predictions}).to_csv(args.output / "predictions.csv", index=False)
    joblib.dump({"model": model, "features": features}, args.output / "model.joblib")
    (args.output / "run.json").write_text(json.dumps({"seed": args.seed, "threads": args.threads,
        "model": "LightGBM", "target": args.target, "n_estimators": 300, "feature_count": len(features),
        "wall_seconds": round(time.monotonic() - started, 3)}, indent=2), encoding="utf-8")
    print((args.output / "run.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
