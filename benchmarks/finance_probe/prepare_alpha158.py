"""Build time-split Qlib Alpha158 inputs and next-open to next-open labels."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernels", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {args.output}")
    qlib.init(provider_uri=str(args.data.resolve()), region=REG_CN, kernels=args.kernels,
              expression_cache=None, dataset_cache=None)
    fields, names = Alpha158DL.get_feature_config({
        "kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
        "rolling": {},
    })
    label_expression = "Ref($open,-2)/Ref($open,-1)-1"
    print(f"loading {len(names)} Qlib features and next-open label", flush=True)
    raw = D.features(D.instruments("csi300"), fields + [label_expression],
                     start_time="2021-01-01", end_time="2025-12-31", freq="day")
    if raw.shape[1] != len(names) + 1 or len(set(names)) != len(names):
        raise ValueError("Alpha158 output columns do not match the feature manifest")
    raw.columns = [*names, "target"]
    data = raw.reset_index().rename(columns={"instrument": "symbol", "datetime": "date"})
    data = data.replace([np.inf, -np.inf], np.nan)
    calendar = pd.DatetimeIndex(pd.to_datetime(
        (args.data / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()))
    positions = calendar.get_indexer(data.date)
    if (positions < 0).any() or (positions + 2 >= len(calendar)).any():
        raise ValueError("signal dates must have two following calendar sessions")
    data["label_date"] = calendar.take(positions + 2)
    data[names] = data[names].astype("float32")
    data = data.sort_values(["date", "symbol"]).reset_index(drop=True)
    splits = {"train": ("2021-01-01", "2023-12-31"),
              "validation": ("2024-01-01", "2024-12-31"),
              "test": ("2025-01-01", "2025-12-31")}
    frames = {}
    for name, (start, end) in splits.items():
        frame = data[(data.date >= start) & (data.date <= end) & (data.label_date <= end)].copy()
        if name == "train":
            frame = frame.dropna(subset=["target"])
        if frame.empty:
            raise ValueError(f"empty {name} split")
        frames[name] = frame
    public = args.output / "task"
    private = args.output / "private_evaluator"
    heldout = args.output / "independent_evaluation"
    for path in (public, private, heldout):
        path.mkdir(parents=True, exist_ok=True)
    frames["train"].drop(columns="label_date").to_parquet(public / "train.parquet", index=False)
    for name, task_path, label_path in (
        ("validation", public / "test.parquet", private / "test_labels.csv"),
        ("test", heldout / "test.parquet", heldout / "test_labels.csv"),
    ):
        frame = frames[name].copy()
        frame.insert(0, "id", np.arange(len(frame)))
        frame.drop(columns=["target", "label_date"]).to_parquet(task_path, index=False)
        frame[["id", "date", "target"]].to_csv(label_path, index=False)
    shutil.copy2(Path(__file__).with_name("evaluate_alpha158.py"), private / "evaluate.py")
    shutil.copy2(Path(__file__).with_name("evaluate_alpha158.py"), heldout / "evaluate.py")
    manifest = {"universe": "community Qlib csi300 membership", "feature_set": "Qlib Alpha158",
                "feature_count": len(names), "features": names,
                "label": label_expression, "splits": splits,
                "rows": {name: len(frame) for name, frame in frames.items()},
                "missing_labels": {name: int(frame.target.isna().sum()) for name, frame in frames.items()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
