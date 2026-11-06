"""Create public inputs and a separate search evaluator for a local smoke pilot."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    public = args.output / "task"
    private = args.output / "private_evaluator"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    training = pd.read_csv(args.prepared / "train.csv.gz").drop(columns="label_date")
    validation = pd.read_csv(args.prepared / "validation.csv.gz").drop(columns="label_date")
    validation.insert(0, "id", range(len(validation)))
    training.to_csv(public / "train.csv", index=False)
    validation.drop(columns="target").to_csv(public / "test.csv", index=False)
    validation[["id", "date", "target"]].to_csv(private / "test_labels.csv", index=False)
    shutil.copy2(Path(__file__).with_name("evaluate_rank_ic.py"), private / "evaluate.py")
    print(f"public={public.resolve()} private={private.resolve()} rows={len(validation)}")


if __name__ == "__main__":
    main()
