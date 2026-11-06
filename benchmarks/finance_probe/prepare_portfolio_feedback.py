"""Prepare a separate task copy whose private evaluator adds Qlib portfolio feedback."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qlib-data", type=Path, required=True)
    parser.add_argument("--python-path", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = args.prepared.resolve()
    target = args.output.resolve()
    data = args.qlib_data.resolve()
    if not (data / "calendars" / "day.txt").is_file():
        raise FileNotFoundError(f"missing Qlib calendar in {data}")
    if not all(path.resolve().is_dir() for path in args.python_path):
        raise FileNotFoundError("one or more Qlib Python paths do not exist")
    (target / "task").mkdir(parents=True)
    private = target / "private_evaluator"
    private.mkdir()
    for name in ("train.parquet", "test.parquet"):
        original, destination = source / "task" / name, target / "task" / name
        try:
            os.link(original, destination)
        except OSError:
            shutil.copy2(original, destination)
    shutil.copy2(source / "private_evaluator" / "test_labels.csv", private / "test_labels.csv")
    shutil.copy2(Path(__file__).with_name("evaluate_alpha158.py"), private / "rank_eval.py")
    shutil.copy2(Path(__file__).with_name("evaluate_alpha158_portfolio.py"), private / "evaluate.py")
    shutil.copy2(Path(__file__).with_name("qlib_portfolio.py"), private / "portfolio_eval.py")
    pd.read_parquet(source / "task" / "test.parquet", columns=["id", "date", "symbol"]).to_parquet(
        private / "signal_rows.parquet", index=False,
    )
    (private / "portfolio_config.json").write_text(json.dumps({
        "qlib_data": str(data), "python_paths": [str(path.resolve()) for path in args.python_path],
    }, indent=2), encoding="utf-8")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    manifest["evaluation"] = "rank IC plus fixed Qlib daily open round-trip portfolio"
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {target}", flush=True)


if __name__ == "__main__":
    main()
