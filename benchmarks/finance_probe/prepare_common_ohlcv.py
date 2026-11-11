"""Create a separate common raw-OHLCV task with the original independent evaluator."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from alphamemo_alignment import load_csi300_panel


def feature_rows(panel, rows: pd.DataFrame) -> pd.DataFrame:
    date_idx = panel.dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.date)))
    symbol_idx = pd.Index(panel.instruments).get_indexer(rows.symbol.astype(str))
    if (date_idx < 0).any() or (symbol_idx < 0).any() or not panel.active[date_idx, symbol_idx].all():
        raise ValueError("source rows do not match the signal-date universe")
    out = rows.copy()
    for name in ("open_", "high", "low", "close", "volume"):
        out[name] = panel.features[name][date_idx, symbol_idx]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("provider", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("output already exists")
    train = pd.read_parquet(args.prepared / "task/train.parquet", columns=["date", "symbol", "target"])
    test = pd.read_parquet(args.prepared / "task/test.parquet", columns=["id", "date", "symbol"])
    first_signal = pd.Timestamp(train.date.min())
    start = first_signal - pd.Timedelta(days=180)
    panel = load_csi300_panel(args.provider, str(start),
                              str(max(train.date.max(), test.date.max())))
    args.output.mkdir(parents=True)
    (args.output / "task").mkdir()
    feature_rows(panel, train).to_parquet(args.output / "task/train.parquet", index=False)
    feature_rows(panel, test).to_parquet(args.output / "task/test.parquet", index=False)
    history_dates = panel.dates < first_signal
    date_idx, symbol_idx = np.where(panel.active & history_dates[:, None])
    history = pd.DataFrame({"date": panel.dates[date_idx],
                            "symbol": pd.Index(panel.instruments).to_numpy()[symbol_idx]})
    for name in ("open_", "high", "low", "close", "volume"):
        history[name] = panel.features[name][date_idx, symbol_idx]
    history.to_parquet(args.output / "task/history.parquet", index=False)
    from sspm.seeds import default_seed_formulas

    (args.output / "task/seed_factors.json").write_text(
        json.dumps(default_seed_formulas(), ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copytree(args.prepared / "private_evaluator", args.output / "private_evaluator")
    manifest = json.loads((args.prepared / "manifest.json").read_text(encoding="utf-8"))
    manifest["feature_mode"] = "common_ohlcv"
    manifest["source_prepared"] = str(args.prepared.resolve())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"train_rows": len(train), "test_rows": len(test), "history_rows": len(history),
                      "feature_mode": "common_ohlcv"}), flush=True)


if __name__ == "__main__":
    main()
