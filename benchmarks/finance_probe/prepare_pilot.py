"""Build a small retrospective forecasting pilot from the audited local Qlib data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calendar = pd.DatetimeIndex(pd.to_datetime(
        (args.data / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
    ))
    members = pd.read_csv(args.data / "instruments/csi300.txt", sep="\t",
                          names=["symbol", "start", "end"], parse_dates=["start", "end"])
    chunks = []
    for symbol, intervals in members.groupby("symbol"):
        file = args.data / "features" / symbol.lower() / "close.day.bin"
        if not file.exists():
            continue
        raw = np.fromfile(file, dtype="<f4")
        if len(raw) < 22:
            continue
        offset = int(raw[0])
        if offset < 0 or offset >= len(calendar):
            continue
        n = min(len(raw) - 1, len(calendar) - offset)
        prices = pd.Series(raw[1:n + 1], index=calendar[offset:offset + n], dtype="float64")
        active = np.zeros(n, dtype=bool)
        for row in intervals.itertuples(index=False):
            active |= (prices.index >= row.start) & (prices.index <= row.end)
        frame = pd.DataFrame({"date": prices.index, "symbol": symbol,
                              "return_5": prices.pct_change(5, fill_method=None).values,
                              "return_20": prices.pct_change(20, fill_method=None).values,
                              "target": (prices.shift(-1) / prices - 1).values,
                              "label_date": prices.index.to_series().shift(-1).values})
        frame = frame[active & (frame.date >= "2021-01-01") & (frame.date < "2025-01-01")]
        # The next-day label must mature inside its designated split.
        frame = frame[(frame.date.dt.year == frame.label_date.dt.year)]
        chunks.append(frame)
    result = pd.concat(chunks, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    # Eligibility must use features known on the signal date, never the future
    # label. Only training rows require an already-matured observed target.
    result = result.dropna(subset=["return_5", "return_20"])
    result["date"] = result.date.dt.strftime("%Y-%m-%d")
    result["label_date"] = result.label_date.dt.strftime("%Y-%m-%d")
    args.output.mkdir(parents=True, exist_ok=True)
    result[result.date < "2024-01-01"].dropna(subset=["target"]).to_csv(args.output / "train.csv.gz", index=False)
    result[result.date >= "2024-01-01"].to_csv(args.output / "validation.csv.gz", index=False)
    print(f"rows={len(result)} dates={result.date.nunique()} symbols={result.symbol.nunique()}")


if __name__ == "__main__":
    main()
