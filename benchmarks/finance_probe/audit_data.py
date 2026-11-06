"""Audit a local Qlib-format CSI 300 dataset; does not modify input data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="extracted qlib_bin directory")
    parser.add_argument("--official-xls", type=Path)
    parser.add_argument("--smoke", action="store_true", help="run a small numerical input/output check")
    args = parser.parse_args()
    calendar = pd.DatetimeIndex(pd.to_datetime(
        (args.data / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
    ))
    rows = pd.read_csv(
        args.data / "instruments/csi300.txt", sep="\t",
        names=["symbol", "start", "end"], parse_dates=["start", "end"],
    )
    names = sorted(rows.symbol.unique())
    lookup = {symbol: index for index, symbol in enumerate(names)}
    membership = np.zeros((len(calendar), len(names)), dtype=bool)
    for row in rows.itertuples(index=False):
        start = calendar.searchsorted(row.start, "left")
        end = calendar.searchsorted(row.end, "right")
        membership[start:end, lookup[row.symbol]] = True
    counts = membership.sum(axis=1)
    window = (calendar >= "2008-01-01") & (calendar <= "2025-12-31")
    abnormal = np.flatnonzero(window & (counts != 300))
    result = {
        "calendar_start": str(calendar.min().date()),
        "calendar_end": str(calendar.max().date()),
        "historical_symbols": len(names),
        "audit_days": int(window.sum()),
        "non_300_days": [
            {"date": str(calendar[i].date()), "count": int(counts[i])}
            for i in abnormal
        ],
    }
    if args.official_xls:
        official = pd.read_excel(
            args.official_xls, dtype={"成份券代码Constituent Code": str}
        )
        comparisons = []
        for date in official["日期Date"].unique():
            day = pd.to_datetime(str(date))
            at_date = rows[(rows.start <= day) & (rows.end >= day)]
            recorded = set(at_date.symbol.str[2:])
            published = set(
                official.loc[
                    official["日期Date"] == date, "成份券代码Constituent Code"
                ].str.zfill(6)
            )
            comparisons.append({
                "date": str(day.date()), "official_count": len(published),
                "local_only": sorted(recorded - published),
                "official_only": sorted(published - recorded),
            })
        result["official_comparisons"] = comparisons
    if args.smoke:
        prices = np.full(membership.shape, np.nan, dtype="float32")
        missing = []
        for index, symbol in enumerate(names):
            file = args.data / "features" / symbol.lower() / "close.day.bin"
            if not file.exists():
                missing.append(symbol)
                continue
            values = np.fromfile(file, dtype="<f4")
            if not len(values):
                continue
            start = int(values[0])
            length = min(len(values) - 1, len(calendar) - start)
            if start >= 0 and length > 0:
                prices[start:start + length, index] = values[1:1 + length]
        missing_share = (membership[window] & ~np.isfinite(prices[window])).sum()
        missing_share /= membership[window].sum()
        correlations, active_counts = [], []
        smoke_window = (calendar >= "2020-01-01") & (calendar <= "2022-12-31")
        for t in np.flatnonzero(smoke_window):
            if t < 5 or t + 1 >= len(calendar):
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                previous = prices[t] / prices[t - 5] - 1
                following = prices[t + 1] / prices[t] - 1
            valid = (membership[t] & np.isfinite(previous) & np.isfinite(following)
                     & (prices[t - 5] > 0) & (prices[t] > 0))
            if valid.sum() >= 30:
                correlation = pd.Series(previous[valid]).rank().corr(
                    pd.Series(following[valid]).rank()
                )
                if pd.notna(correlation):
                    correlations.append(float(correlation))
                    active_counts.append(int(valid.sum()))
        result["smoke"] = {
            "missing_close_symbols": missing,
            "missing_active_close_share_2008_2025": round(float(missing_share), 6),
            "scored_days_2020_2022": len(correlations),
            "mean_daily_spearman": round(float(np.mean(correlations)), 6) if correlations else None,
            "mean_scored_assets": round(float(np.mean(active_counts)), 1) if active_counts else None,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
