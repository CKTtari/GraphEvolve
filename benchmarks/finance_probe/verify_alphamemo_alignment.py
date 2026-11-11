"""Check AlphaMemo labels against the existing public training rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from alphamemo_alignment import aligned_targets, load_csi300_panel, load_settlement_open


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("provider", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = pd.read_parquet(args.prepared / "task" / "train.parquet", columns=["date", "symbol", "target"])
    calendar = pd.DatetimeIndex(pd.to_datetime(
        (args.provider / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()))
    last = calendar.get_indexer([pd.Timestamp(rows.date.max())])[0]
    if last < 0 or last + 2 >= len(calendar):
        raise ValueError("provider calendar does not contain two settlement sessions")
    panel = load_csi300_panel(args.provider, str(rows.date.min()), str(calendar[last + 2]))
    candidate = aligned_targets(panel, rows, load_settlement_open(panel, args.provider))
    reference = rows.target.to_numpy(dtype=float)
    both = np.isfinite(candidate) & np.isfinite(reference)
    result = {"rows": len(rows), "matched": int(both.sum()),
              "reference_only": int((np.isfinite(reference) & ~np.isfinite(candidate)).sum()),
              "candidate_only": int((~np.isfinite(reference) & np.isfinite(candidate)).sum()),
              "max_abs_difference": float(np.max(np.abs(candidate[both] - reference[both]))) if both.any() else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
    if result["reference_only"] or result["candidate_only"] or not both.any() or result["max_abs_difference"] > 1e-6:
        raise ValueError("AlphaMemo and benchmark labels do not match")


if __name__ == "__main__":
    main()
