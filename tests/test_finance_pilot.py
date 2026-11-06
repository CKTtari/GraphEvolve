"""Regression checks for financial pilot data separation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def test_future_missing_price_does_not_remove_prior_public_row(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe/prepare_pilot.py"
    days = pd.bdate_range("2023-12-01", "2024-02-01")
    data = tmp_path / "qlib"
    (data / "calendars").mkdir(parents=True)
    (data / "instruments").mkdir()
    (data / "features/sh600000").mkdir(parents=True)
    (data / "calendars/day.txt").write_text(
        "\n".join(days.strftime("%Y-%m-%d")), encoding="utf-8"
    )
    (data / "instruments/csi300.txt").write_text(
        "SH600000\t2023-12-01\t2024-02-01\n", encoding="utf-8"
    )
    price_file = data / "features/sh600000/close.day.bin"
    prices = np.arange(1, len(days) + 1, dtype="float32") + 100
    np.r_[np.float32(0), prices].astype("<f4").tofile(price_file)
    before = tmp_path / "before"
    subprocess.run([sys.executable, str(script), str(data), str(before)], check=True)
    prices[days.get_loc("2024-01-16")] = np.nan
    np.r_[np.float32(0), prices].astype("<f4").tofile(price_file)
    after = tmp_path / "after"
    subprocess.run([sys.executable, str(script), str(data), str(after)], check=True)
    first = pd.read_csv(before / "validation.csv.gz").set_index("date").loc["2024-01-15"]
    second = pd.read_csv(after / "validation.csv.gz").set_index("date").loc["2024-01-15"]
    assert pd.notna(first.target) and pd.isna(second.target)
    assert first.symbol == second.symbol
    assert first.return_5 == second.return_5 and first.return_20 == second.return_20
