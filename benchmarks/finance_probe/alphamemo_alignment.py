"""Alignment helpers for the upstream AlphaMemo Qlib data adapter."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cache" / "finance_probe" / "reference_alphamemo"))


def next_open_return(open_prices: np.ndarray) -> np.ndarray:
    """Signal on t close; enter on t+1 open and exit on t+2 open."""
    prices = np.asarray(open_prices, dtype=float)
    if prices.ndim != 2:
        raise ValueError("open_prices must have shape (sessions, instruments)")
    result = np.full(prices.shape, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        result[:-2] = prices[2:] / prices[1:-1] - 1.0
    result[~np.isfinite(result)] = np.nan
    return result


def load_csi300_panel(provider: Path, start: str, end: str):
    return load_china_panel(provider, start, end, market='csi300')


def load_china_panel(provider: Path, start: str, end: str, *, market: str):
    """Use AlphaMemo's native panel loading and dynamic constituent handling."""
    from sspm.evaluation.qlib_data import MARKET_SPECS, load_qlib_panel

    if market not in {'csi300', 'csi500'}:
        raise ValueError(f'Unsupported Chinese equity universe: {market}')
    if "csi300" not in MARKET_SPECS:
        MARKET_SPECS["csi300"] = replace(MARKET_SPECS["csi500"], name="csi300",
                                         qlib_market="csi300", instrument_file="csi300.txt",
                                         benchmark="SH000300")
    return load_qlib_panel(market=market, provider_uri=str(provider), start_time=start, end_time=end)


def load_settlement_open(panel, provider: Path) -> np.ndarray:
    """Read opens without future constituent masking; membership is checked at signal time."""
    from sspm.evaluation.qlib_data import _read_calendar, _read_feature_bin

    calendar = _read_calendar(provider)
    positions = calendar.get_indexer(panel.dates)
    if (positions < 0).any():
        raise ValueError("panel sessions are missing from the provider calendar")
    opens = np.full((len(panel.dates), len(panel.instruments)), np.nan, dtype=float)
    for j, symbol in enumerate(panel.instruments):
        opens[:, j] = _read_feature_bin(provider, symbol, "open", len(calendar))[positions]
    return opens


def aligned_targets(panel, rows: pd.DataFrame, settlement_open: np.ndarray | None = None) -> np.ndarray:
    """Project AlphaMemo's next-open labels into the benchmark's exact row order."""
    dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
    date_positions = panel.dates.get_indexer(dates)
    symbol_positions = pd.Index(panel.instruments).get_indexer(rows["symbol"].astype(str))
    if (date_positions < 0).any() or (symbol_positions < 0).any():
        raise ValueError("benchmark rows contain a date or symbol absent from the AlphaMemo panel")
    prices = panel.features["open_"] if settlement_open is None else settlement_open
    if prices.shape != panel.active.shape:
        raise ValueError("settlement opens do not match the panel shape")
    if not panel.active[date_positions, symbol_positions].all():
        raise ValueError("benchmark row is outside the signal-date universe")
    return next_open_return(prices)[date_positions, symbol_positions]
