import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _alignment():
    path = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe/alphamemo_alignment.py"
    spec = importlib.util.spec_from_file_location("alphamemo_alignment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_next_open_labels_and_row_order():
    module = _alignment()
    dates = pd.date_range("2024-01-01", periods=4)
    panel = SimpleNamespace(dates=dates, instruments=["a", "b"], active=np.ones((4, 2), dtype=bool),
                            features={"open_": np.array([[1, 3], [2, 6], [4, 9], [8, 18]])})
    rows = pd.DataFrame({"date": [dates[1], dates[0], dates[3]], "symbol": ["b", "a", "b"]})
    result = module.aligned_targets(panel, rows)
    np.testing.assert_allclose(result[:2], [1.0, 1.0])
    assert np.isnan(result[-1])


def test_exited_stock_still_uses_actual_settlement_open():
    module = _alignment()
    dates = pd.date_range("2024-01-01", periods=3)
    panel = SimpleNamespace(dates=dates, instruments=["a"], active=np.array([[True], [False], [False]]),
                            features={"open_": np.array([[1.0], [np.nan], [np.nan]])})
    rows = pd.DataFrame({"date": [dates[0]], "symbol": ["a"]})
    assert module.aligned_targets(panel, rows, np.array([[1.0], [2.0], [3.0]]))[0] == 0.5


def test_downstream_factors_follow_requested_row_order(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("alphamemo_downstream", root / "alphamemo_downstream.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dates = pd.date_range("2024-01-01", periods=2)
    panel = SimpleNamespace(dates=dates, instruments=["a", "b"], active=np.ones((2, 2), dtype=bool),
                            features={"close": np.array([[1.0, 2.0], [3.0, 4.0]])})
    rows = pd.DataFrame({"date": [dates[1], dates[0]], "symbol": ["b", "a"]})
    result = module.factor_matrix(panel, rows, ["$close"])
    np.testing.assert_array_equal(result[:, 0], [4.0, 1.0])


def test_common_ohlcv_rows_preserve_universe_order(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("prepare_common_ohlcv", root / "prepare_common_ohlcv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dates = pd.date_range("2024-01-01", periods=2)
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    panel = SimpleNamespace(dates=dates, instruments=["a", "b"], active=np.ones((2, 2), dtype=bool),
                            features={name: values for name in ("open_", "high", "low", "close", "volume")})
    rows = pd.DataFrame({"date": [dates[1], dates[0]], "symbol": ["b", "a"]})
    assert module.feature_rows(panel, rows).close.tolist() == [4.0, 1.0]
