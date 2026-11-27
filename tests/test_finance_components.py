import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_conditional_rolling_std_matches_window_reference_with_gaps():
    from benchmarks.finance_probe.components.finance_components import (
        conditional_rolling_std,
    )

    values = pd.Series([np.nan, 1., 2., -1., np.nan, 4., -3., 2., -1., -2., 5., 0.])
    groups = pd.Series(['a'] * 7 + ['b'] * 5)
    for positive in (True, False):
        condition = values > 0 if positive else values < 0
        result = conditional_rolling_std(values, groups=groups, condition=condition,
                                         window=5, min_periods=3, min_selected=2)
        def reference(window, positive=positive):
            selected = window[window > 0] if positive else window[window < 0]
            return selected.std(ddof=1) if len(selected) >= 2 else np.nan
        expected = values.groupby(groups).transform(
            lambda s: s.rolling(5, min_periods=3).apply(reference, raw=True))
        pd.testing.assert_series_equal(result, expected, rtol=1e-10, atol=1e-12)


def test_factorminer_export_fills_empty_admission_set_from_training_statistics():
    path = Path(__file__).resolve().parents[1] / 'benchmarks/finance_probe/run_factorminer_common.py'
    spec = importlib.util.spec_from_file_location('factorminer_common', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prompt = ('Available: $open, $close, $volume\n'
              '- CsRank(Sub($close,$vwap))\n'
              '- Explore $amt and $vwap\n'
              '- CsRank(Sub($close,$open))\nKeep native memory and search rules.')
    actual = module.prompt_for_available_inputs(prompt, module.FEATURES)
    assert '$amt' not in actual and '$vwap' not in actual
    assert 'Available: $open, $close, $volume' in actual
    assert 'CsRank(Sub($close,$open))' in actual and 'Keep native memory and search rules.' in actual
    rows = [
        {'formula': 'qualified', 'ic': 0.05, 'icir': 0.6, 'admitted': True},
        {'formula': 'strong_rejected', 'ic': 0.07, 'icir': 0.2, 'admitted': False},
        {'formula': 'other', 'ic': 0.03, 'icir': 0.1, 'admitted': False},
    ]
    selected, _, _ = module.paper_export_selection(rows, limit=2)
    assert [row['formula'] for row in selected] == ['qualified', 'strong_rejected']
    selected, preferred, _ = module.paper_export_selection(rows[1:], limit=2)
    assert not preferred
    assert [row['formula'] for row in selected] == ['strong_rejected', 'other']


def _components():
    path = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe/components/finance_components.py"
    spec = importlib.util.spec_from_file_location("finance_components", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_factor_matrix_sparse_dates_preserve_order_and_reject_bad_keys():
    from benchmarks.finance_probe.factor_function_entry import factor_matrix

    factors = pd.DataFrame({'date': pd.to_datetime(['2024-01-01']*2+['2024-01-02']*2),
                            'symbol': ['a', 'b']*2, 'x': [1., np.nan, 3., 4.]})
    rows = factors.iloc[[3, 1, 3]][['date', 'symbol']]
    before = factors.copy(deep=True)
    expected = factors.set_index(['date', 'symbol']).reindex(pd.MultiIndex.from_frame(rows)).to_numpy(dtype=np.float32)
    matrix, columns = factor_matrix(factors, rows)
    np.testing.assert_array_equal(matrix, expected)
    assert columns == ['x']
    pd.testing.assert_frame_equal(factors, before)
    with pytest.raises(ValueError, match='exactly one'):
        factor_matrix(pd.concat([factors, factors.iloc[:1]]), rows)
    with pytest.raises(ValueError, match='exactly one'):
        factor_matrix(factors, rows.assign(symbol='missing'))


def test_session_gap_rank_isolation_and_prediction_integrity():
    component = _components()
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02",
                                                   "2024-01-03", "2024-01-03", "2024-01-04"]),
                          "feature": [2.0, 1.0, 9.0, 1.0, 2.0, 3.0]})
    fit, val = component.chronological_split(frame.date, validation_sessions=1, gap_sessions=1)
    assert fit.tolist() == [True, True, True, False, False, False]
    assert val.tolist() == [False, False, False, False, False, True]
    ranked = component.cross_sectional_rank(frame, date_column="date", columns=["feature"])
    assert ranked.feature.iloc[:2].tolist() == [1.0, 0.5]
    changed = frame.copy()
    changed.loc[changed.date == "2024-01-04", "feature"] = 9999
    assert component.cross_sectional_rank(changed, date_column="date", columns=["feature"]).iloc[:2].equals(
        ranked.iloc[:2])
    assert component.prediction_frame(["a", "b"], [2, 1]).id.tolist() == ["a", "b"]
    with pytest.raises(ValueError):
        component.prediction_frame(["a", "b"], [2, np.nan])


def test_calendar_alignment_retains_missing_sessions_without_filling():
    component = _components()
    sessions = pd.to_datetime(['2024-01-02', '2024-01-03', '2024-01-04'])
    frame = pd.DataFrame({'date': sessions[[0, 2]], 'symbol': ['a', 'a'], 'close': [10., 12.]})
    aligned = component.align_trading_sessions(frame, sessions=sessions, date_column='date',
                                               symbol_column='symbol', columns=['close'])
    assert aligned['_observed'].tolist() == [True, False, True]
    assert np.isnan(aligned.close.iloc[1])
    lag = aligned.groupby('symbol').close.shift(1)
    assert np.isnan(lag.iloc[2])  # Previous session is missing, not the earlier observed price 10.
    changed = frame.copy()
    changed.loc[1, 'close'] = 999
    other = component.align_trading_sessions(changed, sessions=sessions, date_column='date',
                                             symbol_column='symbol', columns=['close'])
    pd.testing.assert_frame_equal(aligned.iloc[:2], other.iloc[:2])
    with pytest.raises(ValueError):
        component.align_trading_sessions(pd.concat([frame, frame]), sessions=sessions,
            date_column='date', symbol_column='symbol', columns=['close'])


def test_session_operators_preserve_gaps_and_ignore_future_values():
    c = _components()
    sessions = pd.date_range('2024-01-01', periods=4)
    frame = pd.DataFrame({'date': sessions[[0, 2, 3]], 'symbol': ['a'] * 3, 'close': [10., 12., 20.]})
    aligned = c.align_trading_sessions(frame, sessions=sessions, date_column='date',
                                        symbol_column='symbol', columns=['close'])
    lag = c.session_lag(aligned, symbol_column='symbol', columns=['close'], periods=1)
    assert np.isnan(lag.close.iloc[2]) and lag.close.iloc[3] == 12.
    rolling = c.session_rolling(aligned, symbol_column='symbol', columns=['close'],
                                window=2, statistic='mean', min_periods=2)
    assert np.isnan(rolling.close.iloc[2]) and rolling.close.iloc[3] == 16.
    changed = aligned.copy()
    changed.loc[3, 'close'] = 999
    pd.testing.assert_frame_equal(rolling.iloc[:3], c.session_rolling(changed, symbol_column='symbol',
        columns=['close'], window=2, statistic='mean', min_periods=2).iloc[:3])
    with pytest.raises(ValueError):
        c.session_lag(aligned, symbol_column='symbol', columns=['close'], periods=-1)


def test_normalization_is_per_date_and_preserves_missing_and_constant_values():
    c = _components()
    frame = pd.DataFrame({'date': ['a'] * 3 + ['b'] * 3,
                          'x': [1., 2., 3., 100., 200., np.nan], 'constant': [2.] * 6})
    z = c.cross_sectional_normalize(frame, date_column='date', columns=['x', 'constant'], method='zscore')
    assert z.x.iloc[:3].mean() == pytest.approx(0.) and z.x.iloc[:3].std(ddof=0) == pytest.approx(1.)
    assert np.isnan(z.x.iloc[5]) and z.constant.isna().all()
    changed = frame.copy()
    changed.loc[3:, 'x'] = 0.
    pd.testing.assert_frame_equal(z.iloc[:3], c.cross_sectional_normalize(changed, date_column='date',
        columns=['x', 'constant'], method='zscore', clip_quantiles=(0., 1.)).iloc[:3])


@pytest.mark.parametrize('ddof', [0, 1])
def test_builtin_normalization_matches_callback_reference_with_clipping(ddof):
    c = _components()
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({'date': np.repeat(np.arange(8), 20), 'x': rng.normal(size=160),
                          'constant': np.ones(160)})
    frame.loc[[1, 20, 44], 'x'] = np.nan
    columns = ['x', 'constant']
    values = frame[columns]
    grouped = values.groupby(frame.date, sort=False)
    values = values.clip(lower=grouped.transform(lambda s: s.quantile(.05)),
                         upper=grouped.transform(lambda s: s.quantile(.95)))
    grouped = values.groupby(frame.date, sort=False)
    expected = (values-grouped.transform('mean'))/grouped.transform(lambda s: s.std(ddof=ddof)).replace(0, np.nan)
    actual = c.cross_sectional_normalize(frame, date_column='date', columns=columns,
        method='zscore', ddof=ddof, clip_quantiles=(.05, .95))
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)


def test_catalog_parameters_and_relevance_work_with_native_ranker():
    import json

    c = _components()
    catalog = c.component_catalog()
    assert json.loads(json.dumps(catalog))['transforms']['session_rolling']['signature']
    assert 'group' in catalog['models']['lightgbm_ranker']['fit_signature']
    target = pd.Series([-.1, .2, .2, .3, .1, -.2])
    dates = pd.Series(['a'] * 3 + ['b'] * 3)
    labels = c.ranking_relevance(target, dates=dates, grades=3)
    assert labels.iloc[1] == labels.iloc[2] and labels.iloc[0] < labels.iloc[1]
    model = c.lightgbm_ranker(n_estimators=2, num_leaves=3, min_child_samples=1, n_jobs=1,
                              label_gain=list(range(3)), random_state=42, verbosity=-1)
    x = pd.DataFrame({'feature': [1., 2., 2., 3., 1., 0.]})
    model.fit(x, labels, group=[3, 3])
    assert np.isfinite(model.predict(x)).all()
    assert model.get_params()['n_estimators'] == 2
    with pytest.raises(ValueError):
        c.ranking_relevance(target, dates=dates.set_axis(range(10, 16)), grades=3)


def test_optional_component_task_is_separate_and_editable(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks/finance_probe"
    source, target = tmp_path / "source", tmp_path / "with_components"
    (source / "task").mkdir(parents=True)
    (source / "private_evaluator").mkdir()
    (source / "task/train.parquet").write_bytes(b"train")
    (source / "task/test.parquet").write_bytes(b"test")
    subprocess.run([sys.executable, str(root / "prepare_optional_components.py"), str(source), str(target)],
                   check=True, capture_output=True)
    assert not (source / "task/finance_components.py").exists()
    assert (target / "task/finance_components.py").is_file()
    spec = importlib.util.spec_from_file_location("run_alpha158", root / "run_alpha158.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    assert adapter.make_contract(source).editable_paths == ["solution.py"]
    contract = adapter.make_contract(target)
    assert contract.editable_paths == ["solution.py", "finance_components.py"]
    assert "optional editable finance_components.py" in contract.description
    assert (target/'task/component_catalog.json').is_file()
    assert 'component_catalog.json' in contract.allowed_data_paths
    assert 'component_catalog.json' in contract.protected_paths
    (target / "manifest.json").write_text('{"feature_mode":"common_ohlcv"}', encoding="utf-8")
    raw_contract = adapter.make_contract(target)
    assert "open_, high, low, close and volume" in raw_contract.description
    assert "158 Qlib Alpha158" not in raw_contract.description


def test_local_component_import_is_allowed_but_undeclared_dependency_is_not(tmp_path):
    from graphevolve.execution import Verifier
    from graphevolve.schemas import TaskContract

    script = tmp_path / "solution.py"
    (tmp_path / "finance_components.py").write_text("value = 1\n", encoding="utf-8")
    contract = TaskContract(task_id="test", description="test", workspace_template=str(tmp_path),
                            allowed_data_paths=[], run_command=[sys.executable, "solution.py"],
                            metric_name="score", allowed_dependencies=["numpy"])
    script.write_text("import finance_components\n", encoding="utf-8")
    assert Verifier._dependency_checks(script, contract)[0]["passed"]
    script.write_text("import finance_components\nimport undeclared_dependency\n", encoding="utf-8")
    assert not Verifier._dependency_checks(script, contract)[0]["passed"]
