"""Protect alignment and parity of the shared fixed factor learner."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('fixed_evaluator', ROOT/'benchmarks/finance_probe/evaluate_fixed_factors.py')
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


def test_factors_preserve_rows_and_reject_infinity(tmp_path):
    path = tmp_path/'features.npz'
    data = {'train_values': np.array([[1., np.nan], [2., 3.]]), 'test_values': np.ones((2, 2)),
            'train_row_ids': np.arange(2), 'test_ids': np.array(['a', 'b'])}
    np.savez(path, **data)
    train, _ = EVALUATOR.load_features(path, 2, data['test_ids'])
    assert np.isnan(train[0, 1])
    data['test_ids'] = np.array(['b', 'a'])
    np.savez(path, **data)
    with pytest.raises(ValueError, match='test_ids'):
        EVALUATOR.load_features(path, 2, np.array(['a', 'b']))
    data['test_ids'] = np.array(['a', 'b'])
    data['train_values'][0, 0] = np.inf
    np.savez(path, **data)
    with pytest.raises(ValueError, match='infinity'):
        EVALUATOR.load_features(path, 2, data['test_ids'])


def test_private_fixed_learner_matches_direct_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    train, test, y = rng.normal(size=(100, 3)), rng.normal(size=(12, 3)), rng.normal(size=100)
    y[4] = np.nan
    params = {'n_estimators': 20, 'num_leaves': 5, 'random_state': 42, 'n_jobs': 1, 'verbosity': -1}
    Path('fixed_learner.json').write_text(json.dumps({'parameters': params}))
    np.savez('training_labels.npz', target=y)
    np.savez('factor_features.npz', train_values=train, test_values=test,
             train_row_ids=np.arange(len(train)), test_ids=np.arange(len(test)))
    pd.DataFrame({'id': np.arange(len(test))}).to_csv('test_labels.csv', index=False)
    called = []
    monkeypatch.setattr(runpy, 'run_path', lambda path, **kwargs: called.append(path))
    EVALUATOR.main()
    expected = LGBMRegressor(**params).fit(train[np.isfinite(y)], y[np.isfinite(y)]).predict(test)
    np.testing.assert_allclose(pd.read_csv('predictions.csv').score, expected, atol=1e-12)
    assert called == ['score_predictions.py']


def test_task_contract_dispatches_to_factor_output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'benchmarks/finance_probe'))
    from run_alpha158 import make_contract

    (tmp_path/'manifest.json').write_text(json.dumps({
        'task_kind': 'factor_discovery', 'paired_evidence': {'context': {'protocol_id': 'different-task'}}}))
    contract = make_contract(tmp_path)
    assert contract.required_outputs == ['factor_features.npz']
    assert contract.evaluation_context['protocol_id'] == 'different-task'
    assert 'fixed_learner.json' in contract.protected_paths
    assert sys.executable in contract.private_evaluation_command


def test_public_research_context_reads_metadata_and_shared_config_only(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'benchmarks/finance_probe'))
    from prepare_factor_task import public_task_context

    task=tmp_path/'task'
    task.mkdir()
    pd.DataFrame({'date':['2024-01-01'],'symbol':['A'],'close':[1.]}).to_parquet(task/'train.parquet')
    (task/'fixed_learner.json').write_text('{"parameters":{"num_leaves":31}}',encoding='utf8')
    private=tmp_path/'private_evaluator'
    private.mkdir()
    (private/'metrics.json').write_text('{"secret_score":12345}',encoding='utf8')
    context=public_task_context(tmp_path)
    assert context['inputs']['train.parquet']=={'rows':1,'columns':['date','symbol','close']}
    assert context['fixed_learner']['parameters']['num_leaves']==31
    assert 'secret_score' not in json.dumps(context)


def test_optional_writer_aligns_shuffled_rows_and_keeps_missing_observations(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'benchmarks/finance_probe'))
    from components.finance_components import write_factor_features

    rows = pd.DataFrame({'date': pd.to_datetime(['2023-01-02'] * 3), 'symbol': ['b', 'a', 'c']})
    test = rows.iloc[[2, 0]].copy().assign(id=['id-c', 'id-b'])
    factors = rows.iloc[[1, 2, 0]].copy().assign(feature=[1., np.nan, 2.])
    path = tmp_path/'factors.npz'
    write_factor_features(path, train=rows, test=test, factors=factors, columns=['feature'])
    train, prediction = EVALUATOR.load_features(path, 3, test.id.to_numpy())
    np.testing.assert_allclose(train[:, 0], [2., 1., np.nan], equal_nan=True)
    np.testing.assert_allclose(prediction[:, 0], [np.nan, 2.], equal_nan=True)
    with pytest.raises(ValueError, match='matching factor'):
        write_factor_features(path, train=rows, test=test, factors=factors.iloc[:2], columns=['feature'])


def test_common_feedback_contains_measured_blocks_and_checks_consistency(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'benchmarks/finance_probe'))
    from evaluator_feedback import evaluator_feedback

    metrics = {'rank_ic': .2, 'ic': .1, '_evidence': {
        'metric_name': 'rank_ic', 'aggregation': 'mean', 'context': {'protocol_id': 'same'},
        'units': [{'unit_id': 'd1', 'value': .1, 'block': 'Q1'},
                  {'unit_id': 'd2', 'value': .3, 'block': 'Q2'}]}}
    feedback = evaluator_feedback(metrics)
    assert feedback['metrics'] == {'rank_ic': .2, 'ic': .1}
    assert feedback['evaluation_blocks'] == [{'block': 'Q1', 'units': 1, 'rank_ic': .1},
                                             {'block': 'Q2', 'units': 1, 'rank_ic': .3}]
    assert feedback['evaluation_context'] == {'protocol_id': 'same'}
    with pytest.raises(ValueError, match='disagree'):
        evaluator_feedback(dict(metrics, rank_ic=.8))
