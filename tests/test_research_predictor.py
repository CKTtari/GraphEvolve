"""Candidate learners receive fit labels, while prediction rows stay unlabeled."""
import sys
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/finance_probe'))
from continual_finance import Deployment, load_recipe
from learner_profiles import candidate_specs, fit, predict as profile_predict, validate_spec
import factor_function_entry
import evaluate_research_predictions


def test_whitelisted_learners_fit_and_return_finite_scores():
    x = np.arange(48, dtype=float).reshape(24, 2)
    x[0, 0] = np.nan
    y = np.linspace(-1, 1, len(x))
    for spec in candidate_specs({'n_estimators': 8, 'num_leaves': 4, 'min_child_samples': 1,
                                 'n_jobs': 1, 'verbosity': -1}):
        model = fit(spec, x, y)
        score = profile_predict(model, x[:4])
        assert score.shape == (4,) and np.isfinite(score).all()
    with pytest.raises(ValueError, match='profile must be one'):
        validate_spec({'name': 'arbitrary-python'})


def test_selected_predictor_survives_recipe_load_fit_and_daily_inference(tmp_path):
    workspace = tmp_path/'candidate'
    workspace.mkdir()
    (workspace/'solution.py').write_text(
        "def build_factors(panel, training):\n"
        "    return panel[['date', 'symbol', 'close']].rename(columns={'close': 'price_signal'})\n"
        "def predictor_spec():\n"
        "    return {'name': 'ridge', 'parameters': {'alpha': 0.5}}\n", encoding='utf8')
    dates = pd.bdate_range('2022-01-03', periods=80)
    rows = []
    for index, date in enumerate(dates[:-2]):
        for symbol in range(6):
            close = 20 + symbol + np.sin(index/5)
            rows.append({'date': date, 'label_date': dates[index+2], 'symbol': str(symbol),
                'target': symbol*.03 + np.sin(index/4)*.01,
                'open_': close-.5, 'high': close+1, 'low': close-1,
                'close': close, 'volume': 100+symbol})
    source = pd.DataFrame(rows)
    recipe = load_recipe(workspace, 'ridge-recipe')
    deployment = Deployment('ridge-recipe', recipe, source, dates[-5],
        {'parameters': {}}, tmp_path/'deployments')
    assert deployment.facts()['predictor'] == {'name': 'ridge', 'parameters': {'alpha': .5}}
    output = deployment.predict(source, dates[-4])
    assert 'target' not in output and output.score.notna().all()


def test_custom_predictor_is_fitted_and_used_in_deployment(tmp_path):
    workspace = tmp_path/'candidate'
    workspace.mkdir()
    (workspace/'solution.py').write_text(
        "import numpy as np\n"
        "def build_factors(panel, training):\n"
        "    return panel[['date', 'symbol', 'close']].rename(columns={'close': 'price_signal'})\n"
        "def fit_predictor(values, columns, training):\n"
        "    assert 'target' in training\n"
        "    return float(training.target.mean())\n"
        "def predict_scores(model, values, columns, rows):\n"
        "    assert 'target' not in rows and 'label_date' not in rows\n"
        "    return values[:, 0] + model\n", encoding='utf8')
    dates = pd.bdate_range('2022-01-03', periods=20)
    source = pd.DataFrame([
        {'date': day, 'label_date': dates[i+1], 'symbol': str(j), 'target': .1*j,
         'open_': 10+j, 'high': 12+j, 'low': 9+j, 'close': 11+j, 'volume': 100}
        for i, day in enumerate(dates[:-1]) for j in range(3)])
    recipe = load_recipe(workspace, 'custom')
    deployment = Deployment('custom', recipe, source, dates[-4], {'parameters': {}}, tmp_path/'deployments')
    assert deployment.facts()['predictor']['name'] == 'custom'
    assert deployment.facts()['model_sha256'] == 'not_serialized'
    prediction = deployment.predict(source, dates[-3])
    assert np.isfinite(prediction.score).all() and prediction.score.nunique() == 3


def test_custom_research_predictions_are_scored_by_private_evaluator(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    days = pd.bdate_range('2022-01-03', periods=4)
    train = pd.DataFrame([{'date': day, 'symbol': str(j), 'close': 10+j,
                           'target': j*.1} for day in days[:2] for j in range(4)])
    test = pd.DataFrame([{'id': i*4+j, 'date': day, 'symbol': str(j), 'close': 10+j}
                         for i, day in enumerate(days[2:]) for j in range(4)])
    train.to_parquet('train.parquet', index=False)
    test.to_parquet('test.parquet', index=False)
    train.drop(columns='target').iloc[:0].to_parquet('history.parquet', index=False)
    solution = types.ModuleType('solution')
    solution.build_factors = lambda panel, training: panel[['date', 'symbol', 'close']]
    solution.fit_predictor = lambda values, columns, training: training.target.mean()
    def score(model, values, columns, rows):
        assert rows.date.nunique() == 1
        return values[:, 0] + model
    solution.predict_scores = score
    monkeypatch.setitem(sys.modules, 'solution', solution)
    monkeypatch.setattr(sys, 'argv', ['factor_function_entry.py', '--require-predictor-spec'])
    factor_function_entry.main()
    assert json.loads((tmp_path/'learner.json').read_text())['name'] == 'custom'
    pd.DataFrame({'id': test.id, 'date': test.date, 'target': np.tile(np.arange(4), 2)}).to_csv(
        'test_labels.csv', index=False)
    scorer = Path(__file__).resolve().parents[1]/'benchmarks/finance_probe/evaluate_alpha158.py'
    (tmp_path/'score_predictions.py').write_bytes(scorer.read_bytes())
    evaluate_research_predictions.main()
    assert json.loads((tmp_path/'metrics.json').read_text())['rank_ic'] == pytest.approx(1.0)
