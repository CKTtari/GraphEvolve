"""Whitelisted downstream predictors for the end-to-end finance protocol.

The evaluator owns this module. Research code selects a profile and parameters
through JSON; it cannot provide an arbitrary scoring function or see labels.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor

PROFILES = ('lightgbm', 'ridge', 'extra_trees', 'random_forest', 'mean_ensemble')


def _clean(x):
    return SimpleImputer(strategy='median').fit_transform(np.asarray(x, dtype=float))


def _fit_base(name, x, y, params):
    if name == 'lightgbm':
        defaults = {'n_estimators': 300, 'learning_rate': .05, 'num_leaves': 31,
                    'max_depth': 8, 'subsample': .9, 'colsample_bytree': .9,
                    'random_state': 42, 'n_jobs': 4, 'verbosity': -1}
        defaults.update(params)
        return LGBMRegressor(**defaults).fit(x, y)
    if name == 'ridge':
        return Ridge(alpha=float(params.get('alpha', 10.0))).fit(x, y)
    if name == 'extra_trees':
        defaults = {'n_estimators': 300, 'min_samples_leaf': 5,
                    'random_state': 42, 'n_jobs': 4}
        defaults.update(params)
        return ExtraTreesRegressor(**defaults).fit(x, y)
    if name == 'random_forest':
        defaults = {'n_estimators': 300, 'min_samples_leaf': 5,
                    'random_state': 42, 'n_jobs': 4}
        defaults.update(params)
        return RandomForestRegressor(**defaults).fit(x, y)
    raise ValueError(f'unknown base learner: {name}')


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('predictor spec must be an object')
    name = spec.get('name', 'lightgbm')
    if name not in PROFILES:
        raise ValueError(f'predictor profile must be one of {PROFILES}')
    params = spec.get('parameters', {})
    if not isinstance(params, dict):
        raise ValueError('predictor parameters must be an object')
    if name == 'mean_ensemble':
        members = spec.get('members', ['lightgbm', 'extra_trees'])
        if not isinstance(members, list) or not members or any(m not in PROFILES[:-1] for m in members):
            raise ValueError('mean_ensemble members must be whitelisted base learners')
    return {'name': name, 'parameters': params, **({'members': spec.get('members')} if name == 'mean_ensemble' else {})}


def fit(spec, values, target):
    spec = validate_spec(spec)
    values = np.asarray(values)
    if values.dtype.kind != 'f':
        values = values.astype(float)
    imputer = SimpleImputer(strategy='median')
    x = imputer.fit_transform(values)
    y = np.asarray(target, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError('learner target must be finite')
    if spec['name'] != 'mean_ensemble':
        return spec, (imputer, _fit_base(spec['name'], x, y, spec['parameters']))
    members = spec.get('members') or ['lightgbm', 'extra_trees']
    models = [_fit_base(name, x, y, spec['parameters'].get(name, {})) for name in members]
    return spec, (imputer, models)


def predict(fitted, values):
    # Keep the deployment adapter compatible with legacy test doubles and
    # previously serialized fixed learners.
    if hasattr(fitted, 'predict') and not isinstance(fitted, tuple):
        out = np.asarray(fitted.predict(np.asarray(values, dtype=float)), dtype=float)
        if out.ndim != 1 or not np.isfinite(out).all():
            raise ValueError('learner returned invalid predictions')
        return out
    spec, (imputer, model) = fitted
    x = imputer.transform(np.asarray(values))
    if spec['name'] == 'mean_ensemble':
        out = np.mean([m.predict(x) for m in model], axis=0)
    else:
        out = model.predict(x)
    out = np.asarray(out, dtype=float)
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError('learner returned invalid predictions')
    return out


def candidate_specs(lightgbm_parameters=None):
    return [
        {'name': 'lightgbm', 'parameters': dict(lightgbm_parameters or {})},
        {'name': 'ridge', 'parameters': {'alpha': 10.0}},
        {'name': 'extra_trees', 'parameters': {'n_estimators': 200, 'min_samples_leaf': 5,
                                                'random_state': 42, 'n_jobs': 4}},
        {'name': 'random_forest', 'parameters': {'n_estimators': 200, 'min_samples_leaf': 5,
                                                  'random_state': 42, 'n_jobs': 4}},
        {'name': 'mean_ensemble', 'parameters': {}, 'members': ['lightgbm', 'extra_trees']},
    ]


def select_on_validation(train_values, target, valid_values, validation_rows, lightgbm_parameters=None):
    """Choose a readout on a chronological validation interval, never test rows."""
    scores = []
    for spec in candidate_specs(lightgbm_parameters):
        model = fit(spec, train_values, target)
        prediction = predict(model, valid_values)
        daily = validation_rows[['date', 'target']].assign(score=prediction).groupby('date').apply(
            lambda frame: frame.score.rank().corr(frame.target.rank()), include_groups=False)
        if daily.empty or not np.isfinite(daily.to_numpy()).all():
            continue
        scores.append((float(daily.mean()), spec))
    if not scores:
        raise ValueError('No learner profile produced finite validation RankIC')
    score, spec = max(scores, key=lambda item: item[0])
    return spec, score, [{'spec': candidate, 'validation_rank_ic': value} for value, candidate in scores]
