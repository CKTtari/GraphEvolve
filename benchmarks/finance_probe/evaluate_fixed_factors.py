"""Private, identical downstream learner for all factor-discovery systems."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from learner_profiles import fit as fit_profile, predict as predict_profile


def load_features(path: Path, train_rows: int, test_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        train, test = data['train_values'], data['test_values']
        if (train.ndim != 2 or test.ndim != 2 or train.shape[1] < 1
                or train.shape != (train_rows, test.shape[1]) or len(test) != len(test_ids)):
            raise ValueError('factor matrices must have aligned rows and the same nonempty columns')
        if not np.array_equal(data['train_row_ids'], np.arange(train_rows)):
            raise ValueError('train_row_ids must preserve original train.parquet row order')
        if not np.array_equal(data['test_ids'].astype(str), test_ids.astype(str)):
            raise ValueError('test_ids must preserve original test.parquet row order')
        for matrix in (train, test):
            if matrix.dtype.kind not in 'fiu' or np.isinf(matrix).any():
                raise ValueError('factor values must be real numeric values; NaN is permitted, infinity is not')
        return train, test


def main() -> None:
    config = json.loads(Path('fixed_learner.json').read_text(encoding='utf8'))
    with np.load('training_labels.npz', allow_pickle=False) as data:
        target = data['target']
    labels = pd.read_csv('test_labels.csv')
    train, test = load_features(Path('factor_features.npz'), len(target), labels.id.to_numpy())
    valid = np.isfinite(target)
    learner_path = Path('learner.json')
    if not learner_path.is_file():
        prediction = LGBMRegressor(**config['parameters']).fit(train[valid], target[valid]).predict(test)
    else:
        learner = json.loads(learner_path.read_text(encoding='utf8'))
        if learner['name'] == 'lightgbm' and not learner.get('parameters'):
            learner['parameters'] = config['parameters']
        model = fit_profile(learner, train[valid], target[valid])
        prediction = predict_profile(model, test)
    if not np.isfinite(prediction).all():
        raise ValueError('fixed learner produced invalid predictions')
    pd.DataFrame({'id': labels.id, 'score': prediction}).to_csv('predictions.csv', index=False)
    runpy.run_path('score_predictions.py', run_name='__main__')


if __name__ == '__main__':
    main()
