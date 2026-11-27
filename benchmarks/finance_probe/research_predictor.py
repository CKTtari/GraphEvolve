"""Common execution boundary for researcher-provided prediction procedures.

The caller supplies only labels available at its fit cutoff.  Scoring against
private labels is deliberately outside this interface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fit_predictor(fit, values, columns, training):
    """Fit candidate code with aligned features and mature training labels."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape != (len(training), len(columns)):
        raise ValueError('Predictor training features must align with training rows and columns')
    if not isinstance(training, pd.DataFrame) or 'target' not in training:
        raise ValueError('Predictor training must include mature target labels')
    if values.dtype.kind not in 'fiu' or np.isinf(values).any():
        raise ValueError('Predictor features must be numeric without infinity')
    if not np.isfinite(training['target'].to_numpy(dtype=float)).all():
        raise ValueError('Predictor training targets must be finite')
    if len(set(columns)) != len(columns):
        raise ValueError('Predictor feature names must be unique')
    return fit(values.copy(), list(columns), training.copy(deep=True))


def predict(predict_fn, model, values, columns, rows):
    """Run a frozen fit on unlabeled rows and check the returned score vector."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape != (len(rows), len(columns)):
        raise ValueError('Prediction features must align with prediction rows and columns')
    if values.dtype.kind not in 'fiu' or np.isinf(values).any():
        raise ValueError('Predictor features must be numeric without infinity')
    if 'target' in rows:
        raise ValueError('Prediction rows must not expose target labels')
    scores = np.asarray(predict_fn(model, values.copy(), list(columns), rows.copy(deep=True)))
    if scores.shape != (len(rows),) or scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all():
        raise ValueError('Predictor must return one finite numeric score per row')
    return scores
