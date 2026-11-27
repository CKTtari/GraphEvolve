"""Score researcher-generated predictions using the held-out evaluator."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd


def main():
    labels = pd.read_csv('test_labels.csv', usecols=['id'])
    predictions = pd.read_csv('research_predictions.csv')
    if list(predictions.columns) != ['id', 'score']:
        raise ValueError('Expected id and score columns in research_predictions.csv')
    if predictions.id.duplicated().any() or len(predictions) != len(labels):
        raise ValueError('Predictions must contain one row per evaluation id')
    if set(predictions.id) != set(labels.id) or not np.isfinite(predictions.score.to_numpy(dtype=float)).all():
        raise ValueError('Prediction ids must match and scores must be finite')
    labels.merge(predictions, on='id', validate='one_to_one').to_csv('predictions.csv', index=False)
    runpy.run_path(str(Path('score_predictions.py')), run_name='__main__')


if __name__ == '__main__':
    main()
