"""Frozen Qlib DoubleEnsemble on the common causal financial stream.

Uses the released model implementation and its published workflow parameters;
changes only data splits, CPU count and seed. No LLM or future-label selection.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from continual_finance import PredictionLedger, mature_training, summarize
from run_continual_finance import load_daily_alpha158
from stream_budget import PROTOCOL, StreamBudget
from temporal_finance import write_json

from graphevolve.budget import TokenBudget


def load_doubleensemble(cache):
    """Execute the released file without importing every Qlib model backend.

    qlib.contrib.model.__init__ eagerly imports PyTorch/CatBoost models as well.
    Loading this one unchanged source file avoids their unrelated DLL memory.
    """
    name = 'qlib.contrib.model.double_ensemble'
    spec = importlib.util.spec_from_file_location(name, cache/'pyqlib/qlib/contrib/model/double_ensemble.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.DEnsembleModel


class InMemoryDataset:
    """Minimal DatasetH.prepare interface consumed by the unmodified model."""
    def __init__(self, frames):
        self.frames = frames

    def prepare(self, segments, col_set=None, data_key=None):
        def select(segment):
            frame = self.frames[segment]
            return frame['feature'] if col_set == 'feature' else frame
        return [select(segment) for segment in segments] if isinstance(segments, list) else select(segments)


def labeled_frame(features, rows):
    index = pd.MultiIndex.from_frame(rows[['date', 'symbol']])
    groups = rows.groupby('date').target
    labels = (rows.target - groups.transform('mean')) / groups.transform('std')
    frame = pd.concat({'feature': features.reindex(index),
                       'label': pd.DataFrame({'target': labels.to_numpy()}, index=index)}, axis=1)
    return frame.loc[np.isfinite(labels.to_numpy())]


def run(args):
    started = time.monotonic()
    budget = StreamBudget(started, TokenBudget(30000), args.budget_seconds, lambda: 0)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = Path(__file__).resolve().parents[2]/'cache/finance_probe'
    sys.path.extend([str(cache/'pyqlib'), str(cache/'qlib_deps')])
    import yaml
    DEnsembleModel = load_doubleensemble(cache)

    source = pd.read_parquet(args.stream/'private_source.parquet')
    stream = json.loads((args.stream/'stream.json').read_text(encoding='utf8'))
    as_of = pd.Timestamp(stream['initial_as_of'])
    features = load_daily_alpha158(args.alpha158, args.provider, args.stream, source)
    if args.inputs == 'matched-ohlcv':
        features = features.drop(columns=['VWAP0'], errors='ignore')
    mature = mature_training(source, as_of)
    boundary = (as_of.to_period('M')-5).start_time
    maturity = source.set_index(['date', 'symbol']).label_date.reindex(
        pd.MultiIndex.from_frame(mature[['date', 'symbol']])).to_numpy()
    fit = mature.loc[(mature.date < boundary) & (maturity < boundary)]
    valid = mature.loc[mature.date >= boundary]
    dataset = InMemoryDataset({'train': labeled_frame(features, fit),
                               'valid': labeled_frame(features, valid)})
    parameters = yaml.safe_load(args.reference.read_text(encoding='utf8'))['task']['model']['kwargs']
    parameters.update(num_threads=4, seed=42, feature_fraction_seed=42, bagging_seed=42)
    np.random.seed(42)
    write_json(args.output/'protocol.json', {'model': 'Qlib released DEnsembleModel',
        'parameters': parameters, 'inputs': args.inputs, 'feature_columns': list(features),
        'stream': stream, 'budget_seconds': args.budget_seconds,
        'budget_protocol': PROTOCOL,
        'training': 'purged pre-validation fit; latest six mature months validation; model frozen afterwards',
        'upstream_config_sha256': hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    model = DEnsembleModel(**parameters)
    model.fit(dataset)
    with (args.output/'model.pkl').open('wb') as handle:
        pickle.dump(model, handle)
    model_hash = hashlib.sha256((args.output/'model.pkl').read_bytes()).hexdigest()
    validation = model.predict(InMemoryDataset({'test': dataset.frames['valid']}))
    frame = valid.set_index(['date', 'symbol']).reindex(validation.index)[['target']]
    frame['score'] = validation
    validation_rank_ic = float(frame.groupby(level='date')[['score', 'target']].corr(
        method='spearman').loc[(slice(None), 'score'), 'target'].mean())
    ledger = PredictionLedger(source, args.output)
    calendar = pd.DatetimeIndex(sorted(source.loc[source.date.between(
        stream['prediction_start'], stream['prediction_end']), 'date'].unique()))
    if args.smoke_days:
        calendar = calendar[:args.smoke_days]
    status = 'running'
    try:
        for date in calendar:
            with budget.evaluation(prediction=True):
                ledger.reveal(date)
                rows = source.loc[source.date == date, ['date', 'symbol']]
                index = pd.MultiIndex.from_frame(rows)
                prediction_frame = pd.concat({'feature': features.reindex(index)}, axis=1)
                score = model.predict(InMemoryDataset({'test': prediction_frame})).to_numpy()
                if not np.isfinite(score).all():
                    raise ValueError('Nonfinite static predictions')
                ledger.freeze(rows.assign(score=score, recipe_variant_id='qlib-doubleensemble-alpha158',
                    deployment_id='frozen-initial', fitted_through=str(fit.date.max().date()), model_sha256=model_hash))
        with budget.evaluation():
            ledger.reveal(source.loc[source.date <= calendar[-1], 'label_date'].max())
        if len(ledger.predicted_dates) != len(calendar) or len(ledger.feedback) != len(calendar):
            raise RuntimeError('Incomplete chronological evaluation')
        status = 'completed'
    except Exception:
        status = 'interrupted'
        raise
    finally:
        result = {'status': status, 'aggregate': summarize(ledger.feedback),
            'predicted_dates': len(ledger.predicted_dates), 'validation_rank_ic': validation_rank_ic,
            'budget': budget.snapshot()}
        write_json(args.output/'results.json', result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path, default=Path(
        'cache/finance_probe/strong_static_reference/doubleensemble.yaml'))
    parser.add_argument('--inputs', choices=['matched-ohlcv', 'official'], default='matched-ohlcv')
    parser.add_argument('--alpha158', type=Path, default=Path('cache/finance_probe/alpha158_open_v01'))
    parser.add_argument('--provider', type=Path, default=Path('cache/finance_probe/qlib_bin'))
    parser.add_argument('--budget-seconds', type=int, default=3600)
    parser.add_argument('--smoke-days', type=int, default=0)
    run(parser.parse_args())
