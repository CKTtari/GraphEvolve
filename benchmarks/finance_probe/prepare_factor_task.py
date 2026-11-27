"""Prepare factor discovery with a frozen learner, without changing GraphEvolve's search."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from graphevolve.schemas import TaskContract


def public_task_context(prepared: Path) -> dict:
    """Read public metadata, not private labels or historical experiment scores."""
    task = prepared/'task'
    context = {'inputs': {}}
    for name in ('train', 'test', 'history'):
        path = task/f'{name}.parquet'
        if path.is_file():
            parquet = pq.ParquetFile(path)
            context['inputs'][path.name] = {'rows':parquet.metadata.num_rows, 'columns':parquet.schema.names}
    config = task/'fixed_learner.json'
    if config.is_file():
        context['fixed_learner'] = json.loads(config.read_text(encoding='utf8'))
    catalog = task/'component_catalog.json'
    if catalog.is_file():
        entries = json.loads(catalog.read_text(encoding='utf8'))
        context['optional_transforms'] = {name: item.get('signature','')
            for name,item in entries.get('transforms',{}).items()}
    return context


def make_contract(prepared: Path) -> TaskContract:
    manifest = json.loads((prepared/'manifest.json').read_text(encoding='utf8'))
    return TaskContract(
        task_id='finance-fixed-learner-factor-discovery',
        description=(
            'Discover and combine causal equity factors from open_, high, low, close, volume. '
            'train.parquet has date,symbol,target; test.parquet has id,date,symbol without target; '
            'history.parquet supplies earlier unlabeled observations. Features are available after signal-day '
            'close; target is open_t+2/open_t+1-1. Missing symbol sessions must not be treated as consecutive '
            'market sessions. Reindex each symbol to the union trading-session calendar before shifts or rolling '
            'windows; inserted missing observations stay NaN. Compute shifts and rolling windows directly '
            'on that reindexed calendar series. Do not drop or filter missing rows before a time-series '
            'operator and then scatter results back: that bridges missing sessions. min_periods may allow '
            'NaNs inside a fixed calendar window but must not extend that window to older observations. '
            'Same-date label-free cross-sectional transforms may use that date\'s observed inputs, including test '
            'dates; this is distinct from fitting a predictive estimator on evaluation dates or labels. '
            'Training diagnostics must fit earlier dates and validate later dates, with '
            'two-session label maturity; never use future labels or fit on validation/test periods. '
            'Write factor_features.npz with train_values and test_values: numeric 2D arrays, identical factor '
            'columns, rows in original parquet order; train_row_ids=np.arange(len(train)); test_ids=test.id '
            '(non-object array). NaN for unavailable observations is permitted, infinity is rejected. '
            'Choose formulas, transformations, windows, selection and combinations freely. Training targets '
            'may guide factor selection, but targets cannot themselves be input features. Do not train a '
            'predictive learner to embed predictions as factors: this task evaluates factor discovery. '
            'A private fixed LightGBM learner fits training factors and evaluates mean daily Spearman RankIC '
            'on test factors; higher is better. fixed_learner.json discloses its immutable parameters and '
            'target normalization for local diagnostics. Seed is 42. Optional editable finance_components.py '
            'and public seed_factors.json are references, not required methods; inspect component_catalog.json '
            'on demand. If present in the catalog, write_factor_features can align computed factor rows by '
            'date/symbol and write the required NPZ; it selects no factors or method. Fixed portfolio diagnostics '
            'use the same daily open round-trip rule as the prediction task.'),
        workspace_template=str((prepared/'task').resolve()),
        allowed_data_paths=['train.parquet', 'test.parquet', 'history.parquet', 'seed_factors.json',
                            'component_catalog.json', 'fixed_learner.json'],
        solution_entrypoint='solution.py', run_command=[sys.executable, 'solution.py'],
        private_evaluator_dir=str((prepared/'private_evaluator').resolve()),
        private_evaluation_command=[sys.executable, 'evaluate.py'], required_outputs=['factor_features.npz'],
        metric_name='rank_ic', maximize_metric=True,
        auxiliary_metric_names=['ic', 'rank_icir', 'scored_dates', 'unobserved_labels', 'net_total_return',
                                'net_annualized_return', 'max_drawdown', 'excess_information_ratio',
                                'mean_daily_turnover', 'total_cost_fraction'],
        allowed_dependencies=['numpy', 'pandas', 'sklearn', 'scikit-learn', 'lightgbm', 'pyarrow', 'scipy'],
        editable_paths=['solution.py', 'finance_components.py'],
        protected_paths=['train.parquet', 'test.parquet', 'history.parquet', 'seed_factors.json',
                         'component_catalog.json', 'fixed_learner.json', 'metrics.json'],
        evaluation_context=manifest['paired_evidence']['context'],
        public_context=public_task_context(prepared),
    )


def prepare(source: Path, target: Path) -> dict:
    source, target = source.resolve(), target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError('output must be a new directory outside the source')
    shutil.copytree(source, target)
    private = target/'private_evaluator'
    shutil.copy2(Path(__file__).parent/'components/finance_components.py', target/'task/finance_components.py')
    # Build the small catalog from the same component source shipped in this task.
    from components.finance_components import component_catalog

    (target/'task/component_catalog.json').write_text(json.dumps(component_catalog(), indent=2), encoding='utf8')
    shutil.move(private/'evaluate.py', private/'score_predictions.py')
    shutil.copy2(Path(__file__).with_name('evaluate_fixed_factors.py'), private/'evaluate.py')
    shutil.copy2(Path(__file__).with_name('learner_profiles.py'), private/'learner_profiles.py')
    shutil.copy2(Path(__file__).with_name('learner_profiles.py'), target/'task/learner_profiles.py')
    config = {'estimator': 'lightgbm.LGBMRegressor',
              'target': 'per-training-date z-score, sample standard deviation (ddof=1)',
              'parameters': {'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': 8,
                             'subsample': 0.9, 'colsample_bytree': 0.9, 'random_state': 42,
                             'n_jobs': 4, 'verbosity': -1}}
    for directory in (target/'task', private):
        (directory/'fixed_learner.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    train = pd.read_parquet(target/'task/train.parquet', columns=['date', 'target'])
    groups = train.groupby('date').target
    target_values = (train.target-groups.transform('mean'))/groups.transform('std')
    np.savez(private/'training_labels.npz', target=target_values.to_numpy())
    manifest = json.loads((target/'manifest.json').read_text(encoding='utf8'))
    # Hash all scoring inputs, including the frozen learner and protected labels.
    files = [p for p in private.iterdir() if p.is_file() and p.name != 'evidence_context.json']
    files += [target/'task'/n for n in ('train.parquet', 'test.parquet', 'history.parquet')]
    hashes = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    context = dict(manifest['paired_evidence']['context'])
    context['protocol_id'] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    context['task'] = 'fixed_learner_factor_discovery'
    manifest.update(task_kind='factor_discovery', fixed_learner=config, source_prepared=str(source))
    manifest.update(feature_set='common OHLCV', feature_count=5,
                    features=['open_', 'high', 'low', 'close', 'volume'])
    manifest['optional_components_sha256'] = hashlib.sha256(
        (target/'task/finance_components.py').read_bytes()).hexdigest()
    manifest['paired_evidence'] = {'context': context, 'source_hashes': hashes, 'blocks': 'calendar_quarters'}
    (private/'evidence_context.json').write_text(json.dumps(context, indent=2), encoding='utf8')
    (target/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return context


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.target)))
