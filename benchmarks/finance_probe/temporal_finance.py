"""Chronological task preparation and independent next-window financial scoring."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def eligible_rows(rows: pd.DataFrame, start: str, end: str, *, training: bool) -> pd.DataFrame:
    """Only mature labels can participate in a training or scored interval."""
    mask = rows.date.between(pd.Timestamp(start), pd.Timestamp(end))
    mask &= rows.label_date <= pd.Timestamp(end)
    result = rows.loc[mask].copy()
    if training:
        result = result.dropna(subset=['target'])
    return result.sort_values(['date', 'symbol']).reset_index(drop=True)


def prepare_task(rows: pd.DataFrame, target: Path, train_end: str, evaluation_start: str,
                 evaluation_end: str, stage: dict, config: dict, *, market='csi300') -> None:
    from components.finance_components import component_catalog

    task, private = target / 'task', target / 'private_evaluator'
    task.mkdir(parents=True)
    private.mkdir()
    train = eligible_rows(rows, '2021-01-01', train_end, training=True)
    test = eligible_rows(rows, evaluation_start, evaluation_end, training=False)
    if train.empty or test.empty or train.date.max() >= test.date.min():
        raise ValueError('Expected nonempty ordered training and evaluation periods')
    features = ['open_', 'high', 'low', 'close', 'volume']
    train[['date', 'symbol', *features, 'target']].to_parquet(task / 'train.parquet', index=False)
    test.insert(0, 'id', np.arange(len(test)))
    test[['id', 'date', 'symbol', *features]].to_parquet(task / 'test.parquet', index=False)
    used = pd.MultiIndex.from_frame(pd.concat([train[['date', 'symbol']], test[['date', 'symbol']]]))
    history = rows.loc[(rows.date <= pd.Timestamp(evaluation_end))
                       & ~pd.MultiIndex.from_frame(rows[['date', 'symbol']]).isin(used),
                       ['date', 'symbol', *features]]
    history.to_parquet(task / 'history.parquet', index=False)
    test[['id', 'date', 'target']].to_csv(private / 'test_labels.csv', index=False)
    for directory in (task, private):
        write_json(directory / 'fixed_learner.json', config)
    groups = train.groupby('date').target
    np.savez(private / 'training_labels.npz', target=(train.target - groups.transform('mean')) /
             groups.transform('std'))
    shutil.copy2(HERE / 'evaluate_fixed_factors.py', private / 'evaluate.py')
    shutil.copy2(HERE / 'learner_profiles.py', private / 'learner_profiles.py')
    shutil.copy2(HERE / 'learner_profiles.py', task / 'learner_profiles.py')
    shutil.copy2(HERE / 'evaluate_alpha158.py', private / 'score_predictions.py')
    shutil.copy2(HERE / 'components/finance_components.py', task / 'finance_components.py')
    write_json(task / 'component_catalog.json', component_catalog())
    # No task-specific predictor or historical solution seeds this stream.
    (task / 'seed_factors.json').write_text('[]', encoding='utf8')
    hashes = {str(path.relative_to(target)): hashlib.sha256(path.read_bytes()).hexdigest()
              for directory in (task, private) for path in sorted(directory.iterdir())}
    context = {'protocol_id': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
               'universe': f'community Qlib {market} membership',
               'label': 'open_t+2 / open_t+1 - 1', 'primary_metric': 'mean_daily_rank_ic',
               'task': 'fixed_learner_factor_discovery', 'train_end': train_end,
               'evaluation_start': evaluation_start, 'evaluation_end': evaluation_end,
               'available_at': evaluation_end, 'stage_id': stage['stage_id']}
    write_json(private / 'evidence_context.json', context)
    write_json(target / 'manifest.json', {'task_kind': 'factor_discovery',
        'feature_mode': 'common_ohlcv', 'features': features,
        'fit_labels_available_through': str(train.date.max().date()),
        'splits': {'train': ['2021-01-01', train_end], 'validation': [evaluation_start, evaluation_end]},
        'rows': {'train': len(train), 'validation': len(test)},
        'paired_evidence': {'context': context}, 'research_stage': stage,
        'fixed_learner': config, 'protocol_layer': 'fixed_factor_readout'})


def prepare_stream(provider: Path, config_task: Path, output: Path, cutoffs: list[str]) -> dict:
    from alphamemo_alignment import (
        load_csi300_panel,
        load_settlement_open,
        next_open_return,
    )

    dates = pd.to_datetime(cutoffs)
    if len(dates) < 2 or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError('Provide at least two strictly increasing period boundaries')
    if output.exists():
        raise FileExistsError(output)
    calendar = pd.DatetimeIndex(pd.to_datetime((provider / 'calendars/day.txt').read_text().splitlines()))
    last = calendar.searchsorted(dates[-1], side='right') + 1
    if last >= len(calendar):
        raise ValueError('Provider needs two settlement sessions after the final period')
    panel = load_csi300_panel(provider, '2020-07-01', str(calendar[last].date()))
    targets = next_open_return(load_settlement_open(panel, provider))
    di, si = np.where(panel.active)
    positions = calendar.get_indexer(panel.dates)
    maturity = calendar.take(np.minimum(positions + 2, len(calendar) - 1))
    rows = pd.DataFrame({'date': panel.dates[di], 'label_date': maturity[di],
                         'symbol': np.asarray(panel.instruments)[si], 'target': targets[di, si]})
    for name in ('open_', 'high', 'low', 'close', 'volume'):
        rows[name] = panel.features[name][di, si].astype('float32')
    config = json.loads((config_task / 'task/fixed_learner.json').read_text(encoding='utf8'))
    output.mkdir(parents=True)
    stages = []
    for index, (as_of, end) in enumerate(pairwise(dates), 1):
        validation_start = (as_of.to_period('M') - 5).start_time
        train_end = validation_start - pd.Timedelta(days=1)
        stage = {'stage_id': f'stage-{index:02d}', 'as_of': str(as_of.date()),
                 'training_end': str(train_end.date()), 'validation_start': str(validation_start.date()),
                 'prediction_start': str((as_of + pd.Timedelta(days=1)).date()),
                 'prediction_end': str(end.date()), 'feedback_available_at': str(end.date())}
        directory = output / stage['stage_id']
        prepare_task(rows, directory / 'research', stage['training_end'],
                     stage['validation_start'], stage['as_of'], stage, config)
        prepare_task(rows, directory / 'forward', stage['as_of'],
                     stage['prediction_start'], stage['prediction_end'], stage, config)
        stages.append(stage)
    manifest = {'task': 'continual-financial-factor-research', 'stages': stages,
                'label_maturity_sessions': 2,
                'primary_result': 'mean daily RankIC across non-overlapping forward windows',
                'development_stream': True}
    write_json(output / 'stream.json', manifest)
    return manifest


def task_contract(prepared: Path):
    from prepare_factor_task import make_contract

    contract = make_contract(prepared)
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf8'))
    contract.public_context['research_stage'] = manifest['research_stage']
    contract.description += (
        ' This is one stage of a chronological research stream. Earlier project versions and evidence '
        'remain available under their original dates. Choose whether to retain, retrain, compare, modify '
        'or revisit a version. Research validation informs selection; the selected code will be retrained '
        'on all matured data through as_of and scored on the next unseen period. '
        'The research objective is mean daily RankIC across ALL non-overlapping future stages under '
        'ONE shared research budget, rather than maximizing this stage validation score. Research resumes '
        'after each data reveal with the same versions, evidence and unspent budget. '
        'Stop may explicitly select a measured project version with selected_version_id.')
    return contract


def selected_version(engine) -> str | None:
    events = engine.projects.events(engine.project, engine.session_id, limit=100000)
    for event in reversed(events):
        if event['kind'] == 'research_action_finished' and event['payload']['action'] == 'stop':
            result = engine.store.get(event['payload']['result_id'])
            selected = result['payload']['observation'].get('selected_version_id')
            if selected:
                return selected
    return engine.project.incumbent_variant_id


def score_predictions(workspace: Path, contract, deadline: float) -> dict:
    from graphevolve.execution import Executor

    scoring = contract.model_copy(update={'required_outputs': ['predictions.csv'],
                                         'private_evaluation_command': [sys.executable, 'score_predictions.py']})
    code, timed_out, _, error, path = Executor()._run_private_evaluation(
        workspace, scoring, os.environ.copy(), deadline_monotonic=deadline)
    if code or timed_out:
        raise RuntimeError(f'Forward scoring failed: {error[-1500:]}')
    return json.loads(path.read_text(encoding='utf8'))


def aggregate(stages: list[dict]) -> dict:
    units = [unit for stage in stages for unit in stage['forward_metrics']['_evidence']['units']]
    identifiers = [unit['unit_id'] for unit in units]
    if not units or len(set(identifiers)) != len(identifiers):
        raise ValueError('Forward dates must be nonempty and non-overlapping')
    return {'rank_ic': float(np.mean([unit['value'] for unit in units])),
            'scored_dates': len(units), 'completed_stages': len(stages)}
