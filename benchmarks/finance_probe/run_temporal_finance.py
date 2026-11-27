"""Run research and fixed rolling Alpha158 on an identical chronological task stream."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from temporal_finance import (
    aggregate,
    prepare_stream,
    score_predictions,
    selected_version,
    task_contract,
    write_json,
)

from graphevolve import GraphEvolve, __version__
from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic
from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.memory import MemoryCard


def load_alpha158(prepared: Path, provider: Path, stream: Path, stages: list[dict]) -> pd.DataFrame:
    train = pd.read_parquet(prepared / 'task/train.parquet').drop(columns='target')
    validation = pd.read_parquet(prepared / 'task/test.parquet').drop(columns='id')
    future = pd.read_parquet(prepared / 'independent_evaluation/test.parquet').drop(columns='id')
    source = pd.concat([train, validation, future]).set_index(['date', 'symbol'], verify_integrity=True)
    supplement_path = stream / 'baseline_alpha158_supplement.parquet'
    if supplement_path.is_file():
        source = pd.concat([source, pd.read_parquet(supplement_path)])
        source = source.loc[~source.index.duplicated(keep='first')]
    input_columns = ['date', 'symbol', 'open_', 'high', 'low', 'close', 'volume']
    required = pd.concat([pd.read_parquet(stream / stage['stage_id'] / phase / 'task' / name,
                                          columns=input_columns)
                          for stage in stages for phase in ('research', 'forward')
                          for name in ('train.parquet', 'test.parquet')])
    required = required.drop_duplicates(subset=['date', 'symbol']).set_index(['date', 'symbol'])
    missing = required.index.difference(source.index)
    unobserved = missing[required.loc[missing].isna().all(axis=1)]
    if len(unobserved):
        source = source.reindex(source.index.append(unobserved))
        missing = required.index.difference(source.index)
    if len(missing):
        # Old annual exports intentionally omitted boundary labels. Recompute their
        # public features with Qlib, preserving the current stream's eligible rows.
        cache = Path(__file__).resolve().parents[2] / 'cache/finance_probe'
        # Reuse the project's already installed Qlib distribution and optional dependencies.
        sys.path.extend([str(cache / 'pyqlib'), str(cache / 'qlib_deps')])
        import qlib
        from qlib.constant import REG_CN
        from qlib.contrib.data.loader import Alpha158DL
        from qlib.data import D

        qlib.init(provider_uri=str(provider.resolve()), region=REG_CN, kernels=4,
                  expression_cache=None, dataset_cache=None)
        fields, names = Alpha158DL.get_feature_config({
            'kbar': {}, 'price': {'windows': [0], 'feature': ['OPEN', 'HIGH', 'LOW', 'VWAP']}, 'rolling': {}})
        dates = missing.get_level_values('date')
        raw = D.features(D.instruments('csi300'), fields,
                         start_time=str(dates.min()), end_time=str(dates.max()))
        raw.columns = names
        supplement = raw.reset_index().rename(columns={'instrument':'symbol', 'datetime':'date'})
        supplement['symbol'] = supplement.symbol.str.upper()
        supplement = supplement.set_index(['date', 'symbol'])
        supplement = supplement.loc[supplement.index.isin(missing)]
        supplement.to_parquet(supplement_path)
        source = pd.concat([source, supplement])
        source = source.loc[~source.index.duplicated(keep='first')]
    absent = required.index.difference(source.index)
    if len(absent):
        # Qlib omits entirely unobserved bars. Keep these public rows and express
        # missing features as NaN, just as the factor task does.
        if not required.loc[absent].isna().all(axis=1).all():
            raise ValueError(f'Alpha158 is missing {len(absent)} observed common rows: {list(absent[:5])}')
        source = pd.concat([source, pd.DataFrame(np.nan, index=absent, columns=source.columns)])
    return source


def rolling_baseline(prepared: Path, source: pd.DataFrame, workspace: Path, deadline: float,
                     training_years: int = 3) -> dict:
    """Refit the disclosed fixed learner on all mature data, using Qlib Alpha158."""
    workspace.mkdir(parents=True)
    train = pd.read_parquet(prepared / 'task/train.parquet')
    cutoff = pd.Timestamp(json.loads((prepared / 'manifest.json').read_text())['splits']['train'][1])
    train = train.loc[train.date >= cutoff - pd.DateOffset(years=training_years)].reset_index(drop=True)
    test = pd.read_parquet(prepared / 'task/test.parquet')
    config = json.loads((prepared / 'task/fixed_learner.json').read_text(encoding='utf8'))
    xtrain = source.loc[pd.MultiIndex.from_frame(train[['date', 'symbol']])]
    xtest = source.loc[pd.MultiIndex.from_frame(test[['date', 'symbol']])]
    groups = train.groupby('date').target
    target = (train.target - groups.transform('mean')) / groups.transform('std')
    valid = np.isfinite(target.to_numpy())
    model = LGBMRegressor(**config['parameters'])
    model.fit(xtrain.iloc[np.flatnonzero(valid)], target.iloc[np.flatnonzero(valid)])
    pd.DataFrame({'id': test.id, 'score': model.predict(xtest)}).to_csv(workspace / 'predictions.csv', index=False)
    return score_predictions(workspace, task_contract(prepared), deadline)


def research_allocation(usage: dict, phase_start: float, stages_left: int, scoring_reserve: float) -> dict:
    """Live shared-cost facts; an even-share reference never caps the Agent's actions."""
    spent = max(0.0, usage['composite_seconds'] - phase_start)
    reference = max(0.0, (usage['limit_seconds'] - phase_start - scoring_reserve) / stages_left)
    return {
        'remaining_stream_seconds': max(0.0, usage['limit_seconds'] - usage['composite_seconds']),
        'remaining_stages_including_current': stages_left,
        'spent_research_seconds_this_stage': spent,
        'even_share_reference_seconds_this_stage': reference,
        'reference_remaining_seconds_this_stage': max(0.0, reference - spent),
        'reserved_forward_scoring_seconds': scoring_reserve,
        'reference_is_advisory': True,
    }


def run(args) -> None:
    started = active_monotonic()
    prior = None
    if getattr(args, 'resume', False):
        if args.method != 'rolling-alpha158':
            raise ValueError('This resume entry currently supports the deterministic rolling baseline')
        prior = json.loads((args.output / 'results.json').read_text(encoding='utf8'))
        started -= prior['budget']['local_seconds']
    stream = json.loads((args.stream / 'stream.json').read_text(encoding='utf8'))
    stages = stream['stages']
    args.output.mkdir(parents=True, exist_ok=prior is not None)
    tokens = TokenBudget(args.equivalent_tokens_per_minute)
    llm = None
    engine = None
    baseline_features = None
    if args.method == 'graphevolve':
        llm = OpenAICompatibleLLM(args.model, 'GRAPHEVOLVE_LLM_API_KEY', args.base_url,
            log_path=args.output / 'llm_calls.jsonl',
            reasoning_effort_by_role={role: 'low' for role in
                ('ResearchActionArtifact', 'CodingToolTurn', 'ImplementationReviewArtifact', 'AssessmentArtifact')})
        llm.token_budget = tokens
        llm.resource_started = started
        llm.resource_limit_seconds = args.budget_seconds
        engine = GraphEvolve(args.state_dir, llm, project_id=args.project_id)
    else:
        baseline_features = load_alpha158(args.alpha158, args.provider, args.stream, stages)

    def usage():
        api_wait = llm.api_wait_seconds if llm else 0
        local = active_monotonic() - started - api_wait
        return {'local_seconds': local, 'api_wait_seconds': api_wait,
                'tokens': tokens.snapshot(), 'composite_seconds': local + tokens.seconds,
                'limit_seconds': args.budget_seconds}

    def remaining():
        return max(0, args.budget_seconds - usage()['composite_seconds'])

    write_json(args.output / 'runtime.json', {'method': args.method, 'version': __version__,
        'model': args.model if llm else None, 'stream': str(args.stream.resolve()),
        'budget_seconds': args.budget_seconds, 'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'seed': 42, 'project_id': args.project_id if engine else None,
        'prediction_model': 'task-disclosed LightGBM', 'backtest_mode': 'chronological development replay'})
    source_root = Path(__file__).resolve().parents[2]
    sources = [*sorted((source_root / 'src/graphevolve').glob('*.py')),
               *sorted(Path(__file__).resolve().parent.glob('*.py'))]
    snapshot = {str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    if prior is None:
        write_json(args.output / 'source_snapshot.json', {'version': __version__, 'sha256': snapshot})
    completed = prior['stages'] if prior else []
    previous = None
    pending_feedback = None
    status = 'running'
    try:
        for index, stage in enumerate(stages):
            if index < len(completed):
                continue
            if remaining() < 120:
                status = 'budget_exhausted'
                break
            phase_start = usage()['composite_seconds']
            directory = args.stream / stage['stage_id']
            contract = task_contract(directory / 'research')
            contract.public_context['research_stream'] = {
                'primary_result': stream['primary_result'],
                'schedule': [{key: stage[key] for key in
                              ('stage_id', 'as_of', 'prediction_end', 'feedback_available_at')}
                             for stage in stages],
            }
            forward_contract = task_contract(directory / 'forward')
            research_score = None
            if engine:
                stages_left = len(stages) - index
                # Retain scoring capacity for every future period. The Agent may spend
                # above the even-share suggestion, or stop early to carry resources forward.
                scoring_reserve = 90 * stages_left
                allowance = max(0, int(remaining() - scoring_reserve))
                # Volatile costs belong to the decision state, not the cached task prefix.
                engine.research_resource_context = lambda start=phase_start, left=stages_left, reserve=scoring_reserve: (
                    research_allocation(usage(), start, left, reserve))
                inherited = engine.advance_research_stage(contract, stage['stage_id'])
                if pending_feedback:
                    # Reveal only after the outcome's declared availability time.
                    if pending_feedback['available_at'] > stage['as_of']:
                        raise ValueError('Forward feedback is not mature at this stage')
                    engine.experiment_memory.add(MemoryCard(
                        task_id=contract.task_id, session_id=engine.session_id,
                        variant_id=previous, evidence_parent_ids=[previous],
                        question='How did the deployed version perform in the next market period?',
                        conclusion='Independent next-period measurement is now available.',
                        relation='forward_evaluation', decision='evidence',
                        metric=pending_feedback['run'].metric, metrics=pending_feedback['run'].metrics,
                        run_artifact_id=pending_feedback['run_id'],
                        evaluation_context=pending_feedback['context']))
                if allowance > 0:
                    engine.run_research(contract, allowance, parent_variant_id=inherited)
                else:
                    engine.projects.update_session(engine.project, engine.session, status='completed')
                choice = selected_version(engine) or previous
                research_score = engine.project.incumbent_metric
                if not choice:
                    raise RuntimeError('No executable version was produced before this stage ended')
                selection_id = engine.store.put('stage_selection', {
                    'stage': stage, 'selected_version_id': choice,
                    'session_id': engine.session_id, 'research_metric': research_score,
                    'selected_before_forward_evaluation': True})
                candidate = engine.projects.create_candidate(engine.project, engine.session, forward_contract, choice)
                # Project data hydration normally uses its current research template.
                engine.projects._hydrate_inputs(Path(forward_contract.workspace_template),
                                                 Path(candidate.workspace), forward_contract.allowed_data_paths)
                verified = engine.verifier.verify(Path(candidate.workspace), forward_contract)
                if not verified.passed:
                    raise RuntimeError(f'Selected frozen code verification failed: {verified.checks}')
                forward_run = engine.executor.run(Path(candidate.workspace), forward_contract,
                                                  deadline_monotonic=active_monotonic() + remaining())
                if forward_run.return_code or forward_run.metric is None:
                    engine.projects.record_candidate(engine.project, candidate, status='failed')
                    raise RuntimeError(f'Frozen forward execution failed: {forward_run.stderr[-1200:]}')
                engine.projects.checkpoint_candidate(engine.project, candidate, forward_contract)
                engine.projects.record_candidate(engine.project, candidate, status='forward_evaluated',
                                                metric=forward_run.metric)
                run_id = engine.store.put('forward_run', forward_run, [selection_id])
                forward_metrics = {**forward_run.metrics,
                    '_evidence': forward_run.evaluation_evidence.model_dump(mode='json')}
                pending_feedback = {'available_at': stage['feedback_available_at'], 'run': forward_run,
                                    'context': forward_contract.evaluation_context, 'run_id': run_id}
                previous = choice
                engine.projects.append_event(engine.project, engine.session_id, 'research_stage_finished',
                    {'stage_id': stage['stage_id'], 'selected_version_id': choice,
                     'forward_run_id': run_id, 'forward_rank_ic': forward_run.metric,
                     'feedback_available_at': stage['feedback_available_at']})
                engine._refresh_dashboard()
            else:
                choice = 'rolling-alpha158-lightgbm'
                stage_output = args.output / stage['stage_id']
                if stage_output.exists():
                    stage_output = args.output / f"{stage['stage_id']}-retry-{time.time_ns()}"
                trials = []
                for years in (1, 2, 3):
                    if remaining() <= 60:
                        break
                    metrics = rolling_baseline(directory / 'research', baseline_features,
                        stage_output / f'validation-{years}y',
                        active_monotonic() + remaining(), years)
                    trials.append({'training_years': years, 'rank_ic': metrics['rank_ic']})
                if not trials:
                    status = 'budget_exhausted'
                    break
                best = max(trials, key=lambda trial: trial['rank_ic'])
                # Selection is recorded before the next-period evaluator is invoked.
                write_json(stage_output / 'selection.json',
                           {'validation_trials': trials, 'chosen': best,
                            'as_of': stage['as_of'], 'chosen_before_forward_evaluation': True})
                research_score = best['rank_ic']
                forward_metrics = rolling_baseline(directory / 'forward', baseline_features,
                    stage_output / 'forward',
                    active_monotonic() + remaining(), best['training_years'])
            completed.append({'stage': stage, 'selected_version_id': choice,
                              'research_rank_ic': research_score, 'forward_metrics': forward_metrics,
                              'stage_composite_seconds': usage()['composite_seconds'] - phase_start})
            write_json(args.output / 'results.json', {'status': 'running', 'stages': completed,
                'aggregate': aggregate(completed), 'budget': usage()})
            print(json.dumps({'stage': stage['stage_id'], 'forward_rank_ic': forward_metrics['rank_ic'],
                              'budget': usage()}, ensure_ascii=False), flush=True)
        else:
            status = 'completed'
    except Exception:
        status = 'interrupted'
        raise
    finally:
        write_json(args.output / 'results.json', {'status': status, 'stages': completed,
            'aggregate': aggregate(completed) if completed else None, 'budget': usage()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('provider', type=Path)
    prepare.add_argument('config_task', type=Path)
    prepare.add_argument('output', type=Path)
    prepare.add_argument('--cutoffs', nargs='+', default=[
        '2024-06-30', '2024-09-30', '2024-12-31', '2025-03-31',
        '2025-06-30', '2025-09-30', '2025-12-31'])
    execute = sub.add_parser('run')
    execute.add_argument('stream', type=Path)
    execute.add_argument('output', type=Path)
    execute.add_argument('--method', choices=['graphevolve', 'rolling-alpha158'], required=True)
    execute.add_argument('--state-dir', type=Path, default=Path('cache/finance_probe/graph_state'))
    execute.add_argument('--project-id', default='finance-temporal-v0.48-20261113-t1')
    execute.add_argument('--alpha158', type=Path, default=Path('cache/finance_probe/alpha158_open_v01'))
    execute.add_argument('--provider', type=Path, default=Path('cache/finance_probe/qlib_bin'))
    execute.add_argument('--cpu-affinity', nargs='+', type=int)
    execute.add_argument('--resume', action='store_true')
    execute.add_argument('--model', default='deepseek-v4.1-flash')
    execute.add_argument('--base-url', default='https://yuzapi.fun/v1')
    execute.add_argument('--budget-seconds', type=int, default=3600)
    execute.add_argument('--equivalent-tokens-per-minute', type=float, default=30000)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare_stream(args.provider, args.config_task, args.output, args.cutoffs)))
    else:
        if args.budget_seconds < 120:
            parser.error('budget-seconds must leave time for research and forward scoring')
        if args.cpu_affinity:
            from run_alpha158 import configure_cpu_affinity

            configure_cpu_affinity(args.cpu_affinity)
        run(args)


if __name__ == '__main__':
    main()
