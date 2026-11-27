"""Daily market replay with explicit researcher-selected reviews and model deployments."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from continual_finance import (
    Deployment,
    PredictionLedger,
    ShadowWatch,
    compare_rolling_deployments,
    deployment_feedback,
    load_recipe,
    mature_training,
    pack_recent_feedback,
    prepare,
    recipe_feedback,
    research_allowance_seconds,
    research_view,
    review_due,
    schedule_after,
    summarize,
)
from finance_process import run_prediction_guarded
from lightgbm import LGBMRegressor
from stream_budget import PROTOCOL, StreamBudget, api_wait_total
from temporal_finance import selected_version, write_json

from graphevolve import GraphEvolve, __version__
from graphevolve.budget import TokenBudget
from graphevolve.evidence import measurement_source
from graphevolve.llm import OpenAICompatibleLLM, project_llm_setting
from graphevolve.memory import MemoryCard
from graphevolve.schemas import (
    RESEARCH_DECISION_MODES,
    RESEARCH_VARIANTS,
    EvaluationEvidence,
    EvaluationUnit,
    RunArtifact,
)


def read_alpha158_supplement(path):
    """Read the wide cache in batches with float32 storage and bounded temporary memory."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    columns = [name for name in names if name not in ('date', 'symbol')]
    values = np.empty((parquet.metadata.num_rows, len(columns)), dtype=np.float32)
    dates = np.empty(parquet.metadata.num_rows, dtype='datetime64[ns]')
    symbols = np.empty(parquet.metadata.num_rows, dtype=object)
    start = 0
    for batch in parquet.iter_batches(batch_size=8192, use_threads=False):
        end = start + batch.num_rows
        dates[start:end] = batch.column(names.index('date')).to_numpy(zero_copy_only=False)
        symbols[start:end] = batch.column(names.index('symbol')).to_pylist()
        for index, name in enumerate(columns):
            values[start:end, index] = batch.column(names.index(name)).to_numpy(zero_copy_only=False)
        start = end
    if start != len(values):
        raise ValueError('Incomplete Alpha158 cache read')
    return pd.DataFrame(values, index=pd.MultiIndex.from_arrays([dates, symbols], names=['date', 'symbol']),
                        columns=columns, copy=False)


def load_daily_alpha158(prepared, provider, stream, source):
    """Reuse official features; calculate only uncovered common-universe rows."""
    manifest = json.loads((stream/'stream.json').read_text(encoding='utf8'))
    market = manifest.get('market', 'csi300')
    if market not in {'csi300', 'csi500'}:
        raise ValueError(f'Unsupported Alpha158 universe: {market}')
    needed = source.loc[source.date >= '2021-01-01'].set_index(['date', 'symbol'])
    frames = []
    if market == 'csi300':
        for relative in ('task/train.parquet', 'task/test.parquet', 'independent_evaluation/test.parquet'):
            frames.append(pd.read_parquet(prepared / relative).drop(columns=['id', 'target'], errors='ignore')
                          .set_index(['date', 'symbol']))
    supplement = stream / 'baseline_alpha158_supplement.parquet'
    if supplement.exists():
        frames.append(read_alpha158_supplement(supplement))
    features = pd.concat(frames) if frames else pd.DataFrame(index=needed.index[:0])
    features = features.loc[~features.index.duplicated(keep='first')]
    missing = needed.index.difference(features.index)
    observed = needed.loc[missing, ['open_', 'high', 'low', 'close', 'volume']].notna().any(axis=1)
    observed_missing = missing[observed]
    if len(observed_missing):
        import sys

        cache = Path(__file__).resolve().parents[2] / 'cache/finance_probe'
        sys.path.extend([str(cache / 'pyqlib'), str(cache / 'qlib_deps')])
        import qlib
        from qlib.constant import REG_CN
        from qlib.contrib.data.loader import Alpha158DL
        from qlib.data import D

        qlib.init(provider_uri=str(provider.resolve()), region=REG_CN, kernels=4,
                  expression_cache=None, dataset_cache=None)
        fields, names = Alpha158DL.get_feature_config({
            'kbar': {}, 'price': {'windows': [0], 'feature': ['OPEN', 'HIGH', 'LOW', 'VWAP']}, 'rolling': {}})
        dates = observed_missing.get_level_values('date')
        raw = D.features(D.instruments(market), fields, start_time=str(dates.min()), end_time=str(dates.max()))
        raw.columns = names
        extra = raw.reset_index().rename(columns={'instrument': 'symbol', 'datetime': 'date'})
        extra['symbol'] = extra.symbol.str.upper()
        extra = extra.set_index(['date', 'symbol'])
        extra = extra.loc[extra.index.isin(missing)]
        extra.to_parquet(supplement)
        features = pd.concat([features, extra])
    missing = needed.index.difference(features.index)
    if needed.loc[missing, ['open_', 'high', 'low', 'close', 'volume']].notna().any(axis=1).any():
        raise ValueError('Official Alpha158 lacks observed common-universe rows')
    return features.reindex(needed.index).astype('float32')


class RollingAlpha158:
    """Monthly 1/2/3-year validation selection, then refit on all mature labels."""
    def __init__(self, source, features, as_of, config, output):
        self.recipe_id = 'rolling-alpha158-lightgbm'
        self.deployment_id = f'alpha158-{pd.Timestamp(as_of):%Y%m%d}'
        self.fitted_through = str(pd.Timestamp(as_of).date())
        self.features = features
        training = mature_training(source, as_of)
        validation_start = (pd.Timestamp(as_of).to_period('M') - 5).start_time
        # Match the research adapter's purge at the fit/validation boundary.
        labels = source.set_index(['date', 'symbol']).label_date
        maturity = labels.reindex(pd.MultiIndex.from_frame(training[['date', 'symbol']])).to_numpy()
        validation = training.loc[training.date >= validation_start]
        trials = []
        for years in (1, 2, 3):
            lower = validation_start - pd.DateOffset(years=years)
            fit = training.loc[(training.date >= lower) & (training.date < validation_start)
                               & (maturity < validation_start)]
            model = self.fit(fit, config)
            score = model.predict(features.loc[pd.MultiIndex.from_frame(validation[['date', 'symbol']])])
            metrics = validation[['date', 'target']].assign(score=score).groupby('date')[['target', 'score']]
            rank_ic = metrics.corr(method='spearman').loc[(slice(None), 'target'), 'score'].mean()
            trials.append({'training_years': years, 'rank_ic': float(rank_ic)})
        best = max(trials, key=lambda row: row['rank_ic'])
        training = training.loc[training.date >= pd.Timestamp(as_of) - pd.DateOffset(years=best['training_years'])]
        self.model = self.fit(training, config)
        directory = output / self.deployment_id
        directory.mkdir(parents=True)
        self.model.booster_.save_model(str(directory / 'model.txt'))
        self.model_hash = hashlib.sha256((directory / 'model.txt').read_bytes()).hexdigest()
        write_json(directory / 'deployment.json', {**self.facts(), 'validation_trials': trials, 'selected': best})

    def fit(self, rows, config):
        groups = rows.groupby('date').target
        target = (rows.target - groups.transform('mean')) / groups.transform('std')
        valid = np.isfinite(target.to_numpy())
        return LGBMRegressor(**config['parameters']).fit(
            self.features.loc[pd.MultiIndex.from_frame(rows.loc[valid, ['date', 'symbol']])], target.loc[valid])

    facts = Deployment.facts

    def predict(self, source, signal_date):
        rows = source.loc[source.date == signal_date, ['date', 'symbol']]
        score = self.model.predict(self.features.loc[pd.MultiIndex.from_frame(rows)])
        return rows.assign(score=score, **self.facts())


def stop_observation(engine):
    for event in reversed(engine.projects.events(engine.project, engine.session_id, limit=100000)):
        if event['kind'] == 'research_action_finished' and event['payload']['action'] == 'stop':
            observation = engine.store.get(event['payload']['result_id'])['payload']['observation']
            if not observation.get('action_error') and 'deployment_update' in observation:
                return observation
    return None


def baseline_next_review(method, calendar, current_date):
    """Frozen and rolling controls share the initial fit, differ only in updates."""
    if method == 'frozen-alpha158':
        return None
    next_month = pd.Timestamp(current_date).to_period('M') + 1
    candidates = calendar[calendar.to_period('M') >= next_month]
    return str(candidates[0].date()) if len(candidates) else None


def add_mature_evidence(engine, contract, feedback, previous_cards):
    """One append-only measurement per fitted model per review, not a node per day."""
    grouped = {}
    for row in feedback:
        grouped.setdefault(row['deployment_id'], []).append(row)
    for deployment_id, rows in grouped.items():
        recipe = rows[0]['recipe_variant_id']
        context = {**contract.evaluation_context, 'measurement_kind': 'forward_evaluation',
            'deployment_id': deployment_id, 'fitted_through': rows[0]['fitted_through'],
            'model_sha256': rows[0]['model_sha256'], 'evaluation_start': rows[0]['signal_date'],
            'evaluation_end': rows[-1]['signal_date'], 'available_at': rows[-1]['available_at']}
        units = [EvaluationUnit(unit_id=row['signal_date'], value=row['rank_ic'],
                                block=str(pd.Timestamp(row['signal_date']).to_period('Q'))) for row in rows]
        mean = float(np.mean([unit.value for unit in units]))
        run = RunArtifact(command=['daily-frozen-prediction-ledger'], return_code=0, timed_out=False,
            wall_seconds=0, stdout='', stderr='', metric=mean, metrics={'rank_ic': mean},
            evaluation_evidence=EvaluationEvidence(context=context, metric_name='rank_ic', units=units))
        run_id = engine.store.put('forward_run', run)
        card = engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
            variant_id=recipe, evidence_parent_ids=[recipe],
            evidence_card_ids=[previous_cards[deployment_id]] if deployment_id in previous_cards else [],
            question='How did this fitted deployment perform on newly matured prediction dates?',
            conclusion=f'{len(rows)} new daily frozen predictions have matured; mean RankIC {mean:.6f}.',
            relation='forward_evaluation', decision='evidence', metric=mean, metrics={'rank_ic': mean},
            run_artifact_id=run_id, evaluation_context=context))
        previous_cards[deployment_id] = card.card_id


def archive_shadow_evidence(engine, contract, evidence, previous_cards):
    """Keep mature comparisons between the exact observed fits available to future reviews."""
    pairs = evidence['pairs']
    if not pairs:
        return None
    live, challenger = evidence['live'], evidence['challenger']
    live_id, challenger_id = live['recipe_variant_id'], challenger['recipe_variant_id']
    available_at = max(row['available_at'] for row in pairs)
    if available_at > contract.evaluation_context['available_at']:
        raise ValueError('Shadow evidence is not yet available at this review')
    key = (live['deployment_id'], challenger['deployment_id'], len(pairs))
    if key in previous_cards:
        return previous_cards[key]
    context = {**contract.evaluation_context, 'measurement_kind': 'paired_forward_monitoring',
        'evaluation_start': pairs[0]['signal_date'], 'evaluation_end': pairs[-1]['signal_date'],
        'available_at': available_at, 'live_deployment_id': live['deployment_id'],
        'shadow_deployment_id': challenger['deployment_id']}
    run_id = engine.store.put('shadow_comparison', evidence)
    gain = evidence['mean_gain']
    card = engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
        variant_id=challenger_id, evidence_parent_ids=[live_id, challenger_id],
        question='How did the two frozen fits compare on newly observable signal dates?',
        title='Matched forward comparison', result_kind='deployment_comparison',
        conclusion=f'Shadow minus live RankIC {gain:+.6f} over {len(pairs)} mature matched dates.',
        applicable_conditions=['Comparison covers these exact frozen fits and observed dates.'],
        relation='paired_forward_monitoring', decision='evidence', run_artifact_id=run_id,
        evaluation_context=context, comparison={'status': 'paired_forward_monitoring',
            'parent_variant_id': live_id, 'gain': gain, 'units': len(pairs),
            'five_day_gains': evidence['five_day_gains'], 'live_fit': live, 'shadow_fit': challenger}))
    previous_cards[key] = card.card_id
    return card.card_id


def promote_shadow_fit(watch, current, recipe_id, deployment_id):
    """Return the exact fit observed beside the current deployment."""
    if (watch is None or current is None or watch.status == 'prediction_error'
            or watch.incumbent.deployment_id != current.deployment_id
            or watch.challenger.recipe_id != recipe_id or watch.challenger.deployment_id != deployment_id):
        raise ValueError('Selected shadow fit is no longer available for this deployment')
    watch.status = 'promoted'
    return watch.challenger


def run(args):
    started = time.monotonic()
    stream = json.loads((args.stream / 'stream.json').read_text(encoding='utf8'))
    if stream.get('clock') != 'trading_day':
        raise ValueError('Expected a daily stream, not old quarterly task directories')
    args.output.mkdir(parents=True)
    source = pd.read_parquet(args.stream / 'private_source.parquet')
    config = json.loads((args.stream / 'fixed_learner.json').read_text(encoding='utf8'))
    calendar = pd.DatetimeIndex(sorted(source.loc[source.date.between(
        stream['prediction_start'], stream['prediction_end']), 'date'].unique()))
    if calendar.empty:
        raise ValueError('No prediction dates')
    if getattr(args, 'smoke_days', 0):
        calendar = calendar[:args.smoke_days]
    tokens = TokenBudget(args.equivalent_tokens_per_minute)
    llm = engine = features = None
    if args.method == 'graphevolve':
        llm = OpenAICompatibleLLM(args.model, 'GRAPHEVOLVE_LLM_API_KEY', args.base_url,
            log_path=args.output / 'llm_calls.jsonl', structured_output_mode='tool',
            reasoning_effort_by_role={role: 'low' for role in
                ('ResearchActionArtifact', 'ResearchActionWithoutRemeasurement', 'ResearchDecisionSlate',
                 'ResearchDecisionSelection', 'CodingToolTurn',
                 'ImplementationReviewArtifact', 'AssessmentArtifact')})
        llm.token_budget, llm.resource_started, llm.resource_limit_seconds = tokens, started, args.budget_seconds
        engine = GraphEvolve(args.state_dir, llm, project_id=args.project_id,
                            research_variant=getattr(args, 'research_variant', 'full'),
                            research_decision_mode=getattr(args, 'decision_mode', 'direct'))
    else:
        features = load_daily_alpha158(args.alpha158, args.provider, args.stream, source)
        if getattr(args, 'alpha158_inputs', 'matched-ohlcv') == 'matched-ohlcv':
            # VWAP requires turnover/amount, absent from every Agent's OHLCV panel.
            # Keep the official 158-feature reference available explicitly.
            features = features.drop(columns=['VWAP0'], errors='ignore')
    ledger = PredictionLedger(source, args.output)
    shadow_limit = getattr(args, 'shadow_budget_seconds', 0)
    shadow_seconds = 0.0
    watch = None
    archived_shadow_cards = {}
    deployment, registry, reviews, previous_cards = None, {}, [], {}
    next_date, trigger, feedback_cursor, review_index = stream['initial_as_of'], None, 0, 0
    trigger_feedback_cursor = 0
    last_review_schedule = None
    pending_review = None
    current_date, status = stream['initial_as_of'], 'running'
    budget = StreamBudget(started, tokens, args.budget_seconds,
                          lambda: api_wait_total(llm) if llm else 0,
                          max_input_tokens=getattr(args, 'input_token_budget', 3000000),
                          max_output_tokens=getattr(args, 'output_token_budget', 250000),
                          evaluation_limit_seconds=getattr(args, 'evaluation_budget_seconds', 3600))
    paced_research = engine is not None and getattr(args, 'pace_research_budget', False)

    def usage():
        return budget.snapshot()

    if llm:
        llm.research_budget_snapshot = usage

    def remaining():
        return budget.released_remaining() if paced_research else budget.remaining()

    def watch_available():
        return shadow_seconds < shadow_limit and remaining() > 0

    def save_watch():
        write_json(watch.ledger.output / 'watch.json', watch.facts())

    def publish():
        aggregate = summarize(ledger.feedback)
        progress = {'status': status, 'market_date': str(pd.Timestamp(current_date).date()),
                    'next_review_date': next_date, 'feedback_trigger': trigger,
                    'predicted_dates': len(ledger.predicted_dates), 'scored_dates': len(ledger.feedback),
                    'deployment': deployment.facts() if deployment else None,
                    'metric_name': 'RankIC', 'maximize_metric': True, 'aggregate': aggregate}
        budget = usage()
        write_json(args.output / 'results.json', {**progress,
            'reviews': reviews, 'budget': budget,
            'shadow': {'limit_seconds': shadow_limit, 'local_seconds': shadow_seconds,
                       'current': watch.facts() if watch else None}})
        if engine and engine.project:
            project = engine.projects.project_path(engine.project)
            write_json(project / 'stream_progress.json', progress)
            write_json(project / 'budget.json', budget)
            # Stable URL follows the newest review while historical session pages remain intact.
            engine.export_dashboard(project / 'dashboard.html')
            engine._refresh_dashboard()

    root = Path(__file__).resolve().parents[2]
    snapshot = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for directory in (root / 'src/graphevolve', Path(__file__).parent)
                for path in sorted(directory.glob('*.py'))}
    write_json(args.output / 'source_snapshot.json', {'version': __version__, 'sha256': snapshot})
    write_json(args.output / 'runtime.json', {'version': __version__, 'method': args.method,
        'research_variant': getattr(args, 'research_variant', 'full'),
        'decision_mode': getattr(args, 'decision_mode', 'direct'),
        'budget_protocol': PROTOCOL,
        'model': args.model if llm else None, 'stream': str(args.stream.resolve()),
        'source_sha256': stream['source_sha256'], 'budget_seconds': args.budget_seconds,
        'research_budget_release': 'half_at_start_then_matured_date_fraction' if paced_research else 'unpaced',
        'shadow_budget_seconds': shadow_limit,
        'research_skill_enabled': getattr(args, 'research_skill', False),
        'evaluation_budget_seconds': getattr(args, 'evaluation_budget_seconds', 3600),
        'baseline_features': list(features.columns) if features is not None else None,
        'baseline_input_policy': getattr(args, 'alpha158_inputs', 'matched-ohlcv') if features is not None else None,
        'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'protocol': 'daily predictions frozen before two-session-mature labels; shared fixed learner',
        'timing_policy': ('researcher-selected' if engine else
            'initial validation selection then frozen' if args.method == 'frozen-alpha158' else
            'monthly rolling 1/2/3-year validation selection')})
    try:
        for position, current_date in enumerate([pd.Timestamp(stream['initial_as_of']), *calendar]):
            budget.reserve_for_predictions(len(calendar)-len(ledger.predicted_dates))
            with budget.evaluation():
                new_feedback = ledger.reveal(current_date)
            if paced_research:
                budget.release_research_allowance(len(ledger.feedback), len(calendar))
            if watch and watch.ledger.pending:
                tick = time.perf_counter()
                watch.reveal(current_date, new_feedback)
                save_watch()
                shadow_seconds += time.perf_counter() - tick
            due = review_due(current_date, next_date, trigger,
                             ledger.feedback[trigger_feedback_cursor:]) if (
                next_date is not None or new_feedback) else None
            if (due is None and engine is not None and deployment is not None
                    and last_review_schedule is None and new_feedback and budget.remaining() > 0):
                # A cutoff before the first handoff leaves no agent schedule.
                # Mature feedback can restart research when allowance unlocks.
                due = 'mature_feedback_after_initial_cutoff'
            if watch and watch.review_due():
                due = due or 'mature_shadow_evidence'
            due = pending_review or due
            checkpoint_budget = research_allowance_seconds(remaining())
            if engine is not None or args.method == 'graphevolve':
                checkpoint_budget = remaining()
            if due and (checkpoint_budget > 0 or deployment is None):
                pending_review = None
                review_index += 1
                before = usage()
                if engine:
                    contract = research_view(source, args.output / 'reviews' / f'{review_index:03d}',
                                             current_date, config, stream, review_index)
                    if getattr(args, 'research_skill', False):
                        contract.public_context['research_skill_enabled'] = True
                    if shadow_limit:
                        contract.public_context['shadow_review_enabled'] = True
                        contract.public_context['shadow_review'] = (
                            'Optionally set shadow_variant_id at handoff to monitor one other measured recipe. '
                            'Ten daily predictions share the remaining local research and shadow allowance. '
                            'Two positive five-day blocks can cause a review. Deployment still follows your choice.')
                    inherited = engine.advance_research_stage(contract, f'review-{review_index:03d}')
                    add_mature_evidence(engine, contract, ledger.feedback[feedback_cursor:], previous_cards)
                    feedback_cursor = len(ledger.feedback)
                    shadow_evidence = watch.facts() if watch else None
                    if shadow_evidence:
                        card_id = archive_shadow_evidence(engine, contract, shadow_evidence, archived_shadow_cards)
                        if card_id:
                            shadow_evidence = {**shadow_evidence, 'card_id': card_id}
                    engine.deployment_comparisons = {}
                    def compare_deployments(ids, as_of=current_date, fitted=deployment):
                        if len(ids) != (1 if fitted is not None else 2):
                            raise ValueError('Specify two measured recipes before first deployment or one with a live fit')
                        graph = engine.graph.graph
                        for identifier in ids:
                            node = graph.nodes.get(identifier, {})
                            if (node.get('node_type') != 'outcome' or node.get('metric') is None
                                    or node.get('result_kind', 'experiment') != 'experiment'
                                    or node.get('evaluation_context', {}).get('available_at', '') > str(as_of.date())):
                                raise ValueError('Comparison requires a measured recipe visible at this review')
                        recipes = tuple(sorted({measurement_source(graph, identifier) for identifier in ids}))
                        if len(recipes) != len(ids):
                            raise ValueError('Choose two distinct measured recipes for the first deployment comparison')
                        key = recipes[0] if fitted is not None else recipes
                        if key not in engine.deployment_comparisons:
                            builds = {fitted.recipe_id: fitted.build} if fitted is not None else {}
                            for recipe in recipes:
                                if recipe not in builds:
                                    candidate = engine.projects.get_candidate(engine.project, recipe)
                                    builds[recipe] = load_recipe(candidate.workspace, recipe)
                            engine.deployment_comparisons[key] = compare_rolling_deployments(
                                source, as_of, config, builds, fitted.facts() if fitted is not None else None,
                                ledger.feedback, lambda: remaining() > 0)
                        return engine.deployment_comparisons[key]
                    engine.compare_deployments = compare_deployments
                    shadow_state = ({'remaining_local_seconds': max(0, shadow_limit - shadow_seconds),
                                     'evidence': shadow_evidence,
                                     'available_shadow_fit': (watch.challenger.facts()
                                                              if watch and watch.status != 'prediction_error' else None)}
                                    if shadow_limit else None)
                    engine.research_resource_context = lambda due=due, current_date=current_date, deployment=deployment, shadow_state=shadow_state: {
                    'remaining_research_seconds': remaining(), 'reserved_prediction_seconds': 0,
                        'budget_protocol': PROTOCOL,
                        'shared_research_seconds_available': budget.remaining(),
                        'allocation_policy': 'research local activity and input/output token caps are independent; API latency excluded; fixed inference is separately measured',
                        'input_tokens_remaining': budget.released_input_remaining(),
                        'output_tokens_remaining': budget.released_output_remaining(),
                        'research_release_fraction': budget.research_release_fraction,
                        'research_release_basis': ('half at start; later allowance unlocks as labels mature'
                                                   if paced_research else 'all available at start'),
                        'remaining_prediction_sessions': len(calendar) - len(ledger.predicted_dates),
                        'daily_prediction_profile': budget.snapshot()['prediction_profile'],
                        'review_reason': due, 'market_date': str(pd.Timestamp(current_date).date()),
                        'current_deployment': deployment.facts() if deployment else None,
                        'deployment_comparison_available': deployment is not None,
                        'available_fitted_deployments': [item.facts() for item in list(registry.values())[-8:]],
                        'available_fitted_recipe_ids': list(registry),
                        'mature_forward_summary': summarize(ledger.feedback),
                        'mature_forward_by_recipe': recipe_feedback(ledger.feedback, as_of=str(current_date.date())),
                        'active_fit_monitoring': deployment_feedback(
                            ledger.feedback, deployment.facts() if deployment else None,
                            as_of=str(current_date.date())),
                        'shadow_review': shadow_state,
                        'recent_mature_daily_feedback': pack_recent_feedback(ledger.feedback[-20:])}
                    publish()
                    # LLM validation/repair loops must see the same research
                    # boundary as the action loop.
                    # All provider retries and tools share the elapsed deadline.
                    llm.research_clock = budget.research_clock
                    llm.request_remaining_seconds = remaining
                    llm.request_input_tokens_remaining = budget.released_input_remaining
                    llm.request_output_tokens_remaining = budget.released_output_remaining
                    previous_limit = llm.resource_limit_seconds
                    llm.resource_limit_seconds = args.budget_seconds
                    try:
                        engine.run_research(contract, max(1, int(checkpoint_budget or remaining())), parent_variant_id=inherited)
                    finally:
                        llm.resource_limit_seconds = previous_limit
                    stop = stop_observation(engine)
                    # An interrupted research boundary is not consent to promote
                    # its first current-window candidate or to refit a model.
                    retain_on_cutoff = stop is None and deployment is not None
                    choice = deployment.recipe_id if retain_on_cutoff else selected_version(engine)
                    if not choice:
                        raise RuntimeError('Research produced no measured executable recipe')
                    recipe = measurement_source(engine.graph.graph, choice)
                    update = 'retain' if retain_on_cutoff else stop['deployment_update'] if stop else 'refit'
                    if update == 'promote_shadow':
                        deployment = promote_shadow_fit(watch, deployment, recipe, stop['selected_deployment_id'])
                        registry[recipe] = deployment
                    elif update == 'retain':
                        if recipe not in registry:
                            raise ValueError('Cannot retain a model that was never fitted for this recipe')
                        deployment = registry[recipe]
                    else:
                        workspace = Path(engine.projects.get_candidate(engine.project, recipe).workspace)
                        deployment = Deployment(recipe, load_recipe(workspace, recipe), source,
                                                current_date, config, args.output / 'deployments')
                        registry[recipe] = deployment
                    if watch:
                        watch.reviewed |= watch.review_due()
                        if watch.incumbent.deployment_id != deployment.deployment_id:
                            if watch.status == 'watching':
                                watch.status = 'live_fit_changed'
                            save_watch()
                            watch = None
                    shadow_id = stop.get('shadow_variant_id') if stop else None
                    if shadow_id and watch_available():
                        source_id = measurement_source(engine.graph.graph, shadow_id)
                        if not watch or watch.challenger.recipe_id != source_id:
                            if watch and watch.status == 'watching':
                                watch.status = 'replaced'
                                save_watch()
                                watch = None
                            tick = time.perf_counter()
                            directory = args.output / 'shadow' / f'{review_index:03d}'
                            directory.mkdir(parents=True, exist_ok=True)
                            try:
                                workspace = engine.projects.get_candidate(engine.project, source_id).workspace
                                contender = Deployment(source_id, load_recipe(workspace, source_id), source,
                                                       current_date, config, directory / 'deployments')
                                watch = ShadowWatch(deployment, contender, source, directory)
                                save_watch()
                            except Exception as exc:  # noqa: BLE001 - generated challenger code is optional
                                write_json(args.output / 'shadow' / f'error-{review_index:03d}.json',
                                           {'kind': type(exc).__name__, 'detail': str(exc)[:300]})
                            finally:
                                shadow_seconds += time.perf_counter() - tick
                    if stop:
                        last_review_schedule = stop
                    # A budget interruption is not an Agent decision to stop
                    # observing feedback. Preserve its last chosen review policy.
                    schedule = stop or last_review_schedule
                    next_date = schedule_after(calendar, current_date, schedule['next_review_after_sessions']) if schedule else None
                    trigger = schedule['review_trigger'] if schedule else None
                    trigger_feedback_cursor = len(ledger.feedback)
                    reason = 'agent_choice' if stop else 'research_allowance_exhausted'
                else:
                    deployment = RollingAlpha158(source, features, current_date, config,
                                                 args.output / 'deployments')
                    reference_date = calendar[0] if position == 0 else current_date
                    next_date = baseline_next_review(args.method, calendar, reference_date)
                    reason = ('initial_fit_then_frozen' if args.method == 'frozen-alpha158'
                              else 'fixed_monthly_rolling_refit')
                reviews.append({'as_of': str(pd.Timestamp(current_date).date()), 'trigger_reason': due,
                    'selection_reason': reason, 'deployment': deployment.facts(),
                    'next_review_date': next_date, 'feedback_trigger': trigger,
                    'cost_before': before, 'cost_after': usage()})
                print(json.dumps({'review': review_index, **reviews[-1]}, ensure_ascii=False), flush=True)
                publish()
            elif due:
                if paced_research and budget.remaining() > 0:
                    # A due review remains due even if the feedback trigger
                    # later clears before the next allowance release.
                    if pending_review is None:
                        pending_review = due
                        reviews.append({'as_of': str(current_date.date()), 'trigger_reason': due,
                            'selection_reason': 'research_allowance_pending_retain_fitted_model',
                            'next_review_date': next_date, 'feedback_trigger': trigger,
                            'budget_available_for_research': checkpoint_budget,
                            'evaluation_budget_policy': PROTOCOL})
                else:
                    pending_review = None
                    next_date = schedule_after(calendar, current_date, 20)
                    trigger = None
                    reviews.append({'as_of': str(current_date.date()),
                        'selection_reason': 'research_budget_exhausted_retain_fitted_model',
                        'next_review_date': next_date,
                        'budget_available_for_research': checkpoint_budget,
                        'evaluation_budget_policy': PROTOCOL})
            if position:
                if deployment is None:
                    raise RuntimeError('Cannot predict without a fitted deployment')
                with budget.evaluation(prediction=True):
                    prediction = run_prediction_guarded(
                        lambda deployment=deployment, date=current_date: deployment.predict(source, date),
                        remaining_seconds=budget.evaluation_remaining,
                        status_path=args.output / 'memory_recovery.jsonl')
                    ledger.freeze(prediction)
                if watch and watch.status == 'watching' and len(watch.ledger.predicted_dates) < watch.sessions:
                    if not watch_available():
                        watch.status = 'budget_limited'
                    else:
                        tick = time.perf_counter()
                        try:
                            watch.freeze(watch.challenger.predict(source, current_date), prediction)
                        except Exception as exc:  # noqa: BLE001 - generated challenger code is optional
                            watch.status = 'prediction_error'
                            write_json(watch.ledger.output / 'error.json',
                                       {'kind': type(exc).__name__, 'detail': str(exc)[:300]})
                        finally:
                            shadow_seconds += time.perf_counter() - tick
                    save_watch()
            if position % 5 == 0:
                publish()
        # Settle the final two signal dates; no further research sees their labels.
        tail = source.loc[source.date <= calendar[-1], 'label_date'].max()
        with budget.evaluation():
            ledger.reveal(tail)
        if watch and watch.ledger.pending:
            tick = time.perf_counter()
            watch.reveal(tail, ledger.feedback)
            save_watch()
            shadow_seconds += time.perf_counter() - tick
        if len(ledger.predicted_dates) != len(calendar) or len(ledger.feedback) != len(calendar):
            raise RuntimeError('Incomplete chronological evaluation')
        status = 'completed'
    except Exception:
        status = 'interrupted'
        raise
    finally:
        publish()
        print(json.dumps({'status': status, 'aggregate': summarize(ledger.feedback), 'budget': usage()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('prepare')
    create.add_argument('provider', type=Path)
    create.add_argument('config_task', type=Path)
    create.add_argument('output', type=Path)
    create.add_argument('--market', choices=['csi300', 'csi500'], default='csi300')
    create.add_argument('--start', default='2024-07-01')
    create.add_argument('--end', default='2025-12-31')
    execute = sub.add_parser('run')
    execute.add_argument('stream', type=Path)
    execute.add_argument('output', type=Path)
    execute.add_argument('--method', choices=['graphevolve', 'rolling-alpha158', 'frozen-alpha158'], required=True)
    execute.add_argument('--state-dir', type=Path, default=Path('cache/finance_probe/graph_state'))
    execute.add_argument('--project-id', default='finance-daily-v0.61-20261116-t1')
    execute.add_argument('--research-variant', choices=RESEARCH_VARIANTS,
                         default='full', help='Fixed research-layer ablation; new project required. Execution is shared.')
    execute.add_argument('--decision-mode', choices=RESEARCH_DECISION_MODES, default='slate',
                         help='Compare an explicit action slate before execution, or use the direct control.')
    execute.add_argument('--alpha158', type=Path, default=Path('cache/finance_probe/alpha158_open_v01'))
    execute.add_argument('--alpha158-inputs', choices=['matched-ohlcv', 'official'], default='matched-ohlcv',
                         help='OHLCV-matched excludes VWAP0; official retains all 158 features')
    execute.add_argument('--provider', type=Path, default=Path('cache/finance_probe/qlib_bin'))
    execute.add_argument('--cpu-affinity', type=int, nargs='+')
    execute.add_argument('--model', default=project_llm_setting('GRAPHEVOLVE_LLM_MODEL', 'deepseek-v4.1-flash'))
    execute.add_argument('--base-url', default=project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL', 'https://yuzapi.fun/v1'))
    execute.add_argument('--budget-seconds', type=int, default=1800,
                         help='Research local activity allowance excluding API wait; fixed inference is reported separately')
    execute.add_argument('--evaluation-budget-seconds', type=int, default=3600,
                         help='Planning and recovery allowance for fixed daily inference and settlement; reported separately')
    execute.add_argument('--equivalent-tokens-per-minute', type=float, default=30000)
    execute.add_argument('--input-token-budget', type=int, default=3000000)
    execute.add_argument('--output-token-budget', type=int, default=250000)
    execute.add_argument('--pace-research-budget', action='store_true',
                         help='Unlock half of the research allowance only as forward labels mature')
    execute.add_argument('--shadow-budget-seconds', type=int, default=0,
                         help='Opt-in shared local allowance for one shadow challenger at a time')
    execute.add_argument('--research-skill', action='store_true',
                         help='Allow evidence-backed incremental changes to a project-local research skill')
    execute.add_argument('--smoke-days', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.provider, args.config_task, args.output, args.start, args.end, market=args.market)
    else:
        if args.shadow_budget_seconds < 0:
            parser.error('--shadow-budget-seconds must be nonnegative')
        if args.cpu_affinity:
            from run_alpha158 import configure_cpu_affinity

            configure_cpu_affinity(args.cpu_affinity)
        run(args)


if __name__ == '__main__':
    main()
