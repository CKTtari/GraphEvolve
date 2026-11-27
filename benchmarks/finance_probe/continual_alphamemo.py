"""Chronological adapter for the released AlphaMemo search, not a new search policy.

Search runs on purged fit labels; common validation selects a factor archive.
Native DAG/edit memory persists within this run. Monthly reviews are an explicit
adapter schedule: upstream AlphaMemo does not implement daily research timing.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from continual_finance import (
    Deployment,
    PredictionLedger,
    mature_training,
    public_panel,
    research_allowance_seconds,
    summarize,
)
from finance_process import run_prediction_guarded
from run_alphamemo_strict import FormulaGenerationError, StrictGenerator
from sspm.core.operators import ALLOWED_FUNCS, evaluate_formula, normalize_formula
from sspm.evaluation.formula_eval import FormulaEvaluator
from sspm.evaluation.synthetic import MarketData
from sspm.runner import RunConfig, _is_success, make_strategy
from sspm.seeds import default_seed_formulas
from stream_budget import PROTOCOL, StreamBudget, api_wait_total
from temporal_finance import write_json

from graphevolve.budget import TokenBudget
from graphevolve.llm import project_llm_setting


def formula_panel(panel):
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    symbols = pd.Index(sorted(panel.symbol.unique()))
    features = {name: panel.pivot(index='date', columns='symbol', values=name)
                .reindex(index=dates, columns=symbols).to_numpy(float)
                for name in ('open_', 'high', 'low', 'close', 'volume')}
    return dates, symbols, features


def training_evaluator(source, as_of):
    """No future panel rows or validation/maturing labels reach native search."""
    dates, symbols, features = formula_panel(public_panel(source, as_of))
    available = mature_training(source, as_of)
    boundary = (pd.Timestamp(as_of).to_period('M') - 5).start_time
    maturity = source.set_index(['date', 'symbol']).label_date
    known = maturity.reindex(pd.MultiIndex.from_frame(available[['date', 'symbol']])).to_numpy()
    fit = available.loc[(available.date < boundary) & (known < boundary)]
    target = np.full((len(dates), len(symbols)), np.nan)
    target[dates.get_indexer(fit.date), symbols.get_indexer(fit.symbol)] = fit.target
    return FormulaEvaluator(MarketData(features=features, target=target)), fit, available.loc[
        available.date >= boundary]


def formula_lookback(formula):
    """Exact trailing dependency; recursive/unknown operators retain the full prefix."""
    def horizon(node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return 1
        if isinstance(node, ast.UnaryOp):
            return horizon(node.operand)
        if isinstance(node, ast.BinOp):
            children = [horizon(node.left), horizon(node.right)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            native = ALLOWED_FUNCS.get(node.func.id)
            if native is None or native.__name__ == 'TsEMA':
                return None
            children = [horizon(arg) for arg in node.args]
            if any(value is None for value in children):
                return None
            name = native.__name__
            if name.startswith('Ts') or name in {'Delay', 'Delta'}:
                window = node.args[-1]
                if not isinstance(window, ast.Constant) or not isinstance(window.value, (int, float)):
                    return None
                width = max(1, min(int(float(window.value)), 252))
                return max(children) + width - (0 if name in {
                    'Delay', 'Delta', 'TsDelta', 'TsPctChange', 'TsDiv'} else 1)
        else:
            return None
        return None if any(value is None for value in children) else max(children, default=1)

    return horizon(ast.parse(normalize_formula(formula), mode='eval').body)


def formula_recipe(formulas, *, current_only=False):
    expressions = tuple(formulas)
    if not expressions:
        raise ValueError('No valid native factors; no implicit predictor fallback')
    horizons = [formula_lookback(expression) for expression in expressions] if current_only else []

    def build(panel, training):
        dates, symbols, features = formula_panel(panel)
        rows = panel.loc[panel.date == dates[-1]] if current_only else panel
        di, si = dates.get_indexer(rows.date), symbols.get_indexer(rows.symbol)
        result = rows[['date', 'symbol']].copy()
        for index, formula in enumerate(expressions):
            width = horizons[index] if current_only else None
            inputs = {name: values[-width:] for name, values in features.items()} if width else features
            values = evaluate_formula(formula, inputs)
            result[f'alpha_{index}'] = values[-1, si] if current_only else values[di, si]
        return result.replace([np.inf, -np.inf], np.nan)

    return build


class NativeDeployment(Deployment):
    def __init__(self, recipe_id, formulas, source, as_of, config, output, predictor_spec=None):
        build = formula_recipe(formulas)
        build.predictor_spec = predictor_spec or {'name': 'lightgbm', 'parameters': config['parameters']}
        super().__init__(recipe_id, build, source, as_of, config, output)
        self.current_build = formula_recipe(formulas, current_only=True)

    def predict(self, source, signal_date):
        from factor_function_entry import factor_matrix

        prefix = public_panel(source, signal_date)
        rows = prefix.loc[prefix.date == pd.Timestamp(signal_date), ['date', 'symbol']]
        factors = self.current_build(prefix, self.training)
        matrix, columns = factor_matrix(factors, rows)
        if columns != self.columns:
            raise ValueError('Factor schema changed after model fitting')
        from learner_profiles import predict as predict_profile
        score = predict_profile(self.model, matrix)
        if not np.isfinite(score).all():
            raise ValueError('Daily predictions must be finite')
        return rows.assign(score=score, **self.facts())


def validation_score(formulas, source, as_of, fit, validation, config):
    from factor_function_entry import factor_matrix
    from learner_profiles import select_on_validation

    factors = formula_recipe(formulas)(public_panel(source, as_of), fit)
    x, _ = factor_matrix(factors, fit)
    v, _ = factor_matrix(factors, validation)
    groups = fit.groupby('date').target
    y = (fit.target - groups.transform('mean')) / groups.transform('std')
    valid = np.isfinite(y)
    spec, score, profile_scores = select_on_validation(
        x[valid], y.to_numpy()[valid], v, validation.reset_index(drop=True), config['parameters'])
    return score, spec, profile_scores


def native_export_formulas(events, evaluator, limit=50):
    """Released Qlib export: all valid candidates, ranked on current fit labels.

    DAG admission controls search memory, not downstream feature eligibility.
    Keep discovered-first ordering for stable ties, as upstream's loader does.
    """
    discovered = [row['candidate']['formula'] for row in events if row['success']]
    valid = [row['candidate']['formula'] for row in sorted(
        events, key=lambda row: row['result'].get('abs_icir', 0), reverse=True)
        if row['result']['ok']]
    measured = [(formula, evaluator.evaluate(formula))
                for formula in dict.fromkeys([*discovered, *valid])]
    measured = [(formula, result) for formula, result in measured if result.ok]
    measured.sort(key=lambda pair: (pair[1].abs_icir, pair[1].abs_ic), reverse=True)
    return [formula for formula, _ in measured[:limit]]


def plan_native_batch(strategy, count, step):
    """Use native batch selection, separating paid generation from batch planning.

    All parents/motifs are selected against the same pre-batch memory, exactly
    as upstream. Completed generations can then be committed one at a time.
    """
    requests = []
    generator = strategy.generator
    def capture(request):
        requests.append(request)
        return ''
    strategy.generator = SimpleNamespace(generate=capture)
    try:
        candidates = strategy.propose(count, step)
    finally:
        strategy.generator = generator
    return list(zip(candidates, requests, strict=True))


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    tokens = TokenBudget(args.equivalent_tokens_per_minute)
    generator = StrictGenerator(model=args.model, base_url=args.base_url,
                                api_key_env=getattr(args, 'api_key_env', 'GRAPHEVOLVE_LLM_API_KEY'), timeout=300)
    # One-line formula generation should follow the upstream 180-token budget;
    # the DeepSeek adapter maps an unset effort to provider-supported no-reasoning.
    generator.reasoning_effort = None
    stream = json.loads((args.stream/'stream.json').read_text(encoding='utf8'))
    market = stream.get('market', 'csi300')
    generator.task_context = (
        f'Common task: {market.upper()} daily cross-sectional return prediction. Only open, high, low, '
        'close and volume through signal-day close are available. Target is '
        'open[t+2]/open[t+1]-1; labels become available at t+2. Search metrics use purged '
        'fit labels only; the unchanged native AlphaMemo search exports factors. A shared chronological '
        'validation adapter selects a downstream predictor profile from the same catalog used by GraphEvolve. '
        'The common selection '
        'metric is mean signed daily Spearman RankIC. No future labels are available.')
    generator.trace_path, generator.token_budget = args.output/'llm_calls.jsonl', tokens
    source = pd.read_parquet(args.stream/'private_source.parquet')
    config = json.loads((args.stream/'fixed_learner.json').read_text(encoding='utf8'))
    calendar = pd.DatetimeIndex(sorted(source.loc[source.date.between(
        stream['prediction_start'], stream['prediction_end']), 'date'].unique()))
    if args.smoke_days:
        calendar = calendar[:args.smoke_days]
    ledger = PredictionLedger(source, args.output)
    native = RunConfig(strategy='alphamemo', seed=42, warmup=args.warmup, memory_weight=0.05,
                       success_icir=0.02, corr_threshold=0.70,
                       motif_sample_size=4, random_motif_prob=0.35,
                       evaluator='qlib', market=market, label_days=1,
                       generator='openai-compatible', model=args.model, base_url=args.base_url,
                       api_key_env='GRAPHEVOLVE_LLM_API_KEY', batch_size=10,
                       data_start='2021-01-01', data_end=stream['initial_as_of'])
    strategy = make_strategy('alphamemo', generator, np.random.default_rng(42), native)
    reviews, events, admitted, pending = [], [], [], []
    deployment, last_month, deployed_formulas = None, None, None
    status = 'running'
    budget = StreamBudget(started, tokens, args.budget_seconds,
                          lambda: api_wait_total(generator),
                          max_input_tokens=getattr(args, 'input_token_budget', 3000000),
                          max_output_tokens=getattr(args, 'output_token_budget', 250000))

    def usage():
        return budget.snapshot()

    def remaining():
        return budget.remaining()

    checkpoint_deadline = float('inf')

    def check_budget():
        if budget.research_clock() >= checkpoint_deadline or budget.remaining() <= 0:
            raise TimeoutError('Checkpoint allowance reached')

    generator.check_resource_budget = check_budget
    generator.request_remaining_seconds = lambda: max(0, min(budget.remaining(),
        checkpoint_deadline-budget.research_clock()))
    generator.request_output_tokens_remaining = lambda: max(0, budget.max_output_tokens-tokens.output_tokens)
    write_json(args.output/'protocol.json', {'method': 'released AlphaMemo + monthly time-stream adapter',
        'native': asdict(native), 'stream': stream, 'smoke_days': args.smoke_days,
        'smoke_candidates': args.smoke_candidates, 'model': args.model,
        'budget_seconds': args.budget_seconds,
        'budget_protocol': PROTOCOL,
        'budget_scope': 'Research local activity and input/output token caps are independent; API latency excluded; fixed inference reported separately.',
        'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'transport_retry_policy': 'immediate_no_backoff; reused SDK client; SDK retries disabled',
        'native_max_output_tokens': getattr(generator, 'max_tokens', None),
        'generation_reasoning_policy': 'DeepSeek v4 formula requests disable reasoning; other model defaults unchanged',
        'memory': 'one native DAG/edit memory, no previous projects loaded',
        'selection': 'purged fit-only native search; common validation archive selection; mature-data refit',
        'seed_policy': 'released public seed formulas, explicitly measured; no substitute generated formula',
        'warmup_policy': 'explicit CLI setting; default 30 from upstream Python CLI, paper shell uses 200',
        'export_policy': 'upstream all-ok candidates; current fit abs_icir/abs_ic top50; common validation',
        'task_context': generator.task_context,
        'generation_commit': 'native pre-batch choices; each completed LLM formula evaluated and saved before the next call',
        'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    try:
        for date in [pd.Timestamp(stream['initial_as_of']), *calendar]:
            budget.reserve_for_predictions(len(calendar)-len(ledger.predicted_dates))
            with budget.evaluation():
                ledger.reveal(date)
            month = date.to_period('M')
            allowance = research_allowance_seconds(remaining())
            # The initial review already serves the first prediction month.
            due = deployment is None or (month != last_month and len(ledger.predicted_dates) > 0)
            if due and (allowance or deployment is None):
                evaluator, fit, validation = training_evaluator(source, date)
                if deployment is None:
                    strategy.initialize(evaluator, default_seed_formulas())
                else:
                    # Refresh parent quality on current fit labels, preserving topology/selection counts
                    # and the native historical edit-memory observations.
                    for node in strategy.dag.nodes:
                        result = evaluator.evaluate(node.formula)
                        node.ic, node.icir, node.quality = result.ic, result.icir, result.quality
                for formula in admitted:
                    evaluator.add_to_library(formula)
                checkpoint_deadline = budget.research_clock()+max(0, min(allowance-60, budget.remaining()))
                attempts = 0
                while budget.research_clock() < checkpoint_deadline and budget.remaining() > 0:
                    if args.smoke_candidates and attempts >= args.smoke_candidates:
                        break
                    try:
                        if not pending:
                            pending = plan_native_batch(strategy, 1 if args.smoke_candidates else 10, len(events))
                        candidate, request = pending[0]
                        candidate.formula = generator.generate(request)
                        pending.pop(0)
                    except TimeoutError:
                        break
                    except FormulaGenerationError as exc:
                        pending.pop(0)
                        attempts += 1
                        # No metric or false failure credit enters native edit
                        # memory when no executable factor was produced.
                        failure = {'as_of': str(date.date()), 'candidate': asdict(candidate),
                                   'failure_kind': 'unparseable_generation', 'error': str(exc),
                                   'search_continues': True, 'budget': usage()}
                        with (args.output/'generation_failures.jsonl').open('a', encoding='utf8') as handle:
                            handle.write(json.dumps(failure)+'\n')
                        print(json.dumps({'event': 'candidate_generation_rejected', **failure}), flush=True)
                        continue
                    attempts += 1
                    # A pending parent was selected at an earlier checkpoint: use current parent
                    # quality when crediting this edit, rather than a stale cross-period metric.
                    if candidate.parent_id is not None:
                        candidate.parent_quality = strategy.dag.nodes[candidate.parent_id].quality
                    result = evaluator.evaluate(candidate.formula)
                    success = _is_success(result, native)
                    strategy.update(candidate, result, success, len(events)+1)
                    events.append({'as_of': str(date.date()), 'candidate': asdict(candidate),
                                   'result': asdict(result), 'success': success})
                    if success:
                        evaluator.add_to_library(candidate.formula)
                        admitted = list(dict.fromkeys([*admitted, candidate.formula]))
                    write_json(args.output/'search.json', {'events': events, 'diagnostics': strategy.diagnostics()})
                ranked = native_export_formulas(events, evaluator)
                options = [ranked] if ranked else []
                if deployed_formulas and deployed_formulas != ranked:
                    options.append(deployed_formulas)
                scores = []
                for fs in options:
                    if not fs:
                        continue
                    validation_rank_ic, predictor_spec, profile_scores = validation_score(
                        fs, source, date, fit, validation, config)
                    scores.append((validation_rank_ic, fs, predictor_spec, profile_scores))
                if not scores:
                    raise ValueError('No valid generated archive; public seeds are search parents, not export fallback')
                score, formulas, predictor_spec, profile_scores = max(scores, key=lambda pair: pair[0])
                deployed_formulas = formulas
                identifier = hashlib.sha256(json.dumps(formulas).encode()).hexdigest()
                deployment = NativeDeployment(identifier, formulas, source, date, config,
                                        args.output/'deployments', predictor_spec=predictor_spec)
                last_month = calendar[0].to_period('M') if not ledger.predicted_dates else month
                reviews.append({'as_of': str(date.date()), 'formulas': formulas, 'validation_rank_ic': score,
                                'predictor_spec': predictor_spec, 'predictor_profile_scores': profile_scores,
                                'native_memory': strategy.diagnostics(), 'budget': usage()})
                write_json(args.output/'reviews.json', {'reviews': reviews})
                print(json.dumps({'review': len(reviews), 'validation_rank_ic': score, 'budget': usage()}), flush=True)
            if date in calendar:
                with budget.evaluation(prediction=True):
                    ledger.freeze(run_prediction_guarded(
                        lambda deployment=deployment, date=date: deployment.predict(source, date),
                        remaining_seconds=budget.evaluation_remaining,
                        status_path=args.output / 'memory_recovery.jsonl'))
        with budget.evaluation():
            ledger.reveal(source.loc[source.date <= calendar[-1], 'label_date'].max())
        if len(ledger.predicted_dates) != len(calendar) or len(ledger.feedback) != len(calendar):
            raise RuntimeError('Incomplete chronological evaluation')
        status = 'completed'
    except Exception:
        status = 'interrupted'
        raise
    finally:
        write_json(args.output/'results.json', {'status': status, 'aggregate': summarize(ledger.feedback),
            'predicted_dates': len(ledger.predicted_dates), 'reviews': len(reviews), 'budget': usage()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget-seconds', type=int, default=1800)
    parser.add_argument('--equivalent-tokens-per-minute', type=float, default=30000)
    parser.add_argument('--input-token-budget', type=int, default=3000000)
    parser.add_argument('--output-token-budget', type=int, default=250000)
    parser.add_argument('--model', default=project_llm_setting('GRAPHEVOLVE_LLM_MODEL', 'deepseek-v4.1-flash'))
    parser.add_argument('--base-url', default=project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL', 'https://yuzapi.fun/v1'))
    parser.add_argument('--api-key-env', default='GRAPHEVOLVE_LLM_API_KEY')
    parser.add_argument('--smoke-days', type=int, default=0)
    parser.add_argument('--smoke-candidates', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=30,
                        help='Upstream Python CLI default; use 200 for the released paper shell setting')
    run(parser.parse_args())
