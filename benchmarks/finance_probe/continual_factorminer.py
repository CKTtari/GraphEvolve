"""Monthly chronological adapter retaining FactorMiner's native Ralph loop."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

from finance_process import configure_platform, run_prediction_guarded

configure_platform()

import numpy as np
import pandas as pd
from continual_finance import (
    Deployment,
    PredictionLedger,
    research_allowance_seconds,
    research_view,
    summarize,
)
from run_factorminer_common import prepare_temporal_panel
from run_factorminer_common import run as native_run
from stream_budget import PROTOCOL, StreamBudget
from temporal_finance import write_json

from graphevolve.budget import TokenBudget
from graphevolve.llm import project_llm_setting


def native_recipe(formulas, *, shared_plan=True, current_only=False):
    from factorminer.core.expression_plan import compile_batch
    from factorminer.core.parser import try_parse
    from factorminer.evaluation.runtime import _finalized_outputs, compute_tree_signals

    trees = [try_parse(f) for f in formulas]
    if not trees or any(t is None for t in trees):
        raise ValueError('No valid native formula archive; no substitute predictor')
    batch = compile_batch(trees) if shared_plan else None
    finite = [i for i, plan in enumerate(batch.plans) if plan.max_lookback is not None] if batch else []
    unbounded = [i for i in range(len(trees)) if i not in finite]
    groups = [(finite, max((batch.plans[i].max_lookback for i in finite), default=0)),
              (unbounded, None)] if current_only and batch else [(list(range(len(trees))), None)]
    plans = [(indices, lookback, compile_batch([trees[i] for i in indices]))
             for indices, lookback in groups if indices]

    def build(panel, training):
        dates = pd.DatetimeIndex(sorted(panel.date.unique()))
        symbols = pd.Index(sorted(panel.symbol.unique()))
        data = {'$'+('open' if name == 'open_' else name): panel.pivot(
            index='date', columns='symbol', values=name).reindex(index=dates, columns=symbols)
            .to_numpy(float).T for name in ('open_', 'high', 'low', 'close', 'volume')}
        rows = panel.loc[panel.date == dates[-1]] if current_only else panel
        di, si = dates.get_indexer(rows.date), symbols.get_indexer(rows.symbol)
        result = rows[['date', 'symbol']].copy()
        shape = (len(symbols), len(dates))
        if batch:
            for indices, lookback, plan in plans:
                # Upstream compiler supplies the exact dependency horizon. EMA,
                # cumulative and unknown operators keep the complete observed prefix.
                offset = max(0, len(dates)-lookback-1) if lookback is not None else 0
                subset = {key: value[:, offset:] for key, value in data.items()}
                for j, values, error in _finalized_outputs(plan, [trees[i] for i in indices], subset,
                        (len(symbols), len(dates)-offset), 'reject', None):
                    if error:
                        raise error
                    result[f'factor_{indices[j]}'] = values[si, di-offset]
        else:
            for i, tree in enumerate(trees):
                values = compute_tree_signals(tree, data, shape, backend='numpy')
                result[f'factor_{i}'] = values[si, di]
        return result[['date', 'symbol', *[f'factor_{i}' for i in range(len(trees))]]].replace(
            [np.inf, -np.inf], np.nan)

    return build


class NativeDeployment(Deployment):
    """Same fitted learner; evaluate only rows needed by the current prediction."""
    def __init__(self, recipe_id, formulas, source, as_of, config, output, predictor_spec=None):
        build = native_recipe(formulas)
        build.predictor_spec = predictor_spec or {'name': 'lightgbm', 'parameters': config['parameters']}
        super().__init__(recipe_id, build, source, as_of, config, output)
        self.current_factors = native_recipe(formulas, current_only=True)

    def predict(self, source, signal_date):
        from continual_finance import public_panel
        from factor_function_entry import factor_matrix

        panel = public_panel(source, signal_date)
        rows = panel.loc[panel.date == pd.Timestamp(signal_date), ['date', 'symbol']]
        matrix, columns = factor_matrix(self.current_factors(panel, self.training), rows)
        if columns != self.columns:
            raise ValueError('Native factor schema changed')
        from learner_profiles import predict as predict_profile
        scores = predict_profile(self.model, matrix)
        if not np.isfinite(scores).all():
            raise ValueError('Invalid native prediction')
        return rows.assign(score=scores, **self.facts())


def select_downstream_profile(formulas, source, as_of, config):
    """Common time-ordered readout selection; FactorMiner's Ralph search is unchanged."""
    from factor_function_entry import factor_matrix
    from learner_profiles import select_on_validation
    from continual_finance import mature_training, public_panel

    labeled = mature_training(source, as_of)
    validation_start = (pd.Timestamp(as_of).to_period('M') - 5).start_time
    maturity = source.set_index(['date', 'symbol']).label_date
    known = maturity.reindex(pd.MultiIndex.from_frame(labeled[['date', 'symbol']])).to_numpy()
    fit = labeled.loc[(labeled.date < validation_start) & (known < validation_start)]
    validation = labeled.loc[labeled.date >= validation_start]
    if fit.empty or validation.empty:
        raise ValueError('Need mature fit and validation rows to select downstream predictor')
    build = native_recipe(formulas)
    factors = build(public_panel(source, as_of), fit)
    x, _ = factor_matrix(factors, fit)
    v, _ = factor_matrix(factors, validation)
    grouped = fit.groupby('date').target
    target = ((fit.target - grouped.transform('mean')) / grouped.transform('std')).to_numpy()
    valid = np.isfinite(target)
    spec, score, profile_scores = select_on_validation(
        x[valid], target[valid], v, validation.reset_index(drop=True), config['parameters'])
    return spec, score, profile_scores


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    stream = json.loads((args.stream/'stream.json').read_text(encoding='utf8'))
    config = json.loads((args.stream/'fixed_learner.json').read_text(encoding='utf8'))
    source = pd.read_parquet(args.stream/'private_source.parquet')
    calendar = pd.DatetimeIndex(sorted(source.loc[source.date.between(
        stream['prediction_start'], stream['prediction_end']), 'date'].unique()))
    if args.smoke_days:
        calendar = calendar[:args.smoke_days]
    tokens, api_wait = TokenBudget(args.equivalent_tokens_per_minute), 0.
    ledger = PredictionLedger(source, args.output)
    deployment, last_month, prior, deployed_formulas = None, None, None, None
    reviews = []
    status = 'running'
    budget = StreamBudget(started, tokens, args.budget_seconds, lambda: api_wait,
        max_input_tokens=getattr(args, 'input_token_budget', 3000000),
        max_output_tokens=getattr(args, 'output_token_budget', 250000))

    def usage():
        return budget.snapshot()

    def remaining():
        return budget.remaining()

    write_json(args.output/'protocol.json', {'method': 'released FactorMiner + shared downstream profile adapter',
        'stream': stream, 'budget_seconds': args.budget_seconds,
        'budget_protocol': PROTOCOL,
        'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'schedule': 'monthly; native Ralph loop inside each review',
        'memory': 'native policy restored; prior formulas remeasured, no prior signal buffers',
        'smoke_days': args.smoke_days, 'max_iterations_per_review': args.max_iterations,
        'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    try:
        for date in [pd.Timestamp(stream['initial_as_of']), *calendar]:
            budget.reserve_for_predictions(len(calendar)-len(ledger.predicted_dates))
            with budget.evaluation():
                ledger.reveal(date)
            month = date.to_period('M')
            allowance = research_allowance_seconds(remaining())
            due = deployment is None or (month != last_month and len(ledger.predicted_dates) > 0)
            if due and (allowance or deployment is None):
                index = len(reviews)+1
                directory = args.output/'reviews'/f'{index:03d}'
                research_view(source, directory, date, config, stream, index)
                panel = directory/'native_panel.npz'
                prepare_temporal_panel(directory, args.stream/'private_source.parquet', panel)
                search = directory/'search'
                native_args = argparse.Namespace(prepared=directory, panel=panel, output=search,
                    budget_seconds=max(1, int(allowance)), equivalent_tokens_per_minute=args.equivalent_tokens_per_minute,
                    reserve_seconds=min(300, max(60, int(allowance*.25))), threads=4, seed=42,
                    reasoning_effort='low', cpu_affinity=None, evaluator_python=args.evaluator_python,
                    initialize_only=False, mode='run', source_run=None, training_statistics=None,
                    prior_checkpoint=prior, max_iterations=args.max_iterations,
                    incumbent_formulas=deployed_formulas)
                native_args.budget_mode = 'local_and_tokens'
                native_args.budget_seconds = max(1, int(min(allowance, budget.remaining())))
                native_args.max_input_tokens = max(0, budget.max_input_tokens-tokens.input_tokens)
                native_args.max_output_tokens = max(0, budget.max_output_tokens-tokens.output_tokens)
                native_args.model = getattr(args, 'model', 'deepseek-v4.1-flash')
                native_args.base_url = getattr(args, 'base_url', 'https://yuzapi.fun/v1')
                native_args.api_key_env = getattr(args, 'api_key_env', 'GRAPHEVOLVE_LLM_API_KEY')
                try:
                    native_run(native_args)
                finally:
                    # Native callbacks/providers form cycles retaining the old
                    # panel and signal buffers after run() returns or raises.
                    gc.collect()
                    if (search/'budget.json').exists():
                        cost = json.loads((search/'budget.json').read_text(encoding='utf8'))
                        api_wait += cost['api_wait_seconds']
                        t = cost['tokens']
                        tokens.input_tokens += t['input_tokens']
                        tokens.cached_tokens += t['cached_tokens']
                        tokens.output_tokens += t['output_tokens']
                cost = json.loads((search/'budget.json').read_text(encoding='utf8'))
                best = cost['best']
                if best is None:
                    if deployment is None:
                        raise RuntimeError('Native search produced no measurable archive before its allowance')
                    reason = 'no_new_valid_archive_retain_previous_model'
                else:
                    candidate = search/'checkpoints'/f"iteration-{best['iteration']:04d}"
                    formulas = json.loads((candidate/'factors.json').read_text(encoding='utf8'))
                    deployed_formulas = formulas
                    identifier = hashlib.sha256(json.dumps(formulas).encode()).hexdigest()
                    predictor_spec, validation_rank_ic, profile_scores = select_downstream_profile(
                        formulas, source, date, config)
                    deployment = NativeDeployment(identifier, formulas, source, date, config,
                                                  args.output/'deployments', predictor_spec=predictor_spec)
                    reason = 'best_common_validation_archive'
                checkpoint = search/'checkpoint'
                if (checkpoint/'memory.json').exists():
                    prior = checkpoint
                last_month = calendar[0].to_period('M') if not ledger.predicted_dates else month
                reviews.append({'as_of': str(date.date()), 'reason': reason, 'native_search': str(search),
                    'predictor_spec': predictor_spec if best is not None else None,
                    'predictor_validation_rank_ic': validation_rank_ic if best is not None else None,
                    'predictor_profile_scores': profile_scores if best is not None else None,
                    'deployment': deployment.facts(), 'native_budget': cost, 'budget': usage()})
                write_json(args.output/'reviews.json', {'reviews': reviews})
                print(json.dumps({'review': index, 'as_of': str(date.date()), 'budget': usage()}), flush=True)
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
    parser.add_argument('--model', default=project_llm_setting('GRAPHEVOLVE_LLM_MODEL', 'deepseek-v4.1-flash'))
    parser.add_argument('--base-url', default=project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL', 'https://yuzapi.fun/v1'))
    parser.add_argument('--api-key-env', default='GRAPHEVOLVE_LLM_API_KEY')
    parser.add_argument('--equivalent-tokens-per-minute', type=float, default=30000)
    parser.add_argument('--input-token-budget', type=int, default=3000000)
    parser.add_argument('--output-token-budget', type=int, default=250000)
    parser.add_argument('--smoke-days', type=int, default=0)
    parser.add_argument('--max-iterations', type=int, default=0)
    parser.add_argument('--evaluator-python', default=sys.executable)
    run(parser.parse_args())
