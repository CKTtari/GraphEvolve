"""Run the released FactorMiner loop on GraphEvolve's common financial task.

Prepare the reusable numeric panel with nlphw, then run with conda_factorminer.
Search, operator semantics, admission and memory updates remain upstream code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ['$open', '$high', '$low', '$close', '$volume']


def prompt_for_available_inputs(prompt, features):
    """Remove native examples that contradict the declared common input set."""
    available = set(features)
    return '\n'.join(line for line in prompt.splitlines()
                     if set(re.findall(r'\$[A-Za-z_]\w*', line)) <= available)


def paper_export_selection(measured, limit=40):
    """Appendix C selection: qualified admissions first, valid training-ranked fill."""
    ranked = sorted(measured, key=lambda row: row['ic'], reverse=True)
    preferred = [row for row in ranked if row['admitted'] and row['ic'] >= 0.05 and row['icir'] >= 0.5]
    selected = preferred[:limit]
    used = {row['formula'] for row in selected}
    selected += [row for row in ranked if row['formula'] not in used][:limit-len(selected)]
    return selected, preferred, ranked


def prepare_panel(prepared: Path, provider: Path, output: Path) -> None:
    from alphamemo_alignment import (
        aligned_targets,
        load_csi300_panel,
        load_settlement_open,
    )

    train = pd.read_parquet(prepared / 'task/train.parquet', columns=['date', 'symbol', 'target'])
    test = pd.read_parquet(prepared / 'task/test.parquet', columns=['id', 'date', 'symbol'])
    start = pd.Timestamp(train.date.min()) - pd.Timedelta(days=180)
    panel = load_csi300_panel(provider, str(start), str(test.date.max()))

    def positions(rows):
        dates = panel.dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.date)))
        assets = pd.Index(panel.instruments).get_indexer(rows.symbol.astype(str))
        if (dates < 0).any() or (assets < 0).any() or not panel.active[dates, assets].all():
            raise ValueError('Common task rows do not match signal-date constituents')
        return dates, assets

    td, ta = positions(train)
    vd, va = positions(test)
    reference = train.target.to_numpy(float)
    actual = aligned_targets(panel, train, load_settlement_open(panel, provider))
    if not np.allclose(actual, reference, atol=1e-6, rtol=0, equal_nan=True):
        raise ValueError('FactorMiner labels differ from the common task')
    cutoff = int(td.max()) + 1
    targets = np.full((len(panel.instruments), cutoff), np.nan)
    targets[ta, td] = reference
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    arrays = {f'feature_{i}': panel.features[name].T.astype(np.float32)
              for i, name in enumerate(['open_', 'high', 'low', 'close', 'volume'])}
    np.savez(output, **arrays, targets=targets, train_dates=td, train_assets=ta,
             test_dates=vd, test_assets=va, train_end=cutoff,
             calendar=panel.dates.astype(str).to_numpy(dtype=str),
             instruments=np.asarray(panel.instruments, dtype=str))
    print(json.dumps({'event': 'panel_prepared', 'path': str(output),
                      'bytes': output.stat().st_size, 'train_rows': len(train),
                      'test_rows': len(test), 'maximum_label_difference': float(np.nanmax(abs(actual-reference)))}), flush=True)


def run(args) -> None:
    from evaluator_feedback import evaluator_feedback
    from factorminer.agent.llm_interface import LLMProvider, TruncatedResponseError
    from factorminer.agent.prompt_builder import PromptBuilder
    from factorminer.application.runtime_context import MiningRunContext
    from factorminer.core.ralph_loop import RalphLoop
    from factorminer.utils.config import load_config
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    from graphevolve.llm import OpenAICompatibleLLM

    started = active_monotonic()
    if args.cpu_affinity:
        import psutil
        psutil.Process().cpu_affinity(args.cpu_affinity)
    args.output.mkdir(parents=True, exist_ok=False)
    token_budget = TokenBudget(args.equivalent_tokens_per_minute)
    transport = OpenAICompatibleLLM('deepseek-v4.1-flash', 'GRAPHEVOLVE_LLM_API_KEY',
                                   'https://yuzapi.fun/v1', log_path=args.output/'transport.jsonl')
    feedback = []

    class BudgetStop(RuntimeError):
        pass

    def remaining():
        return args.budget_seconds - (active_monotonic()-started-transport.api_wait_seconds) - token_budget.seconds

    class Provider(LLMProvider):
        @property
        def provider_name(self):
            return 'openai-compatible-common-budget'

        def generate(self, system_prompt, user_prompt, temperature=0.8, max_tokens=4096,
                     *, cacheable_prefix=None):
            if feedback:
                user_prompt += '\nCommon downstream evaluator feedback (higher rank_ic is better):\n' + json.dumps(feedback[-5:])
            for attempt in range(3):
                if remaining() <= args.reserve_seconds:
                    raise BudgetStop('Local time plus token-equivalent budget reached the final-evaluation reserve')
                messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}]
                call = {'model': transport.model, 'messages': messages,
                        'temperature': temperature, 'max_tokens': max(max_tokens, 32768), 'timeout': 300,
                        'reasoning_effort': args.reasoning_effort}
                record = {'attempt': attempt+1, 'request': call, 'native_max_tokens': max_tokens}
                try:
                    request_started = active_monotonic()
                    try:
                        response = transport._request(**call)
                    finally:
                        elapsed = active_monotonic()-request_started
                        transport.api_wait_seconds += elapsed
                        record['api_wait_seconds'] = elapsed
                    usage = response.usage.model_dump() if response.usage else {}
                    token_budget.record(usage)
                    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
                    self.usage.record(usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0), cached)
                    content = response.choices[0].message.content or ''
                    record.update(response=content, usage=usage,
                                  finish_reason=response.choices[0].finish_reason,
                                  reasoning_content_characters=len(getattr(response.choices[0].message, 'reasoning_content', '') or ''))
                    if response.choices[0].finish_reason == 'length':
                        raise TruncatedResponseError('Native generation output token limit reached')
                    if not content.strip():
                        raise ValueError('Provider returned an empty answer')
                    return content
                except TruncatedResponseError:
                    raise  # Native FactorGenerator owns its format/length recovery.
                except (APIConnectionError, APIStatusError, APITimeoutError, ValueError) as exc:
                    record['error'] = f'{type(exc).__name__}: {str(exc)[:300]}'
                    retryable = not isinstance(exc, APIStatusError) or exc.status_code in (408, 409, 429, 500, 502, 503, 504)
                    if attempt == 2 or not retryable:
                        raise RuntimeError('FactorMiner provider unavailable after visible retries') from exc
                finally:
                    with (args.output/'llm_calls.jsonl').open('a', encoding='utf8') as handle:
                        handle.write(json.dumps(record, ensure_ascii=False)+'\n')
                retry_started = active_monotonic()
                time.sleep(2**attempt)
                transport.api_wait_seconds += active_monotonic()-retry_started

    # Check actual parquet imports before any paid search or expensive export.
    train_frame = pd.read_parquet(args.prepared/'task/train.parquet', columns=['date', 'target'])
    test_frame = pd.read_parquet(args.prepared/'task/test.parquet', columns=['id'])
    evaluator_imports = 'import numpy,pandas,scipy,pyarrow'
    evaluator_environment = os.environ.copy()
    if (args.prepared/'private_evaluator/portfolio_config.json').exists():
        evaluator_imports += ',qlib'
        evaluator_config = json.loads((args.prepared/'private_evaluator/portfolio_config.json').read_text(encoding='utf8'))
        evaluator_environment['PYTHONPATH'] = os.pathsep.join(evaluator_config['python_paths'])
    evaluator_probe = subprocess.run([args.evaluator_python, '-c', evaluator_imports],
                                     env=evaluator_environment, text=True, capture_output=True, check=False)
    if evaluator_probe.returncode:
        raise RuntimeError(f'Common evaluator dependency preflight failed: {evaluator_probe.stderr[-2000:]}')
    bundle = np.load(args.panel, allow_pickle=False)
    cutoff = int(bundle['train_end'])
    full_data = {feature: bundle[f'feature_{i}'] for i, feature in enumerate(FEATURES)}
    train_data = {feature: values[:, :cutoff] for feature, values in full_data.items()}
    source = ROOT/'cache/finance_probe/reference_factorminer'
    cfg = load_config(source/'factorminer/configs/paper_repro.yaml', overrides={
        'data': {'universe': 'CSI300', 'frequency': '1d', 'features': FEATURES,
                 'train_period': ['2021-01-01', '2023-12-31'], 'test_period': ['2024-01-01', '2024-12-31'],
                 'purge_bars': 2, 'targets': [{'name': 'paper', 'entry_delay_bars': 1, 'holding_bars': 1,
                     'price_pair': 'open_to_open', 'return_transform': 'simple'}]},
        'evaluation': {'num_workers': args.threads},
        'llm': {'model': transport.model, 'max_tokens': 32768},
    })
    # The evaluation kernel accepts mappings, but native run-artifact code
    # requires the documented (assets, dates, features) tensor interface.
    train_tensor = np.stack([train_data[feature] for feature in FEATURES], axis=2)
    loop = RalphLoop(cfg, train_tensor, bundle['targets'], llm_provider=Provider(),
                     run_context=MiningRunContext(output_dir=args.output.resolve()))
    if Path(loop.settings.output_dir).resolve() != args.output.resolve():
        raise ValueError('Native runtime output directory is not isolated')
    # Tell the native generator the exact common input set. Do not fabricate amount/VWAP.
    native_prompt = PromptBuilder(features=FEATURES).system_prompt
    loop.generator.prompt_builder = PromptBuilder(
        system_prompt=prompt_for_available_inputs(native_prompt, FEATURES), features=FEATURES)
    loop.generator.cacheable_prefix = loop.generator.prompt_builder.system_prompt
    manifest = {'upstream_commit': subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
                'config': asdict(cfg), 'output_dir': str(args.output.resolve()),
                'budget_seconds': args.budget_seconds,
                'final_export_reserve_seconds': args.reserve_seconds,
                'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
                'api_request_timeout_seconds': 300, 'thinking_model_output_token_floor': 32768,
                'reasoning_effort': args.reasoning_effort,
                'evaluator_python': args.evaluator_python,
                'panel_sha256': hashlib.sha256(args.panel.read_bytes()).hexdigest(),
                'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'feedback_adapter_sha256': hashlib.sha256(Path(__file__).with_name('evaluator_feedback.py').read_bytes()).hexdigest(),
                'initial_memory': 'released public default priors; no previous run loaded',
                'extensions': ['common next-open label', 'common five OHLCV inputs',
                               'common downstream model/evaluator feedback and best checkpoint',
                               'composite local plus token-equivalent budget']}
    (args.output/'adapter_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    if args.initialize_only:
        loop._refresh_run_manifest(output_dir=str(args.output))
        _, values = loop.evaluation_kernel.compute_signals(formula='$close', data_dict=train_data,
                                                          returns_shape=bundle['targets'].shape)
        if not np.allclose(values, train_data['$close'], equal_nan=True):
            raise ValueError('Native operator axis/feature alignment failed')
        print(json.dumps({'event': 'native_initialization_verified', 'features': FEATURES,
                          'target_shape': list(bundle['targets'].shape), 'upstream_commit': manifest['upstream_commit']}), flush=True)
        return

    def evaluate(iteration, stats, export_formulas=None):
        if remaining() <= (0 if export_formulas is not None else args.reserve_seconds):
            raise BudgetStop('Budget reserve reached after native factor evaluation')
        formulas = export_formulas if export_formulas is not None else [
            f.formula for f in sorted(loop.library.list_factors(), key=lambda f: abs(f.icir), reverse=True)[:40]]
        if not formulas:
            print(json.dumps({'iteration': iteration, 'library_size': 0, 'remaining': remaining()}), flush=True)
            return
        # Evaluate original expressions with original FactorMiner operator semantics.
        columns = []
        for formula in formulas:
            _, values = loop.evaluation_kernel.compute_signals(formula=formula, data_dict=full_data,
                                                               returns_shape=next(iter(full_data.values())).shape)
            columns.append((values[bundle['train_assets'], bundle['train_dates']],
                            values[bundle['test_assets'], bundle['test_dates']]))
        xtrain = np.asarray([pair[0] for pair in columns], dtype=np.float32).T
        xtest = np.asarray([pair[1] for pair in columns], dtype=np.float32).T
        from lightgbm import LGBMRegressor
        from run_alpha158 import make_contract

        from graphevolve.execution import Executor
        train, test = train_frame, test_frame
        output = args.output/'checkpoints'/f'iteration-{iteration:04d}'
        output.mkdir(parents=True, exist_ok=False)
        contract = make_contract(args.prepared).model_copy(update={
            'private_evaluation_command': [args.evaluator_python, 'evaluate.py']})
        if contract.required_outputs == ['factor_features.npz']:
            np.savez(output/'factor_features.npz', train_values=xtrain, test_values=xtest,
                     train_row_ids=np.arange(len(train)), test_ids=test.id.to_numpy(dtype=str))
        else:
            groups = train.groupby('date').target
            target = (train.target-groups.transform('mean'))/groups.transform('std')
            valid = np.isfinite(target)
            model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=8,
                subsample=0.9, colsample_bytree=0.9, random_state=args.seed, n_jobs=args.threads, verbosity=-1)
            model.fit(xtrain[valid], target[valid])
            prediction = model.predict(xtest)
            if not np.isfinite(prediction).all():
                raise ValueError('Invalid downstream predictions')
            pd.DataFrame({'id': test.id, 'score': prediction}).to_csv(output/'predictions.csv', index=False)
        (output/'factors.json').write_text(json.dumps(formulas), encoding='utf8')
        code, timed_out, _, error, metric_file = Executor()._run_private_evaluation(
            output.resolve(), contract, os.environ.copy())
        if code or timed_out:
            raise RuntimeError(f'Independent evaluator failed: {error[-1000:]}')
        metrics = json.loads(metric_file.read_text(encoding='utf8'))
        row = {'iteration': iteration, 'factor_count': len(formulas), 'rank_ic': metrics['rank_ic'],
               'remaining_seconds': remaining(), **evaluator_feedback(metrics)}
        feedback.append(row)
        (args.output/'feedback.json').write_text(json.dumps(feedback, indent=2), encoding='utf8')
        print(json.dumps(row), flush=True)

    def export_top40(source_run):
        """Paper Appendix C: fill a short admitted set with valid training-ranked factors."""
        from factorminer.evaluation.metrics import (
            compute_ic,
            compute_ic_paper_icir,
            compute_ic_paper_mean,
        )
        from factorminer.evaluation.runtime import SignalComputationError

        archive = json.loads((source_run/'session_log.json').read_text(encoding='utf8'))
        unique = {}
        for factor in archive['factors']:
            unique[factor['expression']] = factor
        measured = []
        rejected = []
        cached_statistics = args.training_statistics
        if cached_statistics:
            cached_manifest = json.loads((cached_statistics.parent/'adapter_manifest.json').read_text(encoding='utf8'))
            if cached_manifest['panel_sha256'] != manifest['panel_sha256']:
                raise ValueError('Cached export statistics come from another numeric panel')
            cached = json.loads(cached_statistics.read_text(encoding='utf8'))
            if Path(cached['source_run']).resolve() != source_run.resolve():
                raise ValueError('Cached export statistics come from another search run')
            measured = cached['all_training_statistics']
            if any(row['formula'] not in unique for row in measured):
                raise ValueError('Cached export contains formulas absent from the search archive')
        for index, (formula, factor) in enumerate([] if cached_statistics else unique.items(), 1):
            if remaining() <= 0:
                raise BudgetStop('Budget exhausted during full-training export selection')
            missing = sorted(set(re.findall(r'\$[A-Za-z_]\w*', formula)) - set(train_data))
            if missing:
                rejected.append({'formula': formula, 'reason': f'Unavailable input fields: {missing}'})
                continue
            try:
                _, values = loop.evaluation_kernel.compute_signals(
                    formula=formula, data_dict=train_data, returns_shape=bundle['targets'].shape)
            except SignalComputationError as exc:
                # The native archive also contains rejected/unevaluable attempts.
                # A single invalid formula must not prevent exporting valid ones.
                rejected.append({'formula': formula, 'reason': str(exc)[:1000]})
                continue
            ic = compute_ic(values, bundle['targets'])
            if not np.isfinite(ic).any():
                continue
            measured.append({'formula': formula, 'ic': compute_ic_paper_mean(ic),
                             'icir': compute_ic_paper_icir(ic), 'admitted': factor['admitted']})
            if index % 100 == 0:
                print(json.dumps({'event': 'export_training_rank', 'done': index,
                                  'total': len(unique), 'remaining': remaining()}), flush=True)
        # Prefer admitted factors meeting the paper's final-selection bar, then
        # fill from the best valid candidates. Never use the held-out labels.
        selected, preferred, ranked = paper_export_selection(measured)
        (args.output/'export_selection.json').write_text(json.dumps({
            'rule': 'paper_appendix_c_top40_training_only_with_valid_candidate_fill',
            'source_run': str(source_run.resolve()), 'valid_candidates': len(measured),
            'preferred_admitted_count': len(preferred), 'selected': selected,
            'all_training_statistics': ranked,
            'rejected_candidates': rejected,
        }, indent=2), encoding='utf8')
        if not selected:
            raise ValueError('No valid model-generated factors available for final export')
        evaluate(0, {}, [r['formula'] for r in selected])

    reason = 'native_target_or_iteration_boundary'
    try:
        if args.mode == 'export':
            if args.source_run is None:
                raise ValueError('--source-run is required for export')
            export_top40(args.source_run)
            reason = 'post_run_export_diagnostic_no_api_calls'
        else:
            try:
                loop.run(max_iterations=args.max_iterations, callback=evaluate, resume=False)
            except BudgetStop as exc:
                reason = str(exc)
            export_top40(args.output)
    except BudgetStop as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        budget = {'local_seconds': active_monotonic()-started-transport.api_wait_seconds,
                  'api_wait_seconds': transport.api_wait_seconds, 'tokens': token_budget.snapshot(),
                  'limit_seconds': args.budget_seconds, 'stop_reason': reason,
                  'best': max(feedback, key=lambda row: row['rank_ic']) if feedback else None}
        (args.output/'budget.json').write_text(json.dumps(budget, indent=2), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'export'])
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--training-statistics', type=Path,
                        help='Reuse verified full-training export statistics for a failed local export')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--provider', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--budget-seconds', type=int, default=3600)
    parser.add_argument('--equivalent-tokens-per-minute', type=float, default=10000)
    parser.add_argument('--reasoning-effort', choices=['low', 'high', 'max'], default='low')
    # Full-training ranking of ~1,300 unique expressions took over ten minutes
    # on four cores; reserve time for all candidates and downstream scoring.
    parser.add_argument('--reserve-seconds', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--evaluator-python', default=sys.executable,
                        help='Conda Python with the common independent evaluator dependencies')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-iterations', type=int, default=0)
    parser.add_argument('--initialize-only', action='store_true')
    parser.add_argument('--cpu-affinity', type=int, nargs='+')
    args = parser.parse_args()
    if args.mode == 'prepare':
        if args.provider is None:
            parser.error('--provider is required for prepare')
        prepare_panel(args.prepared, args.provider, args.panel)
    else:
        if args.output is None:
            parser.error('--output is required for run')
        run(args)


if __name__ == '__main__':
    main()
