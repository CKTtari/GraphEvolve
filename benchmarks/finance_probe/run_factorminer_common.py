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

from finance_process import (
    MemoryRecoveryBudgetExceeded,
    configure_platform,
    run_memory_guarded,
)

configure_platform()

import numpy as np
import pandas as pd

from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ['$open', '$high', '$low', '$close', '$volume']


def request_with_transport_recovery(transport, call, status_path):
    """Network downtime is API wait; native parser still owns output recovery."""
    from openai import APIConnectionError, APITimeoutError

    attempt = 0
    while True:
        if callable(getattr(transport, 'request_remaining_seconds', None)):
            transport._check_resource_budget()
        try:
            response = transport._request(**call)
            status_path.write_text(json.dumps({'status': 'ready', 'transport_retries': attempt}), encoding='utf8')
            return response
        except (APIConnectionError, APITimeoutError) as exc:
            attempt += 1
            status_path.write_text(json.dumps({'status': 'waiting_for_api', 'attempt': attempt,
                'error_type': type(exc).__name__, 'usage': None,
                'reason': 'Request failed before usage was returned; provider billing is unknown'}), encoding='utf8')
            if not callable(getattr(transport, 'request_remaining_seconds', None)):
                time.sleep(min(30, 2**min(attempt, 5)))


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


def restore_temporal_memory(loop, checkpoint, train_data, targets):
    """Carry native memory/formulas forward, never old-window signal arrays."""
    from factorminer.core.factor_library import Factor
    from factorminer.evaluation.metrics import (
        compute_ic,
        compute_ic_paper_icir,
        compute_ic_paper_mean,
    )

    memory = json.loads((checkpoint/'memory.json').read_text(encoding='utf8'))
    loop.memory = loop.memory_policy.restore(memory)
    archive = json.loads((checkpoint/'library.json').read_text(encoding='utf8'))
    for stored in archive['factors']:
        _, values = loop.evaluation_kernel.compute_signals(
            formula=stored['formula'], data_dict=train_data, returns_shape=targets.shape)
        daily = compute_ic(values, targets)
        if not np.isfinite(daily).any():
            raise ValueError(f"Prior formula has no current-window evidence: {stored['formula']}")
        factor = Factor.from_dict(stored)
        factor.signals = values
        factor.ic_mean = float(np.nanmean(daily))
        factor.ic_paper_mean = compute_ic_paper_mean(daily)
        factor.icir = factor.ic_paper_icir = compute_ic_paper_icir(daily)
        factor.ic_abs_mean = float(np.nanmean(abs(daily)))
        loop.library.admit_factor(factor)
    # Constructors bind geometry to the same library; recompute native diversity state.
    return {'carried_factors': loop.library.size, 'memory_version': loop.memory.version,
            'source': str(checkpoint.resolve()), 'signals': 'recomputed on current fit-only panel'}


def prepare_temporal_panel(prepared, source_path, output):
    """Use the exact common research rows, with no future features in native search."""
    from continual_alphamemo import formula_panel

    train = pd.read_parquet(prepared/'task/train.parquet')
    validation = pd.read_parquet(prepared/'task/test.parquet')
    source = pd.read_parquet(source_path)
    manifest = json.loads((prepared/'manifest.json').read_text(encoding='utf8'))
    as_of = pd.Timestamp(manifest['research_stage']['as_of'])
    dates, symbols, features = formula_panel(source.loc[source.date <= as_of])
    td, ta = dates.get_indexer(train.date), symbols.get_indexer(train.symbol)
    vd, va = dates.get_indexer(validation.date), symbols.get_indexer(validation.symbol)
    if min(td.min(), ta.min(), vd.min(), va.min()) < 0:
        raise ValueError('Task rows absent from common source')
    cutoff = int(td.max())+1
    targets = np.full((len(symbols), cutoff), np.nan)
    targets[ta, td] = train.target
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez(output, **{f'feature_{i}': features[name].T.astype(np.float32) for i, name in
        enumerate(['open_', 'high', 'low', 'close', 'volume'])}, targets=targets,
        train_dates=td, train_assets=ta, test_dates=vd, test_assets=va, train_end=cutoff,
        calendar=dates.astype(str).to_numpy(dtype=str), instruments=symbols.to_numpy(dtype=str))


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

    from graphevolve.llm import (
        LLMDeadlineExceeded,
        OpenAICompatibleLLM,
        project_llm_setting,
    )

    started = active_monotonic()
    wall_started = time.monotonic()
    if args.cpu_affinity:
        import psutil
        psutil.Process().cpu_affinity(args.cpu_affinity)
    args.output.mkdir(parents=True, exist_ok=False)
    token_budget = TokenBudget(args.equivalent_tokens_per_minute)
    transport = OpenAICompatibleLLM(getattr(args, 'model', project_llm_setting('GRAPHEVOLVE_LLM_MODEL', 'deepseek-v4.1-flash')),
                                   getattr(args, 'api_key_env', 'GRAPHEVOLVE_LLM_API_KEY'),
                                   getattr(args, 'base_url', project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL', 'https://yuzapi.fun/v1')),
                                   log_path=args.output/'transport.jsonl')
    feedback = []

    class BudgetStop(RuntimeError):
        pass

    def remaining():
        if getattr(args, 'budget_mode', None) == 'local_and_tokens':
            from stream_budget import api_wait_total
            if (token_budget.input_tokens >= args.max_input_tokens
                    or token_budget.output_tokens >= args.max_output_tokens):
                return 0
            return max(0, args.budget_seconds-(active_monotonic()-started-api_wait_total(transport)))
        return args.budget_seconds - (active_monotonic()-started-transport.api_wait_seconds) - token_budget.seconds

    if getattr(args, 'budget_mode', None) == 'local_and_tokens':
        transport.request_remaining_seconds = lambda: max(0, remaining()-args.reserve_seconds)
        transport.request_output_tokens_remaining = lambda: max(0, args.max_output_tokens-token_budget.output_tokens)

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
                        response = request_with_transport_recovery(transport, call, args.output/'api_status.json')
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
                    if response.choices[0].finish_reason == 'length' and not content.strip():
                        error = TruncatedResponseError('Native generation output token limit reached before an answer')
                        # Released FactorGenerator identifies recoverable empty
                        # reasoning truncations by kind, not by exception type.
                        error.kind = 'truncated'
                        raise error
                    if not content.strip():
                        raise ValueError('Provider returned an empty answer')
                    return content
                except LLMDeadlineExceeded as exc:
                    raise BudgetStop('Local activity or token limit reached') from exc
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
                if getattr(args, 'budget_mode', None) != 'local_and_tokens':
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
    common_manifest = json.loads((args.prepared/'manifest.json').read_text(encoding='utf8'))
    common_splits = common_manifest['splits']
    cfg = load_config(source/'factorminer/configs/paper_repro.yaml', overrides={
        'data': {'universe': 'CSI300', 'frequency': '1d', 'features': FEATURES,
                 'train_period': common_splits['train'], 'test_period': common_splits['validation'],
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
    temporal_restore = (restore_temporal_memory(loop, args.prior_checkpoint, train_data, bundle['targets'])
                        if args.prior_checkpoint else None)
    if Path(loop.settings.output_dir).resolve() != args.output.resolve():
        raise ValueError('Native runtime output directory is not isolated')
    # Tell the native generator the exact common input set. Do not fabricate amount/VWAP.
    native_prompt = PromptBuilder(features=FEATURES).system_prompt
    task_manifest = json.loads((args.prepared/'manifest.json').read_text(encoding='utf8'))
    universe = task_manifest.get('paired_evidence', {}).get('context', {}).get('universe', '')
    common_task = (
        f'\n\nCOMMON TASK: daily cross-sectional return prediction for {universe or "the supplied universe"}. Generate signals '
        'after close[t] using only the five declared OHLCV inputs through t. The target is '
        'open[t+2]/open[t+1]-1, observed at t+2, not same-day open-to-close return. '
        'Native mining uses purged fit labels; the chronological adapter selects a '
        'whitelisted downstream predictor profile on the fit/validation split and evaluates '
        'mean signed daily Spearman RankIC. The native formula search policy is unchanged.')
    loop.generator.prompt_builder = PromptBuilder(
        system_prompt=prompt_for_available_inputs(native_prompt, FEATURES)+common_task, features=FEATURES)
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
                'initial_memory': temporal_restore or 'released public default priors; no previous run loaded',
                'task_context': common_task.strip(),
                'incumbent_formulas': getattr(args, 'incumbent_formulas', None),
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

    evaluated_archives = set()

    def evaluate(iteration, stats, export_formulas=None):
        if remaining() <= (0 if export_formulas is not None else args.reserve_seconds):
            raise BudgetStop('Budget reserve reached after native factor evaluation')
        formulas = export_formulas if export_formulas is not None else [
            f.formula for f in sorted(loop.library.list_factors(), key=lambda f: abs(f.icir), reverse=True)[:40]]
        if not formulas:
            print(json.dumps({'iteration': iteration, 'library_size': 0, 'remaining': remaining()}), flush=True)
            return
        archive_key = tuple(formulas)
        if archive_key in evaluated_archives:
            return  # Same factors, panel and learner already measured this review.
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
        # The continual end-to-end judge consumes researcher predictions;
        # retain the original fixed-factor protocol for other prepared tasks.
        research_judge = (args.prepared/'private_evaluator'/'evaluate.py').read_text(encoding='utf8')
        research_predictions = 'research_predictions.csv' in research_judge
        if research_predictions:
            contract = contract.model_copy(update={'required_outputs': ['research_predictions.csv']})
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
            destination = 'research_predictions.csv' if research_predictions else 'predictions.csv'
            pd.DataFrame({'id': test.id, 'score': prediction}).to_csv(output/destination, index=False)
        (output/'factors.json').write_text(json.dumps(formulas), encoding='utf8')
        try:
            code, timed_out, _, error, metric_file = run_memory_guarded(
                lambda: Executor()._run_private_evaluation(
                    output.resolve(), contract, os.environ.copy()),
                remaining_seconds=remaining, status_path=args.output/'memory_recovery.jsonl')
        except MemoryRecoveryBudgetExceeded as exc:
            raise BudgetStop(str(exc)) from exc
        if code or timed_out:
            raise RuntimeError(f'Independent evaluator failed: {error[-1000:]}')
        metrics = json.loads(metric_file.read_text(encoding='utf8'))
        row = {'iteration': iteration, 'factor_count': len(formulas), 'rank_ic': metrics['rank_ic'],
               'remaining_seconds': remaining(), **evaluator_feedback(metrics)}
        feedback.append(row)
        evaluated_archives.add(archive_key)
        (args.output/'feedback.json').write_text(json.dumps(feedback, indent=2), encoding='utf8')
        print(json.dumps(row), flush=True)

    export_statistics, export_rejections = {}, {}

    def export_top40(source_run, iteration=0, *, live=False):
        """Paper Appendix C: fill a short admitted set with valid training-ranked factors."""
        from factorminer.evaluation.metrics import (
            compute_ic,
            compute_ic_paper_icir,
            compute_ic_paper_mean,
        )
        from factorminer.evaluation.runtime import SignalComputationError

        if live:
            # Upstream normally flushes at session end; use its completed rows.
            loop._session_logger.exporter.export(source_run/'session_log.json')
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
            if formula in export_statistics:
                measured.append({**export_statistics[formula], 'admitted': factor['admitted']})
                continue
            if formula in export_rejections:
                rejected.append(export_rejections[formula])
                continue
            if remaining() <= 0:
                raise BudgetStop('Budget exhausted during full-training export selection')
            missing = sorted(set(re.findall(r'\$[A-Za-z_]\w*', formula)) - set(train_data))
            if missing:
                item = {'formula': formula, 'reason': f'Unavailable input fields: {missing}'}
                rejected.append(item)
                export_rejections[formula] = item
                continue
            try:
                _, values = loop.evaluation_kernel.compute_signals(
                    formula=formula, data_dict=train_data, returns_shape=bundle['targets'].shape)
            except SignalComputationError as exc:
                # The native archive also contains rejected/unevaluable attempts.
                # A single invalid formula must not prevent exporting valid ones.
                item = {'formula': formula, 'reason': str(exc)[:1000]}
                rejected.append(item)
                export_rejections[formula] = item
                continue
            ic = compute_ic(values, bundle['targets'])
            if not np.isfinite(ic).any():
                export_rejections[formula] = {'formula': formula, 'reason': 'No finite daily IC'}
                continue
            item = {'formula': formula, 'ic': compute_ic_paper_mean(ic),
                    'icir': compute_ic_paper_icir(ic), 'admitted': factor['admitted']}
            measured.append(item)
            export_statistics[formula] = item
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
            if live or feedback:
                # A skipped native batch has nothing new to export. Keep a
                # measured incumbent/checkpoint and allow native recovery.
                return
            raise ValueError('No valid model-generated factors available for final export')
        evaluate(iteration, {}, [r['formula'] for r in selected])

    reason = 'native_target_or_iteration_boundary'
    try:
        incumbent_formulas = getattr(args, 'incumbent_formulas', None)
        if incumbent_formulas:
            # Same current validation window as new candidates; retain/refit is
            # an explicit measured option, not an untested mandatory replacement.
            evaluate(-1, {}, incumbent_formulas)
        if args.mode == 'export':
            if args.source_run is None:
                raise ValueError('--source-run is required for export')
            export_top40(args.source_run)
            reason = 'post_run_export_diagnostic_no_api_calls'
        else:
            try:
                # Preserve a usable export after every completed native batch.
                # Training statistics are cached within this identical fit panel.
                loop.run(max_iterations=args.max_iterations,
                    callback=lambda iteration, stats: export_top40(args.output, iteration, live=True),
                    resume=False)
            except (BudgetStop, TruncatedResponseError) as exc:
                reason = str(exc)
            export_top40(args.output)
    except BudgetStop as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        budget = {'local_seconds': active_monotonic()-started-transport.api_wait_seconds,
                  'wall_seconds': time.monotonic()-wall_started,
                  'budget_mode': getattr(args, 'budget_mode', 'legacy_composite'),
                  'api_wait_seconds': transport.api_wait_seconds, 'tokens': token_budget.snapshot(),
                  'limit_seconds': args.budget_seconds, 'stop_reason': reason,
                  'best': max(feedback, key=lambda row: row['rank_ic']) if feedback else None}
        (args.output/'budget.json').write_text(json.dumps(budget, indent=2), encoding='utf8')


def main():
    from graphevolve.llm import project_llm_setting
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'prepare-stream', 'run', 'export'])
    parser.add_argument('--stream-source', type=Path)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--prior-checkpoint', type=Path,
                        help='Earlier checkpoint of this chronological run; remeasure formulas on current data')
    parser.add_argument('--training-statistics', type=Path,
                        help='Reuse verified full-training export statistics for a failed local export')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--provider', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--budget-seconds', type=int, default=3600)
    parser.add_argument('--model', default=project_llm_setting('GRAPHEVOLVE_LLM_MODEL', 'deepseek-v4.1-flash'))
    parser.add_argument('--base-url', default=project_llm_setting('GRAPHEVOLVE_LLM_BASE_URL', 'https://yuzapi.fun/v1'))
    parser.add_argument('--api-key-env', default='GRAPHEVOLVE_LLM_API_KEY')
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
    if args.mode == 'prepare-stream':
        if args.stream_source is None:
            parser.error('--stream-source is required for prepare-stream')
        prepare_temporal_panel(args.prepared, args.stream_source, args.panel)
    elif args.mode == 'prepare':
        if args.provider is None:
            parser.error('--provider is required for prepare')
        prepare_panel(args.prepared, args.provider, args.panel)
    else:
        if args.output is None:
            parser.error('--output is required for run')
        run(args)


if __name__ == '__main__':
    main()
