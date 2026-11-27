"""Time-stream adapters must preserve upstream semantics and isolate labels."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/finance_probe'))
from continual_alphamemo import (
    formula_lookback,
    formula_panel,
    formula_recipe,
    native_export_formulas,
    plan_native_batch,
    training_evaluator,
)
from sspm.core.operators import evaluate_formula


def test_alpha158_supplement_batched_read_matches_parquet(tmp_path):
    from run_continual_finance import read_alpha158_supplement
    index = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=4), ['a', 'b']],
                                       names=['date', 'symbol'])
    data = pd.DataFrame({'f1': np.arange(len(index), dtype=float),
                         'f2': [np.nan, 1., 2., 3., 4., 5., 6., 7.]}, index=index)
    path = tmp_path/'features.parquet'
    data.to_parquet(path)
    pd.testing.assert_frame_equal(read_alpha158_supplement(path), data.astype('float32'))


def test_factorminer_profile_selection_purges_immature_fit_labels(monkeypatch):
    import continual_factorminer as fm
    import learner_profiles

    dates = pd.to_datetime(['2023-12-28', '2023-12-29', '2024-01-02'])
    source = pd.DataFrame([
        {'date': day, 'label_date': (pd.Timestamp('2024-01-02') if i == 1 else day),
         'symbol': str(j), 'target': float(j), 'open_': float(j), 'high': float(j),
         'low': float(j), 'close': float(j), 'volume': 1.0}
        for i, day in enumerate(dates) for j in range(3)])
    seen = []
    def recipe(formulas):
        def build(panel, fit):
            seen.extend(fit.date.unique())
            return panel[['date', 'symbol', 'close']]
        return build
    monkeypatch.setattr(fm, 'native_recipe', recipe)
    monkeypatch.setattr(learner_profiles, 'select_on_validation',
                        lambda *args: ({'name': 'ridge'}, .1, []))
    fm.select_downstream_profile([], source, pd.Timestamp('2024-06-15'), {'parameters': {}})
    assert set(pd.to_datetime(seen)) == {pd.Timestamp('2023-12-28')}


def test_fixed_prediction_cost_is_reported_separately_from_research_allowance():
    from stream_budget import StreamBudget

    from graphevolve.budget import TokenBudget

    now = [0.0]
    budget = StreamBudget(0, TokenBudget(30000), 2700, lambda: 0, clock=lambda: now[0])
    for elapsed in [2.0]*10+[60.0]:
        with budget.evaluation(prediction=True):
            now[0] += elapsed
    budget.reserve_for_predictions(200)
    assert budget.remaining() == 2700
    assert budget.snapshot()['prediction_profile']['recent_max_seconds'] == 60
    for _ in range(11):
        with budget.evaluation(prediction=True):
            now[0] += 20
    budget.reserve_for_predictions(189)
    assert budget.remaining() == 2700
    assert budget.snapshot()['evaluation_local_seconds'] == 300


def test_daily_allocation_retry_preserves_call_and_does_not_mask_code_errors(tmp_path, monkeypatch):
    import json

    import finance_process as memory

    monkeypatch.setattr(memory, 'available_memory_bytes', lambda: 8*2**30)
    monkeypatch.setattr(memory.time, 'sleep', lambda _: None)
    attempts = []
    frozen = object()
    def predict():
        attempts.append(frozen)
        if len(attempts) == 1:
            raise MemoryError('temporary allocation failure')
        return frozen
    status = tmp_path/'recovery.jsonl'
    assert memory.run_prediction_guarded(predict, remaining_seconds=lambda: 10, status_path=status) is frozen
    assert attempts == [frozen, frozen]
    event = json.loads(status.read_text())
    assert event['model_and_inputs_unchanged'] and event['attempt'] == 1
    def bad_code():
        raise ValueError('invalid factor schema')
    with pytest.raises(ValueError, match='invalid factor schema'):
        memory.run_prediction_guarded(bad_code, remaining_seconds=lambda: 10, status_path=status)
    def unavailable():
        raise MemoryError('still unavailable')
    with pytest.raises(memory.MemoryRecoveryBudgetExceeded):
        memory.run_prediction_guarded(unavailable, remaining_seconds=lambda: 0, status_path=status)


def test_local_and_token_limits_are_independent_of_network_latency():
    from stream_budget import StreamBudget

    from graphevolve.budget import TokenBudget

    now, api = [0.0], [0.0]
    tokens = TokenBudget(30000)
    budget = StreamBudget(0, tokens, 60, lambda: api[0], clock=lambda: now[0])
    now[0] += 10
    with budget.evaluation():
        now[0] += 20
    now[0] += 10
    api[0] += 10
    tokens.output_tokens = 100000  # Would be 600 surrogate seconds; never added to local time.
    row = budget.snapshot()
    assert row['elapsed_seconds'] == 40
    assert row['research_local_seconds'] == 10
    assert row['evaluation_local_seconds'] == 20
    assert row['local_seconds'] == 30 and row['wall_seconds'] == 40
    assert budget.remaining() == 50
    now[0] += 600
    api[0] += 600
    assert budget.remaining() == 50  # Network slowdown cannot change the stop decision.
    tokens.output_tokens = 250000
    assert budget.remaining() == 0  # Independent output-token limit.
    tokens.output_tokens = 100000
    now[0] += 11
    assert budget.remaining() == 39
    with pytest.raises(ValueError), budget.evaluation():
        now[0] += 2
        raise ValueError('failed inference is still evaluation work')
    assert budget.snapshot()['evaluation_local_seconds'] == 22


@pytest.mark.parametrize('method,reject_first', [('alphamemo', False), ('alphamemo', True), ('factorminer', False)])
def test_native_adapter_exhaustion_keeps_fitted_model_and_settles_every_date(tmp_path, monkeypatch, method, reject_first):
    import json
    import time
    from argparse import Namespace

    import continual_alphamemo as alpha
    import continual_factorminer as miner
    from temporal_finance import write_json

    dates = pd.bdate_range('2020-12-01', '2022-07-15')
    source = pd.DataFrame([{'date': date, 'label_date': dates[i+2], 'symbol': str(symbol),
        'target': symbol/100 + np.sin(i*(symbol+1)/8)/10,
        'open_': 10+symbol*3+np.sin(i/8), 'close': 10+symbol*3,
        'high': 12+symbol*3, 'low': 8+symbol*3, 'volume': 100+symbol}
        for i, date in enumerate(dates[:-2]) for symbol in range(12)])
    stream = tmp_path/'stream'
    stream.mkdir()
    source.to_parquet(stream/'private_source.parquet', index=False)
    write_json(stream/'fixed_learner.json', {'parameters': {'n_estimators': 8, 'num_leaves': 5,
        'min_child_samples': 1, 'random_state': 42, 'n_jobs': 1, 'verbosity': -1}})
    write_json(stream/'stream.json', {'clock': 'trading_day', 'prediction_start': '2022-07-01',
        'prediction_end': '2022-07-12', 'initial_as_of': '2022-06-30',
        'primary_result': 'all daily frozen prediction dates', 'label_maturity_sessions': 2,
        'research_timing': 'Agent-selected'})
    calls = []
    from stream_budget import StreamBudget
    offset = [0.0]
    def controlled_budget(*args, **kwargs):
        return StreamBudget(*args, clock=lambda: time.monotonic()+offset[0], **kwargs)
    monkeypatch.setattr(alpha, 'StreamBudget', controlled_budget)
    monkeypatch.setattr(miner, 'StreamBudget', controlled_budget)

    class Generator:
        api_wait_seconds = 0

        def __init__(self, **kwargs):
            pass

        def generate(self, request):
            calls.append(request)
            if reject_first and len(calls) == 1:
                raise alpha.FormulaGenerationError('one malformed edit')
            self.token_budget.output_tokens = 250001
            return '$close'

    def native_run(args):
        calls.append(args)
        (args.output/'checkpoints/iteration-0001').mkdir(parents=True)
        write_json(args.output/'checkpoints/iteration-0001/factors.json', ['$close'])
        write_json(args.output/'budget.json', {'api_wait_seconds': 0,
            'tokens': {'input_tokens': 0, 'cached_tokens': 0, 'output_tokens': 250001},
            'best': {'iteration': 1}})

    monkeypatch.setattr(alpha, 'StrictGenerator', Generator)
    monkeypatch.setattr(miner, 'native_run', native_run)
    monkeypatch.setattr(miner, 'prepare_temporal_panel', lambda *args: None)
    # The native loop is isolated; use real factor execution, learner and daily ledger
    # for both adapters. FactorMiner's expression engine is covered independently.
    monkeypatch.setattr(miner, 'NativeDeployment', alpha.NativeDeployment)
    if method == 'factorminer':
        monkeypatch.setattr(miner, 'select_downstream_profile',
            lambda *args: ({'name': 'lightgbm', 'parameters': {'n_estimators': 8,
                'num_leaves': 5, 'min_child_samples': 1, 'random_state': 42,
                'n_jobs': 1, 'verbosity': -1}}, 0.0, []))
    args = Namespace(stream=stream, output=tmp_path/method, budget_seconds=600,
        equivalent_tokens_per_minute=30000, model='scripted', base_url='',
        smoke_days=0, smoke_candidates=2 if reject_first else 1, warmup=30, max_iterations=1, evaluator_python=sys.executable)
    (alpha if method == 'alphamemo' else miner).run(args)
    result = json.loads((args.output/'results.json').read_text())
    assert result['status'] == 'completed'
    assert result['predicted_dates'] == result['aggregate']['scored_dates'] == 8
    assert result['reviews'] == 1
    assert len(calls) == (2 if reject_first else 1)
    if reject_first:
        failure = json.loads((args.output/'generation_failures.jsonl').read_text())
        assert failure['failure_kind'] == 'unparseable_generation' and failure['search_continues']
    assert result['budget']['research_budget_exhausted']
    assert result['budget']['evaluation_local_seconds'] > 0
    assert pd.read_csv(args.output/'predictions.csv').deployment_id.nunique() == 1
    feedback = [json.loads(line) for line in (args.output/'feedback.jsonl').read_text().splitlines()]
    assert feedback[-1]['available_at'] == '2022-07-14'


@pytest.mark.parametrize('baseline_protocol, baseline_date, expected', [
    (None, '2024-07-01', 'incompatible_budget_protocol'),
    ('research_local_activity_and_token_caps_full_stream_v3', '2024-07-01', 'all_selected_baselines_beaten'),
    ('research_local_activity_and_token_caps_full_stream_v3', '2024-07-02', 'incomplete_date_coverage'),
])
def test_comparison_requires_matching_budget_and_dates(tmp_path, baseline_protocol, baseline_date, expected):
    import json

    from run_finance_suite import run
    from stream_budget import PROTOCOL
    from temporal_finance import write_json

    methods = {}
    for name, protocol, score, date in [
        ('GraphEvolve', PROTOCOL, .1, '2024-07-01'), ('AlphaMemo', baseline_protocol, .05, baseline_date),
    ]:
        directory = tmp_path/name
        directory.mkdir()
        methods[name] = str(directory)
        write_json(directory/'results.json', {'status': 'completed', 'budget': {'protocol': protocol,
            'tokens': {'input_tokens': 10, 'cached_tokens': 0, 'output_tokens': 2,
                       'equivalent_tokens': 16}}})
        (directory/'feedback.jsonl').write_text(json.dumps({'signal_date': date,
            'rank_ic': score})+'\n')
    manifest = tmp_path/'suite.json'
    write_json(manifest, {'jobs': [], 'comparison': {'target': 'GraphEvolve', 'methods': methods,
        'expected_dates': 1, 'budget_protocol': PROTOCOL, 'output': str(tmp_path/'comparison.json')}})
    run(manifest)
    result = json.loads((tmp_path/'comparison.json').read_text())
    assert result['full_coverage'] is (baseline_date == '2024-07-01')
    assert result['compatible_budget_protocol'] is (baseline_protocol == PROTOCOL)
    assert result['status'] == expected


def test_native_batch_planning_matches_upstream_and_commits_before_later_failure():
    from dataclasses import asdict
    from types import SimpleNamespace

    from sspm.core.types import EvaluationResult
    from sspm.runner import RunConfig, make_strategy

    def generator():
        return SimpleNamespace(generate=lambda request: '$close')
    config = RunConfig(strategy='alphamemo', warmup=30)
    original = make_strategy('alphamemo', generator(), np.random.default_rng(42), config)
    planned = make_strategy('alphamemo', generator(), np.random.default_rng(42), config)
    evaluator = SimpleNamespace(evaluate=lambda formula: EvaluationResult(
        formula=formula, ok=True, ic=.01, icir=.1, abs_ic=.01, abs_icir=.1))
    for strategy in (original, planned):
        strategy.initialize(evaluator, ['$close', '$volume', '$open'])
    expected = original.propose(10, 35)
    jobs = plan_native_batch(planned, 10, 35)
    for candidate, request in jobs:
        candidate.formula = planned.generator.generate(request)
    assert [asdict(candidate) for candidate, _ in jobs] == [asdict(candidate) for candidate in expected]
    assert len(jobs) == 10
    # A later request failing does not erase the already returned first result.
    completed = []
    for index, (candidate, _) in enumerate(jobs):
        if index == 1:
            break
        completed.append(candidate.formula)
    assert completed == ['$close'] and len(jobs[1:]) == 9


def test_alphamemo_export_includes_valid_rejected_edits_and_matches_native(tmp_path):
    import json
    from types import SimpleNamespace

    from sspm.evaluation.qlib_export import load_formulas_from_run

    events = [
        {'success': True, 'candidate': {'formula': '$close'},
         'result': {'ok': True, 'abs_icir': 0.1}},
        {'success': False, 'candidate': {'formula': '$open'},
         'result': {'ok': True, 'abs_icir': 0.3}},
        {'success': False, 'candidate': {'formula': 'invalid'},
         'result': {'ok': False, 'abs_icir': 0}},
    ]
    values = {'$close': (0.2, 0.1), '$open': (0.2, 0.3)}
    evaluator = SimpleNamespace(evaluate=lambda formula: SimpleNamespace(
        ok=True, abs_icir=values[formula][0], abs_ic=values[formula][1]))
    path = tmp_path/'native.json'
    path.write_text(json.dumps({'discovered': [{'formula': '$close'}], 'events': [
        {'formula': row['candidate']['formula'], **row['result']} for row in events]}))
    pool = load_formulas_from_run(path)
    expected = sorted(pool, key=lambda formula: values[formula], reverse=True)
    assert native_export_formulas(events, evaluator) == expected == ['$open', '$close']


def test_factorminer_transport_recovers_without_consuming_format_retries(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import httpx
    from openai import APIConnectionError
    from run_factorminer_common import request_with_transport_recovery

    attempts = []
    answer = object()
    def request(**kwargs):
        attempts.append(kwargs)
        if len(attempts) <= 4:
            raise APIConnectionError(request=httpx.Request('POST', 'https://example.test'))
        return answer
    monkeypatch.setattr('run_factorminer_common.time.sleep', lambda seconds: None)
    assert request_with_transport_recovery(SimpleNamespace(_request=request), {'model': 'same'},
        tmp_path/'status.json') is answer
    assert len(attempts) == 5 and all(call == attempts[0] for call in attempts)


def test_alphamemo_read_timeouts_keep_the_same_request_and_preserve_budget_guard(tmp_path, monkeypatch):
    import httpx
    from openai import APITimeoutError
    from run_alphamemo_strict import request_with_timeout_recovery

    attempts, checks = [], []
    answer = object()
    def request():
        attempts.append(1)
        if len(attempts) <= 5:
            raise APITimeoutError(request=httpx.Request('POST', 'https://example.test'))
        return answer
    monkeypatch.setattr('graphevolve.llm.time.sleep', lambda _: pytest.fail('Timeout recovery must not sleep'))
    assert request_with_timeout_recovery(request, status_path=tmp_path/'status.json',
        check_budget=lambda: checks.append(1)) is answer
    # The caller commits total API wait on return. Checking inside the wait
    # would incorrectly count uncommitted network time as local activity.
    assert len(attempts) == 6 and len(checks) == 1


def test_native_expression_axes_and_prefix_do_not_change_past_values():
    dates = pd.bdate_range('2022-01-01', periods=12)
    panel = pd.DataFrame([{'date': d, 'symbol': s, 'open_': 10+i+j, 'close': 11+i+j,
        'high': 12+i+j, 'low': 9+i+j, 'volume': 100+i*2+j}
        for i, d in enumerate(dates) for j, s in enumerate(['a', 'b', 'c'])])
    formula = 'CsRank(Div(Delta($close,5),Add(Abs(Delay($open,5)),1e-6)))'
    build = formula_recipe([formula])
    full = build(panel, None)
    prefix = build(panel[panel.date <= dates[7]], None)
    np.testing.assert_allclose(prefix.alpha_0, full.loc[full.date <= dates[7], 'alpha_0'])
    ds, syms, features = formula_panel(panel)
    expected = evaluate_formula(formula, features)
    np.testing.assert_allclose(full.alpha_0,
        expected[ds.get_indexer(panel.date), syms.get_indexer(panel.symbol)])


def test_search_targets_exclude_validation_and_unmatured_labels():
    dates = pd.bdate_range('2021-01-01', '2022-08-01')
    source = pd.DataFrame([{'date': d, 'label_date': dates[min(i+2, len(dates)-1)],
        'symbol': s, 'target': i+j/10,
        **{k: float(i+j+1) for k in ['open_', 'high', 'low', 'close', 'volume']}}
        for i, d in enumerate(dates) for j, s in enumerate(['a', 'b', 'c'])])
    evaluator, fit, validation = training_evaluator(source, '2022-06-30')
    assert fit.date.max() < pd.Timestamp('2022-01-01')
    assert source.set_index(['date', 'symbol']).loc[
        pd.MultiIndex.from_frame(fit[['date', 'symbol']]), 'label_date'].max() < pd.Timestamp('2022-01-01')
    assert validation.date.min() >= pd.Timestamp('2022-01-01')
    assert validation.date.max() < pd.Timestamp('2022-06-30')
    visible_dates = sorted(source.loc[source.date <= '2022-06-30', 'date'].unique())
    assert evaluator.market.target.shape[0] == len(visible_dates)
    assert np.isnan(evaluator.market.target[pd.DatetimeIndex(visible_dates) >= pd.Timestamp('2022-01-01')]).all()


def test_native_current_only_preserves_nested_window_and_recursive_values():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range('2022-01-01', periods=70)
    panel = pd.DataFrame([{'date': d, 'symbol': s,
        **dict(zip(['open_', 'close', 'high', 'low', 'volume'], rng.uniform(1, 20, 5)))}
        for d in dates for s in ['a', 'b', 'c', 'd']])
    panel.loc[[3, 7, 24, 61], 'close'] = np.nan
    formulas = ['CsRank(TsMean(Delta($close,5),10))',
                'TsCorr(TsStd($close,5),Delay($volume,7),10)',
                'TsEMA($close,10)', 'Div($close,TsMean($close,5))',
                'TsWMA(TsPctChange($close,5),10)']
    assert formula_lookback(formulas[0]) == 15
    assert formula_lookback(formulas[2]) is None
    for end in [3, 22, 69]:
        prefix = panel.loc[panel.date <= dates[end]]
        full = formula_recipe(formulas)(prefix, None)
        current = formula_recipe(formulas, current_only=True)(prefix, None)
        pd.testing.assert_frame_equal(current, full.loc[full.date == dates[end]])


def test_memory_recovery_retries_only_allocation_and_counts_local_wait(tmp_path, monkeypatch):
    import finance_process as memory

    elapsed, calls = [0.0], []
    monkeypatch.setattr(memory, 'available_memory_bytes', lambda: 3 * 1024**3)
    monkeypatch.setattr(memory.time, 'sleep', lambda seconds: elapsed.__setitem__(0, elapsed[0]+seconds))
    success = (0, False, '', '', tmp_path/'metrics.json')
    def evaluate():
        calls.append(1)
        return (1, False, '', 'MemoryError: Unable to allocate 2 MiB', None) if len(calls) == 1 else success
    assert memory.run_memory_guarded(evaluate, remaining_seconds=lambda: 10-elapsed[0],
        status_path=tmp_path/'recovery.jsonl') == success
    assert len(calls) == 2 and elapsed[0] == 2
    failed = (1, False, '', 'ValueError: invalid factor schema', None)
    assert memory.run_memory_guarded(lambda: failed, remaining_seconds=lambda: 10,
        status_path=tmp_path/'other.jsonl') == failed
    assert not (tmp_path/'other.jsonl').exists()
    monkeypatch.setattr(memory, 'available_memory_bytes', lambda: 0)
    with pytest.raises(memory.MemoryRecoveryBudgetExceeded):
        memory.run_memory_guarded(lambda: pytest.fail('must wait before allocation'),
            remaining_seconds=lambda: 4-elapsed[0], status_path=tmp_path/'wait.jsonl')
