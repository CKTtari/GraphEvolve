"""Causal daily deployment lifecycle, including the real GraphEvolve research loop."""
import json
import sys
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/finance_probe'))
import run_continual_finance as runner
from continual_finance import (
    PredictionLedger,
    ShadowWatch,
    deployment_feedback,
    public_panel,
    recipe_feedback,
    research_allowance_seconds,
    review_due,
    schedule_after,
    summarize,
)
from factor_function_entry import checked_factors
from temporal_finance import write_json

from graphevolve.llm import LLMDeadlineExceeded


def test_paced_budget_waits_for_usable_output_allowance():
    from stream_budget import MIN_RELEASED_OUTPUT_TOKENS, StreamBudget

    from graphevolve.budget import TokenBudget

    tokens = TokenBudget(30000)
    budget = StreamBudget(0, tokens, 1800, lambda: 0, clock=lambda: 0,
                          max_input_tokens=3000000, max_output_tokens=250000)
    budget.release_research_allowance(0, 125)
    tokens.output_tokens = 125000 - 1000
    assert budget.released_output_remaining() == 1000
    assert budget.remaining() > 0 and budget.released_remaining() == 0
    budget.release_research_allowance(9, 125)
    assert budget.released_output_remaining() >= MIN_RELEASED_OUTPUT_TOKENS
    assert budget.released_remaining() > 0
    tokens.output_tokens = 250000
    assert budget.remaining() == 0


def test_recipe_lazy_imports_remain_version_local_and_restore_host(tmp_path, monkeypatch):
    from continual_finance import load_recipe

    host = SimpleNamespace(value='host')
    monkeypatch.setitem(sys.modules, 'finance_components', host)
    original_path = sys.path[:]
    functions = []
    for index in (1, 2):
        workspace = tmp_path/str(index)
        workspace.mkdir()
        (workspace/'finance_components.py').write_text(f'value = {index}\n', encoding='utf8')
        (workspace/'solution.py').write_text(
            'def build_factors(panel, training):\n'
            '    from finance_components import value\n'
            '    if training:\n'
            '        raise ValueError("fixture failure")\n'
            '    return value\n', encoding='utf8')
        functions.append(load_recipe(workspace, str(index)))
    assert [functions[i](None, False) for i in (0, 1, 0)] == [1, 2, 1]
    with pytest.raises(ValueError, match='fixture failure'):
        functions[0](None, True)
    assert sys.modules['finance_components'] is host
    assert sys.path == original_path

from graphevolve.dashboard import score_summary, write_dashboard
from graphevolve.research_actions import deployment_choice
from graphevolve.schemas import CodePlanArtifact, FileEdit, ResearchActionArtifact


def test_dashboard_only_connects_matched_windows_and_includes_remeasurements():
    from graphevolve.dashboard import graph_display, research_metric_series

    initial = {'stage_id': 'review-001', 'evaluation_start': '2024-01-01',
               'evaluation_end': '2024-06-30', 'protocol_id': 'a'}
    later = {**initial, 'stage_id': 'review-002', 'evaluation_start': '2024-04-01',
             'evaluation_end': '2024-09-03', 'protocol_id': 'b'}
    nodes = [
        {'id': 'a', 'evaluation_context': initial},
        {'id': 'b', 'evaluation_context': initial},
        {'id': 'c', 'evaluation_context': later},
        {'id': 'retest', 'measurement_source_variant_id': 'b', 'iteration': 1,
         'evaluation_context': later, 'metric': .03},
        {'id': 'other-protocol', 'measurement_source_variant_id': 'b', 'iteration': 1,
         'evaluation_context': {**later, 'protocol_id': 'different'}, 'metric': .04},
        {'id': 'missing', 'measurement_source_variant_id': 'b', 'metric': None},
    ]
    events = [{'kind': 'iteration_finished', 'stage_index': stage,
               'payload': {'variant_id': identifier, 'iteration': iteration, 'metric': score}}
              for identifier, stage, iteration, score in [('a', 1, 1, .05), ('b', 1, 2, .06), ('c', 2, 1, .04)]]
    events.append({'kind': 'iteration_finished', 'stage_index': 2,
                   'payload': {'variant_id': 'unfinished', 'iteration': 2, 'metric': .9,
                               'completed_research': False}})
    rows = research_metric_series(graph_display({'method_graph': {'nodes': nodes}, 'events': events}))
    by_id = {row['variant_id']: row for row in rows}
    assert len(rows) == 5
    assert by_id['a']['comparison_key'] == by_id['b']['comparison_key']
    assert by_id['b']['comparison_key'] != by_id['c']['comparison_key']
    assert by_id['c']['comparison_key'] == by_id['retest']['comparison_key']
    assert by_id['c']['comparison_key'] != by_id['other-protocol']['comparison_key']
    assert by_id['retest']['measurement_kind'] == '原码复测'
    assert by_id['c']['evaluation_context'] == later


def test_stream_rank_icir_uses_daily_sample_deviation_and_handles_short_stream():
    summary = summarize([{'signal_date': '2024-07-01', 'rank_ic': 0.1},
                         {'signal_date': '2024-07-02', 'rank_ic': 0.3}])
    assert summary['rank_icir'] == pytest.approx(0.2 / np.std([0.1, 0.3], ddof=1))
    assert summary['quarters']['2024Q3']['rank_icir'] == summary['rank_icir']
    assert summarize([])['rank_icir'] is None
    assert summarize([{'signal_date': '2024-07-01', 'rank_ic': 0.1}])['rank_icir'] is None


def test_recipe_monitoring_does_not_replace_full_history_with_last_matured_tail():
    rows = [{'recipe_variant_id': 'old', 'deployment_id': 'fit1', 'signal_date': f'2024-07-{day:02d}',
             'available_at': f'2024-07-{day + 2:02d}', 'rank_ic': value}
            for day, value in [(1, .2), (2, .2), (3, -.1)]]
    rows.append({'recipe_variant_id': 'new', 'deployment_id': 'fit2', 'signal_date': '2024-07-05',
                 'available_at': '2024-07-07', 'rank_ic': 1.0})
    monitoring = recipe_feedback(rows, as_of='2024-07-05')
    assert len(monitoring) == 1 and monitoring[0]['recipe_variant_id'] == 'old'
    assert monitoring[0]['scored_dates'] == 3
    assert monitoring[0]['rank_ic'] == pytest.approx(.1)
    assert monitoring[0]['signal_start'] == '2024-07-01' and monitoring[0]['signal_end'] == '2024-07-03'
    assert monitoring[0]['recent_months'] == [{'month': '2024-07', 'rank_ic': pytest.approx(.1), 'scored_dates': 3}]
    assert monitoring[0]['rank_ic_std'] == pytest.approx(np.std([.2, .2, -.1], ddof=1))
    assert monitoring[0]['positive_months'] == monitoring[0]['observed_months'] == 1
    json.dumps(monitoring)  # The decision context must remain serializable.

    rows[-1]['recipe_variant_id'] = 'old'  # same recipe, newly fitted model
    new_fit = {'deployment_id': 'fit2', 'fitted_through': '2024-07-04'}
    assert deployment_feedback(rows, new_fit, as_of='2024-07-05')['scored_dates'] == 0
    active = deployment_feedback(rows, new_fit, as_of='2024-07-07')
    assert active['scored_dates'] == 1 and active['rank_ic'] == 1.0
    assert recipe_feedback(rows, as_of='2024-07-07')[0]['scored_dates'] == 4


@pytest.mark.parametrize('maximize,expected', [(True, .04), (False, .03)])
def test_dashboard_score_summary_separates_forward_results_and_current_window(tmp_path, maximize, expected):
    previous = {'available_at': '2024-06-30', 'evaluation_start': '2024-01-01',
                'evaluation_end': '2024-06-30', 'protocol_id': 'previous'}
    current = {**previous, 'available_at': '2024-12-01', 'protocol_id': 'current'}
    payload = {'project': {'incumbent_metric': None},
        'stream_progress': {'status': 'completed', 'metric_name': 'RankIC', 'maximize_metric': maximize,
            'aggregate': {'rank_ic': .04479, 'rank_icir': .2411, 'scored_dates': 368}},
        'method_graph': {'nodes': [
            {'id': 'old', 'node_type': 'outcome', 'metric': .9, 'evaluation_context': previous},
            {'id': 'now-a', 'node_type': 'outcome', 'metric': .03, 'evaluation_context': current},
            {'id': 'now-b', 'node_type': 'outcome', 'metric': .04, 'evaluation_context': current}]}}
    summary = {row['key']: row for row in score_summary(payload)}
    assert summary['validation_best']['value'] == expected
    assert summary['stream_rank_ic']['value'] == .04479
    assert summary['stream_rank_icir']['value'] == .2411
    html = write_dashboard(tmp_path/'dashboard.html', payload).read_text(encoding='utf8')
    assert 'aria-label="当前分数总览"' in html and '0.044790' in html
    assert f'{expected:.6f}' in html and '__SCORE_SUMMARY__' not in html
    assert '当前图仅展示此历史检查点' in html
    assert '研究额度不足 · 继续逐日预测' in html
    assert "projectBase+'budget.json'" in html


def test_deployment_default_does_not_silently_choose_a_worse_working_branch():
    engine = SimpleNamespace(project=SimpleNamespace(incumbent_variant_id='best-current'),
        research_resource_context=lambda: {'current_deployment': {'recipe_variant_id': 'deployed'}})
    stop = ResearchActionArtifact(action='stop', reason='Keep best checkpoint', next_review_after_sessions=20)
    assert deployment_choice(engine, stop, 'latest-worse') == 'best-current'
    assert deployment_choice(engine, stop.model_copy(update={'deployment_update': 'retain'}), 'latest-worse') == 'deployed'
    explicit = stop.model_copy(update={'selected_version_id': 'chosen-by-agent'})
    assert deployment_choice(engine, explicit, 'latest-worse') == 'chosen-by-agent'
    engine.project.incumbent_variant_id = None
    assert deployment_choice(engine, stop, 'inherited') == 'inherited'
    engine.research_resource_context = dict
    with pytest.raises(ValueError, match='No current fitted deployment'):
        deployment_choice(engine, stop.model_copy(update={'deployment_update': 'retain'}), None)


def test_prefix_guard_detects_future_membership_and_accepts_observed_only_ranks():
    from components.finance_components import align_trading_sessions

    dates = pd.bdate_range('2022-07-01', periods=7)
    panel = pd.DataFrame([{'date': date, 'symbol': symbol, 'close': 10 if symbol == 'a' else 20}
                         for i, date in enumerate(dates) for symbol in ('a', 'b')
                         if symbol == 'a' or i in (0, 1, 6)])

    def factors(rows, training, *, observed_only):
        grid = align_trading_sessions(rows, sessions=sorted(rows.date.unique()),
            date_column='date', symbol_column='symbol', columns=['close'])
        grid['factor'] = grid.groupby('symbol').close.transform(lambda s: s.rolling(5, min_periods=1).mean())
        if observed_only:
            grid.loc[~grid['_observed'], 'factor'] = np.nan
        grid['factor'] = grid.groupby('date').factor.rank(pct=True)
        return rows[['date', 'symbol']].merge(grid[['date', 'symbol', 'factor']], on=['date', 'symbol'])

    training = panel.loc[panel.date < dates[2]].assign(target=0.)
    validation = panel.loc[panel.date >= dates[2]]
    with pytest.raises(ValueError, match='Prefix consistency failed'):
        checked_factors(lambda p, t: factors(p, t, observed_only=False), panel, training, validation)
    good = checked_factors(lambda p, t: factors(p, t, observed_only=True), panel, training, validation)
    assert len(good) == len(panel)


def test_daily_labels_triggers_and_frozen_prediction_identity(tmp_path):
    dates = pd.bdate_range('2022-07-01', periods=5)
    source = pd.DataFrame({'date': [dates[0]] * 3, 'symbol': ['a', 'b', 'c'],
        'label_date': [dates[2]] * 3, 'target': [.1, .3, .2],
        **{key: [1, 2, 3] for key in ('open_', 'high', 'low', 'close', 'volume')}})
    ledger = PredictionLedger(source, tmp_path)
    predictions = source[['date', 'symbol']].assign(score=[1, 3, 2], recipe_variant_id='one',
        deployment_id='fit-one', fitted_through='2022-06-30', model_sha256='frozen')
    ledger.freeze(predictions)
    assert ledger.reveal(dates[1]) == []
    with pytest.raises(ValueError, match='overwritten'):
        ledger.freeze(predictions)
    assert ledger.reveal(dates[2])[0]['rank_ic'] == pytest.approx(1)
    assert 'target' not in public_panel(source, dates[0])
    assert schedule_after(dates, '2022-06-30', 3) == str(dates[2].date())
    assert review_due(dates[1], str(dates[2].date()), None, []) is None
    assert review_due(dates[2], str(dates[2].date()), None, []) == 'scheduled_review'
    trigger = {'window_sessions': 2, 'rank_ic_below': .1}
    assert review_due(dates[1], None, trigger, [{'rank_ic': .05}, {'rank_ic': .04}])
    assert review_due(dates[1], None, trigger, [{'rank_ic': .05}]) is None


@pytest.mark.parametrize('first_block_positive', [True, False])
def test_shadow_review_uses_only_matched_mature_feedback(tmp_path, first_block_positive):
    calendar = pd.bdate_range('2024-01-01', periods=12)
    source = pd.DataFrame([{'date': day, 'symbol': symbol, 'label_date': calendar[i+2], 'target': rank}
                           for i, day in enumerate(calendar[:10]) for rank, symbol in enumerate('abc')])
    def model(name):
        return SimpleNamespace(recipe_id=name, deployment_id=name, facts=lambda: {'deployment_id': name})

    (tmp_path/'live').mkdir()
    (tmp_path/'shadow').mkdir()
    live_ledger = PredictionLedger(source, tmp_path/'live')
    watch = ShadowWatch(model('live'), model('shadow'), source, tmp_path/'shadow')
    for index, day in enumerate(calendar):
        watch.reveal(day, live_ledger.reveal(day))
        if index == 10:
            assert watch.facts()['paired_days'] == 9
            assert not watch.review_due()
        if index >= 10:
            continue
        keys = source.loc[source.date == day, ['date', 'symbol']]
        good = first_block_positive or index >= 5
        def prediction(fit, scores, keys=keys):
            return keys.assign(score=scores, recipe_variant_id=fit,
                               deployment_id=fit, fitted_through='2023-12-31', model_sha256=fit)
        live = prediction('live', [3, 2, 1] if good else [1, 2, 3])
        contender = prediction('shadow', [1, 2, 3] if good else [3, 2, 1])
        if index == 0:
            with pytest.raises(ValueError, match='identical'):
                watch.freeze(contender.iloc[:-1], live)
        live_ledger.freeze(live)
        watch.freeze(contender, live)
    assert watch.facts()['paired_days'] == 10
    assert watch.review_due() is first_block_positive
    assert {row['deployment_id'] for row in live_ledger.feedback} == {'live'}
    if first_block_positive:
        with pytest.raises(ValueError, match='no longer available'):
            runner.promote_shadow_fit(watch, watch.incumbent, 'shadow', 'mismatched-fit')
        assert runner.promote_shadow_fit(watch, watch.incumbent, 'shadow', 'shadow') is watch.challenger
        assert watch.status == 'promoted'
    watch.reviewed = True
    assert not watch.review_due()


def test_shadow_comparison_enters_skill_context_and_preserves_both_sources(tmp_path):
    from graphevolve.artifacts import ArtifactStore
    from graphevolve.memory import ExperimentMemory, MemoryCard
    from graphevolve.research_actions import ResearchController

    memory = ExperimentMemory(tmp_path/'memory')
    engine = SimpleNamespace(store=ArtifactStore(tmp_path/'artifacts'), experiment_memory=memory,
                             session_id='review-1')
    for recipe in ('live', 'shadow'):
        memory.add(MemoryCard(task_id='test', session_id='review-1', variant_id=recipe, question='Fit?',
            conclusion='Initial measured recipe', relation='explore', decision='evidence'))
    contract = SimpleNamespace(task_id='test', evaluation_context={'available_at': '2024-03-12'},
                               public_context={'research_stage': {'as_of': '2024-03-12'}})
    evidence = {'live': {'recipe_variant_id': 'live', 'deployment_id': 'original'},
                'challenger': {'recipe_variant_id': 'shadow', 'deployment_id': 'alternate'},
                'pairs': [{'signal_date': '2024-03-08', 'available_at': '2024-03-12', 'gain': .02}],
                'mean_gain': .02, 'five_day_gains': []}
    seen = {}
    with pytest.raises(ValueError, match='not yet available'):
        runner.archive_shadow_evidence(engine, SimpleNamespace(task_id='test',
            evaluation_context={'available_at': '2024-03-11'}), evidence, seen)
    card_id = runner.archive_shadow_evidence(engine, contract, evidence, seen)
    assert runner.archive_shadow_evidence(engine, contract, evidence, seen) == card_id
    assert len(memory.graph.nodes) == 3
    linked = {memory.graph.nodes[edge['source']]['variant_id'] for edge in memory.graph.edges
              if edge['target'] == card_id}
    assert linked == {'live', 'shadow'}
    controller = SimpleNamespace(engine=engine, contract=contract)
    [record] = ResearchController.skill_handoff_evidence(controller)
    assert record['kind'] == 'forward_pair' and record['card_id'] == card_id and record['paired_gain'] == .02
    assert engine.store.get(record['source_run_id'])['payload']['challenger']['deployment_id'] == 'alternate'
    contract.public_context['research_stage']['as_of'] = '2024-03-11'
    assert ResearchController.skill_handoff_evidence(controller) == []


def test_native_baseline_checkpoint_budget_preserves_later_reviews():
    calendar = pd.bdate_range('2024-01-01', periods=40)
    assert research_allowance_seconds(3600) == 1800
    assert research_allowance_seconds(900) == 450
    retry = schedule_after(calendar, calendar[4], 20)
    assert retry == str(calendar[24].date())
    assert review_due(calendar[23], retry, None, []) is None
    assert review_due(calendar[24], retry, None, []) == 'scheduled_review'


def test_optional_latest_factor_hook_is_audited_once_then_used_without_full_rebuild():
    from continual_finance import Deployment

    dates = pd.bdate_range('2022-07-01', periods=3)
    source = pd.DataFrame([{'date': date, 'label_date': dates[-1], 'symbol': symbol,
        'target': float(i), 'open_': float(i+1), 'high': float(i+2), 'low': float(i),
        'close': float(i+1), 'volume': 100.0} for i, date in enumerate(dates[:-1])
        for symbol in ('a', 'b')])
    deployment = Deployment.__new__(Deployment)
    deployment.recipe_id = 'latest-hook'
    deployment.deployment_id = 'deployment'
    deployment.fitted_through = str(dates[0].date())
    deployment.model_hash = 'hash'
    deployment.training = pd.DataFrame()
    deployment.columns = ['open_', 'high', 'low', 'close', 'volume', 'signal']
    deployment.latest_audited = False
    deployment.build = lambda panel, training: panel.assign(signal=panel.open_)
    calls = {'latest': 0, 'full': 0}
    original_build = deployment.build
    def full(panel, training):
        calls['full'] += 1
        return original_build(panel, training)
    def latest(panel, training, as_of):
        calls['latest'] += 1
        return panel.loc[panel.date == as_of].assign(signal=lambda rows: rows.open_)
    deployment.build = full
    deployment.build_latest = latest
    class Echo:
        def predict(self, matrix):
            return matrix[:, 0]
    deployment.model = Echo()
    first = deployment.predict(source, dates[1])
    assert first.score.tolist() == [2, 2]
    assert calls == {'latest': 1, 'full': 1}
    deployment.build = lambda *_: (_ for _ in ()).throw(AssertionError('full path should not repeat'))
    second = deployment.predict(source, dates[1])
    assert second.score.tolist() == [2, 2]
    assert calls['latest'] == 2


def test_latest_factor_error_is_caught_during_validation_before_deployment():
    from factor_function_entry import checked_factors
    dates = pd.bdate_range('2022-07-01', periods=4)
    panel = pd.DataFrame({'date': list(dates)*2, 'symbol': ['a']*4 + ['b']*4,
                          'close': [1., 2., 3., 4., 5., 6., 7., 8.]})
    def full(panel, training):
        # Joining the keys yields a new positional index, as it does in an
        # ordinary factor pipeline. Validation must use deployment's interface.
        merged = panel[['date', 'symbol']].merge(panel, on=['date', 'symbol'])
        return panel[['date', 'symbol']].assign(factor=merged.close)
    def latest(panel, training, signal_date):
        return full(panel, training).loc[panel.date == signal_date]
    assert len(checked_factors(full, panel, pd.DataFrame(), panel, latest)) == 8
    def wrong(panel, training, signal_date):
        return latest(panel, training, signal_date).assign(factor=99.)
    with pytest.raises(ValueError, match='repair the daily path'):
        checked_factors(full, panel, pd.DataFrame(), panel, wrong)


def test_fit_diagnostics_reports_actual_label_coverage():
    from factor_function_entry import fit_diagnostics

    dates = pd.to_datetime(['2024-01-02', '2024-01-03', '2024-02-01'])
    history = pd.DataFrame({'date': [dates[0], dates[2]], 'symbol': ['a', 'a'], 'close': [1., 5.]})
    training = pd.DataFrame({'date': [dates[1]]*3, 'symbol': ['a', 'b', 'c'],
                             'close': [2., 3., 4.], 'target': [-1., 0., 1.]})

    def build(panel, training):
        assert panel.date.max() == dates[1]
        assert 'target' not in panel and len(panel) == 4
        return panel.rename(columns={'close': 'factor'})

    unseen = fit_diagnostics(build, history, training, '2024-02-01')
    assert unseen['status'] == 'no_labeled_rows_in_requested_dates' and unseen['matched_fit_rows'] == 0
    result = fit_diagnostics(build, history, training)
    assert result['fit_end'] == result['scored_through'] == '2024-01-03'
    assert result['monthly']['2024-01']['factor'] == {'rank_ic': 1.0, 'dates': 1}


def test_feedback_trigger_requires_new_mature_labels_since_last_review():
    trigger = {'window_sessions': 3, 'rank_ic_below': 0.0}
    old_window = [{'rank_ic': -0.1}] * 3
    assert review_due('2024-01-08', None, trigger, old_window) == 'researcher_selected_feedback_trigger'
    assert review_due('2024-01-09', None, trigger, []) is None
    fresh_window = [{'rank_ic': 0.1}, {'rank_ic': -0.2}, {'rank_ic': -0.1}]
    assert review_due('2024-01-10', None, trigger, fresh_window) == 'researcher_selected_feedback_trigger'


def test_frozen_reference_does_not_refit_at_a_month_boundary():
    dates = pd.bdate_range('2024-06-28', '2024-07-05')
    assert runner.baseline_next_review('frozen-alpha158', dates, dates[0]) is None
    assert runner.baseline_next_review('rolling-alpha158', dates, dates[0]) == '2024-07-01'


@pytest.mark.parametrize('interrupted_boundary,exhaust_research,promote_shadow,pace_research,pending_release,first_cutoff',
                         [(False, False, False, False, False, False), (True, False, False, False, False, False),
                          (False, True, False, False, False, False), (False, False, True, False, False, False),
                          (False, False, False, True, False, False), (False, False, False, True, True, False),
                          (False, False, False, True, False, True)])
def test_real_daily_runner_waits_retains_refits_and_settles_tail(tmp_path, monkeypatch, interrupted_boundary,
                                                              exhaust_research, promote_shadow, pace_research,
                                                              pending_release, first_cutoff):
    from stream_budget import StreamBudget
    offset = [0.0]
    monkeypatch.setattr(runner, 'StreamBudget', lambda *a, **kw:
        StreamBudget(*a, clock=lambda: time.monotonic()+offset[0], **kw))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    rows = []
    dates = pd.bdate_range('2020-12-01', '2022-07-15')
    for i, date in enumerate(dates[:-2]):
        for symbol in range(4):
            rows.append({'date': date, 'label_date': dates[i + 2], 'symbol': str(symbol),
                'target': symbol / 10 + np.sin(i / 8) / 100,
                'open_': 10 + symbol * 3 + np.sin(i / 8),
                'high': 12 + symbol * 3, 'low': 8 + symbol * 3,
                'close': 10 + symbol * 3, 'volume': 100 + symbol})
    stream = tmp_path / 'stream'
    stream.mkdir()
    pd.DataFrame(rows).to_parquet(stream / 'private_source.parquet', index=False)
    write_json(stream / 'fixed_learner.json', {'parameters': {'n_estimators': 8, 'num_leaves': 5,
        'min_child_samples': 1, 'random_state': 42, 'n_jobs': 1, 'verbosity': -1}})
    write_json(stream / 'stream.json', {'clock': 'trading_day', 'prediction_start': '2022-07-01',
        'prediction_end': '2022-07-12', 'initial_as_of': '2022-06-30', 'source_sha256': 'test',
        'primary_result': 'all daily frozen prediction dates', 'label_maturity_sessions': 2,
        'research_timing': 'Agent-selected'})

    class LLM:
        supports_research_actions = True
        api_wait_seconds = 0

        def __init__(self):
            self.contexts = []
            self.initial_recipe = None

        def complete(self, system, user, response_model):
            assert self.resource_limit_seconds == 600  # The complete research allowance excludes fixed evaluation.
            if response_model is CodePlanArtifact:
                shadow_edit = promote_shadow and len(self.contexts) == 2
                return CodePlanArtifact(summary='Measure raw factor', expected_test='Independent learner',
                    edits=[FileEdit(operation='replace' if shadow_edit else 'create', path='solution.py',
                        purpose='pure factor function', old_text="'open_'" if shadow_edit else None,
                        new_text="'high'" if shadow_edit else
                        ("def build_factors(panel, training):\n    return panel[['date','symbol','open_']].copy()\n"
                         "def predictor_spec():\n    return {'name': 'ridge', 'parameters': {'alpha': 1.0}}\n"))])
            assert response_model is ResearchActionArtifact
            context = json.loads(user.split('Context:\n')[1])
            self.contexts.append(context)
            index = len(self.contexts)
            if index == 2 and exhaust_research:
                self.token_budget.output_tokens = 250001  # Independent token cap; not surrogate seconds.
            if index == 2 and first_cutoff:
                self.token_budget.output_tokens += self.request_output_tokens_remaining()
                assert self.request_remaining_seconds() == 0
                raise LLMDeadlineExceeded('Initial released allowance spent before scheduling')
            if index == 3 and first_cutoff:
                resource = context['resource_allocation']
                assert resource['market_date'] == '2022-07-05'
                assert resource['recent_mature_daily_feedback']['days'][0][0] == '2022-07-01'
                assert resource['output_tokens_remaining'] > 0
                return ResearchActionArtifact(action='stop', reason='Refit after the first mature feedback',
                    selected_version_id=context['working_variant_id'], deployment_update='refit',
                    next_review_after_sessions=99)
            if index == 3 and pace_research and not pending_release:
                self.token_budget.output_tokens += self.request_output_tokens_remaining()
                assert self.request_remaining_seconds() == 0
                raise LLMDeadlineExceeded('Current released allowance spent')
            if index == 1:
                return ResearchActionArtifact(action='experiment', reason='Initial measurement',
                    candidates=[{'title': 'raw', 'research_question': 'Does raw open order returns?',
                        'rationale': 'measure', 'mutation_class': 'implementation',
                        'method': {'family': 'raw', 'components': {'feature': 'open'}, 'changed_factors': ['open']}}],
                    selected_index=0)
            if promote_shadow:
                if index == 2:
                    self.initial_recipe = context['working_variant_id']
                    return ResearchActionArtifact(action='experiment', reason='Measure the alternate', selected_index=0,
                        candidates=[{'title': 'alternate', 'research_question': 'Does high price order returns?',
                            'rationale': 'measure another factor', 'parent_variant_id': self.initial_recipe,
                            'mutation_class': 'implementation', 'method': {'family': 'raw',
                                'components': {'feature': 'high'}, 'changed_factors': ['high']}}])
                if index == 3:
                    return ResearchActionArtifact(action='stop', reason='Watch the alternate',
                        selected_version_id=self.initial_recipe, next_review_after_sessions=3,
                        shadow_variant_id=context['working_variant_id'])
                watch = context['resource_allocation']['shadow_review']
                assert watch['evidence']['paired_days'] == 1
                return ResearchActionArtifact(action='stop', reason='Promote the already observed model',
                    selection_basis='exploratory', selected_version_id=watch['available_shadow_fit']['recipe_variant_id'],
                    deployment_update='promote_shadow', next_review_after_sessions=99)
            if index == (3 if pending_release else 4):
                return ResearchActionArtifact(action='evaluate', reason='Measure same recipe on new evidence',
                    comparison_variant_ids=[context['working_variant_id']])
            return ResearchActionArtifact(action='stop', reason='Wait for more mature evidence',
                selected_version_id=context['working_variant_id'],
                next_review_after_sessions={2: 1 if pending_release else 3, 3: 2}.get(index, 99),
                deployment_update='retain' if index == 3 else 'refit')

    llm = LLM()
    monkeypatch.setattr(runner, 'OpenAICompatibleLLM', lambda *a, **k: llm)
    make_research_view = runner.research_view
    def end_to_end_view(*view_args, **view_kwargs):
        contract = make_research_view(*view_args, **view_kwargs)
        assert contract.task_id == 'finance-daily-end-to-end-research'
        assert 'fixed_learner' not in contract.public_context
        assert 'research_predictions.csv' in contract.required_outputs and 'learner.json' in contract.required_outputs
        assert contract.public_context['predictor_catalog']['profiles']
        assert 'fixed LightGBM learner fits' not in contract.description
        return contract
    monkeypatch.setattr(runner, 'research_view', end_to_end_view)
    real_stop_observation = runner.stop_observation
    observed_boundaries = []

    def stop_or_interruption(engine):
        observed_boundaries.append(engine.session_id)
        if pending_release and len(observed_boundaries) == 1:
            offset[0] += 310  # Reach the initial allowance after a valid scheduling decision.
        if interrupted_boundary and len(observed_boundaries) == 2:
            return None  # Same handoff as an exhausted checkpoint without a stop artifact.
        return real_stop_observation(engine)

    monkeypatch.setattr(runner, 'stop_observation', stop_or_interruption)
    args = Namespace(stream=stream, output=tmp_path / 'output', method='graphevolve',
        model='scripted', base_url='', budget_seconds=600, equivalent_tokens_per_minute=30000,
        state_dir=tmp_path / 'state', project_id='daily-test', shadow_budget_seconds=30 if promote_shadow else 0,
        pace_research_budget=pace_research)
    runner.run(args)
    result = json.loads((args.output / 'results.json').read_text())
    assert result['status'] == 'completed'
    assert result['aggregate']['scored_dates'] == result['predicted_dates'] == 8
    if first_cutoff:
        initial, resumed = result['reviews']
        assert initial['selection_reason'] == 'research_allowance_exhausted'
        assert initial['next_review_date'] is None
        assert resumed['trigger_reason'] == 'mature_feedback_after_initial_cutoff'
        assert resumed['as_of'] == '2022-07-05'
        assert resumed['deployment']['deployment_id'] != initial['deployment']['deployment_id']
        assert resumed['next_review_date'] is None
        assert len(llm.contexts) == 3
        return
    if pending_release:
        initial, waiting, resumed = result['reviews']
        assert initial['next_review_date'] == waiting['as_of'] == waiting['next_review_date'] == '2022-07-01'
        assert waiting['selection_reason'] == 'research_allowance_pending_retain_fitted_model'
        assert waiting['budget_available_for_research'] == 0
        assert resumed['as_of'] == '2022-07-05'  # First new label maturity.
        assert resumed['trigger_reason'] == waiting['trigger_reason'] == 'scheduled_review'
        assert resumed['deployment']['recipe_variant_id'] == initial['deployment']['recipe_variant_id']
        assert resumed['deployment']['deployment_id'] != initial['deployment']['deployment_id']
        assert len(llm.contexts) == 4
        return
    if promote_shadow:
        initial, promoted = [row['deployment'] for row in result['reviews']]
        assert initial['deployment_id'] != promoted['deployment_id']
        assert initial['fitted_through'] == promoted['fitted_through'] == '2022-06-30'
        fit = llm.contexts[3]['resource_allocation']['shadow_review']['available_shadow_fit']
        assert fit == promoted
        predictions = pd.read_csv(args.output / 'predictions.csv')
        assert predictions.loc[predictions.date >= '2022-07-05', 'deployment_id'].eq(fit['deployment_id']).all()
        return
    if exhaust_research:
        assert result['budget']['research_budget_exhausted']
        assert result['budget']['evaluation_local_seconds'] > 0
        assert len(llm.contexts) == 2
        assert len(pd.read_csv(args.output / 'predictions.csv').deployment_id.unique()) == 1
        assert len((args.output / 'feedback.jsonl').read_text().splitlines()) == 8
        return
    last_date = '2022-07-08' if interrupted_boundary or pace_research else '2022-07-07'
    assert [row['as_of'] for row in result['reviews']] == ['2022-06-30', '2022-07-05', last_date]
    one, two, three = [row['deployment'] for row in result['reviews']]
    assert one == two  # Waiting or cutting off research must preserve the actual fit.
    if interrupted_boundary or pace_research:
        assert result['reviews'][1]['selection_reason'] == 'research_allowance_exhausted'
        assert result['reviews'][1]['next_review_date'] == last_date
    if pace_research:
        initial_resources = llm.contexts[0]['resource_allocation']
        later_resources = llm.contexts[3]['resource_allocation']
        assert initial_resources['research_release_fraction'] == 0.5
        assert initial_resources['output_tokens_remaining'] == 125000
        assert later_resources['research_release_fraction'] == 0.75
        assert later_resources['output_tokens_remaining'] == 46875
        assert not result['budget']['research_budget_exhausted']
    assert three['recipe_variant_id'] == one['recipe_variant_id']
    assert three['deployment_id'] != one['deployment_id']
    assert three['fitted_through'] == last_date
    assert llm.resource_limit_seconds == 600
    feedback = [json.loads(line) for line in (args.output / 'feedback.jsonl').read_text().splitlines()]
    assert feedback[0]['available_at'] == '2022-07-05'
    assert feedback[-1]['available_at'] == '2022-07-14'
    assert len(llm.contexts) == 5  # No research API on waiting/prediction-only days.
    resources = llm.contexts[2]['resource_allocation']
    packed = resources['recent_mature_daily_feedback']
    first = dict(zip(packed['columns'], packed['days'][0]))
    assert {**first, **packed['deployment_metadata'][first['deployment_id']]} == feedback[0]
    assert resources['current_deployment']['fitted_through'] == '2022-06-30'
    assert any(card['relation'] == 'forward_evaluation' for card in llm.contexts[2]['memory']['nodes'])
    # Mature-label filtering must not erase known OHLC near the training/validation boundary.
    task = args.output / 'reviews/001/task'
    known = pd.concat([pd.read_parquet(task / name)[['date', 'symbol']]
                       for name in ('train.parquet', 'test.parquet', 'history.parquet')])
    assert not known.duplicated().any()
    assert known.date.max() == pd.Timestamp('2022-06-30')
    assert pd.Timestamp('2021-12-31') in set(known.date)
    page = args.state_dir / '.graphevolve/projects/daily-test/dashboard.html'
    assert page.exists()
    # The comparison must actually run its monthly selection/refit and use identical dates.
    source = pd.DataFrame(rows)
    monkeypatch.setattr(runner, 'load_daily_alpha158', lambda *a: source.set_index(['date', 'symbol'])[['open_']])
    baseline_args = Namespace(**{**vars(args), 'method': 'rolling-alpha158',
        'output': tmp_path / 'baseline', 'alpha158': tmp_path, 'provider': tmp_path})
    runner.run(baseline_args)
    baseline = json.loads((baseline_args.output / 'results.json').read_text())
    assert baseline['status'] == 'completed' and baseline['aggregate']['scored_dates'] == 8
    assert len(baseline['reviews']) == 1
    assert baseline['budget']['tokens']['input_tokens'] == 0
    assert pd.read_csv(baseline_args.output / 'predictions.csv')[['date', 'symbol']].equals(
        pd.read_csv(args.output / 'predictions.csv')[['date', 'symbol']])


def test_stream_status_distinguishes_research_stop_from_environment_end(tmp_path):
    payload = {'session': {'status': 'completed'},
        'stream_progress': {'status': 'running', 'market_date': '2024-07-01'}}
    page = write_dashboard(tmp_path / 'dashboard.html', payload).read_text(encoding='utf8')
    assert 'data-state="active"' in page
    payload['stream_progress']['status'] = 'completed'
    assert 'data-state="completed"' in write_dashboard(tmp_path / 'done.html', payload).read_text(encoding='utf8')


def test_dashboard_distinguishes_proposal_measurement_feedback_and_live_deployment(tmp_path):
    from copy import deepcopy

    from graphevolve.dashboard import graph_display

    payload = {'project': {'incumbent_variant_id': 'old'},
        'stream_progress': {'status': 'running', 'deployment': {
            'recipe_variant_id': 'live', 'fitted_through': '2025-06-09'}},
        'method_graph': {'nodes': [
            {'id': 'proposal', 'node_type': 'proposal', 'title': 'Same title', 'iteration': 1},
            {'id': 'old', 'node_type': 'outcome', 'title': 'Old', 'status': 'adopted'},
            {'id': 'live', 'node_type': 'outcome', 'title': 'Same title', 'iteration': 1,
             'evaluation_context': {'stage_id': 'review-007'}}],
            'edges': [{'source': 'proposal', 'target': 'live', 'relation': 'executed_as'}]},
        'memory_graph': {'nodes': [{'card_id': 'first', 'variant_id': 'live', 'origin': True,
            'iteration': 1, 'evaluation_context': {'stage_id': 'review-007'}},
            {'card_id': 'feedback', 'variant_id': 'live', 'relation': 'forward_evaluation',
             'iteration': 1, 'evaluation_context': {'evaluation_end': '2025-09-01'}}], 'edges': []}}
    original = deepcopy(payload)
    display = graph_display(payload)
    assert display['deployment_summary']['title'] == 'Same title'
    assert display['deployment_summary']['recipe_variant_id'] == 'live'
    proposal, _, live = display['method_graph']['nodes']
    assert proposal['display_kind'] == '候选设想' and live['display_kind'] == '已执行版本'
    assert proposal['display_round'] == live['display_round'] == '检查点 7 · 第 1 轮'
    assert display['memory_graph']['nodes'][0]['display_round'] == '检查点 7 · 第 1 轮'
    assert display['memory_graph']['nodes'][1]['display_round'] == '反馈截至 2025-09-01'
    assert payload == original
    html = write_dashboard(tmp_path/'dashboard.html', payload).read_text(encoding='utf8')
    assert 'aria-label="当前实际部署方案"' in html and '在方法图定位当前方案' in html
