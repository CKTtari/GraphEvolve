"""Stage boundaries, delayed labels, and the actual chronological runner."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/finance_probe'))
import run_temporal_finance as runner
from temporal_finance import (
    aggregate,
    eligible_rows,
    prepare_task,
    task_contract,
    write_json,
)

from graphevolve.memory import MemoryCard
from graphevolve.research_actions import ResearchController
from graphevolve.schemas import (
    CodePlanArtifact,
    ContextQuery,
    FileEdit,
    ResearchActionArtifact,
)


def test_maturity_and_day_weighted_forward_metric():
    rows = pd.DataFrame({'date': pd.to_datetime(['2021-01-04', '2021-01-05']),
                         'label_date': pd.to_datetime(['2021-01-06', '2021-01-07']),
                         'target': [0.1, np.nan], 'symbol': ['a', 'a']})
    assert len(eligible_rows(rows, '2021-01-01', '2021-01-05', training=True)) == 0
    assert len(eligible_rows(rows, '2021-01-01', '2021-01-07', training=False)) == 2
    stages = [{'forward_metrics': {'_evidence': {'units': [
        {'unit_id': 'a', 'value': 0.1}]}}},
        {'forward_metrics': {'_evidence': {'units': [
            {'unit_id': 'b', 'value': 0.2}, {'unit_id': 'c', 'value': 0.3}]}}}]
    assert aggregate(stages)['rank_ic'] == pytest.approx(0.2)
    with pytest.raises(ValueError, match='non-overlapping'):
        aggregate([stages[0], stages[0]])


def test_live_allocation_shows_spent_cost_without_imposing_a_stage_cap():
    early = runner.research_allocation({'limit_seconds': 3600, 'composite_seconds': 20}, 0, 6, 540)
    later = runner.research_allocation({'limit_seconds': 3600, 'composite_seconds': 800}, 0, 6, 540)
    assert early['even_share_reference_seconds_this_stage'] == 510
    assert early['reference_remaining_seconds_this_stage'] == 490
    assert later['reference_remaining_seconds_this_stage'] == 0
    assert later['remaining_stream_seconds'] == 2800
    assert later['spent_research_seconds_this_stage'] == 800
    assert later['reference_is_advisory'] is True


def test_two_stage_runner_retains_code_and_reveals_forward_feedback_at_next_boundary(tmp_path, monkeypatch):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    rows = []
    dates = pd.bdate_range('2020-12-01', '2022-01-10')
    for i, date in enumerate(dates[:-2]):
        for symbol in range(4):
            rows.append({'date': date, 'label_date': dates[i + 2], 'symbol': str(symbol),
                         'open_': 10 + symbol * 3 + np.sin(i / 8), 'target': symbol / 10,
                         'high': 12 + symbol * 3, 'low': 8 + symbol * 3,
                         'close': 10 + symbol * 3, 'volume': 100 + symbol})
    rows = pd.DataFrame(rows)
    config = {'parameters': {'n_estimators': 8, 'num_leaves': 5, 'min_child_samples': 1,
                              'random_state': 42, 'n_jobs': 1, 'verbosity': -1}}
    stream = tmp_path / 'stream'
    stages = []
    for name, train, validation, as_of, end in [
        ('one', '2021-03-31', '2021-04-01', '2021-06-30', '2021-09-30'),
        ('two', '2021-06-30', '2021-07-01', '2021-09-30', '2021-12-31')]:
        stage = {'stage_id': name, 'as_of': as_of, 'prediction_end': end,
                 'feedback_available_at': end}
        prepare_task(rows, stream / name / 'research', train, validation, as_of, stage, config)
        forward_start = str((pd.Timestamp(as_of) + pd.Timedelta(days=1)).date())
        prepare_task(rows, stream / name / 'forward', as_of, forward_start, end, stage, config)
        stages.append(stage)
    write_json(stream / 'stream.json', {'stages': stages,
        'primary_result': 'mean daily RankIC across non-overlapping forward windows'})

    class LLM:
        supports_research_actions = True
        api_wait_seconds = 0

        def __init__(self, *args, **kwargs):
            self.contexts = []

        def complete(self, system, user, response_model):
            if response_model is CodePlanArtifact:
                code = ("import numpy as np,pandas as pd\n"
                        "a=pd.read_parquet('train.parquet');b=pd.read_parquet('test.parquet')\n"
                        "np.savez('factor_features.npz',train_values=a[['open_']].to_numpy(),"
                        "test_values=b[['open_']].to_numpy(),train_row_ids=np.arange(len(a)),"
                        "test_ids=b.id.to_numpy(dtype=str))\n")
                return CodePlanArtifact(summary='Raw measured factor', expected_test='independent evaluator',
                    edits=[FileEdit(operation='create', path='solution.py', new_text=code, purpose='factor')])
            assert response_model is ResearchActionArtifact
            context = json.loads(user.split('Context:\n')[1])
            assert 'stream_resources' not in user.split('Context:\n')[0]
            assert 'mean daily RankIC across ALL non-overlapping future stages' in user
            self.contexts.append(context)
            if len(self.contexts) == 1:
                return ResearchActionArtifact(action='experiment', reason='Initial factor measurement',
                    candidates=[{'title':'raw factor', 'research_question':'Does raw open rank returns?',
                    'rationale':'Measure raw factor', 'mutation_class':'implementation',
                    'method': {'family':'raw','components':{'feature':'open'},'changed_factors':['open']}}],
                    selected_index=0)
            if len(self.contexts) in (3, 4):
                return ResearchActionArtifact(action='evaluate', reason='Measure the carried recipe on the new window',
                    comparison_variant_ids=[context['evidence_workspace']['versions'][0]['variant_id']])
            return ResearchActionArtifact(action='stop', reason='Retain measured code',
                selected_version_id=context['working_variant_id'])

    llm = LLM()
    monkeypatch.setattr(runner, 'OpenAICompatibleLLM', lambda *a, **k: llm)
    captured = []
    factory = runner.GraphEvolve

    def capture_engine(*args, **kwargs):
        engine = factory(*args, **kwargs)
        captured.append(engine)
        return engine

    monkeypatch.setattr(runner, 'GraphEvolve', capture_engine)
    args = Namespace(stream=stream, output=tmp_path / 'results', method='graphevolve',
        model='scripted', base_url='', budget_seconds=600, equivalent_tokens_per_minute=30000,
        state_dir=tmp_path / 'state', project_id='temporal-integration')
    runner.run(args)
    results = json.loads((args.output / 'results.json').read_text())
    assert results['status'] == 'completed' and results['aggregate']['completed_stages'] == 2
    assert results['stages'][0]['selected_version_id'] != results['stages'][1]['selected_version_id']
    assert results['stages'][1]['research_rank_ic'] is not None
    assert results['aggregate']['scored_dates'] > 100
    engine = captured[0]
    assert engine.project.incumbent_metric is not None
    assert len(list((engine.projects.project_path(engine.project) / 'sessions').iterdir())) == 2
    # First stage had no forward outcome. Second stage receives its now-mature measurement.
    assert all(card.get('relation') != 'forward_evaluation'
               for card in llm.contexts[0]['memory']['nodes'])
    assert any(card.get('relation') == 'forward_evaluation'
               for card in llm.contexts[2]['memory']['nodes'])
    assert any(item['measurement_kind'] == 'forward_evaluation'
               for item in llm.contexts[-1]['evidence_workspace']['versions'][0]['historical_measurements'])
    assert llm.contexts[2]['evidence_workspace']['versions'][0]['current_measurement'] is None
    first = llm.contexts[3]['last_observation']['measurements'][0]
    second = llm.contexts[4]['last_observation']['measurements'][0]
    assert first['reused_measurement'] is False and second['reused_measurement'] is True
    assert first['measured_variant_id'] == second['measured_variant_id']
    assert first['recipe_variant_id'] == results['stages'][0]['selected_version_id']
    assert first['code_changed'] is False and second['code_changed'] is False
    assert llm.contexts[4]['working_variant_id'] == first['measured_variant_id']
    frozen = next(row for row in llm.contexts[4]['methods']['nodes']
                  if row['node_id'] == first['measured_variant_id'])
    assert frozen['record_kind'] == 'frozen_measurement' and frozen['code_changed'] is False
    assert frozen['recipe_variant_id'] == first['recipe_variant_id']
    assert llm.contexts[1]['resource_allocation']['spent_research_seconds_this_stage'] > 0
    assert 'remaining_seconds' not in llm.contexts[1]
    assert llm.contexts[1]['current_research_allowance_seconds'] > 0
    assert llm.contexts[2]['resource_allocation']['remaining_stages_including_current'] == 1
    assert llm.contexts[4]['evidence_workspace']['versions'][0]['current_measurement'] is not None
    current = task_contract(stream / 'two/research')
    controller = ResearchController(engine, current)
    future = engine.experiment_memory.add(MemoryCard(task_id=current.task_id,
        session_id=engine.session_id, variant_id='future', question='Hidden future', conclusion='Hidden',
        relation='explore', decision='evidence', evaluation_context={'available_at':'2022-01-01'}))
    assert controller.query(ContextQuery(kind='memory', ids=[future.card_id]))['nodes'] == []
    assert all(item['variant_id'] != 'future' for item in controller.context(120)['evidence_workspace']['versions'])
    parent = results['stages'][0]['selected_version_id']
    for gain in (0.1, -0.2):
        engine.experiment_memory.add(MemoryCard(task_id=current.task_id,
            session_id=engine.session_id, variant_id=str(gain), parent_variant_id=parent,
            question='Measured alternative', conclusion='Inspect observed gain',
            relation='explore', decision='evidence',
            comparison={'status':'paired', 'gain':gain, 'parent_variant_id':parent},
            evaluation_context=current.evaluation_context))
    evidence = controller.context(120)['comparative_evidence']
    assert {row['comparison']['gain'] for row in evidence} == {0.1, -0.2}
