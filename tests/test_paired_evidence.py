import json
import sys
from statistics import fmean

import pytest

from graphevolve.agents import _compact_node, _compact_run
from graphevolve.evidence import compare_runs
from graphevolve.execution import Executor
from graphevolve.memory import ExperimentMemory, MemoryCard
from graphevolve.orchestrator import _selection_view
from graphevolve.path_graph import ExperimentPathGraph
from graphevolve.schemas import (
    CandidatePath,
    EvaluationEvidence,
    EvaluationUnit,
    MethodDescriptor,
    MutationClass,
    PathNode,
    RunArtifact,
    TaskContract,
)


def measured(values=(0.1, 0.2), protocol='same'):
    return RunArtifact(command=['test'], return_code=0, timed_out=False, wall_seconds=1,
                       stdout='', stderr='', metric=fmean(values),
                       evaluation_evidence=EvaluationEvidence(context={'protocol_id': protocol}, metric_name='ic',
                           units=[EvaluationUnit(unit_id=str(i), value=v, block=f'block{i}')
                                  for i, v in enumerate(values)]))


def test_paired_credit_preserves_alignment_sign_and_block_disagreement():
    parent, current = measured(), measured((0.3, 0.1))
    comparison = compare_runs(parent, current, parent_variant_id='p', parent_run_id='r', maximize=True)
    assert comparison['status'] == 'paired' and comparison['gain'] == pytest.approx(0.05)
    assert comparison['mixed_block_signs'] and comparison['credit_scope'] == 'whole_declared_change'
    assert comparison['favored_version_role'] == 'current'
    assert [b['gain'] for b in comparison['blocks']] == pytest.approx([0.2, -0.1])
    minimized = compare_runs(parent, current, parent_variant_id='p', parent_run_id='r', maximize=False)
    assert minimized['gain'] < 0 and minimized['favored_version_role'] == 'parent'
    current.comparison = comparison
    packed = _compact_run(current.model_dump())
    assert packed['comparison'] == comparison and 'evaluation_evidence' not in packed


def test_dated_comparison_preserves_recent_sign_against_full_window():
    parent, current = measured((.3, .3, .3, .3)), measured((.0, .1, .1, .4))
    for run in (parent, current):
        for month, unit in enumerate(run.evaluation_evidence.units, 1):
            unit.unit_id = f'2024-{month:02d}-02'
    comparison = compare_runs(parent, current, parent_variant_id='p', parent_run_id='r', maximize=True)
    assert comparison['gain'] < 0
    rows = comparison['recent_months']
    assert [row['month'] for row in rows] == ['2024-02', '2024-03', '2024-04']
    assert [row['units'] for row in rows] == [1, 1, 1]
    assert rows[-1]['gain'] == pytest.approx(.1)
    current.evaluation_evidence.units[-1].unit_id = '2024-04-03'
    unpaired = compare_runs(parent, current, parent_variant_id='p', parent_run_id='r', maximize=True)
    assert 'recent_months' not in unpaired and unpaired['reason'] == 'evaluation_units_mismatch'


@pytest.mark.parametrize('limit', [2200, 10000])
def test_context_names_favored_recipe_when_comparison_reference_is_reversed(limit):
    from graphevolve.research_actions import pack_evidence_context
    stronger, weaker = measured((.04,.06)), measured((.02,.04))
    comparison = compare_runs(stronger, weaker, parent_variant_id='strong', parent_run_id='fit', maximize=True)
    comparison['interpretation'] = 'Archived commentary duplicated beside the numeric evidence. ' * 60
    workspace = {'versions': [], 'current_evaluation_context': {'protocol_id':'same'},
        'paired_effects': [{'reference_variant_id':'strong', 'alternative_variant_id':'weak',
                            'measurements':[comparison]}]}
    original = json.dumps(workspace, sort_keys=True)
    result = pack_evidence_context(workspace,limit)
    row = result['paired_effects'][0]['measurements'][0]
    assert row['gain'] == pytest.approx(-.02)
    assert row['favored_variant_id'] == 'strong'
    assert 'positive favors alternative' in row['gain_definition']
    assert ('content_form' in result) == (limit == 2200)
    assert json.dumps(workspace,sort_keys=True) == original


@pytest.mark.parametrize('corruption', ['protocol', 'units', 'duplicate', 'blocks', 'mean', 'failure'])
def test_incomparable_results_cannot_become_measured_gain(corruption):
    parent, current = measured(), measured((0.3, 0.4))
    if corruption == 'protocol':
        current.evaluation_evidence.context = {'protocol_id': 'different'}
    elif corruption == 'units':
        current.evaluation_evidence.units[0].unit_id = 'different'
    elif corruption == 'duplicate':
        current.evaluation_evidence.units[0].unit_id = '1'
    elif corruption == 'blocks':
        current.evaluation_evidence.units[0].block = 'different'
    elif corruption == 'mean':
        current.metric = 0.9
    else:
        current.return_code = 1
    result = compare_runs(parent, current, parent_variant_id='p', parent_run_id='r', maximize=True)
    assert result['status'] == 'unavailable' and 'gain' not in result


def test_graph_memory_keeps_measured_difference_and_marks_changed_conditions(tmp_path):
    memory = ExperimentMemory(tmp_path)
    parent = memory.add(MemoryCard(task_id='t', session_id='s', variant_id='p', question='a',
                                  conclusion='a', relation='explore', decision='adopt'))
    comparison = compare_runs(measured(), measured((0.3, 0.1)), parent_variant_id='p',
                              parent_run_id='r', maximize=True)
    card = memory.add(MemoryCard(task_id='t', session_id='s', variant_id='c', parent_variant_id='p',
                     question='a+b', conclusion='conditional', relation='combine', decision='adopt',
                     evaluation_context={'protocol_id': 'same'}, comparison=comparison, run_artifact_id='new'))
    memory = ExperimentMemory(tmp_path)
    edge = next(e for e in memory.graph.edges if e['source'] == parent.card_id and e['target'] == card.card_id)
    assert edge['evidence_kind'] == 'paired_measurement' and edge['comparison'] == comparison
    found = memory.search('t', 'a', seed_variant_ids=['c'], evaluation_context={'protocol_id': 'new'})[0]
    assert found['condition_match'] is False and found['paired_measurement_available'] is True
    assert found['condition_comparison'] == {
        'same': {},
        'different': {'protocol_id': {'recorded': 'same', 'current': 'new'}},
        'recorded_only': {},
        'current_only': {},
    }
    assert _compact_node(found)['comparison'] == comparison
    assert memory.for_variant('c').run_artifact_id == 'new'


def test_calibration_uses_only_measured_compatible_comparisons(tmp_path):
    graph = ExperimentPathGraph(tmp_path/'graph.json')
    method = MethodDescriptor(family='linear', changed_factors=['feature'])
    graph.add_node(PathNode(variant_id='base', title='base', mutation_class=MutationClass.IMPLEMENTATION,
        question='base', evidence_summary='measured', status='adopted', metric=0.78,
        evaluation_context={'p':'same'}))
    for context, gain, name in [({'p': 'different'}, 0.9, 'wrong'), ({'p': 'same'}, 0.02, 'right')]:
        graph.add_node(PathNode(variant_id=name, title=name, mutation_class=MutationClass.IMPLEMENTATION,
            parent_variant_id='base',
            question='compare', relation='deepen', evidence_summary='observed', status='adopted', metric=0.8,
            evaluation_context=context, comparison={'status': 'paired', 'gain': gain}, method=method))
    candidate = CandidatePath(variant_id='next', title='next', relation='deepen', expected_gain=0.01,
            parent_variant_id='base',
            information_gain=0.5, estimated_seconds=1, failure_risk=0,
            evaluation_context={'p': 'same'}, method=method)
    result = graph.calibrate(candidate)
    # The same +.02 from .78 reproduces .80, the best already measured;
    # it is not another +.02 beyond the project best.
    assert 0 < result.expected_gain < 0.01
    for i in range(5):
        graph.add_node(PathNode(variant_id=f'unrelated-{i}', parent_variant_id='other', title='other',
            mutation_class=MutationClass.IMPLEMENTATION, question='other', relation='deepen',
            evidence_summary='observed', status='adopted', metric=0.8,
            evaluation_context={'p': 'same'}, comparison={'status': 'paired', 'gain': 0.9}, method=method))
    assert graph.calibrate(candidate).expected_gain == result.expected_gain
    graph.graph.nodes['right']['comparison'] = {'status': 'unavailable'}
    assert graph.calibrate(candidate).expected_gain == candidate.expected_gain


@pytest.mark.parametrize('factors,parent', [(['normalization'], 'base'),
    (['score_sign', 'normalization'], 'base'), (['score_sign'], 'different'), ([], 'base')])
def test_similar_methods_do_not_transfer_gain_for_a_different_whole_change(tmp_path, factors, parent):
    graph = ExperimentPathGraph(tmp_path/'graph.json')
    graph.add_node(PathNode(variant_id='flip', parent_variant_id='base', title='flip',
        mutation_class=MutationClass.IMPLEMENTATION, question='flip scores', relation='deepen',
        evidence_summary='observed', status='adopted', metric=0.05,
        evaluation_context={'p': 'same'}, comparison={'status': 'paired', 'gain': 0.1},
        method=MethodDescriptor(family='ranker', changed_factors=['score_sign'])))
    candidate = CandidatePath(variant_id='next', parent_variant_id=parent, title='next', relation='deepen',
        expected_gain=0.01, information_gain=0.5, estimated_seconds=1, failure_risk=0,
        evaluation_context={'p': 'same'}, method=MethodDescriptor(family='ranker', changed_factors=factors))
    assert graph.calibrate(candidate).expected_gain == candidate.expected_gain


def test_ranking_gain_scale_excludes_cross_window_and_frozen_measurements(tmp_path):
    from graphevolve.schemas import ValueWeights

    graph = ExperimentPathGraph(tmp_path / 'graph.json')
    context = {'window': 'current'}
    for name, parent, metric, conditions, source, gain in [
        ('base', None, 0.02, context, None, None),
        ('edited', 'base', 0.05, context, None, 0.03),
        ('shifted', 'base', 0.9, {'window': 'other'}, None, 0.88),
        ('frozen', 'base', 0.8, context, 'base', 0.78),
    ]:
        graph.add_node(PathNode(variant_id=name, parent_variant_id=parent, title=name,
            mutation_class=MutationClass.IMPLEMENTATION, question='measure', evidence_summary='observed',
            status='adopted', metric=metric, evaluation_context=conditions,
            measurement_source_variant_id=source,
            comparison={'status': 'paired', 'gain': gain} if gain is not None else {}))
    candidate = CandidatePath(variant_id='next', title='next', relation='explore',
        expected_gain=0.01, information_gain=0.5, estimated_seconds=10, failure_risk=0,
        evaluation_context=context, method=MethodDescriptor(family='new', changed_factors=['new']))
    graph.graph.add_node('next', evaluation_context=context)
    graph.rank([candidate], 100, ValueWeights())
    assert graph.ranking_gain_scale == pytest.approx(0.02)  # median(.01 prior, .03 paired edit)


def test_selector_keeps_a_bounded_core_and_a_lower_ranked_alternative():
    rows = [{'index': i, 'priority': 100-i, 'candidate': {'expected_gain': 0, 'information_gain': 0},
             'graph_signal': {'feasible': True, 'semantic_novelty': int(i == 99)}} for i in range(100)]
    chosen = _selection_view(rows)
    assert len(chosen) == 6
    assert {0, 1, 2, 99}.issubset({r['index'] for r in chosen})


@pytest.mark.parametrize('budget', [True, False])
def test_partial_evaluator_metrics_are_diagnostics_not_a_measured_score(tmp_path, monkeypatch, budget):
    metric_file = tmp_path/'.graphevolve.private.metrics.json'
    metric_file.write_text('{"ic": 0.9}', encoding='utf8')
    contract = TaskContract(task_id='t', description='test', workspace_template=str(tmp_path),
        allowed_data_paths=[], solution_entrypoint='', run_command=[sys.executable, '-c', 'pass'],
        private_evaluator_dir=str(tmp_path/'private'), private_evaluation_command=['evaluate'], metric_name='ic')
    executor = Executor()
    monkeypatch.setattr(executor, '_run_private_evaluation', lambda *a, **kw:
        (1, budget, '', 'research budget deadline reached' if budget else 'judge failed', metric_file))
    run = executor.run(tmp_path, contract)
    assert run.metric is None and run.metrics == {}
    assert run.incomplete_metrics == {'ic': 0.9}
    assert run.budget_exhausted is budget


@pytest.mark.parametrize('matching', [True, False])
def test_executor_requires_evaluator_owned_matching_evidence(tmp_path, matching):
    workspace, private = tmp_path/'public', tmp_path/'private'
    workspace.mkdir()
    private.mkdir()
    payload = {'ic': 0.15, '_evidence': measured().evaluation_evidence.model_dump()}
    (private/'evaluate.py').write_text('import json\njson.dump('+repr(payload)+', open("metrics.json","w"))', encoding='utf8')
    contract = TaskContract(task_id='t', description='test', workspace_template=str(workspace),
        allowed_data_paths=[], solution_entrypoint='', run_command=[sys.executable, '-c', 'pass'],
        private_evaluator_dir=str(private), private_evaluation_command=[sys.executable, 'evaluate.py'],
        metric_name='ic', evaluation_context={'protocol_id': 'same' if matching else 'other'})
    run = Executor().run(workspace, contract)
    if matching:
        assert run.return_code == 0 and run.evaluation_evidence.context == contract.evaluation_context
    else:
        assert run.return_code == -4 and 'evidence' in run.stderr
    assert not (workspace/'evaluate.py').exists()
    assert json.loads((workspace/'.graphevolve.private.metrics.json').read_text())['ic'] == 0.15


def test_private_evaluator_cannot_reuse_a_previous_metric_when_it_writes_none(tmp_path):
    workspace, private = tmp_path/'public', tmp_path/'private'
    workspace.mkdir()
    private.mkdir()
    (workspace/'.graphevolve.private.metrics.json').write_text('{"ic":0.9}',encoding='utf8')
    (private/'evaluate.py').write_text('pass\n',encoding='utf8')
    contract=TaskContract(task_id='t',description='test',workspace_template=str(workspace),
        allowed_data_paths=[],solution_entrypoint='',run_command=[sys.executable,'-c','pass'],
        private_evaluator_dir=str(private),private_evaluation_command=[sys.executable,'evaluate.py'],
        metric_name='ic')
    run=Executor().run(workspace,contract)
    assert run.metric is None
    assert run.evaluation_return_code != 0
    assert 'metric' in run.evaluation_stderr
