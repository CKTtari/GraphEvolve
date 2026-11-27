"""Integration coverage for autonomous actions, policy history and directed context."""

import json
import sys
from pathlib import Path

import pytest

from graphevolve.orchestrator import GraphEvolve
from graphevolve.research_actions import (
    ResearchActionWithoutRemeasurement,
    ResearchController,
    option_graph_evidence,
    trace_graph,
)
from graphevolve.schemas import (
    ChangeRequestArtifact,
    CodePlanArtifact,
    ContextPolicy,
    ContextQuery,
    FileEdit,
    ProbeSpec,
    RecoveryArtifact,
    ResearchActionArtifact,
    ResearchDecisionSelection,
    ResearchDecisionSlate,
    ResearchPolicy,
    TaskContract,
)


def make_contract(tmp_path):
    task = tmp_path / "task"
    private = tmp_path / "private"
    task.mkdir()
    private.mkdir()
    (task / "public.txt").write_text("public evidence\nsecond line\n", encoding="utf8")
    (private / "evaluate.py").write_text(
        "import json\njson.dump({'score':0.8},open('metrics.json','w'))\n",
        encoding="utf8",
    )
    return TaskContract(
        task_id="actions-toy",
        description="Write predictions. Maximize score.",
        workspace_template=str(task),
        allowed_data_paths=["public.txt"],
        editable_paths=["solution.py"],
        protected_paths=["metrics.json"],
        run_command=[sys.executable, "solution.py"],
        private_evaluator_dir=str(private),
        private_evaluation_command=[sys.executable, "evaluate.py"],
        required_outputs=["predictions.csv"],
        metric_name="score",
    )


def change(title, parent=None):
    return ChangeRequestArtifact(
        title=title,
        research_question=title,
        rationale="test this question",
        parent_variant_id=parent,
        mutation_class="implementation",
        method={
            "family": "toy",
            "components": {"implementation": title},
            "changed_factors": ["implementation"],
        },
    )


class ScriptedLLM:
    supports_research_actions = True
    api_wait_seconds = 0

    def __init__(self, actions):
        self.actions = list(actions)
        self.contexts = []
        self.code = "print('probe-observation')\n"

    def complete(self, system, user, response_model):
        if issubclass(response_model, ResearchActionArtifact):
            context = json.loads(user.split("Context:\n", 1)[1])
            self.contexts.append(context)
            action = self.actions.pop(0)
            return action(context) if callable(action) else action
        if response_model is CodePlanArtifact:
            context = json.loads(user.split("Context:\n", 1)[1])
            if context["entrypoint_exists"]:
                return CodePlanArtifact(
                    summary="Complete prediction implementation",
                    expected_test="run",
                    edits=[
                        FileEdit(
                            operation="replace",
                            path="solution.py",
                            old_text=self.code,
                            new_text="open('predictions.csv','w').write('prediction')\n",
                            purpose="complete method",
                        )
                    ],
                )
            return CodePlanArtifact(
                summary="Diagnostic implementation",
                expected_test="run",
                edits=[
                    FileEdit(
                        operation="create",
                        path="solution.py",
                        new_text=self.code,
                        purpose="scoped test",
                    )
                ],
            )
        raise AssertionError(f"Unexpected extra Agent call {response_model}")


@pytest.mark.parametrize('variant', ['full', 'no-priority'])
def test_propose_rank_then_choose_one_executable_candidate(tmp_path, variant):
    contract = make_contract(tmp_path)
    seen = []
    high = change('high-advisory').model_copy(update={'expected_gain': .4, 'information_gain': .7})
    low = change('low-advisory').model_copy(update={'expected_gain': 0, 'information_gain': .2})
    unknown = change('unknown-advisory')

    class SlateLLM(ScriptedLLM):
        def complete(self, system, user, response_model):
            if response_model is ResearchDecisionSlate:
                if seen:
                    return ResearchDecisionSlate(alternatives=[
                        ResearchActionArtifact(action='stop', reason='The diagnostic is complete')],
                        only_viable_reason='The task needs only one working implementation')
                return ResearchDecisionSlate(alternatives=[
                    ResearchActionArtifact(action='experiment', reason=item.title,
                                           candidates=[item], selected_index=0)
                    for item in (high, low, unknown)])
            if response_model is ResearchDecisionSelection:
                context = json.loads(user.split('Context:\n',1)[1])
                seen.append(context)
                return ResearchDecisionSelection(option_id='option-2', reason='The lower-priority test is more targeted')
            return super().complete(system, user, response_model)

    llm = SlateLLM([])
    llm.code = "open('predictions.csv','w').write('prediction')\n"
    engine = GraphEvolve(tmp_path/'state', llm, project_id='slate-priority',
                         research_variant=variant, research_decision_mode='slate')
    results = engine.run_research(contract, 120)
    assert len(results) == len(seen) == 1 and results[0].run.metric == .8
    first, second, unestimated = seen[0]['options']
    assert first['candidate']['id'] != second['candidate']['id']
    assert second['candidate']['expected_gain'] == 0
    assert unestimated['candidate']['expected_gain'] is None
    assert unestimated['candidate']['information_gain'] is None
    assert 'advisory_priority' not in unestimated
    if variant == 'full':
        assert first['advisory_priority'] > second['advisory_priority']
    else:
        assert 'advisory_priority' not in first and 'advisory_priority' not in second
    assert results[0].change.title == 'low-advisory'
    assert engine.graph.graph.has_edge(second['candidate']['id'], results[0].artifact_ids['variant'])
    assert first['candidate']['id'] in dict(engine.graph.frontier_changes())
    recovered = dict(engine.graph.frontier_changes())[unestimated['candidate']['id']]
    assert recovered.research_estimates()['expected_gain'] is None
    assert engine.store.recent('research_decision_selection')[0]['payload']['option_id'] == 'option-2'


def test_selector_can_replan_multiple_viable_options_without_running_them(tmp_path):
    contract = make_contract(tmp_path)
    missing = 'Test a replacement branch before committing to either addition.'
    draft_contexts = []

    class ReplanLLM(ScriptedLLM):
        def complete(self, system, user, response_model):
            if response_model is ResearchDecisionSlate:
                context = json.loads(user.split('Context:\n', 1)[1])
                draft_contexts.append(context)
                if len(draft_contexts) == 1:
                    return ResearchDecisionSlate(alternatives=[
                        ResearchActionArtifact(action='experiment', reason=label, selected_index=0,
                            candidates=[change(label)]) for label in ('addition-a', 'addition-b')])
                return ResearchDecisionSlate(alternatives=[
                    ResearchActionArtifact(action='experiment', reason=missing, selected_index=0,
                        candidates=[change('replacement')])], only_viable_reason=missing)
            if response_model is ResearchDecisionSelection:
                return ResearchDecisionSelection(option_id='replan', reason=missing)
            return super().complete(system, user, response_model)

    llm = ReplanLLM([])
    llm.code = "open('predictions.csv','w').write('prediction')\n"
    engine = GraphEvolve(tmp_path/'state', llm, project_id='replan-slate', research_decision_mode='slate')
    results = engine.run_research(contract, 120, max_iterations=1)
    assert len(draft_contexts) == 2
    assert draft_contexts[1]['selector_replan_request'] == missing
    assert draft_contexts[1]['last_observation'] == draft_contexts[0]['last_observation']
    assert len(results) == 1 and results[0].change.title == 'replacement'
    assert any(row['kind'] == 'research_replan' for row in engine.projects.events(engine.project, engine.session_id))


@pytest.mark.parametrize('mode', ['direct', 'slate'])
def test_independent_branch_after_first_solution_uses_template_and_keeps_evidence(tmp_path, mode):
    contract = make_contract(tmp_path)

    class IndependentLLM(ScriptedLLM):
        def complete(self, system, user, response_model):
            if response_model in (ResearchActionArtifact, ResearchDecisionSlate):
                context = json.loads(user.split('Context:\n', 1)[1])
                self.contexts.append(context)
                parent = context['working_variant_id']
                candidate = change('working solution') if not parent else change('different hypothesis').model_copy(
                    update={'start_from_template': True, 'evidence_parent_ids': [parent]})
                action = ResearchActionArtifact(action='experiment', reason=candidate.title,
                                                selected_index=0, candidates=[candidate])
                if response_model is ResearchDecisionSlate:
                    return ResearchDecisionSlate(alternatives=[action], only_viable_reason=action.reason)
                return action
            if response_model is CodePlanArtifact:
                context = json.loads(user.split('Context:\n', 1)[1])
                assert not context['entrypoint_exists']
            return super().complete(system, user, response_model)

    model = IndependentLLM([])
    model.code = "open('predictions.csv','w').write('prediction')\n"
    engine = GraphEvolve(tmp_path/'state', model, project_id='independent', research_decision_mode=mode)
    first, second = engine.run_research(contract, 120, max_iterations=2)
    assert first.run.metric == second.run.metric == .8
    assert first.artifact_ids['variant'] in second.change.evidence_parent_ids
    assert second.change.parent_variant_id is None
    record = engine.projects.get_candidate(engine.project, second.artifact_ids['variant'])
    assert record.parent_commit == engine.project.baseline_commit


def test_slate_follows_each_proposals_own_related_method_edge(tmp_path):
    contract = make_contract(tmp_path)
    seen = []

    class PickRelatedEvidence(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            context = json.loads(user.split('Context:\n', 1)[1])
            seen.extend(context['options'])
            return ResearchDecisionSelection(option_id='option-1', reason='Test the related method')

    engine = GraphEvolve(tmp_path/'state', PickRelatedEvidence([]), project_id='slate-evidence',
                         research_decision_mode='slate')
    engine._ensure_project_session(contract)
    for identifier, family in [('parent', 'baseline'), ('old-rank', 'rank'), ('old-scale', 'scale')]:
        engine.graph.graph.add_node(identifier, node_type='outcome', title=identifier, metric=.5,
                                    method={'family':family}, status='adopted')
    controller = ResearchController(engine, contract, 'parent')
    controller.context_id = engine.store.put('research_context', {})
    alternatives = []
    for family in ('rank', 'scale'):
        candidate = change('test-'+family, 'parent')
        candidate.method.family = family
        candidate.method.changed_factors = [family]
        alternatives.append(ResearchActionArtifact(action='experiment', reason=family,
            candidates=[candidate], selected_index=0))
    slate = ResearchDecisionSlate(alternatives=alternatives)
    controller.select_slate(slate, {}, 120)
    for option, expected, other in zip(seen, ('old-rank', 'old-scale'), ('old-scale', 'old-rank')):
        methods = {row['node_id']:row for row in option['methods']['nodes']}
        assert 'parent' in methods and other not in methods
        assert methods[expected]['edge_trace'][0]['target'] == option['candidate']['id']
        assert methods[expected]['edge_trace'][0]['relation'] == 'same_family'


def test_slate_recovers_a_rebased_draft_and_keeps_actual_parent(tmp_path):
    contract = make_contract(tmp_path)
    packets = []

    class SelectRebased(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            packet = json.loads(user.split('Context:\n', 1)[1])
            packets.append(packet)
            return ResearchDecisionSelection(option_id='option-1', reason='Run on the measured parent')

    engine = GraphEvolve(tmp_path/'state', SelectRebased([]), project_id='rebased-slate',
                         research_decision_mode='slate')
    engine._ensure_project_session(contract)
    engine.graph.graph.add_node('measured', node_type='outcome', metric=.4)
    controller = ResearchController(engine, contract, 'measured')
    controller.context_id = engine.store.put('research_context', {})
    root = change('normalization')
    old_id, _ = engine.graph.attach_proposals(None,[root],1)[0]
    draft = root.model_copy(update={'parent_variant_id':'measured'})
    slate = ResearchDecisionSlate.model_validate({'alternatives':[
        {'action':'experiment','reason':'Test the same idea on the measured parent',
         'candidate_id':old_id,'candidates':[draft.model_dump(mode='json')],'selected_index':0},
        {'action':'experiment','reason':'Try the original independent version','candidate_id':old_id},
        {'action':'stop','reason':'Keep the measured version'},
    ]})
    chosen = controller.select_slate(slate, {'last_observation':{'kind':'experiment','run':{'metric':.4}},
        'evidence_workspace':{'observed_action_costs':{'experiment':{'median_composite_seconds':78}}},
        'resource_allocation':{'remaining_prediction_sessions':80}}, 120)
    ids = {option['candidate']['parent_variant_id']:option['candidate']['id']
           for option in packets[0]['options'] if 'candidate' in option}
    assert ids == {'measured':chosen.candidate_id,None:old_id}
    assert chosen.candidate_id != old_id
    assert packets[0]['working_facts']['latest_observation']['run']['metric'] == .4
    assert packets[0]['working_facts']['observed_action_costs']['experiment']['median_composite_seconds'] == 78
    assert controller.choose_change(chosen).parent_variant_id == 'measured'
    assert controller.choose_change(slate.alternatives[1]).parent_variant_id is None


def test_first_deployment_does_not_require_an_existing_deployment_comparison(tmp_path):
    contract = make_contract(tmp_path)
    contract.public_context['research_stream'] = {'clock': 'trading_day'}
    engine = GraphEvolve(tmp_path/'state', ScriptedLLM([]), project_id='first-deployment',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    controller.context_id = engine.store.put('research_context', {})
    engine.graph.graph.add_node('first', node_type='outcome', metric=.4)
    engine.research_resource_context = lambda: {'current_deployment': None}
    original = ResearchActionArtifact(action='stop', reason='Deploy the best measured recipe',
        selected_version_id='first', selection_basis='measured_superiority', next_review_after_sessions=20)
    chosen = controller.select_slate(ResearchDecisionSlate(
        alternatives=[original], only_viable_reason='Ready for the first deployment'),
        {'resource_allocation': engine.research_resource_context()}, 120)
    assert chosen.selection_basis == 'initial'
    assert controller.deployment_evidence(original, 'first') == {
        'selection_basis': 'initial', 'reference_recipe_id': None,
        'selected_recipe_id': 'first', 'recipe_changed': False}
    engine.research_resource_context = lambda: {'current_deployment': {'recipe_variant_id': 'first'}}
    with pytest.raises(ValueError, match='existing deployment'):
        controller.deployment_evidence(chosen, 'first')


def test_first_handoff_can_compare_two_measured_recipes_without_a_live_fit(tmp_path):
    contract = make_contract(tmp_path)
    contract.public_context['research_stream'] = {'clock': 'trading_day'}
    calls = []

    class ChooseComparison(ScriptedLLM):
        def complete(self, system, user, response_model):
            packet = json.loads(user.split('Context:\n', 1)[1])
            assert {option['action'] for option in packet['options']} == {'stop', 'query'}
            return ResearchDecisionSelection(option_id='compare-initial-fits', reason='Compare deploy-fit robustness')

    engine = GraphEvolve(tmp_path/'state', ChooseComparison([]), project_id='initial-fit-comparison',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    for name, metric in [('alpha', .4), ('beta', .3), ('stale', .5)]:
        context = contract.evaluation_context if name != 'stale' else {'available_at': '2020-01-01'}
        engine.graph.graph.add_node(name, node_type='outcome', metric=metric, evaluation_context=context)
    engine.compare_deployments = lambda ids: calls.append(ids) or {'status': 'paired_rolling_refits'}
    controller.context_id = engine.store.put('research_context', {})
    deploy = ResearchActionArtifact(action='stop', reason='Ready to deploy', selected_version_id='alpha',
                                    next_review_after_sessions=20)
    slate = ResearchDecisionSlate(alternatives=[deploy], only_viable_reason='Ready to deploy')
    chosen = controller.select_slate(slate, {}, 120)
    assert calls == []
    assert controller.query(chosen.query)['status'] == 'paired_rolling_refits'
    assert calls == [['alpha', 'beta']]
    engine.deployment_comparisons = {('alpha', 'beta'): {'status': 'paired_rolling_refits'}}
    assert controller.select_slate(slate, {}, 120).selection_basis == 'initial'


def test_handoff_comparison_keeps_live_model_distinct_from_refitting_its_recipe():
    from graphevolve.research_actions import handoff_comparison

    current = {'recipe_variant_id': 'active', 'deployment_id': 'active-fit'}
    evidence = {'status': 'paired_rolling_refits', 'as_of': '2024-10-29',
        'retained_deployment': current, 'refit_days': 55,
        'refit_rank_ic_by_recipe': {'active': -.0105, 'challenger': -.0003},
        'retained_comparison': {'days': 19, 'rank_ic': .0083,
                               'refit_rank_ic_on_same_dates': {'active': -.0079, 'challenger': .003}}}
    challenger = handoff_comparison([evidence], 'challenger', 'refit', current)
    assert challenger['versus_refitting_live_recipe']['rank_ic_gain'] == pytest.approx(.0102)
    assert challenger['versus_keeping_live_fit']['rank_ic_gain'] == pytest.approx(-.0053)
    refit = handoff_comparison([evidence], 'active', 'refit', current)
    assert refit['versus_keeping_live_fit']['rank_ic_gain'] == pytest.approx(-.0162)
    retain = handoff_comparison([evidence], 'active', 'retain', current)
    assert retain['versus_keeping_live_fit']['rank_ic_gain'] == 0
    assert 'versus_refitting_live_recipe' not in retain
    assert handoff_comparison([evidence], 'active', 'retain',
                              {**current, 'deployment_id': 'another-fit'}) is None


def test_measured_switch_accepts_current_rolling_evidence_against_the_exact_live_fit(tmp_path):
    contract = make_contract(tmp_path)
    contract.public_context['research_stage'] = {'as_of': '2025-03-06'}
    engine = GraphEvolve(tmp_path/'state', ScriptedLLM([]), project_id='rolling-handoff')
    controller = ResearchController(engine, contract)
    current = {'recipe_variant_id': 'active', 'deployment_id': 'active-fit'}
    engine.research_resource_context = lambda: {'current_deployment': current}
    comparison = {'status': 'paired_rolling_refits', 'as_of': '2025-03-06',
                  'retained_deployment': dict(current), 'refit_days': 38,
                  'refit_rank_ic_by_recipe': {'active': -.0191, 'challenger': -.0175},
                  'retained_comparison': {'days': 19, 'rank_ic': -.0164,
                                          'refit_rank_ic_on_same_dates': {'active': -.0143, 'challenger': .0100}}}
    engine.deployment_comparisons = {'challenger': comparison}
    action = ResearchActionArtifact(action='stop', reason='Use the paired difference',
                                    selected_version_id='challenger', selection_basis='measured_superiority')
    result = controller.deployment_evidence(action, 'challenger')
    assert result['historical_action_comparison']['versus_keeping_live_fit']['rank_ic_gain'] == pytest.approx(.0264)
    comparison['as_of'] = '2025-03-07'
    with pytest.raises(ValueError, match='no positive matched comparison'):
        controller.deployment_evidence(action, 'challenger')
    comparison['as_of'] = '2025-03-06'
    current['deployment_id'] = 'different-fit'
    with pytest.raises(ValueError, match='no positive matched comparison'):
        controller.deployment_evidence(action, 'challenger')


@pytest.mark.parametrize('mode', ['challenger', 'incumbent', 'misbound_challenger'])
def test_refit_handoff_compares_distinct_deployment_actions(tmp_path, mode):
    contract = make_contract(tmp_path)
    contract.public_context['research_stream'] = {'clock': 'trading_day'}
    seen = []

    class SelectComparison(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            seen.append(json.loads(user.split('Context:\n', 1)[1]))
            return ResearchDecisionSelection(option_id='compare-deployment', reason='Check refit evidence')

    engine = GraphEvolve(tmp_path/'state', SelectComparison([]), project_id='deployment-options',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    controller.context_id = engine.store.put('research_context', {})
    for name in ('old','new'):
        engine.graph.graph.add_node(name, node_type='outcome', metric=.4)
    calls = []
    engine.compare_deployments = lambda ids: calls.append(ids) or {'status':'paired_rolling_refits'}
    context = {'resource_allocation':{'current_deployment':{'recipe_variant_id':'old'},
                                      'available_fitted_recipe_ids':['old']},
               'latest_probe_evidence':{'scope':'fit labels','scored_through':'2024-03-27'}}
    historical = {'reference_variant_id': 'old', 'alternative_variant_id': 'new',
                  'measurements': [{'status': 'paired', 'parent_run_id': 'run-old', 'run_id': 'run-new',
                                    'gain': -.01, 'units': 6, 'parent_metric': .4, 'current_metric': .39,
                                    'context': {'available_at': '2024-03-27'},
                                    'paired_research_validation': True}]}
    fit = {'deployment_id': 'fit-one', 'rank_ic': -.02}
    current_comparison = {'reference_variant_id': 'old', 'alternative_variant_id': 'new',
        'measurements': [{'status': 'paired', 'parent_run_id': 'current-old', 'run_id': 'current-new',
                          'gain': .02, 'units': 6, 'context': contract.evaluation_context,
                          'recent_months': ['verbose'] * 1000}]}
    context['decision_evidence'] = controller.decision_evidence(
        {'paired_effects': [historical, current_comparison]}, 'old', active_fit=fit)
    original = ResearchActionArtifact(action='stop',reason='Try the improved recipe',
        selected_version_id='new',selection_basis='measured_superiority',next_review_after_sessions=20)
    incumbent = original.model_copy(update={'selected_version_id':'old','selection_basis':'continuation'})
    if mode == 'misbound_challenger':
        wrong = original.model_copy(update={'selection_basis': 'continuation'})
        slate = ResearchDecisionSlate(alternatives=[wrong], only_viable_reason='Ready to hand off')
    else:
        slate = (ResearchDecisionSlate(alternatives=[incumbent, original]) if mode == 'challenger' else
             ResearchDecisionSlate(alternatives=[incumbent], only_viable_reason='Ready to hand off'))
    selected = controller.select_slate(slate, context, 120)
    assert not calls
    options = seen[0]['options']
    comparison = next(row for row in options if row['option_id'] == 'compare-deployment')
    assert ('even when the alternative recipe is ruled out' in comparison['rationale']) is (mode == 'challenger')
    expected = {('old','retain'),('old','refit')}
    if mode == 'challenger':
        expected.add(('new','refit'))
    assert {(row['target']['selected_version_id'],row['deployment_update']) for row in options
            if row['action']=='stop'} == expected
    evidence = seen[0]['decision_evidence']
    assert evidence['active_fit_monitoring'] == fit
    assert evidence['previous_paired_research_validation']['run_id'] == 'run-new'
    assert evidence['paired_current_comparisons'][0]['run_id'] == 'current-new'
    assert evidence['paired_current_comparisons'][0]['gain'] == .02
    assert 'does not compare against the exact currently deployed fit' in evidence['paired_current_comparisons'][0]['comparison_scope']
    assert evidence['paired_current_comparisons'][0]['recent_months'] == ['verbose'] * 3
    assert seen[0]['latest_probe_evidence']['scored_through']=='2024-03-27'
    assert controller.query(selected.query)['status']=='paired_rolling_refits'
    assert calls == [['new' if mode == 'challenger' else 'old']]


def test_decision_evidence_identifies_overlapping_windows(tmp_path):
    contract = make_contract(tmp_path)
    contract.evaluation_context.update(evaluation_start='2024-03-01', evaluation_end='2024-08-23')
    engine = GraphEvolve(tmp_path/'state', ScriptedLLM([]), project_id='window-overlap')
    controller = ResearchController(engine, contract)
    edge = {'reference_variant_id': 'old', 'alternative_variant_id': 'new', 'measurements': [{
        'status': 'paired', 'parent_run_id': 'a', 'run_id': 'b', 'gain': .01, 'units': 10,
        'parent_metric': .1, 'current_metric': .11, 'paired_research_validation': True,
        'context': {'evaluation_start': '2024-02-01', 'evaluation_end': '2024-07-26',
                    'available_at': '2024-07-26'}}]}
    overlap = controller.decision_evidence({'paired_effects': [edge]}, 'old')['previous_paired_research_validation']['overlap_with_current']
    assert overlap['start'] == '2024-03-01' and overlap['end'] == '2024-07-26'
    assert overlap['calendar_days'] == 148


def test_shadow_option_cites_only_the_available_frozen_fit(tmp_path):
    contract = make_contract(tmp_path)
    contract.public_context.update(research_stream={'clock': 'trading_day'}, shadow_review_enabled=True)
    packets = []

    class SelectShadow(ScriptedLLM):
        def complete(self, system, user, response_model):
            packets.append(json.loads(user.split('Context:\n', 1)[1]))
            return ResearchDecisionSelection(option_id='promote-shadow', reason='Use the measured forward fit')

    engine = GraphEvolve(tmp_path/'state', SelectShadow([]), project_id='shadow-options')
    controller = ResearchController(engine, contract)
    controller.context_id = engine.store.put('research_context', {})
    for name in ('live', 'shadow'):
        engine.graph.graph.add_node(name, node_type='outcome', metric=.4)
    live = {'recipe_variant_id': 'live', 'deployment_id': 'fit-current'}
    shadow = {'recipe_variant_id': 'shadow', 'deployment_id': 'fit-shadow'}
    evidence = {'live': live, 'challenger': shadow, 'card_id': 'shadow-card', 'mean_gain': .02,
                'pairs': [{'signal_date': '2024-06-03', 'available_at': '2024-06-05'}]}
    allocation = {'current_deployment': live, 'market_date': '2024-06-05',
                  'shadow_review': {'evidence': evidence, 'available_shadow_fit': shadow}}
    engine.research_resource_context = lambda: allocation
    refit = ResearchActionArtifact(action='stop', reason='Refit this recipe',
                                    selected_version_id='shadow', selection_basis='exploratory',
                                    next_review_after_sessions=4)
    slate = ResearchDecisionSlate(alternatives=[refit], only_viable_reason='Deploy')
    chosen = controller.select_slate(slate, {'resource_allocation': allocation}, 100)
    assert chosen.deployment_update == 'promote_shadow'
    options = {item['option_id']: item for item in packets[0]['options']}
    assert 'forward_action_comparison' not in options['option-1']
    pair = options['promote-shadow']['forward_action_comparison']
    assert pair['shadow'] == shadow and pair['card_id'] == 'shadow-card'
    assert controller.deployment_evidence(chosen, 'shadow')['forward_action_comparison'] == pair
    allocation['shadow_review']['available_shadow_fit'] = {**shadow, 'deployment_id': 'new-fit'}
    with pytest.raises(ValueError, match='currently available shadow fit'):
        controller.deployment_evidence(chosen, 'shadow')
    assert controller.select_slate(slate, {'resource_allocation': allocation}, 100) == refit


def test_slate_preserves_handoff_and_other_valid_choices_after_partial_rejection(tmp_path):
    contract = make_contract(tmp_path)
    selected = []

    class PickHandoff(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            context = json.loads(user.split('Context:\n', 1)[1])
            selected.append(context)
            stop = next(option for option in context['options'] if option['action'] == 'stop')
            return ResearchDecisionSelection(option_id=stop['option_id'], reason='Use the valid handoff')

    engine = GraphEvolve(tmp_path/'state', PickHandoff([]), project_id='partial-slate',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    controller.context_id = engine.store.put('research_context', {})
    original = change('measured')
    measured_id, declared = engine.graph.attach_proposals(None, [original], 1)[0]
    engine.graph.mark_proposal_selected(measured_id)
    engine.graph.graph.nodes[measured_id].update(node_type='outcome', metric=.4)
    slate = ResearchDecisionSlate.model_validate({'alternatives': [
        {'action':'stop', 'reason':'Malformed sibling', 'reason_for_stop':'Unexpected field'},
        {'action':'experiment', 'reason':'Already evaluated', 'candidates':[declared.model_dump(mode='json')],
         'selected_index':0},
        {'action':'stop', 'reason':'Preserve the incumbent'},
        {'action':'query', 'reason':'Read the current observations', 'query': {'kind':'file', 'path':'public.txt'}},
    ]})
    action = controller.select_slate(slate, {}, 120)
    assert action.action == 'stop'
    assert {row['action'] for row in selected[0]['options']} == {'query','stop'}
    assert len(selected[0]['excluded_options']) == 2


def test_flat_retrieval_changes_paths_without_hiding_facts_or_visible_time(tmp_path):
    from graphevolve.memory import MemoryCard
    from graphevolve.schemas import PathNode

    contract = make_contract(tmp_path)
    contract.public_context['research_stage'] = {'as_of': '2024-02-01'}
    engine = GraphEvolve(tmp_path/'state', ScriptedLLM([]), project_id='flat',
                         research_variant='flat-retrieval')
    controller = ResearchController(engine, contract)
    for identifier, parent, available in [('old', None, '2023-01-01'),
                                          ('working', 'old', '2024-01-01'),
                                          ('recent', None, '2024-01-02'),
                                          ('future', None, '2025-01-01')]:
        node = PathNode(variant_id=identifier, parent_variant_id=parent, iteration=1,
            title=identifier, question='test', mutation_class='implementation', status='deferred',
            evidence_summary='Observed fixture', metric=.4, evaluation_context={'available_at':available})
        engine.graph.add_node(node)
        engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
            variant_id=identifier, parent_variant_id=parent, question='test', conclusion=identifier,
            relation='deepen',decision='evidence',metric=.4, evaluation_context=node.evaluation_context))
    controller.parent = 'working'
    for kind in ('methods', 'memory'):
        query = ContextQuery(kind=kind, limit=2)
        flat = controller.query(query)['nodes']
        ids = [r.get('variant_id',r['node_id']) for r in flat]
        assert ids == ['working','recent']
        assert all(r['edge_trace'] == [] and r['metric'] == .4 for r in flat)
        controller.variant = 'full'  # Same store and policy; only traversal is switched for this local gate.
        directed = controller.query(query)['nodes']
        ids = [r.get('variant_id',r['node_id']) for r in directed]
        assert ids == ['working','old']
        assert directed[1]['edge_trace']
        controller.variant = 'flat-retrieval'
        for variant in ('flat-methods', 'flat-memory'):
            controller.variant = variant
            assert controller.query(query)['nodes'] == (flat if variant == f'flat-{kind}' else directed)
        controller.variant = 'flat-retrieval'
    for variant in ('flat-retrieval', 'full'):
        controller.variant = variant
        for kind in ('methods', 'memory'):
            for missing in ('nonexistent', 'future'):
                assert controller.query(ContextQuery(kind=kind, ids=[missing]))['nodes'] == []
    controller.variant = 'flat-retrieval'
    assert engine.graph.graph.has_edge('old','working')  # Audit store is not erased by retrieval ablation.
    with pytest.raises(ValueError,match='cannot change research variant'):
        ResearchController(GraphEvolve(tmp_path/'state', ScriptedLLM([]),project_id='flat',
                                       session_id=engine.session_id),contract)


def test_no_remeasurement_changes_schema_and_service_but_keeps_probe_and_feedback(tmp_path):
    from pydantic import ValidationError

    from graphevolve.llm import _generation_schema

    schema = _generation_schema(ResearchActionWithoutRemeasurement)
    assert schema['properties']['action']['enum'] == ['query', 'probe', 'experiment', 'adjust', 'stop']
    assert 'method' in schema['$defs']['ChangeRequestArtifact']['required']

    with pytest.raises(ValidationError):
        ResearchActionWithoutRemeasurement(action='evaluate',reason='not available',comparison_variant_ids=['v'])
    contract = make_contract(tmp_path)
    llm = ScriptedLLM([
        ResearchActionArtifact(action='evaluate',reason='stale client tries a disabled action',comparison_variant_ids=['v']),
        ResearchActionArtifact(action='probe',reason='Use an ordinary scoped diagnostic',
            probe=ProbeSpec(command=[sys.executable,'-c',"print('still-available')"],scope='local',
                observation='read output',requires_implementation=False)),
        ResearchActionArtifact(action='stop',reason='Finished diagnostic')])
    engine = GraphEvolve(tmp_path/'state',llm,project_id='no-remeasurement',research_variant='no-remeasurement')
    result = engine.run_research(contract,120)
    assert 'remeasurement is unavailable' in llm.contexts[1]['last_observation']['detail']
    assert 'still-available' in result[0].run.stdout
    assert llm.contexts[-1]['last_observation']['kind'] == 'probe'
    assert 'unavailable' in llm.contexts[0]['evidence_workspace']['measurement_execution']
    assert all(not r.get('measurements') for r in [c['last_observation'] for c in llm.contexts])


def test_query_adjust_probe_experiment_stop_normal_entry(tmp_path):
    contract = make_contract(tmp_path)
    policy = ResearchPolicy(
        guidance="Investigate uncertainty before expensive work.",
        context=ContextPolicy(direction="ancestors", depth=1, memory_limit=2),
    )

    def execute_from_probe(context):
        parent = context["last_observation"]["artifact_ids"]["variant"]
        return ResearchActionArtifact(
            action="experiment",
            reason="Probe evidence supports a complete test",
            candidates=[change("diagnostic", parent)],
            selected_index=0,
        )

    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="query",
                reason="Inspect public task evidence",
                query=ContextQuery(kind="file", path="public.txt", lines=1),
            ),
            ResearchActionArtifact(
                action="adjust",
                reason="Use ancestry and shorter working memory",
                policy=policy,
            ),
            ResearchActionArtifact(
                action="probe",
                reason="Check implementation viability",
                candidates=[change("diagnostic")],
                selected_index=0,
                probe=ProbeSpec(
                    command=[sys.executable, "solution.py"],
                    scope="Tiny deterministic fixture",
                    observation="Does the diagnostic print its observation?",
                ),
            ),
            execute_from_probe,
            ResearchActionArtifact(action="stop", reason="Question answered"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="project")
    results = engine.run_research(contract, 120)
    assert len(results) == 2
    probe, experiment = results
    assert probe.run.result_kind == "probe" and probe.run.metric is None
    assert "probe-observation" in probe.run.stdout
    assert probe.run.evaluation_return_code is None
    assert experiment.run.metric == 0.8 and engine.project.incumbent_metric == 0.8
    assert experiment.change.parent_variant_id == probe.artifact_ids["variant"]
    assert engine.session.status == "completed"
    probe_node = engine.graph.graph.nodes[probe.artifact_ids["variant"]]
    assert probe_node["result_kind"] == "probe"
    assert probe_node["policy_version"]
    cards = engine.experiment_memory._read()
    assert (
        next(
            c for c in cards if c.variant_id == probe.artifact_ids["variant"]
        ).result_kind
        == "probe"
    )
    assert (
        next(
            c for c in cards if c.variant_id == probe.artifact_ids["variant"]
        ).policy_version
        == probe_node["policy_version"]
    )
    assert (
        engine.store.get(probe.artifact_ids["run"])["payload"]["policy_version"]
        == probe_node["policy_version"]
    )
    assert llm.contexts[1]["last_observation"]["lines"] == ["1: public evidence"]
    assert llm.contexts[2]["policy"]["context"]["direction"] == "ancestors"
    controller = ResearchController(engine, contract)
    assert controller.policy == policy
    policies = [e for e in controller.events() if e["kind"] == "policy_changed"]
    assert (
        len(policies) == 2
        and policies[1]["payload"]["previous_version"]
        == policies[0]["payload"]["policy_version"]
    )
    assert engine.store.get(policies[0]["payload"]["policy_version"])["payload"][
        "policy"
    ] != policy.model_dump(mode="json")


def test_conditional_policy_revision_traces_exact_mature_evidence_without_promoting(tmp_path):
    from graphevolve.memory import MemoryCard
    from graphevolve.schemas import ResearchRevision, RunArtifact

    contract = make_contract(tmp_path)
    contract.public_context['research_stage'] = {'as_of': '2024-07-01'}
    engine = GraphEvolve(tmp_path/'state', ScriptedLLM([]), project_id='revisions')
    controller = ResearchController(engine, contract)
    cards = []
    for variant, date, score in [('a', '2024-06-01', 0.6), ('b', '2024-06-30', 0.4),
                                 ('future', '2024-07-02', 0.9)]:
        run_id = engine.store.put('run', RunArtifact(command=['fixture'], return_code=0,
            timed_out=False, wall_seconds=0, stdout='', stderr='', metric=score))
        cards.append(engine.experiment_memory.add(MemoryCard(task_id=contract.task_id,
            session_id=engine.session_id, variant_id=variant, question='old versus new',
            conclusion='Observed window result', relation='comparison', decision='evidence',
            metric=score, evaluation_context={'available_at': date}, run_artifact_id=run_id)))
    revision = ResearchRevision(prior_expectation='Always extend the latest version.',
        revised_rule='Check whether the earlier advantage persists before extending it.',
        applies_when='The latest mature comparison conflicts with the prior one.',
        reconsider_when='A matched comparison separates the alternatives.',
        supporting_ids=[cards[0].card_id], challenging_ids=[cards[1].card_id])
    policy_id = controller.change_policy(ResearchPolicy(guidance=revision.revised_rule),
        'Two visible observations motivate a conditional change.', [], revision)
    context = controller.policy_evidence_context()
    assert context['status'] == 'provisional'
    assert [row['card_id'] for row in context['sources']] == [c.card_id for c in cards[:2]]
    assert [row['role'] for row in context['sources']] == ['supporting', 'challenging']
    rule = engine.experiment_memory.for_variant('policy:'+policy_id)
    assert rule.metric is None and engine.project.incumbent_metric is None
    edges = [edge for edge in engine.experiment_memory.graph.edges if edge['target'] == rule.card_id]
    assert {edge['relation'] for edge in edges} == {'supports_rule', 'challenges_prior_rule'}
    assert ResearchController(engine, contract).policy_evidence_context() == context
    future = revision.model_copy(update={'supporting_ids': [cards[-1].card_id]})
    with pytest.raises(ValueError, match='not yet available'):
        controller.change_policy(controller.policy, 'future', [], future)
    assert controller.policy_id == policy_id
    hypothesis = revision.model_copy(update={'supporting_ids': [rule.card_id]})
    with pytest.raises(ValueError, match='not another rule'):
        controller.change_policy(controller.policy, 'circular opinion', [], hypothesis)
    assert controller.policy_id == policy_id


@pytest.mark.parametrize('valid_evidence', [True, False])
def test_stop_can_revise_policy_for_next_stage_without_extra_action(tmp_path, valid_evidence):
    from graphevolve.memory import MemoryCard
    from graphevolve.schemas import ResearchRevision, RunArtifact

    contract = make_contract(tmp_path)
    contract.public_context['research_stage'] = {'as_of': '2024-07-01'}
    llm = ScriptedLLM([])
    engine = GraphEvolve(tmp_path/'state', llm, project_id='stop-revision')
    engine.advance_research_stage(contract, 'first')
    controller = ResearchController(engine, contract)
    run_id = engine.store.put('run', RunArtifact(command=['fixture'], return_code=0,
        timed_out=False, wall_seconds=0, stdout='', stderr='', metric=.4))
    card = engine.experiment_memory.add(MemoryCard(task_id=contract.task_id,
        session_id=engine.session_id, variant_id='prior', question='Transfer to next window?',
        conclusion='No gain after a time-matched comparison', relation='evaluate', decision='evidence',
        metric=.4, evaluation_context={'available_at':'2024-06-30'}, run_artifact_id=run_id))
    revision = ResearchRevision(prior_expectation='Prior gain transfers immediately.',
        revised_rule='Check comparability before extrapolating.',
        applies_when='The data window has changed.', reconsider_when='Two matched windows agree.',
        challenging_ids=[card.card_id if valid_evidence else 'missing'])
    updated = controller.policy.model_copy(update={'guidance':revision.revised_rule})
    llm.actions = [ResearchActionArtifact(action='stop', reason='Hand off daily predictions',
                                         policy_revision=revision)]
    engine.run_research(contract, 120)
    assert len(llm.contexts) == 1 and engine.session.status == 'completed'
    events = engine.projects.events(engine.project, engine.session_id)
    finish = next(e for e in events if e['kind']=='research_action_finished')
    result = engine.store.get(finish['payload']['result_id'])['payload']['observation']
    assert result['policy_update']['applied'] is valid_evidence
    later = contract.model_copy(deep=True)
    later.public_context['research_stage']['as_of'] = '2024-08-01'
    engine.advance_research_stage(later, 'second')
    carried = ResearchController(engine, later)
    assert carried.policy == (updated if valid_evidence else controller.policy)
    assert bool(carried.policy_evidence_context()) is valid_evidence


def test_incremental_research_skill_survives_stage_and_retires_one_rule(tmp_path):
    from graphevolve.memory import MemoryCard
    from graphevolve.schemas import ResearchRevision, RunArtifact

    contract = make_contract(tmp_path)
    contract.public_context.update(research_skill_enabled=True,
                                   research_stage={'as_of':'2024-07-01'})
    llm = ScriptedLLM([])
    engine = GraphEvolve(tmp_path/'state', llm, project_id='incremental-skill')
    engine.advance_research_stage(contract, 'one')
    controller = ResearchController(engine, contract)
    run_id = engine.store.put('run', RunArtifact(command=['fixture'], return_code=0,
        timed_out=False, wall_seconds=0, stdout='', stderr='', metric=.4))
    earlier, later = [engine.experiment_memory.add(MemoryCard(task_id=contract.task_id,
        session_id=engine.session_id, variant_id=day,
        question='When does the measured effect apply?', conclusion='A measured difference',
        relation='evaluate', decision='evidence', metric=.4, run_artifact_id=run_id,
        evaluation_context={'available_at':day})) for day in ('2024-06-30','2024-07-02')]

    def action(rule, operation, card, kind='adjust'):
        return ResearchActionArtifact(action=kind, reason='Apply one scoped lesson',
            policy_revision=ResearchRevision(prior_expectation='One score is enough.',
                revised_rule=f'Check {rule} under comparable windows.',
                applies_when='Labels have matured.', reconsider_when='Matched results contradict it.',
                supporting_ids=[card.card_id], skill_edit={'rule_id':rule, 'operation':operation}))

    with pytest.raises(ValueError, match='not yet available'):
        controller.apply_action_policy(action('stale', 'add', later))
    first_id = controller.apply_action_policy(action('stale', 'add', earlier))
    policy = controller.policy
    later_contract = contract.model_copy(deep=True)
    later_contract.public_context['research_stage']['as_of'] = '2024-07-05'
    engine.projects.update_session(engine.project, engine.session, status='completed')
    engine.advance_research_stage(later_contract, 'two')
    llm.actions = [action('matched', 'add', later), action('stale', 'retire', later, 'stop')]
    engine.run_research(later_contract, 120)
    assert set(llm.contexts[0]['research_skill']) == {'stale'}
    assert set(llm.contexts[1]['research_skill']) == {'stale', 'matched'}
    assert llm.contexts[1]['research_skill']['matched']['evidence_card_ids'] == [later.card_id]
    carried = ResearchController(engine, later_contract)
    assert carried.policy == policy
    assert set(carried.skill_rules) == {'matched'}
    assert set(engine.store.get(first_id)['payload']['skill_rules']) == {'stale'}
    with pytest.raises(ValueError, match='existing ID'):
        carried.apply_action_policy(action('stale', 'replace', later))


@pytest.mark.parametrize('with_edit', [True, False])
def test_selector_can_attach_optional_skill_edit_at_handoff(tmp_path, with_edit):
    from graphevolve.memory import MemoryCard

    contract = make_contract(tmp_path)
    contract.public_context.update(research_skill_enabled=True, research_stage={'as_of':'2024-07-01'})
    class ChooseHandoff(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            context = json.loads(user.split('Context:\n', 1)[1])
            assert len(context['skill_handoff_evidence']) == 1
            card_id = context['skill_handoff_evidence'][0]['card_id']
            revision = {'prior_expectation':'The old result transfers without checking.',
                'revised_rule':'Compare the same dates before using an older result.',
                'applies_when':'A new window changes what was measured.',
                'reconsider_when':'Matched results contradict the rule.',
                'supporting_ids':[card_id], 'skill_edit':{'operation':'add','rule_id':'matched'}}
            return ResearchDecisionSelection(option_id='option-1', reason='Finish this review',
                                             skill_revision=revision if with_edit else None)

    engine = GraphEvolve(tmp_path/'state', ChooseHandoff([]), project_id='skill-handoff',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    for day in ('2024-06-30','2024-07-02'):
        engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
            variant_id=day, question='Does the score transfer?', conclusion='Measured paired difference.',
            relation='evaluate', decision='evidence', metric=.4, run_artifact_id='observed-test-fixture',
            evaluation_context={'available_at':day}))
    controller.context_id = engine.store.put('research_context', {})
    slate = ResearchDecisionSlate(alternatives=[ResearchActionArtifact(action='stop', reason='Wait'),
        ResearchActionArtifact(action='query', reason='Read records', query={'kind':'memory'})])
    action = controller.select_slate(slate, {}, 120)
    assert action.action == 'stop'
    assert bool(action.policy_revision) is with_edit
    if with_edit:
        controller.apply_action_policy(action)
        assert list(controller.skill_rules) == ['matched']


def test_probe_never_updates_best_and_stop_works_without_candidates(tmp_path):
    contract = make_contract(tmp_path)
    contract.description += ' Long research context.' * 200
    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Inspect a fixture",
                candidates=[change("diagnostic")],
                selected_index=0,
                probe=ProbeSpec(
                    command=[sys.executable, "solution.py"],
                    scope="fixture",
                    observation="output",
                ),
            ),
            ResearchActionArtifact(action="stop", reason="Enough evidence"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="probe-only")
    result = engine.run_research(contract, 120)
    assert result[0].run.metric is None
    probe_id = result[0].artifact_ids['variant']
    assert 'probe-observation' in engine.graph.graph.nodes[probe_id]['evidence_summary']
    card = next(c for c in engine.experiment_memory._read() if c.variant_id == probe_id)
    assert 'probe-observation' in card.evidence[0]
    assert len(card.evidence[0]) <= 3000
    recalled = ResearchController(engine, contract).query(ContextQuery(kind='memory', ids=[card.card_id]))
    assert 'probe-observation' in json.dumps(recalled)
    assert (
        engine.project.incumbent_variant_id is None
        and engine.project.incumbent_metric is None
    )
    assert not any(
        e["kind"] == "iteration_finished"
        for e in engine.projects.events(engine.project, engine.session_id)
    )


def test_directed_retrieval_keeps_provenance_and_policy_limits():
    nodes = {k: {"title": k} for k in ["a", "b", "c", "d"]}
    edges = [
        {"source": "a", "target": "b", "edge_type": "lineage"},
        {"source": "c", "target": "b", "edge_type": "evidence"},
        {"source": "b", "target": "d", "edge_type": "related"},
    ]
    ancestors = trace_graph(
        nodes,
        edges,
        ["b"],
        direction="ancestors",
        edge_types=["lineage"],
        depth=2,
        limit=8,
    )
    assert [r["node_id"] for r in ancestors] == ["b", "a"]
    assert ancestors[1]["edge_trace"][0] == {
        "source": "a",
        "target": "b",
        "edge_type": "lineage",
        "direction": "ancestor",
    }
    descendants = trace_graph(
        nodes,
        edges,
        ["b"],
        direction="descendants",
        edge_types=["related"],
        depth=1,
        limit=2,
    )
    assert [r["node_id"] for r in descendants] == ["b", "d"]


def test_queries_cannot_read_private_files_or_unreferenced_artifacts(tmp_path):
    contract = make_contract(tmp_path)
    engine = GraphEvolve(tmp_path / "state", ScriptedLLM([]), project_id="scope")
    controller = ResearchController(engine, contract)
    foreign = engine.store.put("run", {"private": "another project"})
    for query in [
        ContextQuery(kind="file", path="../private/evaluate.py"),
        ContextQuery(kind="file", path=".git/config"),
        ContextQuery(kind="artifact", ids=[foreign]),
    ]:
        with pytest.raises(PermissionError):
            controller.query(query)
    # A model-written reason containing an unrelated ID must not grant access.
    controller.event(
        "research_action_started",
        {"action_id": "local", "action": "query", "reason": foreign},
    )
    with pytest.raises(PermissionError):
        controller.query(ContextQuery(kind="artifact", ids=[foreign]))
    with pytest.raises(ValueError, match="project"):
        controller.change_policy(ResearchPolicy(), "invented evidence", ["nonexistent"])


def test_optional_action_limit_counts_queries_and_recovers_policy(tmp_path):
    contract = make_contract(tmp_path)
    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="query",
                reason="read",
                query=ContextQuery(kind="file", path="public.txt"),
            )
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="limited")
    assert engine.run_research(contract, 120, max_iterations=1) == []
    assert engine.session.status == "completed"
    events = engine.projects.events(engine.project, engine.session_id)
    assert events[-1]["payload"]["reason"] == "action_limit"


def test_command_only_probe_can_succeed_without_a_source_edit(tmp_path):
    contract = make_contract(tmp_path)
    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Inspect input dimensions",
                candidates=[change("read data")],
                selected_index=0,
                probe=ProbeSpec(
                    requires_implementation=False,
                    command=[
                        sys.executable,
                        "-c",
                        "print('observed rows',len(open('public.txt').readlines()))",
                    ],
                    scope="public text fixture",
                    observation="Count available input rows",
                ),
            ),
            ResearchActionArtifact(action="stop", reason="Inspection complete"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="no-edit")
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and results[0].run.return_code == 0
    assert "observed rows 2" in results[0].run.stdout
    assert not (results[0].workspace / "solution.py").exists()
    assert engine.project.incumbent_metric is None


def test_failed_command_probe_returns_technical_evidence_to_decider(tmp_path):
    contract = make_contract(tmp_path)

    def stop_with_evidence(context):
        assert context["last_observation"]["run"]["return_code"] != 0
        assert context["last_observation"]["resume_mode"] == "technical"
        assert context["last_observation"]["action_error"] == "ProbeExecutionError"
        assert not context["memory"]["nodes"]
        return ResearchActionArtifact(
            action="stop", reason="Diagnostic needs a new design"
        )

    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Check assumption",
                candidates=[change("bad command")],
                selected_index=0,
                probe=ProbeSpec(
                    requires_implementation=False,
                    command=[
                        sys.executable,
                        "-c",
                        "raise ValueError('fixture failure')",
                    ],
                    scope="fixture",
                    observation="test",
                ),
            ),
            stop_with_evidence,
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="probe-error")
    results = engine.run_research(contract, 120)
    assert results[0].resume_mode == "technical"
    assert engine.project.incumbent_metric is None
    assert any(event['kind']=='research_action_finished' and event['payload']['status']=='error'
               for event in engine.projects.events(engine.project, engine.session_id))


def test_decision_tokens_count_once_and_api_wait_is_excluded(tmp_path, monkeypatch):
    from graphevolve.budget import TokenBudget

    clock = [1000.0]
    monkeypatch.setattr("graphevolve.orchestrator.active_monotonic", lambda: clock[0])
    contract = make_contract(tmp_path)

    class TimedLLM(ScriptedLLM):
        def complete(self, system, user, response_model):
            clock[0] += 100
            self.api_wait_seconds += 100
            self.token_budget.record({"prompt_tokens": 20, "completion_tokens": 0})
            return super().complete(system, user, response_model)

    llm = TimedLLM(
        [
            ResearchActionArtifact(
                action="query",
                reason="Inspect",
                query=ContextQuery(kind="file", path="public.txt"),
            ),
            ResearchActionArtifact(action="stop", reason="Done"),
        ]
    )
    llm.token_budget = TokenBudget(60)  # twenty tokens cost twenty equivalent seconds
    llm.resource_started = 1000.0
    llm.resource_limit_seconds = 35
    engine = GraphEvolve(tmp_path / "state", llm, project_id="clock")
    engine.run_research(contract, 35)
    finished = [
        e
        for e in engine.projects.events(engine.project, engine.session_id)
        if e["kind"] == "research_action_finished"
    ]
    assert len(llm.contexts) == 2 and len(finished) == 2
    assert llm.contexts[1]["remaining_seconds"] == 15
    snapshot = finished[-1]['payload']['resource_budget']
    assert snapshot['api_wait_seconds'] == 200
    assert snapshot['local_seconds'] == 0
    assert snapshot['composite_seconds'] == 40
    assert snapshot['tokens']['input_tokens'] == 40
    assert engine.session.status == "completed"


def test_implemented_probe_repairs_runtime_error_without_a_metric(tmp_path):
    contract = make_contract(tmp_path)

    class RepairLLM(ScriptedLLM):
        plans = 0

        def complete(self, system, user, response_model):
            if response_model is CodePlanArtifact:
                self.plans += 1
                broken = "raise ValueError('technical fixture')\n"
                if self.plans == 1:
                    return CodePlanArtifact(
                        summary="diagnostic",
                        expected_test="run",
                        edits=[
                            FileEdit(
                                operation="create",
                                path="solution.py",
                                new_text=broken,
                                purpose="fixture",
                            )
                        ],
                    )
                return CodePlanArtifact(
                    summary="repair diagnostic",
                    expected_test="run",
                    edits=[
                        FileEdit(
                            operation="replace",
                            path="solution.py",
                            old_text=broken,
                            new_text="print('repaired observation')\n",
                            purpose="fix error",
                        )
                    ],
                )
            if response_model is RecoveryArtifact:
                return RecoveryArtifact(
                    failure_class="execution",
                    diagnosis="technical error",
                    repair_directions=["correct the fixture"],
                    preserve_question=True,
                    return_to_reflection_reason="same question",
                )
            return super().complete(system, user, response_model)

    llm = RepairLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Test",
                candidates=[change("diagnostic")],
                selected_index=0,
                probe=ProbeSpec(
                    command=[sys.executable, "solution.py"],
                    scope="fixture",
                    observation="output",
                ),
            ),
            ResearchActionArtifact(action="stop", reason="Done"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="repair")
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and llm.plans == 2
    assert results[0].run.metric is None and results[0].run.return_code == 0
    assert "repaired observation" in results[0].run.stdout
    assert len(results[0].artifact_ids["repair"]) == 2
    assert engine.project.incumbent_metric is None


def test_policy_weights_change_advisory_order_and_context_is_bounded(tmp_path):
    from graphevolve.schemas import ValueWeights

    contract = make_contract(tmp_path)
    llm = ScriptedLLM([ResearchActionArtifact(action="stop", reason="context check")])
    engine = GraphEvolve(tmp_path / "state", llm, project_id="weights")
    controller = ResearchController(engine, contract)
    a = change("gain")
    a.expected_gain = 0.1
    a.information_gain = 0
    b = change("information")
    b.expected_gain = 0
    b.information_gain = 1
    engine.graph.attach_proposals(None, [a, b], 1)
    controller.change_policy(
        ResearchPolicy(weights=ValueWeights(alpha=1, beta=0)), "value gain", []
    )
    assert controller.context(100)["pending"][0]["change"]["title"] == "gain"
    controller.change_policy(
        ResearchPolicy(
            weights=ValueWeights(alpha=0, beta=1),
            context=ContextPolicy(
                method_limit=1, memory_limit=0, context_characters=16000
            ),
        ),
        "value information",
        [],
    )
    assert controller.context(100)["pending"][0]["change"]["title"] == "information"
    assert controller.context(100)["memory"]["nodes"] == []
    assert controller.decide(100).action == "stop"
    artifact = engine.store.recent("research_context", limit=1)[0]
    assert artifact["payload"]["characters"] <= 16000
    assert llm.contexts[0]["policy_version"] == controller.policy_id


def test_candidate_dispositions_and_execution_edges_are_real(tmp_path):
    from graphevolve.schemas import CandidateUpdate

    contract = make_contract(tmp_path)
    llm = ScriptedLLM([])
    engine = GraphEvolve(tmp_path / "state", llm, project_id="dispositions")
    controller = ResearchController(engine, contract)
    candidate_id, _ = engine.graph.attach_proposals(None, [change("alternative")], 1)[0]
    updates = [
        CandidateUpdate(
            candidate_id=candidate_id, status="paused", reason="wait for evidence"
        )
    ]
    llm.actions = [
        ResearchActionArtifact(
            action="adjust", reason="pause this branch", candidate_updates=updates
        )
    ]
    engine.run_research(contract, 120, max_iterations=1)
    assert engine.graph.graph.nodes[candidate_id]["status"] == "paused"
    assert engine.graph.frontier_changes() == []
    assert ResearchController(engine, contract).query(
        ContextQuery(kind="methods", ids=[candidate_id])
    )["nodes"]
    controller.update_candidates(
        [
            CandidateUpdate(
                candidate_id=candidate_id, status="active", reason="new evidence"
            )
        ]
    )
    assert engine.graph.frontier_changes()[0][0] == candidate_id
    with pytest.raises(ValueError, match="unexecuted"):
        controller.update_candidates(
            [
                CandidateUpdate(
                    candidate_id=candidate_id,
                    status="retired",
                    reason="test atomic validation",
                ),
                CandidateUpdate(
                    candidate_id="missing", status="paused", reason="invalid"
                ),
            ]
        )
    assert engine.graph.graph.nodes[candidate_id]["status"] == "proposed"
    engine.graph.graph.add_node("result", node_type="outcome", title="result")
    engine.graph.record_outcome(candidate_id, "result", "adopted")
    edges = controller.query(
        ContextQuery(
            kind="methods",
            ids=["result"],
            direction="ancestors",
            edge_types=["execution"],
        )
    )["nodes"]
    assert {row["node_id"] for row in edges} == {candidate_id, "result"}
    controller.update_candidates(
        [
            CandidateUpdate(
                candidate_id=candidate_id, status="retired", reason="Already evaluated"
            )
        ]
    )
    assert engine.graph.graph.nodes[candidate_id]["status"] == "retired"
    assert engine.graph.graph.has_edge(candidate_id, "result")
    assert engine.graph.graph.nodes["result"]["node_type"] == "outcome"
    with pytest.raises(ValueError, match="unexecuted"):
        controller.update_candidates(
            [
                CandidateUpdate(
                    candidate_id=candidate_id, status="active", reason="Invalid rerun"
                )
            ]
        )


def test_saved_policy_and_unfinished_intent_restore_without_reexecution(tmp_path):
    contract = make_contract(tmp_path)
    llm = ScriptedLLM([])
    root = tmp_path / "state"
    engine = GraphEvolve(root, llm, project_id="restore")
    controller = ResearchController(engine, contract)
    policy = ResearchPolicy(guidance="Inspect a stored alternative before expanding.")
    policy_id = controller.change_policy(policy, "test persistence", [])
    candidate_id, _ = engine.graph.attach_proposals(None, [change("saved")], 1)[0]
    controller.event(
        "research_action_started", {"action_id": "unfinished", "action": "query"}
    )
    restored = GraphEvolve(
        root, llm, project_id="restore", session_id=engine.session_id
    )
    recovered = ResearchController(restored, contract)
    assert recovered.policy_id == policy_id and recovered.policy == policy
    assert (
        recovered.last_observation["unfinished_actions"][0]["action_id"] == "unfinished"
    )
    assert (
        recovered.choose_change(
            ResearchActionArtifact(
                action="experiment",
                reason="Evaluate the stored candidate",
                candidate_id=candidate_id,
            )
        ).title
        == "saved"
    )
    assert (
        llm.contexts == []
    )  # Reading recovery state performs no hidden model/execution call.


def test_large_graph_context_preserves_nodes_edges_and_observation_references():
    from graphevolve.research_actions import _bounded

    edge = {
        "source": "parent",
        "target": "child",
        "edge_type": "lineage",
        "relation": "deepen",
        "direction": "ancestor",
    }
    graph = {
        "kind": "methods",
        "seeds": ["child"],
        "nodes": [
            {
                "node_id": "child",
                "card_id": "card-" + "a" * 32,
                "run_artifact_id": "run-" + "b" * 32,
                "evaluation_context": {"protocol_id": "c" * 64, "evaluation_end": "2025-03-31"},
                "parent_variant_id": "parent",
                "metric": 0.04,
                "edge_trace": [],
                "question": "test the added features " * 100,
                "method": {"components": {"a": "feature description " * 300}},
                "implementation_summary": "implementation detail " * 400,
            },
            {
                "node_id": "parent",
                "metric": 0.03,
                "edge_trace": [edge],
                "conclusion": "measured evidence " * 300,
            },
        ],
    }
    packed = _bounded(graph, 4500)
    assert "excerpt" not in packed
    assert len(json.dumps(packed, ensure_ascii=False)) <= 4500
    nodes = {n["node_id"]: n for n in packed["nodes"] if "node_id" in n}
    assert set(nodes) == {"parent", "child"}
    assert nodes["parent"]["edge_trace"] == [edge]
    assert nodes['child']['card_id'] == 'card-' + 'a' * 32
    assert nodes['child']['run_artifact_id'] == 'run-' + 'b' * 32
    assert nodes['child']['evaluation_context'] == graph['nodes'][0]['evaluation_context']
    assert (
        nodes["child"]["parent_variant_id"] == "parent"
        and nodes["child"]["metric"] == 0.04
    )
    obs = _bounded(
        {
            "artifact_ids": {"run": "run-id", "variant": "child"},
            "run": {"metric": 0.04, "stdout": "large output\n" * 2000},
        },
        1500,
    )
    assert obs["artifact_ids"] == {"run": "run-id", "variant": "child"}
    assert obs["run"]["metric"] == 0.04 and "excerpt" not in obs


def test_graph_packet_keeps_readable_parent_and_shared_conditions():
    from graphevolve.research_actions import pack_graph_context

    condition = {'protocol_id': 'x'*64, 'available_at': '2024-06-30', 'details': 'fixed protocol '*25}
    nodes = {key: {'parent_variant_id': 'parent' if key == 'child' else None,
        'metric': .04, 'evaluation_context': condition, 'title': key,
        'method': {'family': 'features', 'components': {'normalization':
            'per-date cross-sectional percentile rank; amplitude discarded',
            **{str(i): 'long component '*60 for i in range(4)}}},
        'implementation_summary': 'implementation '*500} for key in ['child', 'parent', 'diagnostic']}
    edges = [{'source': 'diagnostic', 'target': 'child', 'edge_type': 'evidence', 'relation': 'informed_by'},
             {'source': 'parent', 'target': 'child', 'edge_type': 'lineage', 'relation': 'deepen'}]
    traced = trace_graph(nodes, edges, ['child'], direction='ancestors',
        edge_types=['lineage', 'evidence'], depth=2, limit=3)
    assert [row['node_id'] for row in traced[:2]] == ['child', 'parent']
    packet = pack_graph_context({'kind': 'methods', 'seeds': ['child'], 'nodes': traced}, 4500)
    assert len(json.dumps(packet, ensure_ascii=False)) <= 4500
    assert [row['node_id'] for row in packet['nodes'][:2]] == ['child', 'parent']
    assert packet['nodes'][1]['edge_trace'][0]['source'] == 'parent'
    assert len(packet['conditions']) == 1
    for node in packet['nodes'][:2]:
        assert packet['conditions'][node['evaluation_context_ref']] == condition
        assert 'amplitude discarded' in node['method']['components']['normalization']
    tight = pack_graph_context({'kind': 'methods', 'seeds': ['child'], 'nodes': traced}, 2100)
    assert len(json.dumps(tight, ensure_ascii=False)) <= 2100
    parent = next(node for node in tight['nodes'] if node['node_id'] == 'parent')
    assert parent['metric'] == .04
    assert tight['conditions'][parent['evaluation_context_ref']] == condition
    assert parent['edge_trace'][0]['source'] == 'parent'


@pytest.mark.parametrize('use_task_context', [False, True])
def test_evidence_packing_keeps_complete_ids_scores_and_signed_blocks(use_task_context):
    from graphevolve.research_actions import pack_evidence_context

    current = {'protocol_id': 'p' * 64, 'available_at': '2025-06-01'}
    old = {**current, 'available_at': '2025-03-01'}
    versions = ['a' * 32, 'b' * 32, 'c' * 32]
    measurement = lambda v: {'measured_variant_id': v, 'run_id': v + '-run', 'metric': .1,
                             'evaluation_context': old, 'measurement_kind': 'forward_evaluation'}
    workspace = {'current_evaluation_context': current,
        'unmeasured_current_version_ids': versions,
        'versions': [{'variant_id': v, 'title': 'version', 'current_measurement': None,
                      'historical_measurements': [measurement(v)] * 3} for v in versions],
        'paired_effects': [{'reference_variant_id': versions[0], 'alternative_variant_id': v,
            'measurements': [{'status': 'paired', 'context': old, 'parent_run_id': 'run-a',
                'run_id': v + '-run', 'gain': .01, 'units': 20,
                'blocks': [{'block': 'first', 'gain': -.02}, {'block': 'second', 'gain': .04}],
                'mixed_block_signs': True}]} for v in versions[1:]]}
    packed = pack_evidence_context(workspace, 2500,
        current_context=current if use_task_context else None)
    assert len(json.dumps(packed, ensure_ascii=False)) <= 2500
    assert len(packed['versions']) == 3 and packed['paired_effects']
    assert '[truncated]' not in json.dumps(packed)
    if use_task_context:
        assert packed['current_evaluation_context_ref'] == 'Task.evaluation_context'
        assert 'current_evaluation_context' not in packed
    for edge in packed['paired_effects']:
        assert edge['reference_variant_id'] == versions[0]
        assert edge['alternative_variant_id'] in versions
        for row in edge['measurements']:
            assert row['gain'] == .01 and row['blocks'][0]['gain'] == -.02
            changes = packed['conditions'][row['evaluation_context_ref']]
            recovered = {**{key: value for key, value in current.items()
                            if key not in changes['removed_keys']}, **changes['overrides']}
            assert recovered == old
    assert workspace['versions'][0]['historical_measurements'][0]['evaluation_context'] == old
    tight = pack_evidence_context(workspace, 1500, current_context=current)
    assert len(json.dumps(tight, ensure_ascii=False)) <= 1500
    assert tight['paired_effects'][0]['measurements'][0]['gain'] == .01


def test_score_update_cannot_overwrite_external_pause(tmp_path):
    contract = make_contract(tmp_path)
    engine = GraphEvolve(tmp_path / "state", ScriptedLLM([]), project_id="pause")
    engine._ensure_project_session(contract)
    external = engine.projects.load_session(engine.project, engine.session_id)
    engine.projects.update_session(engine.project, external, status="paused")
    engine.projects.update_session(engine.project, engine.session, last_metric=0.1)
    saved = engine.projects.load_session(engine.project, engine.session_id)
    assert saved.status == "paused" and saved.last_metric == 0.1
    engine.projects.update_session(engine.project, engine.session, status="active")
    assert (
        engine.projects.load_session(engine.project, engine.session_id).status
        == "active"
    )


def test_repeat_declaration_attaches_once_and_execution_can_retire_alternatives(
    tmp_path,
):
    from graphevolve.schemas import CandidateUpdate

    contract = make_contract(tmp_path)
    selected = change("diagnostic")
    selected.repeat_reason = "Revisit after new evidence"
    llm = ScriptedLLM([])
    engine = GraphEvolve(tmp_path / "state", llm, project_id="single-registration")
    ResearchController(engine, contract)
    old_id, _ = engine.graph.attach_proposals(None, [change("alternative")], 1)[0]
    llm.actions = [
        ResearchActionArtifact(
            action="probe",
            reason="Investigate and clean up an obsolete branch",
            candidates=[selected],
            selected_index=0,
            candidate_updates=[
                CandidateUpdate(
                    candidate_id=old_id, status="retired", reason="Superseded"
                )
            ],
            probe=ProbeSpec(
                command=[sys.executable, "solution.py"],
                scope="fixture",
                observation="stdout",
            ),
        ),
        ResearchActionArtifact(action="stop", reason="Done"),
    ]
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and results[0].run.return_code == 0
    nodes = [
        n
        for _, n in engine.graph.graph.nodes(data=True)
        if n.get("node_type") == "proposal" and n.get("title") == "diagnostic"
    ]
    assert len(nodes) == 1 and nodes[0]["status"] == "probe_completed_outcome"
    assert engine.graph.graph.nodes[old_id]["status"] == "retired"
    assert (
        llm.contexts[1]["last_observation"]["candidate_updates"][0]["candidate_id"]
        == old_id
    )


def test_readonly_probe_needs_no_method_candidate(tmp_path):
    contract = make_contract(tmp_path)
    def stop_after_probe(context):
        assert context['working_variant_id'] is None
        assert 'schema checked' in context['last_observation']['run']['stdout']
        return ResearchActionArtifact(action="stop", reason="Done")

    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Inspect inputs before deciding on a method",
                probe=ProbeSpec(
                    requires_implementation=False,
                    command=[sys.executable, "-c", "print('schema checked')"],
                    scope="input inspection",
                    observation="What input schema is available?",
                ),
            ),
            stop_after_probe,
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="no-invented-method")
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and results[0].run.metric is None
    assert results[0].run.return_code == 0 and "schema checked" in results[0].run.stdout
    assert engine.project.incumbent_metric is None
    probe_id = results[0].artifact_ids['variant']
    assert not engine.graph.graph.nodes[probe_id]['code_changed']
    controller = ResearchController(engine, contract)
    for kind in ('methods', 'memory'):
        packet = controller.query(ContextQuery(kind=kind, ids=[probe_id]))
        row = option_graph_evidence(packet)['nodes'][0]
        assert row['record_kind'] == 'read_only_probe'
        assert row['code_changed'] is False
        assert 'recipe_variant_id' not in row
    engine.graph.graph.add_node('measured-recipe', node_type='outcome', result_kind='experiment', metric=.4)
    engine.graph.graph.nodes[probe_id]['parent_variant_id'] = 'measured-recipe'
    row = controller.query(ContextQuery(kind='memory', ids=[probe_id]))['nodes'][0]
    assert row['recipe_variant_id'] == 'measured-recipe'


def test_slate_excludes_probe_when_required_source_is_absent(tmp_path):
    contract = make_contract(tmp_path)
    contract.public_context['diagnostic_interface'] = {
        'command_prerequisites': {'--diagnostic': ['solution.py']}}
    seen = []

    class ChooseExperiment(ScriptedLLM):
        def complete(self, system, user, response_model):
            assert response_model is ResearchDecisionSelection
            seen.append(json.loads(user.split('Context:\n', 1)[1]))
            return ResearchDecisionSelection(option_id='option-2', reason='Implement first')

    engine = GraphEvolve(tmp_path/'state', ChooseExperiment([]), project_id='probe-prerequisite',
                         research_decision_mode='slate')
    controller = ResearchController(engine, contract)
    controller.context_id = engine.store.put('research_context', {})
    probe = ProbeSpec(requires_implementation=False, command=[sys.executable, 'tool.py', '--diagnostic'],
                      scope='Recipe diagnostic', observation='Inspect the existing recipe')
    slate = ResearchDecisionSlate(alternatives=[
        ResearchActionArtifact(action='probe', reason='Check the recipe', probe=probe),
        ResearchActionArtifact(action='experiment', reason='Create a recipe',
                               candidates=[change('first recipe')], selected_index=0)])
    assert controller.select_slate(slate, {}, 120).action == 'experiment'
    assert [row['option_id'] for row in seen[0]['options']]==['option-2']
    assert 'requires existing sources: solution.py' in seen[0]['excluded_options'][0]['reason']

    candidate = engine.projects.create_candidate(engine.project, engine.session, contract, None)
    (Path(candidate.workspace)/'solution.py').write_text('pass\n', encoding='utf8')
    engine.projects.checkpoint_candidate(engine.project, candidate, contract)
    controller.validate_probe_sources(probe, candidate.variant_id)


def test_invalid_pool_update_does_not_block_independent_readonly_probe(tmp_path):
    from graphevolve.schemas import CandidateUpdate

    contract = make_contract(tmp_path)
    llm = ScriptedLLM(
        [
            ResearchActionArtifact(
                action="probe",
                reason="Inspect current inputs",
                candidate_updates=[
                    CandidateUpdate(
                        candidate_id="unknown-node",
                        status="retired",
                        reason="Stale reference",
                    )
                ],
                probe=ProbeSpec(
                    requires_implementation=False,
                    command=[sys.executable, "-c", "print('checked')"],
                    scope="input schema",
                    observation="Confirm inputs",
                ),
            ),
            ResearchActionArtifact(action="stop", reason="Done"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="optional-bookkeeping")
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and results[0].run.return_code == 0
    warning = llm.contexts[1]["last_observation"]["candidate_updates"][0]
    assert warning["applied"] is False and warning["error"]
    assert "unknown-node" not in engine.graph.graph


def test_progress_reports_plateau_without_counting_probes_or_limiting_actions(tmp_path):
    contract = make_contract(tmp_path)
    engine = GraphEvolve(tmp_path / "state", ScriptedLLM([]), project_id="progress")
    controller = ResearchController(engine, contract)
    assert controller.context(120)["progress"]["experiments_since_best"] is None
    engine.project.incumbent_variant_id = "best"
    engine.project.incumbent_metric = 0.8
    for i in range(9):
        controller.event(
            "iteration_finished",
            {
                "iteration": i + 1,
                "variant_id": "best" if i == 2 else str(i),
                "metric": 0.8 if i == 2 else 0.7,
                "decision": "adopt" if i == 2 else "defer",
            },
        )
    controller.event("probe_finished", {"variant_id": "probe", "metric": 1.0})
    progress = controller.context(120)["progress"]
    assert progress["completed_experiments"] == 9
    assert progress["experiments_since_best"] == 6 and progress["best_iteration"] == 3
    assert len(progress["recent_results"]) == 6
    assert progress["recent_results"][0]["iteration"] == 4
    assert engine.session.status == "active"


def test_new_stage_keeps_recipe_search_history_without_mixing_scoreboards(tmp_path):
    from graphevolve.schemas import PathNode

    contract = make_contract(tmp_path)
    engine = GraphEvolve(tmp_path / 'state', ScriptedLLM([]), project_id='stage-history')
    controller = ResearchController(engine, contract)
    for identifier, source, kind in [('recipe', None, 'experiment'),
                                     ('remeasurement', 'recipe', 'experiment'),
                                     ('diagnostic', None, 'probe')]:
        engine.graph.add_node(PathNode(variant_id=identifier, title=identifier, iteration=1,
            measurement_source_variant_id=source, result_kind=kind, mutation_class='implementation',
            status='deferred', question='original hypothesis', evidence_summary='measured', metric=0.8,
            evaluation_context={'evaluation_end': '2024-06-30'}))
    progress = controller.progress()
    assert progress['completed_experiments'] == 0
    assert progress['project_recipe_experiments'] == 1
    assert progress['recent_recipe_experiments'][0]['recipe_variant_id'] == 'recipe'
    assert progress['recent_recipe_experiments'][0]['evaluation_context']['evaluation_end'] == '2024-06-30'
    engine.research_resource_context = lambda: {'shared_research_seconds_available': 1900}
    context = controller.context(300)
    assert context['current_research_allowance_seconds'] == 300
    assert context['resource_allocation']['shared_research_seconds_available'] == 1900
    assert 'remaining_research_seconds_shared_across_stages' not in context


@pytest.mark.parametrize('changed_conditions', [False, True])
def test_comparison_normal_entry_reuses_or_runs_frozen_versions(tmp_path, monkeypatch, changed_conditions):
    from graphevolve.memory import MemoryCard
    from graphevolve.schemas import (
        EvaluationEvidence,
        EvaluationUnit,
        PathNode,
        RunArtifact,
    )

    contract = make_contract(tmp_path).model_copy(update={'evaluation_context': {'protocol_id': 'current'}})
    evaluator = tmp_path / 'private' / 'evaluate.py'
    evaluator.write_text(
        "import json\njson.dump({'score':0.8,'_evidence':{'context':{'protocol_id':'current'},"
        "'metric_name':'score','units':[{'unit_id':'day','block':'period','value':0.8}]}},"
        "open('metrics.json','w'))\n", encoding='utf8')
    llm = ScriptedLLM([])
    engine = GraphEvolve(tmp_path / 'state', llm, project_id='comparison')
    controller = ResearchController(engine, contract)
    identifiers = []
    historical = {'protocol_id': 'old' if changed_conditions else 'current'}
    for score in (0.6, 0.7):
        candidate = engine.projects.create_candidate(engine.project, engine.session, contract, None)
        (tmp_path / candidate.workspace / 'solution.py').write_text(
            "open('predictions.csv','w').write('prediction')\n", encoding='utf8')
        engine.projects.checkpoint_candidate(engine.project, candidate, contract)
        engine.projects.record_candidate(engine.project, candidate, status='evaluated', metric=score)
        run = RunArtifact(command=contract.run_command, return_code=0, timed_out=False,
            wall_seconds=0, stdout='', stderr='', metric=score,
            evaluation_evidence=EvaluationEvidence(context=historical, metric_name='score',
                units=[EvaluationUnit(unit_id='day', block='period', value=score)]))
        run_id = engine.store.put('run', run)
        engine.graph.add_node(PathNode(variant_id=candidate.variant_id, iteration=1,
            title='measured code', mutation_class='implementation', question='comparison',
            evidence_summary='independent measurement', status='deferred', metric=score,
            evaluation_context=historical))
        engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
            variant_id=candidate.variant_id, question='comparison', conclusion='measured',
            relation='explore', decision='evidence', metric=score,
            evaluation_context=historical, run_artifact_id=run_id))
        identifiers.append(candidate.variant_id)

    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail('Frozen comparisons should reuse their existing Git commits')

    monkeypatch.setattr(engine.projects, 'checkpoint_candidate', unexpected_checkpoint)
    # A later feedback card for another window must not hide an exact-condition run.
    if not changed_conditions:
        shadow = run.model_copy(update={'evaluation_evidence': run.evaluation_evidence.model_copy(
            update={'context': {'protocol_id': 'different-window'}})})
        shadow_id = engine.store.put('forward_run', shadow)
        engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
            variant_id=identifiers[-1], question='Later feedback', conclusion='Another window',
            relation='forward_evaluation', decision='evidence', metric=run.metric,
            evaluation_context={'protocol_id': 'different-window'}, run_artifact_id=shadow_id))
    # The actual autonomous query must receive condition facts, without going through search().
    row = controller.query(ContextQuery(kind='memory', ids=[identifiers[0]]))['nodes'][0]
    assert row['condition_match'] is (not changed_conditions)
    llm.actions = [ResearchActionArtifact(action='compare', reason='Compare immutable alternatives',
        comparison_variant_ids=identifiers, decision_test={'question':'Which version to develop?',
        'current_choice':identifiers[0], 'outcome_actions':['Continue the better measured version']}),
        ResearchActionArtifact(action='stop', reason='Comparison inspected')]
    engine.run_research(contract, 120)
    observation = llm.contexts[-1]['last_observation']
    assert len(observation['measurements']) == 2
    assert all(row['reused_measurement'] is (not changed_conditions) for row in observation['measurements'])
    for row in observation['measurements']:
        source = engine.projects.get_candidate(engine.project, row['source_variant_id'])
        measured = engine.projects.get_candidate(engine.project, row['measured_variant_id'])
        assert measured.commit == source.commit
    if changed_conditions:
        altered = engine.projects.create_candidate(engine.project, engine.session, contract, identifiers[0])
        (Path(altered.workspace) / 'solution.py').write_text('raise RuntimeError()\n', encoding='utf8')
        with pytest.raises(ValueError, match='Frozen-code evaluation changed'):
            engine.projects.verify_frozen_candidate(altered, contract)
    assert observation['comparisons'][0]['status'] == 'paired'
    assert observation['comparisons'][0]['credit_scope'] == 'version_comparison'
    assert observation['comparisons'][0]['gain'] == pytest.approx(0 if changed_conditions else 0.1)
    assert observation['decision_test']['current_choice'] == identifiers[0]
    comparison_card = engine.experiment_memory.for_variant(
        'comparison:' + observation['comparison_artifact_id'])
    pair = comparison_card.comparison['pairs'][0]
    assert pair['context'] == contract.evaluation_context
    assert {key: pair[key] for key in observation['comparisons'][0]} == observation['comparisons'][0]
    assert len(comparison_card.evidence_parent_ids) == 2
    assert all(any(edge['source'] == card_id and edge['target'] == comparison_card.card_id
                   for edge in engine.experiment_memory.graph.edges)
               for card_id, card in engine.experiment_memory.graph.nodes.items()
               if card_id in comparison_card.evidence_card_ids)
    assert len(comparison_card.evidence_card_ids) == 2
    if not changed_conditions:
        assert shadow_id not in [engine.experiment_memory.graph.nodes[key]['run_artifact_id']
                                 for key in comparison_card.evidence_card_ids]
    assert all(engine.projects.get_candidate(engine.project, key).metric == score
               for key, score in zip(identifiers, (0.6, 0.7)))
    workspace_controller = ResearchController(engine, contract, identifiers[0])
    for seconds in (176.0, 736.0):
        engine.projects.append_event(engine.project, engine.session_id, 'research_action_finished',
            {'action': 'experiment', 'status': 'completed', 'resource_seconds': seconds})
    workspace = workspace_controller.evidence_workspace(
        {'nodes': [{'node_id': identifier} for identifier in identifiers]})
    costs = workspace['observed_action_costs']['experiment']
    assert costs['minimum_composite_seconds'] == 176
    assert costs['maximum_composite_seconds'] == 736
    assert costs['most_recent_composite_seconds'] == 736
    assert all(row['current_measurement'] is not None for row in workspace['versions'])
    if not changed_conditions:
        assert workspace['paired_effects'][0]['measurements'][0]['gain'] == pytest.approx(0.1)
        # A measured switch must use aligned runs, not the latest score from
        # another window. Exploration remains an autonomous valid choice.
        engine.research_resource_context = lambda: {'current_deployment': {'recipe_variant_id': identifiers[0]}}
        selected = ResearchActionArtifact(action='stop', reason='Use matched gain',
            selected_version_id=identifiers[1], selection_basis='measured_superiority')
        assert workspace_controller.deployment_evidence(selected, identifiers[1])['comparison']['gain'] == pytest.approx(.1)
        workspace_controller.contract = contract.model_copy(update={'evaluation_context': {'protocol_id': 'next'}})
        with pytest.raises(ValueError, match='no positive matched comparison'):
            workspace_controller.deployment_evidence(selected, identifiers[1])
        assert workspace_controller.deployment_evidence(
            selected.model_copy(update={'selection_basis': 'exploratory'}), identifiers[1])['recipe_changed']
        with pytest.raises(ValueError, match='recipe switch needs selection_basis'):
            workspace_controller.deployment_evidence(selected.model_copy(update={'selection_basis': None}), identifiers[1])
        for i in range(5):
            context = {'protocol_id': f'feedback-{i}'}
            feedback = run.model_copy(update={'evaluation_evidence': run.evaluation_evidence.model_copy(
                update={'context': context})})
            artifact = engine.store.put('forward_run', feedback)
            engine.experiment_memory.add(MemoryCard(task_id=contract.task_id, session_id=engine.session_id,
                variant_id=identifiers[0], question='Forward monitor', conclusion='Another window',
                relation='forward_evaluation', decision='evidence', metric=feedback.metric,
                evaluation_context=context, run_artifact_id=artifact))
        workspace_controller.parent = identifiers[1]
        bounded = workspace_controller.evidence_workspace({'nodes': [{'node_id': identifiers[1]}]})
        assert bounded['versions'][0]['variant_id'] == identifiers[0]  # deployed is always an anchor
        history = bounded['versions'][0]['historical_measurements']
        assert any(row['evaluation_context'] == historical for row in history)
        assert sum(row['measurement_kind'] == 'forward_evaluation' for row in history) == 1
        panel = workspace_controller.decision_evidence(bounded, identifiers[0])
        assert all(row['current_validation'] is None for row in panel['versions'])
        assert panel['paired_current_comparisons'] == []
    else:
        from graphevolve.research_actions import run_comparison

        measured = observation['measurements'][0]['measured_variant_id']
        alias_action = ResearchActionArtifact(action='compare', reason='Check recipe versus its measurement',
            comparison_variant_ids=[identifiers[0], measured])
        alias = run_comparison(engine, contract, alias_action, 'local-alias-check', controller.policy_id, lambda: 120)
        assert alias['comparison_status'] == 'same_recipe'
        assert alias['recipe_aliases'] == {identifiers[0]: identifiers[0], measured: identifiers[0]}
        assert len(alias['measurements']) == 1 and alias['measurements'][0]['reused_measurement']
        assert alias['comparisons'] == []
