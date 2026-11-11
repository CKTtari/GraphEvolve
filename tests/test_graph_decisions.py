"""Regression coverage for provenance and the decision score's reference."""
import pytest

from graphevolve.agents import (
    AssessAgent,
    ChooseAgent,
    _compact_state,
    _context,
    _research_view,
)
from graphevolve.orchestrator import _selection_view
from graphevolve.path_graph import ExperimentPathGraph
from graphevolve.schemas import (
    AssessmentArtifact,
    CandidatePath,
    ChangeRequestArtifact,
    MethodDescriptor,
    MutationClass,
    PathNode,
    ResearchPlanArtifact,
    ResearchState,
    RunArtifact,
    TaskContract,
)


def outcome(identifier, parent=None, evidence=(), metric=0.1, **kwargs):
    return PathNode(variant_id=identifier, parent_variant_id=parent, evidence_parent_ids=list(evidence),
                    title=identifier, mutation_class=MutationClass.IMPLEMENTATION, question='test',
                    evidence_summary='measured', status='adopted', metric=metric, **kwargs)


def test_citing_parent_preserves_code_lineage_after_reload(tmp_path):
    graph = ExperimentPathGraph(tmp_path/'graph.json')
    graph.add_node(outcome('parent'))
    graph.add_node(outcome('child', 'parent', ['parent']))
    graph = ExperimentPathGraph(tmp_path/'graph.json')
    edge = graph.graph.edges['parent','child']
    assert edge['edge_type'] == 'lineage'
    assert edge['cited_as_evidence']
    assert ('parent','path_history') in {(r['node_id'],r['context_role']) for r in graph.context_for('child','test')}
    for corrupt_role in ('evidence','related','missing'):
        if corrupt_role=='missing':
            graph.graph.remove_edge('parent','child')
        else:
            graph.graph.edges['parent','child'].update(edge_type=corrupt_role,relation='informed_by')
        graph._save()
        graph=ExperimentPathGraph(tmp_path/'graph.json')
        assert graph.graph.edges['parent','child']['edge_type']=='lineage'


def test_evidence_and_similarity_are_not_code_ancestors(tmp_path):
    graph = ExperimentPathGraph(tmp_path/'graph.json')
    graph.add_node(outcome('parent'))
    graph.add_node(outcome('branch', 'parent'))
    graph.add_node(outcome('cited', metric=0.2))
    graph.add_node(outcome('active', 'parent', ['cited']))
    graph.graph.add_edge('branch','active',edge_type='related',relation='same_family')
    graph.graph.add_node('proposal',node_type='proposal',title='future option')
    graph.graph.add_edge('active','proposal',edge_type='evidence',relation='informed_by')
    rows=graph.context_for('active','test')
    ancestors={r['node_id'] for r in rows if r['context_role']=='path_history'}
    assert ancestors == {'parent'}
    assert any(r['node_id']=='cited' and r['context_role']=='evidence_source' for r in rows)
    assert any(r['node_id']=='active' and r['context_role']=='active_method' for r in rows)
    assert any(r['node_id']=='proposal' and r['context_role']=='informed_alternative' for r in rows)
    # Repeated task vocabulary must not evict the current method from its own context.
    assert graph.context_for('active','branch '*1000,limit=1)[0]['node_id']=='active'


@pytest.mark.parametrize('maximize,parent,best,result', [(True,.01,.1,.03),(False,.5,.2,.4)])
def test_historical_gain_over_weak_parent_is_not_gain_over_best(tmp_path,maximize,parent,best,result):
    graph=ExperimentPathGraph(tmp_path/'graph.json')
    context={'protocol_id':'same'}
    method=MethodDescriptor(family='f',components={'features':'a'},changed_factors=['change'])
    graph.add_node(outcome('parent',metric=parent,evaluation_context=context))
    graph.add_node(outcome('best',metric=best,evaluation_context=context))
    graph.add_node(outcome('trial','parent',metric=result,evaluation_context=context,method=method,
                           comparison={'status':'paired','gain':abs(result-parent)}))
    candidate=CandidatePath(variant_id='proposal',parent_variant_id='parent',title='retest',relation='explore',
        expected_gain=.005,information_gain=.5,estimated_seconds=10,failure_risk=0,method=method,
        evaluation_context=context)
    assert graph.calibrate(candidate,maximize).expected_gain < candidate.expected_gain


def test_selector_does_not_spend_alternative_slots_on_already_selected_rows():
    rows=[{'index':i,'priority':100-i,'candidate':{'expected_gain':int(i==8),'information_gain':int(i==7)},
           'graph_signal':{'feasible':True,'semantic_novelty':1 if i==0 else .9 if i==9 else 0}}
          for i in range(10)]
    chosen={r['index'] for r in _selection_view(rows)}
    assert {0,1,2,7,8,9} == chosen


def test_context_deduplicates_method_details_without_losing_card_evidence():
    summary='actual implementation'
    row={'node_id':'v','variant_id':'v','node_type':'outcome','implementation_summary':summary,
         'wall_seconds':30,'resource_seconds':400,
         'method':{'family':'test','components':{'feature':'raw'}},
         'comparison':{'status':'paired','gain':.1,'blocks':[{'block':'period','gain':.1}]}}
    state=_compact_state({'graph_context':[row],'method_pool':[row],
                          'memory_context':[{'variant_id':'v','card_id':'card','conclusion':'measured gain',
                                             'implementation_summary':summary,'comparison':row['comparison'],
                                             'edge_trace':[{'source':'p','target':'v'}]}]})
    assert not state['method_pool']
    assert state['graph_context'][0]['implementation_summary']==summary
    assert state['graph_context'][0]['wall_seconds']==30
    assert state['graph_context'][0]['resource_seconds']==400
    assert state['memory_context'][0]['conclusion']=='measured gain'
    assert state['memory_context'][0]['edge_trace']
    assert 'implementation_summary' not in state['memory_context'][0]
    assert state['memory_context'][0]['method_reference']=='v'
    assert state['graph_context'][0]['comparison']['blocks']==row['comparison']['blocks']
    assert 'comparison' not in state['memory_context'][0]
    assert state['memory_context'][0]['comparison_reference']=='v'


def test_research_context_preserves_complete_contract_when_neighborhood_is_large(tmp_path):
    import json

    contract=TaskContract(task_id='test',description='public task fact. '*210+'KEEP_FINAL_CONSTRAINT',
                          workspace_template=str(tmp_path),allowed_data_paths=[],
                          run_command=['python','solution.py'],metric_name='score')
    state={'graph_context':[{'node_id':str(i),'title':'history '*500,
                             'implementation_summary':'implementation '*200} for i in range(12)]}
    prompt=_context('compare',context_limit=12000,contract=contract,state=state)
    payload=json.loads(prompt.split('Context:\n',1)[1])
    assert payload['contract']==contract.llm_context()
    assert len(prompt)<12200
    small=_context('compare',context_limit=12000,contract=contract,state={'graph_context':[]})
    assert small.split('"state":',1)[0]==prompt.split('"state":',1)[0]
    from graphevolve.agents import SourceContextTooLarge
    with pytest.raises(SourceContextTooLarge):
        _context('compare',context_limit=500,contract=contract)


def test_assessment_scopes_evidence_to_selected_method_and_keeps_directed_trace(tmp_path):
    import json

    calls=[]
    class Capture:
        def complete(self,system,user,response_model):
            calls.append(json.loads(user.split('Context:\n',1)[1]))
            return AssessmentArtifact(decision='adopt',reason='measured improvement')
    contract=TaskContract(task_id='test',description='score task',workspace_template=str(tmp_path),
                          allowed_data_paths=[],run_command=['python','solution.py'],metric_name='score')
    selected={'node_id':'parent','variant_id':'parent','node_type':'outcome','metric':.1,
              'edge_trace':[{'source':'older','target':'parent','edge_type':'lineage','relation':'deepen'}]}
    state=ResearchState(task_id='test',iteration=4,remaining_seconds=100,best_metric=.2,
                        incumbent_metric=.2,incumbent_variant_id='best',
                        graph_context=[selected,{'node_id':'unrelated','title':'unrelated speculative idea'}],
                        method_pool=[{'node_id':'best','variant_id':'best','node_type':'outcome','metric':.2},
                                     {'node_id':'pending','node_type':'proposal','title':'unrelated pending idea'}],
                        memory_context=[{'variant_id':'parent','conclusion':'parent measured finding'},
                                        {'variant_id':'unrelated','conclusion':'irrelevant history'}])
    change=ChangeRequestArtifact(title='selected',mutation_class=MutationClass.IMPLEMENTATION,
                                 research_question='improves?',rationale='compare',parent_variant_id='parent')
    run=RunArtifact(command=['python','solution.py'],return_code=0,timed_out=False,wall_seconds=1,
                    metric=.3,metrics={'score':.3},stdout='',stderr='')
    AssessAgent(Capture()).assess(contract,state,change,run)
    packet=calls[0]
    assert {r['node_id'] for r in packet['state']['graph_context']}=={'parent','best'}
    assert packet['state']['graph_context'][0]['edge_trace'][0]['source']=='older'
    assert packet['state']['memory_context'][0]['conclusion']=='parent measured finding'
    assert not packet['state']['method_pool']
    assert 'unrelated speculative idea' not in json.dumps(packet)
    assert packet['run']['metric']==.3
    assert len(state.graph_context)==2 and len(state.method_pool)==2


def test_joint_planning_schema_requires_method_metadata():
    from graphevolve.llm import _generation_schema

    schema=_generation_schema(ResearchPlanArtifact)
    assert 'method' in schema['$defs']['ChangeRequestArtifact']['required']
    assert {'family','components','changed_factors'} <= set(schema['$defs']['MethodDescriptor']['required'])
    assert list(schema['properties'])==['proposals','hypothesis']


def test_research_view_separates_measured_implementation_from_speculative_agenda():
    state=ResearchState(task_id='t',iteration=4,remaining_seconds=100,
        incumbent_variant_id='v',graph_context=[{
            'node_id':'v','variant_id':'v','node_type':'outcome','metric':.1,
            'implementation_summary':'Actual code emits rank only.',
            'method':{'family':'f','components':{'representation':'raw and rank (old proposal)'}},
            'evidence_summary':'Adding columns proves breadth is harmful.',
            'edge_trace':[{'source':'parent','target':'v','edge_type':'lineage'}]}],
        method_pool=[{'node_id':'pending','node_type':'proposal','status':'ranked','title':'Try alternative',
                      'method':{'family':'other','components':{'transform':'different'}}}],
        memory_context=[{'variant_id':'v','conclusion':'Maybe redundancy matters.',
                         'edge_trace':[{'source':'older','target':'v','edge_type':'evidence'}]}])
    packet=_research_view(state)
    assert packet['measured_methods'][0]['implementation_summary']=='Actual code emits rank only.'
    assert packet['measured_methods'][0]['edge_trace'][0]['source']=='parent'
    assert 'old proposal' not in str(packet['measured_methods'])
    assert 'proves breadth' not in str(packet)
    assert packet['pending_methods_unmeasured'][0]['node_id']=='pending'
    assert packet['memory_interpretations'][0]['conclusion']=='Maybe redundancy matters.'
    assert packet['memory_interpretations'][0]['edge_trace'][0]['edge_type']=='evidence'
    assert state.graph_context[0]['method']['components']


def test_research_view_keeps_memory_only_failed_sibling_and_excludes_closed_proposals():
    state=ResearchState(task_id='t',iteration=4,remaining_seconds=100,
        memory_context=[{'card_id':'c','variant_id':'losing','metric':.05,
            'implementation_summary':'Added channels but retained rank-only outputs.',
            'memory_graph_trace':{'path':[{'large':'not needed '*1000}],
                                  'edges':[{'source':'parent','target':'losing','edge_type':'lineage'}]}}],
        graph_context=[{'node_id':'done','node_type':'proposal','status':'adopted_outcome'},
                       {'node_id':'rejected','node_type':'proposal','status':'replan_rejected'}],
        method_pool=[{'node_id':'pending','node_type':'proposal','status':'ranked'}])
    packet=_research_view(state)
    assert packet['measured_methods'][0]['variant_id']=='losing'
    assert packet['measured_methods'][0]['metric']==.05
    assert [x['node_id'] for x in packet['pending_methods_unmeasured']]==['pending']
    assert packet['memory_interpretations'][0]['edge_trace'][0]['target']=='losing'
    assert 'not needed' not in str(packet)


def test_selector_preserves_candidate_reasoning_and_original_indices(tmp_path):
    import json

    from graphevolve.schemas import CandidateSelectionArtifact, HypothesisArtifact

    calls=[]
    class Capture:
        def complete(self,system,user,response_model):
            calls.append(json.loads(user.split('Context:\n',1)[1]))
            return CandidateSelectionArtifact(selected_index=7,reason='independent judgment')
    rows=[{'index':7,'priority':.9,'graph_signal':{'semantic_novelty':1},'candidate':{
        'title':'complete method','rationale':'highest information, run first',
        'expected_gain':0,'information_gain':.95,'estimated_seconds':200,'failure_risk':.2,
        'method':{'family':'f','components':{'model':'test'}}}}]
    state=ResearchState(task_id='t',iteration=1,remaining_seconds=3600)
    contract=TaskContract(task_id='t',description='generic',workspace_template=str(tmp_path),
        allowed_data_paths=[],run_command=['python','solution.py'],metric_name='score')
    hypothesis=HypothesisArtifact(observation='no results',hypothesis='unknown',evidence_needed=[],
        comparison_plan='one experiment',adoption_condition='score',fallback_condition='retain best')
    agent=ChooseAgent(Capture())
    for current in (state,state.model_copy(update={'best_metric':0.0})):
        assert agent.select(contract,current,hypothesis,rows).selected_index==7
        selected=calls[-1]['ranked_candidates'][0]
        assert selected['index']==7
        assert selected['rationale']==rows[0]['candidate']['rationale']
        assert selected['information_gain']==.95
        assert selected['priority']==.9
        assert selected['method']==rows[0]['candidate']['method']
    assert rows[0]['candidate']['information_gain']==.95
