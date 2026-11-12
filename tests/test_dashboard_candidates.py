"""Dashboard reconstruction of the candidates actually visible at decision time."""
from graphevolve.dashboard import decision_candidates, write_dashboard


def test_autonomous_candidates_include_history_and_new_choices(tmp_path):
    payload = {
        'events': [
            {'kind': 'iteration_finished', 'payload': {'iteration': 1}},
            {'kind': 'research_context', 'payload': {'artifact_id': 'ctx'}},
            {'kind': 'research_action_started', 'payload': {'action_id': 'act', 'action': 'experiment', 'action_index': 3}},
        ],
        'artifacts': [
            {'id': 'ctx', 'payload': {'context': {'pending': [
                {'candidate_id': 'old1', 'advisory_priority': 0.2, 'change': {'title': 'old one'}},
                {'candidate_id': 'old2', 'advisory_priority': 0.1, 'change': {'title': 'old two'}},
            ]}}},
            {'id': 'act', 'payload': {'decision': {'candidates': [{'title': f'new {i}'} for i in range(3)],
                                                 'selected_index': 1, 'reason': 'Compare alternatives'}}},
        ],
    }
    decisions = decision_candidates(payload)
    assert decisions[0]['iteration'] == 2
    rows = decisions[0]['rows']
    assert len(rows) == 5 and sum(row['selected'] for row in rows) == 1
    assert next(row for row in rows if row['selected'])['candidate']['title'] == 'new 1'
    assert all(row['priority'] is None for row in rows if row['source'] == '本次新增')
    # A later action selects one of the historical candidates, generating none.
    payload['artifacts'][1]['payload']['decision'] = {'candidate_id': 'old2', 'reason': 'Reuse evidence'}
    rows = decision_candidates(payload)[0]['rows']
    assert len(rows) == 2 and next(row for row in rows if row['selected'])['candidate_id'] == 'old2'
    html = write_dashboard(tmp_path / 'view.html', payload).read_text(encoding='utf8')
    assert '研究决策候选与选择' in html and 'LLM 未返回完整排序' in html
    assert '至少4个候选的比较要求' not in html


def test_omitted_context_rows_are_not_counted_as_candidates():
    payload = {
        'events': [
            {'kind': 'research_context', 'payload': {'artifact_id': 'ctx'}},
            {'kind': 'research_action_started', 'payload': {'action_id': 'act', 'action': 'experiment'}},
        ],
        'artifacts': [
            {'id': 'ctx', 'payload': {'context': {'pending': [{'omitted': 5, 'node_ids': ['specific-id']}]}}},
            {'id': 'act', 'payload': {'decision': {'candidate_id': 'specific-id'}}},
        ],
    }
    decision = decision_candidates(payload)[0]
    assert decision['omitted'] == 5 and len(decision['rows']) == 1
    assert decision['rows'][0]['selected'] and decision['rows'][0]['source'] == '按 ID 选择'
