import json

from graphevolve.agents import (
    ImplementationReviewAgent,
    _review_dependencies,
    _review_packets,
)
from graphevolve.schemas import (
    ChangeRequestArtifact,
    CodePlanArtifact,
    FileEdit,
    ImplementationReviewArtifact,
    MutationClass,
    TaskContract,
)


def test_actual_unified_diff_attaches_correct_files_and_source_versions():
    diff = ('--- a/first.py\n+++ b/first.py\n@@ -1 +1 @@\n-before = 1\n+after = 2\n'
            '--- a/second.py\n+++ b/second.py\n@@ -1 +1 @@\n-old = 3\n+new = 4\n')
    current = [{'path': 'first.py', 'content': 'after = 2\n'}, {'path': 'second.py', 'content': 'new = 4\n'}]
    parent = [{'path': 'first.py', 'content': 'before = 1\n'}, {'path': 'second.py', 'content': 'old = 3\n'}]
    segments = [s for packet in _review_packets(diff, current, parent) for s in packet['segments']]
    assert {s['path'] for s in segments} == {'first.py', 'second.py'}
    for segment in segments:
        evidence = {r['version']: r['excerpt'] for r in segment['nearby_evidence']}
        expected = 'after = 2' if segment['path'] == 'first.py' else 'new = 4'
        previous = 'before = 1' if segment['path'] == 'first.py' else 'old = 3'
        assert expected in evidence['current'] and previous in evidence['parent']


def test_repair_review_uses_delta_current_bindings_and_previous_implementation(tmp_path):
    requests = []
    systems = []

    class CaptureLLM:
        supports_implementation_review = True

        def complete(self, system, user, response_model):
            systems.append(system)
            requests.append(json.loads(user.split('Context:\n', 1)[1]))
            return ImplementationReviewArtifact(passed=True, decision='pass', summary='fixed')

    contract = TaskContract(task_id='test', description='test', workspace_template=str(tmp_path),
                            allowed_data_paths=[], run_command=['python', 'solution.py'], metric_name='score')
    change = ChangeRequestArtifact(title='test', mutation_class=MutationClass.IMPLEMENTATION,
                                    research_question='same comparison', rationale='test')
    plan = CodePlanArtifact(summary='repair', expected_test='check', edits=[
        FileEdit(operation='replace', path='solution.py', old_text='fit = train', new_text='fit = train[mask]',
                 purpose='preserve validation separation')])
    plan.execution_checks = [{'tool':'run_command','edit_count':1,'result':'exit 0\nchecked current mask'}]
    delta = '--- a/solution.py\n+++ b/solution.py\n@@ -2 +2 @@\n-fit = train\n+fit = train[mask]\n'
    cumulative = '--- a/solution.py\n+++ b/solution.py\n@@ -0,0 +1,10000 @@\n' + '+unrelated = 0\n' * 10000
    source = 'mask = dates < cutoff\nfit = train[mask]\n'
    previous = ImplementationReviewArtifact(passed=False, summary='filter rows', issues=['fit ignores mask'])
    ImplementationReviewAgent(CaptureLLM()).review(
        contract, change, plan, cumulative, [{'path': 'solution.py', 'content': source}],
        previous_review=previous, repair_diff=delta,
        parent_context=[{'path': 'solution.py', 'content': ''}],
        repair_parent_context=[{'path': 'solution.py', 'content': 'mask = dates < cutoff\nfit = train\n'}])
    assert len(requests) == 1
    request = requests[0]
    assert json.loads(systems[0].split('Task contract:\n', 1)[1]) == contract.llm_context()
    assert 'contract' not in request
    assert request['review_scope'] == 'repair_delta'
    assert 'unrelated = 0' not in json.dumps(request)
    assert 'mask = dates < cutoff' in json.dumps(request['referenced_bindings'])
    assert request['previous_review']['issues'] == previous.issues
    assert request['plan']['execution_checks']==plan.execution_checks
    evidence = request['review_segment']['segments'][0]['nearby_evidence']
    assert 'fit = train[mask]' in evidence[0]['excerpt']
    assert 'fit = train[mask]' not in evidence[1]['excerpt']


def test_review_working_set_does_not_grow_with_unchanged_file():
    diff = 'diff --git a/solution.py b/solution.py\n@@ -2 +2 @@\n-    return 1\n+    return 2\n'
    source = 'def score():\n    return 2\n'
    def render(text):
        return json.dumps(_review_packets(diff, [{'path': 'solution.py', 'content': text}], []))
    small = render(source)
    large = render(source + '\n# unchanged\n' * 20000)
    assert len(large) < len(small) + 2000
    assert '+    return 2' in large
    assert '-    return 1' in large


def test_review_retrieves_only_referenced_unchanged_definitions_with_bounded_size():
    helper = 'def session_lag(frame, periods):\n    return frame.shift(periods)\n'
    unrelated = '\n'.join(f'def unused_{i}():\n    return {i}' for i in range(1000))
    sources = [{'path': 'components.py', 'content': helper + unrelated},
               {'path': 'solution.py', 'content': 'def main():\n    return 1\n'},
               {'path': 'nested\\changed.py', 'content': helper}]
    dependencies = _review_dependencies('+x = fc.session_lag(frame, 2)\n+main()', sources,
                                         {'solution.py', 'nested/changed.py'})
    assert len(dependencies) == 1
    assert dependencies[0]['path'] == 'components.py'
    assert dependencies[0]['code'] == helper.rstrip()
    large = [{'path': 'components.py', 'content': '\n'.join(
        f'def helper_{i}():\n    return ' + repr('x' * 900) for i in range(20))}]
    selected = _review_dependencies(' '.join(f'helper_{i}' for i in range(20)), large, set())
    assert sum(len(row['code']) for row in selected) <= 8000
    assert len(selected) < 20


def test_large_added_source_is_fully_covered_in_bounded_review_batches():
    lines = [f'+value_{i} = {i}\n' for i in range(3000)]
    diff = 'diff --git a/solution.py b/solution.py\n@@ -0,0 +1,3000 @@\n' + ''.join(lines)
    packets = _review_packets(diff, [], [])
    covered = ''.join(segment['diff'] for packet in packets for segment in packet['segments'])
    assert all(line in covered for line in lines)
    assert all(len(json.dumps(packet)) < 30000 for packet in packets)
