import json
import sys

import pytest

from graphevolve.coding_tools import (
    CodingWorkspace,
    _project_coding_context,
    build_plan_with_tools,
)
from graphevolve.llm import LLMTransientError
from graphevolve.schemas import ChangeRequestArtifact, MutationClass, TaskContract
from graphevolve.workspace import WorkspaceManager


def test_coding_context_keeps_current_task_and_recent_turns():
    original = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]
    for i in range(8):
        args = json.dumps({"path": "solution.py", "content": "x" * 30_000})
        original.extend([{"role": "assistant", "tool_calls": [{"id": str(i), "function":
                          {"name": "edit_file", "arguments": args}}]},
                         {"role": "tool", "tool_call_id": str(i),
                          "content": "Error: failed edit" if i == 1 else "completed"}])
    assert _project_coding_context(original) is original
    projected = _project_coding_context(original, character_limit=200_000)
    assert projected[:2] == original[:2]
    assert "Error: failed edit" in projected[2]["content"]
    assert projected[-1] == original[-1]
    assert projected[-2] == original[-2]
    assert projected[3:] == original[-8:]
    assert len(json.dumps(projected)) < len(json.dumps(original)) * 0.6
    assert len(json.loads(original[2]["tool_calls"][0]["function"]["arguments"])["content"]) == 30_000


def test_coding_context_never_edits_unfinished_or_latest_tool_call():
    args = json.dumps({"path": "solution.py", "content": "x" * 5000})
    old = {"role": "assistant", "tool_calls": [{"id": "old", "function":
           {"name": "create_file", "arguments": args}}]}
    new = {"role": "assistant", "tool_calls": [{"id": "new", "function":
           {"name": "create_file", "arguments": args}}]}
    assert _project_coding_context([old, new]) == [old, new]
    messages = [old, {"role": "tool", "tool_call_id": "old", "content": "ok"}, new]
    assert _project_coding_context(messages) is messages


def _contract(tmp_path):
    return TaskContract(task_id="test", description="test", workspace_template=str(tmp_path),
                        allowed_data_paths=["train.csv"], run_command=[sys.executable, "solution.py"],
                        metric_name="score", editable_paths=["solution.py"],
                        protected_paths=["secret.txt"])


def _change():
    return ChangeRequestArtifact(title="change", mutation_class=MutationClass.IMPLEMENTATION,
                                 research_question="change one value", rationale="test")


@pytest.mark.parametrize('failure', ['transient', 'empty'])
def test_transient_coding_request_retries_without_losing_session(tmp_path, failure):
    (tmp_path / "solution.py").write_text("x = 1\n", encoding="utf-8")

    class FakeLLM:
        calls = 0

        def coding_tool_turn(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                if failure == 'empty':
                    return {'role': 'assistant', 'content': ' ', 'reasoning_content': 'Next edit'}
                raise LLMTransientError("connection failed")
            if self.calls == 2 and failure == 'empty':
                assert self.coding_tool_choice == 'required'
                assert messages[-2]['reasoning_content'] == 'Next edit'
            if self.calls == 3 and failure == 'empty':
                assert self.coding_tool_choice == 'auto'
            if self.calls == 2:
                return {"role": "assistant", "tool_calls": [{"id": "1", "function":
                        {"name": "read_file", "arguments": json.dumps({"path": "solution.py"})}}]}
            if self.calls == 3:
                return {"role": "assistant", "tool_calls": [{"id": "2", "function":
                        {"name": "edit_file", "arguments": json.dumps({"path": "solution.py", "old_string":
                         "x = 1", "new_string": "x = 2", "purpose": "fix"})}}]}
            return {"role": "assistant", "tool_calls": [{"id": "3", "function":
                    {"name": "finish", "arguments": json.dumps({"summary": "fix", "expected_test": "run"})}}]}

    agent = FakeLLM()
    plan = build_plan_with_tools(agent, tmp_path, _contract(tmp_path), _change(), lambda: None)
    assert agent.calls == 4
    assert plan.edits[0].new_text == "x = 2"


@pytest.mark.parametrize('edit_after_check', [False, True])
def test_plan_keeps_only_checks_for_current_edit_revision(tmp_path, edit_after_check, monkeypatch):
    monkeypatch.setenv('SAMPLE_SECRET_KEY', 'test-secret-value-12345')
    (tmp_path/'solution.py').write_text('x = 1\n', encoding='utf8')
    actions=[('read_file',{'path':'solution.py'}),
             ('edit_file',{'path':'solution.py','old_string':'x = 1','new_string':'x = 2','purpose':'change'}),
             ('run_command',{'command':[sys.executable,'-c',"print('checked-version-2 test-secret-value-12345')"]})]
    if edit_after_check:
        actions.append(('edit_file',{'path':'solution.py','old_string':'x = 2','new_string':'x = 3','purpose':'change again'}))
    actions.append(('finish',{'summary':'done','expected_test':'run'}))
    class FakeLLM:
        def coding_tool_turn(self,messages,tools):
            name,args=actions.pop(0)
            return {'role':'assistant','tool_calls':[{'id':str(len(actions)), 'function':{
                'name':name,'arguments':json.dumps(args)}}]}
    plan=build_plan_with_tools(FakeLLM(),tmp_path,_contract(tmp_path),_change(),lambda:None)
    if edit_after_check:
        assert not plan.execution_checks
    else:
        assert plan.execution_checks[0]['tool']=='run_command'
        assert 'checked-version-2' in plan.execution_checks[0]['result']
        assert 'test-secret-value-12345' not in plan.execution_checks[0]['result']
        assert '[REDACTED]' in plan.execution_checks[0]['result']


def test_tool_loop_reads_latest_edits_and_recovers_from_bad_match(tmp_path):
    (tmp_path / "solution.py").write_text("x = 1\nprint(x)\n", encoding="utf8")
    contract = _contract(tmp_path)
    change = _change()

    def call(name, args, number):
        return {"role": "assistant", "tool_calls": [{"id": str(number), "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]}

    class FakeToolLLM:
        def __init__(self):
            self.steps = [
                call("edit_file", {"path": "solution.py", "old_string": "x = 1", "new_string": "x = 2", "purpose": "change"}, 1),
                call("read_file", {"path": "solution.py"}, 2),
                call("edit_file", {"path": "solution.py", "old_string": "x = 1", "new_string": "x = 2", "purpose": "change"}, 3),
                call("edit_file", {"path": "solution.py", "old_string": "x = 2", "new_string": "x = 3", "purpose": "correct"}, 4),
                call("finish", {"summary": "change", "expected_test": "run"}, 5),
            ]

        def coding_tool_turn(self, messages, tools):
            if len(self.steps) == 4:
                assert "read the file" in messages[-1]["content"]
            return self.steps.pop(0)

    plan = build_plan_with_tools(FakeToolLLM(), tmp_path, contract, change, lambda: None)
    assert (tmp_path / "solution.py").read_text(encoding="utf8") == "x = 1\nprint(x)\n"
    WorkspaceManager(tmp_path / "runs").apply_plan(tmp_path, plan, contract, change)
    assert (tmp_path / "solution.py").read_text(encoding="utf8") == "x = 3\nprint(x)\n"


def test_tool_workspace_protects_data_and_checks_syntax(tmp_path):
    (tmp_path / "solution.py").write_text("x = 1\n", encoding="utf8")
    (tmp_path / "train.csv").write_text("x\n1\n", encoding="utf8")
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change())
    assert "x" in workspace.read("train.csv")
    try:
        workspace.edit("train.csv", "x", "y", "bad")
    except PermissionError:
        pass
    else:
        raise AssertionError("data file was editable")
    workspace.read("solution.py")
    workspace.edit("solution.py", "x = 1", "x = (")
    assert workspace.edits[-1].purpose == _change().title
    assert "Syntax check passed" not in workspace.check()


def test_default_support_file_read_can_continue_at_next_line(tmp_path):
    rows = [f"row_{i}" for i in range(1, 87)]
    (tmp_path / "train.csv").write_text("\n".join(rows), encoding="utf-8")
    (tmp_path / "solution.py").write_text("\n".join(rows), encoding="utf-8")
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change())
    first_page = workspace.read("train.csv")
    assert "80: row_80" in first_page and "81: row_81" not in first_page
    assert "offset=81, limit=80" in first_page
    assert "81: row_81" in workspace.read("train.csv", offset=81)
    assert "81: row_81" in workspace.read("train.csv", limit=100)
    assert "81: row_81" in workspace.read("solution.py")


def test_parent_snapshot_stays_original_during_repair(tmp_path):
    (tmp_path / "solution.py").write_text("value = 2\n", encoding="utf-8")
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change(),
                                parent_sources={"solution.py": "value = 1\n"})
    assert "value = 1" in workspace.read_parent("solution.py")
    assert "value = 2" in workspace.read("solution.py")
    workspace.edit("solution.py", "value = 2", "value = 3", "repair")
    assert "value = 1" in workspace.read_parent("solution.py")
    assert "value = 3" in workspace.read("solution.py")
    with pytest.raises(FileNotFoundError):
        workspace.read_parent("train.csv")


def test_declared_check_runs_staged_code_without_changing_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-only-secret")
    source = tmp_path / "solution.py"
    source.write_text("assert False\n", encoding="utf8")
    (tmp_path / "train.csv").write_text("original\n", encoding="utf8")
    contract = _contract(tmp_path)
    contract.test_command = [sys.executable, "solution.py"]
    workspace = CodingWorkspace(tmp_path, contract, _change())
    assert workspace.run_checks(lambda: None).startswith("Error: command failed")
    assert workspace._command_root.parent.parent == tmp_path.parent
    workspace.read("solution.py")
    workspace.edit("solution.py", "assert False", "assert True", "fix")
    assert "solution.py:1: assert True" in workspace.search_files("assert True")
    assert "exit 0" in workspace.run_checks(lambda: None)
    result = workspace.run_commands([[sys.executable, "-c", "import solution; print('diagnostic-ok')"]], lambda: None)
    assert "exit 0" in result and "diagnostic-ok" in result
    workspace.run_commands([[sys.executable, "-c", "open('diagnostic.txt','w').write('saved')"]], lambda: None)
    assert "saved" in workspace.read("diagnostic.txt")
    result = workspace.run_commands([[sys.executable, "-c", "print(open('diagnostic.txt').read())"]], lambda: None)
    assert "saved" in result
    result = workspace.run_commands([[sys.executable, "-c", "print('first-line'); print('x' * 9000); print('last-line')"]], lambda: None)
    assert "output truncated" in result and "full output available via read_file" in result
    assert 'first-line' in result and 'last-line' in result
    assert 'bytes omitted' in result and len(result) < 9000
    log_path = result.split("read_file: ", 1)[1].split("]", 1)[0]
    assert "first-line" in workspace.read(log_path, offset=1, limit=1)
    workspace.run_commands([[sys.executable, "-c", "open('train.csv','w').write('temporary')"]], lambda: None)
    assert "temporary" in workspace.read("train.csv")
    assert (tmp_path / "train.csv").read_text(encoding="utf8") == "original\n"
    result = workspace.run_commands([[sys.executable, "-c", "import os; print(os.getenv('LLM_API_KEY', 'not-set'))"]], lambda: None)
    assert "not-set" in result and "test-only-secret" not in result
    assert source.read_text(encoding="utf8") == "assert False\n"
    workspace.close()


def test_large_data_read_is_paginated_without_storing_full_file(tmp_path):
    (tmp_path / "train.csv").write_text("a" * 1_000_010 + "\nneedle\n", encoding="utf8")
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change())
    assert "2: needle" in workspace.read("train.csv", offset=2, limit=1)
    assert "train.csv" not in workspace.contents
    assert "2: needle" in workspace.search("train.csv", "needle")


def test_source_lookup_returns_bounded_context_and_current_patch_evidence(tmp_path):
    source = "def calculate():\n    value = 1\n    return value\n\ndef unrelated():\n    return 0\n"
    (tmp_path / "solution.py").write_text(source, encoding="utf8")
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change())
    found = workspace.search("solution.py", "value =", context=1)
    assert "1: def calculate():" in found and "3:     return value" in found
    assert "unrelated" not in found
    assert "No matches." == workspace.search("solution.py", "missing")
    with pytest.raises(PermissionError):
        workspace.search("secret.txt", "anything")
    first_page = workspace.read("solution.py", limit=2)
    assert "offset=3" in first_page and "return value" not in first_page
    workspace.edit("solution.py", "value = 1", "value = 2", "fix")
    with pytest.raises(ValueError, match="Nearby current code") as failure:
        workspace.edit("solution.py", "value = 1", "value = 3", "stale patch")
    assert "value = 2" in str(failure.value)
    assert workspace.contents["solution.py"].count("value = 2") == 1
    workspace.edit("solution.py", "value = 2", "value = 3", "corrected patch")
    assert "value = 3" in workspace.read("solution.py")


def test_command_result_does_not_echo_inline_program_and_keeps_failure(tmp_path):
    workspace = CodingWorkspace(tmp_path, _contract(tmp_path), _change())
    marker = "inline_source_must_not_be_repeated_" + "x" * 4000
    try:
        result = workspace.run_commands([[sys.executable, "-c", f"# {marker}\nprint('observed')"]], lambda: None)
        assert "exit 0" in result and "observed" in result
        assert marker not in result and len(result) < 300
        failed = workspace.run_commands([[sys.executable, "-c", "raise ValueError('actual-fault')"]], lambda: None)
        assert failed.startswith("Error: command failed") and "actual-fault" in failed
    finally:
        workspace.close()


def test_duplicate_reads_reference_available_evidence_and_refresh_after_edit(tmp_path):
    (tmp_path/'solution.py').write_text('value = 1\n', encoding='utf8')

    class FakeLLM:
        def __init__(self):
            self.step = 0
            self.original_read = None

        def coding_tool_turn(self, messages, tools):
            if self.step == 1:
                self.original_read = dict(messages[-1])
            if self.step == 2:
                assert 'unchanged from read tool_call_id=0' in messages[-1]['content']
                assert self.original_read in messages
            if self.step == 3:
                assert '1: value = 1' in messages[-1]['content']
                assert 'unchanged from' not in messages[-1]['content']
            if self.step == 5:
                assert '1: value = 2' in messages[-1]['content']
                assert 'unchanged from' not in messages[-1]['content']
                assert self.original_read in messages
            actions = [
                ('read_file', {'path': 'solution.py'}),
                ('read_file', {'path': 'solution.py'}),
                ('read_file', {'path': 'solution.py', 'refresh': True}),
                ('edit_file', {'path': 'solution.py', 'old_string': 'value = 1',
                               'new_string': 'value = 2', 'purpose': 'change'}),
                ('read_file', {'path': 'solution.py'}),
                ('finish', {'summary': 'done', 'expected_test': 'check'}),
            ]
            name, args = actions[self.step]
            message = {'role': 'assistant', 'tool_calls': [{'id': str(self.step),
                       'function': {'name': name, 'arguments': json.dumps(args)}}]}
            self.step += 1
            return message

    plan = build_plan_with_tools(FakeLLM(), tmp_path, _contract(tmp_path), _change(), lambda: None)
    assert plan.edits[0].new_text == 'value = 2'


def test_coding_loop_reports_ready_outputs_and_budget_without_reusing_stale_output(tmp_path):
    from graphevolve.budget import TokenBudget

    (tmp_path / 'solution.py').write_text('x = 1\n', encoding='utf8')
    contract = _contract(tmp_path).model_copy(update={'required_outputs': ['predictions.csv']})

    class FakeLLM:
        token_budget = TokenBudget()

        def __init__(self):
            self.step = 0
            self.token_budget.record({'prompt_tokens': 1000, 'completion_tokens': 100})

        def coding_tool_turn(self, messages, tools):
            if self.step == 3:
                assert 'Required outputs were produced' in messages[-1]['content']
                assert 'token-equivalent cost' in messages[-1]['content']
            if self.step == 4:
                assert 'Required outputs were produced' not in messages[-1]['content']
            actions = [
                ('read_file', {'path': 'solution.py'}),
                ('edit_file', {'path': 'solution.py', 'old_string': 'x = 1', 'new_string': 'x = 2', 'purpose': 'fix'}),
                ('run_command', {'command': [sys.executable, '-c', "open('predictions.csv','w').write('id,score\\na,1\\n')"]}),
                ('run_command', {'command': [sys.executable, '-c', "print('unchanged output')"]}),
                ('finish', {'summary': 'done', 'expected_test': 'run'}),
            ]
            name, args = actions[self.step]
            self.step += 1
            return {'role': 'assistant', 'tool_calls': [{'id': str(self.step), 'function': {
                'name': name, 'arguments': json.dumps(args)}}]}

    plan = build_plan_with_tools(FakeLLM(), tmp_path, contract, _change(), lambda: None)
    assert plan.edits[0].new_text == 'x = 2'


@pytest.mark.parametrize('changed_after_run', [False, 'edit', 'failure', 'independent'])
def test_delivery_reserve_submits_only_unchanged_output_producing_code(tmp_path, monkeypatch, changed_after_run):
    from graphevolve import coding_tools
    from graphevolve.budget import TokenBudget

    (tmp_path/'solution.py').write_text('x = 1\n', encoding='utf8')
    contract = _contract(tmp_path).model_copy(update={'required_outputs': ['predictions.csv']})
    monkeypatch.setattr(coding_tools, 'active_monotonic', lambda: 0.)

    class DeliveryLLM:
        def __init__(self):
            self.step = 0
            self.token_budget = TokenBudget()
            self.resource_limit_seconds = 1000
            self.resource_started = self.api_wait_seconds = 0.
            if changed_after_run == 'independent':
                self.request_remaining_seconds = lambda: 900
                self.request_input_tokens_remaining = lambda: 800000
                self.request_output_tokens_remaining = lambda: 40000

        def coding_tool_turn(self, messages, tools):
            if changed_after_run == 'independent' and self.step == 3:
                assert 'Local research time remaining: 900.0 seconds.' in messages[-1]['content']
                assert 'Input tokens remaining: 800,000.' in messages[-1]['content']
                assert 'Output tokens remaining: 40,000.' in messages[-1]['content']
                assert 'token-equivalent cost' not in messages[-1]['content']
            actions = [
                [('read_file', {'path': 'solution.py'})],
                [('edit_file', {'path': 'solution.py', 'old_string': 'x = 1', 'new_string': 'x = 2', 'purpose': 'fix'})],
                [('run_command', {'command': [sys.executable, '-c', "open('predictions.csv','w').write('id,score\\na,1\\n')"]})],
            ]
            if changed_after_run == 'edit':
                actions[2].append(('edit_file', {'path': 'solution.py', 'old_string': 'x = 2',
                                                'new_string': 'x = 3', 'purpose': 'new change'}))
            if changed_after_run == 'failure':
                actions[2].append(('run_command', {'command': [sys.executable, '-c', "raise ValueError('bad check')"]}))
            if changed_after_run:
                actions.append([('finish', {'summary': 'explicit finish after new edit', 'expected_test': 'run'})])
            assert self.step < len(actions), 'Ready implementation should be submitted without another API call'
            if self.step == 2:
                self.token_budget.record({'completion_tokens': 40000})  # 720 equivalent seconds.
            calls = actions[self.step]
            self.step += 1
            return {'role': 'assistant', 'tool_calls': [{'id': f'{self.step}-{i}', 'function':
                {'name': name, 'arguments': json.dumps(args)}} for i, (name, args) in enumerate(calls)]}

    llm = DeliveryLLM()
    plan = build_plan_with_tools(llm, tmp_path, contract, _change(), lambda: None)
    assert llm.step == (4 if changed_after_run else 3)
    assert len(plan.edits) == (2 if changed_after_run == 'edit' else 1)


def test_command_audit_records_duration_and_redacts_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-only-secret-value")
    (tmp_path / "solution.py").write_text("x = 1\n", encoding="utf8")

    class FakeLLM:
        log_path = tmp_path / "llm_calls.jsonl"
        api_key_env = "LLM_API_KEY"
        def __init__(self):
            self.calls = [
                ("run_command", {"command": [sys.executable, "-c", "print('test-only-secret-value')"]}),
                ("read_file", {"path": "solution.py"}),
                ("edit_file", {"path": "solution.py", "old_string": "x = 1", "new_string": "x = 2", "purpose": "change"}),
                ("finish", {"summary": "done", "expected_test": "run"}),
            ]

        def coding_tool_turn(self, messages, tools):
            name, args = self.calls.pop(0)
            return {"role": "assistant", "tool_calls": [{"id": name, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}

    build_plan_with_tools(FakeLLM(), tmp_path, _contract(tmp_path), _change(), lambda: None)
    text = (tmp_path / "coding_tools.jsonl").read_text(encoding="utf8")
    event = json.loads(text.splitlines()[0])
    assert event["elapsed_seconds"] >= 0 and event["command"][-1] == "print('[REDACTED]')"
    assert "test-only-secret-value" not in text


def test_read_and_edit_turns_are_not_counted_as_repair_limit(tmp_path):
    (tmp_path / "solution.py").write_text("x = 1\n", encoding="utf8")
    contract = _contract(tmp_path)
    contract.max_repair_steps = 2

    class FakeLLM:
        def __init__(self):
            self.calls = [("check", {})] * 3 + [
                ("read_file", {"path": "solution.py"}),
                ("edit_file", {"path": "solution.py", "old_string": "x = 1", "new_string": "x = 2", "purpose": "change"}),
                ("finish", {"summary": "done", "expected_test": "run"}),
            ]

        def coding_tool_turn(self, messages, tools):
            name, args = self.calls.pop(0)
            return {"role": "assistant", "tool_calls": [{"id": name, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}

    plan = build_plan_with_tools(FakeLLM(), tmp_path, contract, _change(), lambda: None)
    assert plan.edits[0].new_text == "x = 2"
