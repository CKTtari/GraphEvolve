import json
import sys

from graphevolve.coding_tools import (
    CodingWorkspace,
    build_plan_with_tools,
)
from graphevolve.schemas import ChangeRequestArtifact, MutationClass, TaskContract
from graphevolve.workspace import WorkspaceManager


def _contract(tmp_path):
    return TaskContract(task_id="test", description="test", workspace_template=str(tmp_path),
                        allowed_data_paths=["train.csv"], run_command=[sys.executable, "solution.py"],
                        metric_name="score", editable_paths=["solution.py"],
                        protected_paths=["secret.txt"])


def _change():
    return ChangeRequestArtifact(title="change", mutation_class=MutationClass.IMPLEMENTATION,
                                 research_question="change one value", rationale="test")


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
    workspace.edit("solution.py", "x = 1", "x = (", "bad syntax")
    assert "Syntax check passed" not in workspace.check()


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
    result = workspace.run_commands([[sys.executable, "-c", "print('first-line'); print('x' * 9000)"]], lambda: None)
    assert "output truncated" in result and "full output available via read_file" in result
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
