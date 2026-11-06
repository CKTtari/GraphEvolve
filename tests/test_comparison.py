"""Offline preparation and deadline enforcement for the next comparison."""

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def comparison(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "comparison.py"
    spec = importlib.util.spec_from_file_location("comparison_test_module", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    profile = module.read_json(script.with_name("comparison_5h.json"))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    for adapter in profile["tasks"].values():
        folder = tmp_path / adapter
        (folder / "task").mkdir(parents=True)
        (folder / "task" / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
        (folder / "task" / "test.csv").write_text("x\n2\n", encoding="utf-8")
        (folder / "task_contract.json").write_text(json.dumps({
            "allowed_data_paths": ["train.csv", "test.csv"],
            "task_id": adapter, "metric_name": "score", "maximize_metric": False,
        }), encoding="utf-8")
        (folder / "mlevolve_description.md").write_text("Task interface only.", encoding="utf-8")
    return module, profile


def test_prepare_and_inspection_never_start_trials(comparison, monkeypatch, tmp_path, capsys):
    module, profile = comparison

    def forbidden(*args, **kwargs):
        pytest.fail("Offline preparation or inspection launched a process")

    monkeypatch.setattr(module.subprocess, "Popen", forbidden)
    monkeypatch.setenv("LLM_API_KEY", "fake-secret-for-no-leak-test")
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    output = tmp_path / "batch"
    paths = module.prepare(path, output)
    assert len(paths) == 6
    plans = [module.read_json(item) for item in paths]
    for task in profile["tasks"]:
        pair = [plan for plan in plans if plan["task"] == task]
        assert pair[0]["settings"] == pair[1]["settings"]
        assert pair[0]["public_data_sha256"] == pair[1]["public_data_sha256"]
        assert pair[0]["settings"]["budget_seconds"] == 7200
        assert pair[0]["settings"]["online_memory"] is True
        assert pair[0]["settings"]["external_prior_evidence"] is False
    assert len({plan["trial_dir"] for plan in plans}) == 6
    assert all(not Path(plan["trial_dir"]).exists() for plan in plans)
    assert "fake-secret-for-no-leak-test" not in json.dumps(plans)
    module.main(["run", str(paths[0])])
    assert json.loads(capsys.readouterr().out)["started"] is False
    assert not Path(plans[0]["trial_dir"]).exists()
    with pytest.raises(FileExistsError):
        module.prepare(path, output)


def test_mlevolve_keeps_memory_and_proportional_fusion_window(comparison, tmp_path):
    module, profile = comparison
    plan = module.build_plan(profile, "spooky", "mlevolve", tmp_path / "batch")
    overrides = module.mlevolve_overrides(plan, {
        "agent": {"time_limit": 43200, "search": {
            "fusion_min_time_hours": 6, "fusion_max_time_hours": 10,
        }},
    })
    assert overrides["agent"]["time_limit"] == 7200
    assert overrides["exec"]["timeout"] == 7200
    assert overrides["agent"]["steps"] == profile["step_safety_cap"]
    assert overrides["agent"]["use_global_memory"] is True
    assert overrides["coldstart"]["use_coldstart"] is False
    assert overrides["init_solution"]["use"] is False
    search = overrides["agent"]["search"]
    assert search["parallel_search_num"] == 1
    assert search["fusion_min_time_hours"] == pytest.approx(1.0)
    assert search["fusion_max_time_hours"] == pytest.approx(5 / 3)
    assert overrides["agent"]["code"]["api_key"] == "ENV:LLM_API_KEY"


def test_memory_initialization_cannot_silently_change_comparison(comparison):
    module, _ = comparison
    with pytest.raises(RuntimeError, match="must not silently disable"):
        module.require_fresh_online_memory(None)
    with pytest.raises(RuntimeError, match="historical"):
        module.require_fresh_online_memory(SimpleNamespace(records=["old-card"]))
    module.require_fresh_online_memory(SimpleNamespace(records=[]))


@pytest.mark.parametrize("system", ["mlevolve", "graphevolve"])
def test_outer_deadline_stops_either_system(comparison, monkeypatch, tmp_path, system):
    module, profile = comparison
    plan = module.build_plan(profile, "spooky", system, tmp_path / "batch")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "fake-test-key")
    ticks = iter([0.0, 0.25, 7200.5])
    # Keep the fake clock local to the comparison module; patching the global
    # time module also affects unrelated telemetry threads running in pytest.
    from types import SimpleNamespace

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    waits = []

    class FakeProcess:
        returncode = None

        def wait(self, timeout):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("fake trial", timeout)

    process = FakeProcess()
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: process)
    stopped = []

    def stop_tree(target):
        stopped.append(target)
        target.returncode = -1

    monkeypatch.setattr(module, "stop_process_tree", stop_tree)
    record = module.execute(plan_path)
    assert waits == [7199.75]
    assert stopped == [process]
    assert record["status"] == "budget_exhausted"
    assert record["wall_seconds"] == 7200.5
    assert (Path(plan["trial_dir"]) / "execution.json").is_file()


def test_changed_inputs_are_rejected_before_launch(comparison, monkeypatch, tmp_path):
    module, profile = comparison
    plan = module.build_plan(profile, "spooky", "mlevolve", tmp_path / "batch")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    (Path(plan["adapter"]) / "task" / "train.csv").write_text("changed", encoding="utf-8")

    def forbidden(*args, **kwargs):
        pytest.fail("Changed input launched a trial")

    monkeypatch.setattr(module.subprocess, "Popen", forbidden)
    with pytest.raises(ValueError, match="Public data changed"):
        module.execute(plan_path)
    assert not Path(plan["trial_dir"]).exists()
