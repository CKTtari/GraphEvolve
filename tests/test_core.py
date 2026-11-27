from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from graphevolve.agents import SourceContextTooLarge, _compact_node, _context
from graphevolve.artifacts import ArtifactStore
from graphevolve.execution import Executor, Verifier
from graphevolve.llm import (
    LLMDeadlineExceeded,
    LLMOutputValidationError,
    LLMRequestTimeout,
    LLMTransientError,
    OpenAICompatibleLLM,
)
from graphevolve.memory import BugMemory, ExperimentMemory, MemoryCard
from graphevolve.orchestrator import (
    GraphEvolve,
    _candidate_contract_issues,
    _metric_deteriorated,
)
from graphevolve.path_graph import ExperimentPathGraph, candidate_coverage_gap
from graphevolve.project import ProjectManager
from graphevolve.repository import RepoMap
from graphevolve.schemas import (
    AssessmentArtifact,
    CandidatePath,
    CandidateProposalArtifact,
    CandidateSelectionArtifact,
    ChangeRequestArtifact,
    CodePlanArtifact,
    FileEdit,
    HypothesisArtifact,
    ImplementationReviewArtifact,
    MethodDescriptor,
    MutationClass,
    PathNode,
    RecoveryArtifact,
    ResearchPlanArtifact,
    TaskContract,
    ValueWeights,
)
from graphevolve.workspace import WorkspaceManager


def test_agent_context_is_bounded_but_keeps_directed_graph_identity() -> None:
    state = {
        "task_id": "demo",
        "iteration": 9,
        "remaining_seconds": 300,
        "incumbent_variant_id": "outcome-8",
        "graph_context": [
            {
                "node_id": f"node-{index}",
                "node_type": "outcome",
                "title": f"method {index}",
                "parent_variant_id": f"node-{index - 1}",
                "relation": "deepen",
                "metric": index / 100,
                "change_logic": "x" * 2000,
                "edge_trace": [{"relation": "lineage", "reason": "edge"}],
            }
            for index in reversed(range(30))
        ],
        "method_pool": [
            {
                "node_id": f"proposal-{index}",
                "node_type": "proposal",
                "title": f"proposal {index}",
                "change_logic": "y" * 3000,
            }
            for index in range(100)
        ],
        "memory_context": [],
    }
    rendered = _context("select one candidate", context_limit=12_000, state=state)
    assert len(rendered) <= 12_500
    assert '"node_id":"node-29"' in rendered
    assert '"parent_variant_id":"node-28"' in rendered
    assert "truncated" in rendered


def test_memory_trace_compacts_nested_change_but_keeps_edge_direction() -> None:
    item = {"card_id": "child", "memory_graph_trace": {"path": ["root", "child"],
            "edges": [{"source": "root", "target": "child", "relation": "lineage",
                       "target_change": {"title": "candidate", "change_logic": "x" * 3000}}]}}
    edge = _compact_node(item)["memory_graph_trace"]["edges"][0]
    assert (edge["source"], edge["target"], edge["relation"]) == ("root", "child", "lineage")
    assert len(edge["target_change"]["change_logic"]) < 600


def test_candidate_context_preserves_original_indices() -> None:
    candidates = [
        {
            "index": index,
            "priority": 1.0 - index / 100,
            "graph_signal": {"feasible": True, "required_seconds": 20},
            "candidate": {
                "title": f"candidate {index}",
                "relation": "combine",
                "method": {"family": "fusion", "changed_factors": ["features"]},
                "rationale": "z" * 5000,
            },
        }
        for index in range(30)
    ]
    rendered = _context("choose", context_limit=20_000, ranked_candidates=candidates)
    for index in range(30):
        assert f'"index":{index}' in rendered


def test_research_context_bounds_ranked_neighborhoods_without_cutting_paths() -> None:
    cards = [{"card_id": f"card-{i}", "variant_id": f"v-{i}",
              "implementation_summary": 'Coding report: ' + 'x' * 1800 + ' includes raw and rank output columns',
              "method_components": {f"component-{j}": "description " * 50 for j in range(15)},
              "memory_graph_trace": {"path": ["ancestor", f"card-{i}"],
                                     "edges": [{"source": "ancestor", "target": f"card-{i}",
                                                "relation": "informed_by"}]}}
             for i in range(8)]
    rendered = _context('choose', context_limit=20000,
                        state={"iteration": 8, "memory_context": cards},
                        ranked_candidates=[{"index": i, "candidate": {"title": f"alternative-{i}"}}
                                           for i in range(6)])
    context = json.loads(rendered.split('Context:\n', 1)[1])
    assert len(rendered.split('Context:\n', 1)[1]) <= 20000
    assert [row['index'] for row in context['ranked_candidates']] == list(range(6))
    first = context['state']['memory_context'][0]
    assert first['card_id'] == 'card-0'
    assert first['memory_graph_trace']['path'] == ['ancestor', 'card-0']
    assert first['memory_graph_trace']['edges'][0]['relation'] == 'informed_by'
    assert first['implementation_summary'].endswith('includes raw and rank output columns')


def test_context_keeps_memory_profile_components_and_directed_trace() -> None:
    profile = {"card_count": 15, "method_families": {"family-a": 8, "family-b": 7},
               "decisions": {"adopt": 3, "evidence": 12}, "linked_card_count": 20}
    card = {
        "card_id": "card-a", "variant_id": "outcome-a", "method_family": "family-a",
        "method_components": {"features": "representation-a"}, "changed_factors": ["factor-a"],
        "retrieval_source": "memory_graph",
        "memory_graph_trace": {"card_id": "card-a", "distance": 1, "path": ["seed", "card-a"],
                               "edges": [{"relation": "informed_by", "direction": "ancestor", "reason": "matched evidence"}]},
    }
    rendered = _context("research decision", state={"memory_graph_context": profile, "memory_context": [card]})
    state = json.loads(rendered.split("Context:\n", 1)[1])["state"]
    assert state["memory_graph_context"] == profile
    memory = state["memory_context"][0]
    assert memory["card_id"] == "card-a"
    assert memory["method_family"] == "family-a"
    assert memory["method_components"] == {"features": "representation-a"}
    assert memory["changed_factors"] == ["factor-a"]
    assert memory["memory_graph_trace"]["path"] == ["seed", "card-a"]
    assert memory["memory_graph_trace"]["edges"][0]["direction"] == "ancestor"


def test_method_pool_preserves_old_pending_candidates_and_incumbent() -> None:
    pool = [{"node_id": "incumbent", "node_type": "outcome", "status": "adopted"}]
    pool.append({"node_id": "old-pending", "node_type": "proposal", "status": "proposed"})
    pool.extend({"node_id": f"done-{i}", "node_type": "outcome", "status": "deferred"} for i in range(45))
    rendered = _context("propose", state={"incumbent_variant_id": "incumbent", "method_pool": pool})
    packed = json.loads(rendered.split("Context:\n", 1)[1])["state"]["method_pool"]
    ids = {item["node_id"] for item in packed}
    assert "incumbent" in ids and "old-pending" in ids
    assert len(packed) == 36
    # Under a tighter context budget, already prioritized entries still survive.
    rendered = _context("propose", context_limit=2000, state={
        "incumbent_variant_id": "incumbent", "method_pool": pool,
    })
    ids = {item["node_id"] for item in json.loads(rendered.split("Context:\n", 1)[1])["state"]["method_pool"]}
    assert {"incumbent", "old-pending"}.issubset(ids)


def test_candidate_context_keeps_graph_repeat_and_novelty_evidence() -> None:
    signal = {"feasible": True, "family_status": "saturated", "family_outcome_count": 5,
              "family_unproductive_count": 4, "factor_stuck": True,
              "novel_changed_factors": ["new-factor"], "gain_multiplier": 0.45,
              "information_multiplier": 1.25, "exact_measured": False}
    rendered = _context("choose", ranked_candidates=[{
        "index": 3, "priority": 0.1, "candidate": {"title": "candidate"}, "graph_signal": signal,
    }])
    packed = json.loads(rendered.split("Context:\n", 1)[1])
    assert packed["ranked_candidates"][0]["graph_signal"] == signal


def test_repo_map_reads_workspace_under_parent_runs_directory(tmp_path: Path) -> None:
    """A candidate workspace may itself be nested below a directory named runs."""

    workspace = tmp_path / "runs" / "project" / "wt" / "candidate"
    workspace.mkdir(parents=True)
    (workspace / "solution.py").write_text(
        "def predict():\n    return 1\n", encoding="utf-8"
    )
    for folder in ("no-use", ".graphevolve", ".methodtrail"):
        archived = workspace / folder
        archived.mkdir()
        (archived / "obsolete_solution.py").write_text("def predict(): return 0\n", encoding="utf-8")
    repo = RepoMap(workspace)
    assert [file.path for file in repo.files] == ["solution.py"]
    context = repo.retrieve("repair solution", full_paths={"solution.py"})
    assert context and context[0]["path"] == "solution.py"
    assert "def predict" in context[0]["content"]


def test_editable_source_tail_survives_retrieval_and_prompt_compaction(tmp_path: Path) -> None:
    source = "# " + "x" * 30_000 + "\ndef main():\n    return 1\n\nif __name__ == '__main__':\n    main()\n"
    (tmp_path / "solution.py").write_text(source, encoding="utf-8")
    context = RepoMap(tmp_path).retrieve("repair", full_paths={"solution.py"})
    assert context[0]["content"] == source
    rendered = _context(
        "repair one local block", context_limit=40_000, repository_context=context,
        known_failures=["old failure " + "z" * 5000 for _ in range(12)],
    )
    packed = json.loads(rendered.split("Context:\n", 1)[1])
    assert packed["repository_context"][0]["content"] == source
    assert len(rendered) < 40_100


def test_oversized_source_is_explicitly_rejected_instead_of_hidden() -> None:
    with pytest.raises(SourceContextTooLarge, match="source was not truncated"):
        _context("repair", context_limit=1000, repository_context=[
            {"path": "solution.py", "content": "x" * 2000},
        ])


def test_schema_correction_receives_previous_invalid_patch() -> None:
    bad = json.dumps({
        "summary": "patch", "expected_test": "run", "edits": [{
            "operation": "replace", "path": "solution.py", "old_text": "old",
            "symbol": "main", "new_text": "new", "purpose": "local fix",
        }],
    })
    good = json.loads(bad)
    good["edits"][0]["symbol"] = None
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        content = bad if len(requests) == 1 else json.dumps(good)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = "test", None, None
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.complete("system", "original task", CodePlanArtifact).edits[0].symbol is None
    assert requests[1]["messages"][2] == {"role": "assistant", "content": bad}
    assert "symbol=null" in requests[1]["messages"][3]["content"]


def test_llm_keeps_schema_prefix_stable_and_sets_only_requested_role_effort() -> None:
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"summary": "ok", "expected_test": "run", "edits": [{
                "operation": "create", "path": "solution.py", "new_text": "pass",
                "purpose": "initial implementation",
            }]})
        ))])

    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = "test", None, None
    llm.reasoning_effort_by_role = {"CodePlanArtifact": "low"}
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm.complete("system", "first task", CodePlanArtifact)
    llm.complete("system", "second task", CodePlanArtifact)
    first = requests[0]["messages"][1]["content"]
    second = requests[1]["messages"][1]["content"]
    assert first.removesuffix("first task") == second.removesuffix("second task")
    assert all(request["reasoning_effort"] == "low" for request in requests)


@pytest.mark.parametrize('recovers', [True, False])
def test_blank_provider_response_retries_without_schema_repair_context(monkeypatch, tmp_path, recovers) -> None:
    requests = []
    good = {'observation': 'none', 'hypothesis': 'test', 'evidence_needed': ['metric'],
            'comparison_plan': 'same split', 'adoption_condition': 'improves', 'fallback_condition': 'otherwise'}

    def create(**kwargs):
        requests.append(kwargs)
        content = json.dumps(good) if recovers and len(requests) == 3 else ' '
        return SimpleNamespace(id='response-test', model='test', usage=None,
                               choices=[SimpleNamespace(finish_reason='stop',
                                                        message=SimpleNamespace(content=content))])

    monkeypatch.setattr('graphevolve.llm.time.sleep', lambda _: None)
    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = 'test', None, tmp_path / 'calls.jsonl'
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    if recovers:
        assert llm.complete('system', 'task', HypothesisArtifact).hypothesis == 'test'
    else:
        with pytest.raises(LLMTransientError, match='empty answer'):
            llm.complete('system', 'task', HypothesisArtifact)
    assert len(requests) == 3
    assert all(row['messages'] == requests[0]['messages'] for row in requests)
    log = [json.loads(line) for line in llm.log_path.read_text(encoding='utf8').splitlines()]
    assert log[0]['response_metadata']['finish_reason'] == 'stop'
    assert log[0]['response_metadata']['usage_reported'] is False


def test_llm_request_timeout_is_bounded_before_research_deadline() -> None:
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        raise TimeoutError("provider stalled")

    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = "test", time.monotonic() + 3600, None
    llm.request_timeout_seconds = 300.0
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(LLMRequestTimeout):
        llm.complete("system", "request", CodePlanArtifact)
    assert requests[0]["timeout"] == 300.0


def test_transient_provider_error_retries_and_records_wait(monkeypatch) -> None:
    import httpx
    from openai import APIStatusError

    calls = []
    request = httpx.Request("POST", "https://example.test")
    response = httpx.Response(502, request=request)

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise APIStatusError("temporary", response=response, body=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"summary": "ok", "expected_test": "run", "edits": [{
                "operation": "create", "path": "solution.py", "new_text": "pass",
                "purpose": "initial implementation",
            }]})
        ))])

    monkeypatch.setattr("graphevolve.llm.time.sleep", lambda _: None)
    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model, llm.deadline, llm.log_path = "test", None, None
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.complete("system", "request", CodePlanArtifact).summary == "ok"
    assert len(calls) == 2
    assert llm.api_wait_seconds >= 0


@pytest.mark.parametrize("gateway_truncation", [False, True])
def test_transient_connection_retried_for_structured_and_coding_calls(monkeypatch, gateway_truncation) -> None:
    import httpx
    from openai import APIConnectionError, APIStatusError

    monkeypatch.setattr("graphevolve.llm.time.sleep", lambda _: None)
    request = httpx.Request("POST", "https://example.test")
    for coding in (False, True):
        calls = []

        def create(_calls=calls, _coding=coding, **kwargs):
            _calls.append(kwargs)
            if len(_calls) == 1:
                if gateway_truncation:
                    raise APIStatusError('code=11101; unexpected EOF',
                                         response=httpx.Response(400, request=request), body=None)
                raise APIConnectionError(request=request)
            if _coding:
                message = SimpleNamespace(content=None, tool_calls=[], model_dump=lambda **_: {"role": "assistant"})
                return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
            message = SimpleNamespace(content=json.dumps({"summary": "ok", "expected_test": "run", "edits": [{
                "operation": "create", "path": "solution.py", "new_text": "pass", "purpose": "test",
            }]}))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
        llm.model, llm.deadline, llm.log_path = "test", None, None
        llm.api_wait_seconds, llm.request_timeout_seconds = 0.0, 30.0
        llm.reasoning_effort_by_role = {}
        llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        if coding:
            assert llm.coding_tool_turn([], []) == {"role": "assistant"}
        else:
            assert llm.complete("system", "request", CodePlanArtifact).summary == "ok"
        assert len(calls) == 2 and llm.api_wait_seconds >= 0
        assert calls[0]['messages'] == calls[1]['messages']


def test_gateway_retry_is_bounded_and_ordinary_bad_request_is_not_retried(monkeypatch) -> None:
    import httpx
    from openai import APIStatusError

    monkeypatch.setattr("graphevolve.llm.time.sleep", lambda _: None)
    request = httpx.Request("POST", "https://example.test")
    for coding in (False, True):
        for description, expected in (("invalid parameter", 1), ("11101 unexpected EOF", 3)):
            calls = []

            def create(**kwargs):
                calls.append(kwargs)
                raise APIStatusError(description, response=httpx.Response(400, request=request), body=None)

            llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
            llm.model, llm.deadline, llm.log_path = "test", None, None
            llm.api_wait_seconds, llm.request_timeout_seconds = 0.0, 30.0
            llm.reasoning_effort_by_role = {}
            llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with pytest.raises(RuntimeError, match="HTTP 400"):
                if coding:
                    llm.coding_tool_turn([], [])
                else:
                    llm.complete("system", "request", CodePlanArtifact)
            assert len(calls) == expected


def test_research_clock_excludes_api_wait() -> None:
    trail = GraphEvolve.__new__(GraphEvolve)
    llm = SimpleNamespace(api_wait_seconds=0.0)
    trail.question_agent = SimpleNamespace(llm=llm)
    before = trail._budget_now()
    llm.api_wait_seconds = 120.0
    assert abs((trail._budget_now() - before) + 120.0) < 0.5


def test_experiment_memory_preserves_all_evaluator_metrics(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path)
    card = memory.add(MemoryCard(task_id="finance", session_id="s", variant_id="v",
                                 question="compare", conclusion="measured", relation="explore",
                                 decision="adopt", metric=0.08,
                                 metrics={"rank_ic": 0.08, "net_total_return": -0.17},
                                 measured_facts=["measured by evaluator"]))
    assert memory.graph.nodes[card.card_id]["metrics"]["net_total_return"] == -0.17
    retrieved = memory.search("finance", "compare", seed_variant_ids=["v"])[0]
    assert _compact_node(retrieved)["metrics"] == {"rank_ic": 0.08, "net_total_return": -0.17}
    graph_path = tmp_path / "methods.json"
    graph = ExperimentPathGraph(graph_path)
    graph.add_node(PathNode(variant_id="v", title="measured", mutation_class=MutationClass.IMPLEMENTATION,
                            question="compare", evidence_summary="measured", status="adopted",
                            metric=0.08, metrics=card.metrics))
    restored = ExperimentPathGraph(graph_path)
    assert _compact_node(restored.graph.nodes["v"])["metrics"]["net_total_return"] == -0.17


@pytest.mark.skipif(sys.platform != "win32", reason="Windows unbiased interrupt clock")
def test_active_clock_uses_unbiased_interrupt_time(monkeypatch) -> None:
    from graphevolve import clock

    values = iter([100.0, 100.0, 102.0])
    monkeypatch.setattr(clock, "_unbiased_seconds", lambda: next(values))
    monkeypatch.setattr(clock, "_offset", 0.0)
    assert clock.active_monotonic() == 100.0
    assert clock.active_monotonic() == 100.0
    assert clock.active_monotonic() == 102.0


def test_artifact_store_round_trip(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts.sqlite")
    artifact_id = store.put("fact", {"metric": 0.42})
    assert store.get(artifact_id)["payload"] == {"metric": 0.42}


def test_path_priority_prefers_information_with_same_cost(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    candidates = [
        CandidatePath(
            variant_id="a",
            title="low",
            relation="explore",
            expected_gain=0.01,
            information_gain=0.01,
            estimated_seconds=30,
            failure_risk=0.1,
        ),
        CandidatePath(
            variant_id="b",
            title="high",
            relation="explore",
            expected_gain=0.01,
            information_gain=0.08,
            estimated_seconds=30,
            failure_risk=0.1,
        ),
    ]
    ranked = graph.rank(candidates, 300, ValueWeights())
    assert ranked[0][0].variant_id == "b"


def test_path_graph_marks_candidates_that_cannot_fit_tail_budget(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    candidate = CandidatePath(
        variant_id="late",
        title="late candidate",
        relation="explore",
        expected_gain=0.1,
        information_gain=0.5,
        estimated_seconds=20,
        failure_risk=0.1,
    )
    signal = graph.selection_signal(candidate, remaining_seconds=25, reserve_seconds=10)
    assert signal["feasible"] is False
    assert signal["required_seconds"] == 30
    assert graph.rank([candidate], 25, ValueWeights(), reserve_seconds=10)[0][1] == float("-inf")


def test_deterioration_is_strict_and_direction_aware() -> None:
    # For a maximize metric, a lower score is deterioration.
    assert _metric_deteriorated(0.8, 0.7, True)
    assert not _metric_deteriorated(0.8, 0.8, True)
    assert not _metric_deteriorated(0.8, 0.9, True)
    # For a minimize metric, a higher loss is deterioration.
    assert _metric_deteriorated(0.3, 0.4, False)
    assert not _metric_deteriorated(0.3, 0.3, False)
    assert not _metric_deteriorated(0.3, 0.2, False)
    assert not _metric_deteriorated(None, 0.4, False)
    assert not _metric_deteriorated(0.35683099178266087, 0.35683099178266003, True)
    assert not _metric_deteriorated(0.35683099178266003, 0.35683099178266087, False)


def test_numeric_tie_does_not_replace_incumbent(tmp_path: Path) -> None:
    trail = GraphEvolve(tmp_path, FakeLLM())
    trail.project = SimpleNamespace(incumbent_metric=0.35683099178266087)
    contract = TaskContract(
        task_id="tie", description="toy", workspace_template=str(tmp_path),
        allowed_data_paths=[], run_command=[sys.executable, "solution.py"],
        metric_name="loss", maximize_metric=False,
    )
    assert not trail._metric_improves_incumbent(contract, 0.35683099178266003)
    assert trail._metric_improves_incumbent(contract, 0.35)


@pytest.mark.parametrize("legacy_prior", [False, True])
def test_new_project_never_reads_other_projects_cards(tmp_path: Path, legacy_prior: bool) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="prior-context",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        metric_name="loss",
        maximize_metric=False,
    )
    state_root = tmp_path / "state"
    manager = ProjectManager(state_root / (".methodtrail" if legacy_prior else ".graphevolve"))
    prior = manager.ensure_project(contract, "prior")
    current_manager = ProjectManager(state_root / ".graphevolve")
    current_manager.ensure_project(contract, "current")
    memory_dir = manager.project_path(prior) / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    cards = [
        MemoryCard(
            task_id=contract.task_id,
            session_id="s1",
            variant_id="old-a",
            question="a",
            conclusion="a result",
            relation="explore",
            decision="adopt",
            metric=0.30,
            method_family="family-a",
        ),
        MemoryCard(
            task_id=contract.task_id,
            session_id="s1",
            variant_id="old-b",
            question="b",
            conclusion="b result",
            relation="explore",
            decision="adopt",
            metric=0.20,
            method_family="family-b",
        ),
    ]
    (memory_dir / "cards.jsonl").write_text(
        "".join(card.model_dump_json() + "\n" for card in cards), encoding="utf-8"
    )
    original_cards = (memory_dir / "cards.jsonl").read_bytes()
    trail = GraphEvolve(
        state_root,
        FakeLLM(),
        project_id="current",
    )
    trail._ensure_project_session(contract)
    state = trail._state(contract, 1000, None)
    assert state.memory_context == []
    assert state.graph_context == []
    assert state.method_pool == []
    assert state.incumbent_metric is None
    assert state.incumbent_variant_id is None
    assert "prior_evidence_context" not in state.model_dump()
    assert (memory_dir / "cards.jsonl").read_bytes() == original_cards
    assert not (current_manager.project_path(current_manager.load_project("current")) / "memory" / "cards.jsonl").exists()


def test_existing_research_needs_explicit_resume_and_keeps_its_memory(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="cold-start-boundary", description="toy memory", workspace_template=str(template),
        allowed_data_paths=[], run_command=[sys.executable, "solution.py"], metric_name="loss",
    )
    root = tmp_path / "state"
    initial = GraphEvolve(root, FakeLLM(), project_id="trial")
    initial._ensure_project_session(contract)
    card = initial.experiment_memory.add(MemoryCard(
        task_id=contract.task_id, session_id=initial.session_id, variant_id="measured",
        question="toy memory", conclusion="same research evidence", relation="explore",
        decision="adopt", metric=0.3,
    ))
    original_cards = initial.experiment_memory.path.read_bytes()
    project_path = initial.projects.project_path(initial.project)
    sessions_before = sorted(path.name for path in (project_path / "sessions").iterdir())
    implicit = GraphEvolve(root, FakeLLM(), project_id="trial")
    with pytest.raises(ValueError, match="new project ID to start from zero"):
        implicit.run_iteration(contract, 1000)
    with pytest.raises(ValueError, match="new project ID to start from zero"):
        implicit.run_iteration(contract, 1000)
    invented = GraphEvolve(root, FakeLLM(), project_id="trial", session_id="new-session")
    with pytest.raises(ValueError, match="existing session ID"):
        invented.run_iteration(contract, 1000)
    assert sorted(path.name for path in (project_path / "sessions").iterdir()) == sessions_before
    resumed = GraphEvolve(root, FakeLLM(), project_id="trial", session_id=initial.session_id)
    resumed._ensure_project_session(contract)
    context = resumed._state(contract, 1000, None).memory_context
    assert any(row["card_id"] == card.card_id for row in context)
    assert resumed.experiment_memory.path.read_bytes() == original_cards
    fresh = GraphEvolve(root, FakeLLM(), project_id="independent-trial")
    fresh._ensure_project_session(contract)
    assert fresh._state(contract, 1000, None).memory_context == []


def test_legacy_prior_cards_are_not_forwarded_to_agents() -> None:
    prompt = _context("Inspect current research", state={
        "task_id": "legacy", "iteration": 1, "remaining_seconds": 1000,
        "prior_evidence_context": [{"conclusion": "FORBIDDEN_CROSS_PROJECT_EVIDENCE"}],
        "memory_context": [{"conclusion": "CURRENT_RESEARCH_EVIDENCE"}],
    })
    assert "FORBIDDEN_CROSS_PROJECT_EVIDENCE" not in prompt
    assert "CURRENT_RESEARCH_EVIDENCE" in prompt


def test_initial_candidate_coverage_requires_a_distinct_direction() -> None:
    word = ChangeRequestArtifact(
        title="word representation",
        mutation_class=MutationClass.IMPLEMENTATION,
        research_question="compare representations",
        rationale="word features",
        method=MethodDescriptor(family="word", components={"features": "word ngrams"}),
    )
    character = word.model_copy(
        update={
            "title": "character representation",
            "method": MethodDescriptor(
                family="character", components={"features": "character ngrams"}
            ),
        }
    )
    assert candidate_coverage_gap([word, character], initial=True) is None
    same_family_components = [
        word.model_copy(
            update={
                "title": "another word representation",
                "method": MethodDescriptor(
                    family="word", components={"features": "word ngrams"}
                ),
            }
        ),
        word.model_copy(
            update={
                "title": "third word representation",
                "method": MethodDescriptor(
                    family="word", components={"features": "word ngrams"}
                ),
            }
        ),
    ]
    gap = candidate_coverage_gap(same_family_components, initial=True)
    assert gap and "distinct" in gap
    combined = word.model_copy(
        update={
            "title": "combined representations",
            "relation": "combine",
            "mutation_class": MutationClass.COMPOSITION,
            "method": MethodDescriptor(
                family="word_character_fusion",
                components={"word": "word ngrams", "character": "character ngrams"},
                changed_factors=["feature fusion"],
            ),
        }
    )
    assert candidate_coverage_gap([word, character, combined], initial=True) is None
    same_family_different_components = [
        word.model_copy(
            update={
                "method": MethodDescriptor(
                    family="tfidf", components={"view": "word"}
                )
            }
        ),
        word.model_copy(
            update={
                "method": MethodDescriptor(
                    family="tfidf", components={"view": "character"}
                )
            }
        ),
    ]
    assert candidate_coverage_gap(same_family_different_components, initial=True) is None


def test_composition_candidate_is_not_penalized_before_positive_history(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    candidate = CandidatePath(
        variant_id="fusion",
        title="combined features",
        relation="combine",
        expected_gain=0.05,
        information_gain=0.8,
        estimated_seconds=30,
        failure_risk=0.2,
        method=MethodDescriptor(
            family="feature_fusion",
            components={"a": "one", "b": "two"},
            changed_factors=["feature fusion"],
        ),
    )
    signal = graph.selection_signal(candidate, 300)
    assert signal["composition_penalty"] is False

def test_portfolio_respects_minimization_metric(tmp_path: Path) -> None:
    from graphevolve.portfolio import PortfolioManager, VariantProfile

    portfolio = PortfolioManager(tmp_path / "portfolio.json")
    low = VariantProfile(
        variant_id="low",
        metric=0.2,
        wall_seconds=10,
        reliability=1.0,
        information_gain=0.5,
        failure_risk=0.1,
        signature="low",
    )
    high = low.model_copy(update={"variant_id": "high", "metric": 0.8})
    portfolio.profiles = {"low": low, "high": high}
    assert [item.variant_id for item in portfolio.pareto(maximize_metric=False)] == ["low"]


def test_path_graph_keeps_directed_history_and_matched_branches(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="root",
            title="linear baseline",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="build baseline",
            evidence_summary="baseline runs",
            status="adopted",
            method=MethodDescriptor(family="linear", components={"features": "raw"}),
        )
    )
    graph.add_node(
        PathNode(
            variant_id="active",
            title="regularized linear model",
            parent_variant_id="root",
            relation="deepen",
            mutation_class=MutationClass.CONFIGURATION,
            question="does regularization help?",
            evidence_summary="stable gain",
            status="adopted",
            method=MethodDescriptor(
                family="linear", components={"features": "raw", "l2": "1.0"}, changed_factors=["l2"]
            ),
        )
    )
    graph.add_node(
        PathNode(
            variant_id="sibling",
            title="feature ablation",
            parent_variant_id="root",
            relation="ablate",
            mutation_class=MutationClass.CONFIGURATION,
            question="are raw features necessary?",
            evidence_summary="feature removal hurt",
            status="deferred",
            method=MethodDescriptor(family="linear", components={"features": "none"}),
        )
    )
    context = graph.context_for("active", "regularization features")
    roles = {(row["node_id"], row["context_role"]) for row in context}
    assert ("root", "path_history") in roles
    assert ("sibling", "matched_alternative") in roles
    ancestor = next(row for row in context if row["node_id"] == "root")
    assert ancestor["traversal"] == "backtrack_ancestor"
    assert ancestor["edge_trace"][0]["target"] == "active"
    assert ancestor["edge_trace"][0]["relation"] == "deepen"


def test_path_graph_preserves_intent_without_inference_from_component_keys(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="parent",
            title="tree model",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="baseline",
            evidence_summary="valid",
            status="adopted",
            method=MethodDescriptor(family="tree", components={"depth": "4"}),
        )
    )
    proposed = ChangeRequestArtifact(
        title="increase depth",
        mutation_class=MutationClass.CONFIGURATION,
        relation="explore",
        research_question="does a deeper tree help?",
        rationale="one controlled change",
        method=MethodDescriptor(
            family="tree", components={"depth": "6"}, changed_factors=["depth"]
        ),
    )
    attached = graph.attach_proposals("parent", [proposed], iteration=2)
    proposal_id, normalized = attached[0]
    assert normalized.relation == "explore"
    edge = graph.graph.edges["parent", proposal_id]
    assert edge["relation"] == "explore"
    assert edge["edge_type"] == "candidate"
    assert edge["target_change"]["change_logic"] == "one controlled change"

    standalone = ChangeRequestArtifact(
        title="word-only control",
        mutation_class=MutationClass.IMPLEMENTATION,
        relation="explore",
        research_question="what is the word-only control?",
        rationale="remove the character view for an attributable ablation",
        method=MethodDescriptor(
            family="word", components={"features": "word"}, changed_factors=["word view"]
        ),
    )
    graph.graph.nodes["parent"]["method"] = {
        "family": "fusion",
        "components": {"word": "word", "character": "character"},
    }
    normalized_standalone = graph.attach_proposals(
        "parent", [standalone], iteration=3
    )[0][1]
    assert normalized_standalone.relation == "explore"
    standalone_id = next(
        node_id
        for node_id, data in graph.graph.nodes(data=True)
        if data.get("title") == "word-only control"
    )
    # Free-form component keys can be regrouped or replaced. Neither that nor
    # component removal establishes the Agent's experimental intent.
    assert not graph.graph.nodes[standalone_id].get("relation_warning")

    explicit_ablation = standalone.model_copy(
        update={
            "relation": "ablate",
            "method": standalone.method.model_copy(
                update={"changed_factors": ["word view", "declared ablation"]}
            ),
        }
    )
    explicit_id, explicit = graph.attach_proposals(
        "parent", [explicit_ablation], iteration=4
    )[0]
    assert explicit.relation == "ablate"
    assert graph.graph.nodes[explicit_id]["relation"] == "ablate"


def test_path_graph_deduplicates_methods_and_links_related_nodes(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    first = ChangeRequestArtifact(
        title="first depth change",
        mutation_class=MutationClass.CONFIGURATION,
        relation="explore",
        research_question="does depth help?",
        rationale="compare depth",
        method=MethodDescriptor(
            family="tree", components={"depth": "6"}, changed_factors=["depth"]
        ),
    )
    attached = graph.attach_proposals(None, [first], iteration=1)
    assert len(attached) == 1
    proposal_id = attached[0][0]
    root_edges = [
        data
        for source, target, data in graph.graph.edges(data=True)
        if target == proposal_id and data.get("edge_type") == "root"
    ]
    assert len(root_edges) == 1
    assert root_edges[0]["relation"] == "explore"
    assert graph.attach_proposals(None, [first], iteration=2) == []
    graph.add_node(
        PathNode(
            variant_id="measured",
            iteration=1,
            title="measured depth change",
            relation="deepen",
            mutation_class=MutationClass.CONFIGURATION,
            question="does depth help?",
            evidence_summary="measured",
            status="adopted",
            method=first.method,
        )
    )
    related = [
        data
        for _, _, data in graph.graph.edges(data=True)
        if data.get("edge_type") == "related"
    ]
    assert related


def test_frontier_does_not_repeat_measured_method_without_reason(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    change = ChangeRequestArtifact(
        title="same method",
        mutation_class=MutationClass.IMPLEMENTATION,
        relation="deepen",
        research_question="does depth help?",
        rationale="compare depth",
        method=MethodDescriptor(
            family="tree", components={"depth": "6"}, changed_factors=["depth"]
        ),
    )
    proposal_id = graph.attach_proposals(None, [change], iteration=1)[0][0]
    graph.mark_proposal_selected(proposal_id)
    graph.add_node(
        PathNode(
            variant_id="measured",
            iteration=1,
            title="same method",
            relation="deepen",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="does depth help?",
            evidence_summary="measured",
            status="needs_evidence",
            method=change.method,
        )
    )
    graph.record_outcome(proposal_id, "measured", "needs_evidence")
    assert graph.frontier_changes() == []

    repeated = change.model_copy(
        update={"repeat_reason": "repeat with seed 43 to test split sensitivity"}
    )
    repeated_id = graph.attach_proposals(None, [repeated], iteration=2)[0][0]
    graph.set_proposal_priority(repeated_id, 0.5)
    frontier = graph.frontier_changes()
    assert [node_id for node_id, _ in frontier] == [repeated_id]
    graph.add_node(PathNode(
        variant_id="repeat-result", iteration=2, title="repeat completed", relation="deepen",
        mutation_class=MutationClass.IMPLEMENTATION, question="does depth help?",
        evidence_summary="repeat measured", status="promising", method=change.method))
    graph.record_outcome(repeated_id, "repeat-result", "promising")
    assert graph.frontier_changes() == []
    assert graph.graph.has_edge(repeated_id, "repeat-result")
    fresh_id = graph.attach_proposals(None, [repeated], iteration=3)[0][0]
    assert [node_id for node_id, _ in graph.frontier_changes()] == [fresh_id]


def test_candidate_contract_preflight_is_small_and_deterministic() -> None:
    invalid = ChangeRequestArtifact(
        title="invalid ablation",
        mutation_class=MutationClass.IMPLEMENTATION,
        relation="ablate",
        research_question="test ablation",
        rationale="remove one component",
        required_invariants=["fixed 3-fold and fixed 5-fold protocol", "fixed 3-fold and fixed 5-fold protocol"],
    )
    issues = _candidate_contract_issues(invalid, initial_candidate=False)
    assert any("changed_factors" in issue for issue in issues)
    assert any("duplicate" in issue for issue in issues)
    assert any("fold counts" in issue for issue in issues)


def test_path_graph_records_multiple_evidence_parents_separately_from_code_parent(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    for node_id in ("evidence-a", "evidence-b"):
        graph.add_node(
            PathNode(
                variant_id=node_id,
                title=node_id,
                mutation_class=MutationClass.IMPLEMENTATION,
                question="prior result",
                evidence_summary="measured",
                status="adopted",
                method=MethodDescriptor(family=node_id, components={"x": node_id}),
            )
        )
    change = ChangeRequestArtifact(
        title="multi-source proposal",
        mutation_class=MutationClass.COMPOSITION,
        relation="combine",
        research_question="combine both findings",
        evidence_parent_ids=["evidence-a", "evidence-b"],
        rationale="use both measured results",
        method=MethodDescriptor(family="combined", components={"x": "both"}),
    )
    attached = graph.attach_proposals(None, [change], iteration=3)
    proposal_id = attached[0][0]
    evidence_edges = [
        data
        for source, target, data in graph.graph.edges(data=True)
        if target == proposal_id and data.get("edge_type") == "evidence"
    ]
    assert {data["relation"] for data in evidence_edges} == {"informed_by"}
    assert len(evidence_edges) == 2
    assert graph.graph.nodes[proposal_id]["change_request"]["evidence_parent_ids"] == [
        "evidence-a",
        "evidence-b",
    ]


def test_path_graph_returns_unselected_branch_as_frontier(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="parent",
            title="parent",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="parent",
            evidence_summary="parent",
            status="adopted",
        )
    )
    attached = graph.attach_proposals(
        "parent",
        [
            ChangeRequestArtifact(
                title="branch one",
                mutation_class=MutationClass.IMPLEMENTATION,
                relation="explore",
                research_question="branch one",
                rationale="one",
            ),
            ChangeRequestArtifact(
                title="branch two",
                mutation_class=MutationClass.IMPLEMENTATION,
                relation="explore",
                research_question="branch two",
                rationale="two",
            ),
        ],
        iteration=1,
    )
    graph.set_proposal_priority(attached[0][0], 0.9)
    graph.set_proposal_priority(attached[1][0], 0.5)
    graph.mark_proposal_selected(attached[0][0])
    graph.record_outcome(attached[0][0], "active", "adopted")
    graph.add_node(
        PathNode(
            variant_id="active",
            title="active",
            parent_variant_id="parent",
            relation="explore",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="active",
            evidence_summary="active",
            status="adopted",
        )
    )
    context = graph.context_for("active", "branch")
    assert any(row["node_id"] == attached[1][0] for row in context)


def test_path_graph_blends_llm_estimate_with_measured_history(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="base",
            title="base",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="base",
            evidence_summary="base",
            metric=0.50,
            status="adopted",
            method=MethodDescriptor(family="tree", components={"depth": "4"}),
        )
    )
    graph.add_node(
        PathNode(
            variant_id="observed",
            title="deepen",
            parent_variant_id="base",
            relation="deepen",
            mutation_class=MutationClass.CONFIGURATION,
            question="deepen",
            evidence_summary="measured",
            metric=0.70,
            wall_seconds=20,
            status="adopted",
            method=MethodDescriptor(family="tree", components={"depth": "6"}, changed_factors=["depth"]),
        )
    )
    candidate = CandidatePath(
        variant_id="new",
        title="new deepen",
        relation="deepen",
        expected_gain=0.01,
        information_gain=0.1,
        estimated_seconds=100,
        failure_risk=0.2,
        method=MethodDescriptor(family="tree", components={"depth": "8"}, changed_factors=["depth"]),
    )
    calibrated = graph.calibrate(candidate)
    assert calibrated.expected_gain > candidate.expected_gain
    assert calibrated.estimated_seconds < candidate.estimated_seconds
    graph.record_resource_cost('observed', 180)
    assert graph.calibrate(candidate).estimated_seconds > candidate.estimated_seconds
    reloaded = ExperimentPathGraph(tmp_path / 'graph.json')
    assert reloaded.graph.nodes['observed']['resource_seconds'] == 180


def test_candidate_ranking_is_invariant_to_primary_metric_units(tmp_path: Path) -> None:
    candidates = [CandidatePath(variant_id=str(i), title=str(i), relation='explore',
                               expected_gain=gain, information_gain=information,
                               estimated_seconds=20, failure_risk=0.1)
                  for i, (gain, information) in enumerate([(0.0008, 0.8), (0.0, 0.9), (0.0015, 0.7)])]
    graph = ExperimentPathGraph(tmp_path / 'graph.json')
    first = graph.rank(candidates, 600, ValueWeights())
    scale = graph.ranking_gain_scale
    rescaled = [candidate.model_copy(update={'expected_gain': candidate.expected_gain*1000})
                for candidate in candidates]
    second = graph.rank(rescaled, 600, ValueWeights())
    assert [candidate.variant_id for candidate, _ in first] == [candidate.variant_id for candidate, _ in second]
    assert [score for _, score in first] == pytest.approx([score for _, score in second])
    assert graph.ranking_gain_scale == pytest.approx(scale*1000)
    assert graph.selection_signal(rescaled[0], 600)['metric_gain_scale'] == graph.ranking_gain_scale


@pytest.mark.parametrize("maximize,reference,best", [(True, 0.2, 0.23), (False, 0.3, 0.27)])
def test_pending_forecast_tracks_incumbent_and_can_be_refreshed(
    tmp_path: Path, maximize: bool, reference: float, best: float,
) -> None:
    graph = ExperimentPathGraph(tmp_path / 'graph.json')
    change = ChangeRequestArtifact(
        title='unexecuted direction', mutation_class=MutationClass.IMPLEMENTATION,
        research_question='does another representation improve prediction?', rationale='initial estimate',
        expected_gain=0.05, information_gain=0.5, estimated_seconds=50,
        method=MethodDescriptor(family='alternative', components={'features': 'new'},
                                changed_factors=['representation']),
    )
    graph.add_node(PathNode(
        variant_id='reference', title='earlier measured version', mutation_class=MutationClass.IMPLEMENTATION,
        question='test', evidence_summary='measurement', metric=reference, status='adopted',
    ))
    proposal_id = graph.attach_proposals('reference', [change], 1, incumbent_metric=reference)[0][0]
    graph.add_node(PathNode(
        variant_id='best', title='measured', mutation_class=MutationClass.IMPLEMENTATION,
        question='test', evidence_summary='measurement', metric=best, status='adopted',
    ))
    candidate = CandidatePath(variant_id=proposal_id, title=change.title, relation='explore',
                              expected_gain=0.05, information_gain=0.5, estimated_seconds=50,
                              failure_risk=0, method=change.method)
    ranked, _ = graph.rank([candidate], 600, ValueWeights(), maximize_metric=maximize)[0]
    assert ranked.expected_gain == pytest.approx(0.02)
    assert graph.graph.nodes[proposal_id]['expected_gain'] == 0.05

    # Refreshing a pending estimate reuses its identity and original lineage.
    edges = list(graph.graph.edges)
    updated = change.model_copy(update={'expected_gain': 0.004, 'rationale': 'new evidence'})
    refreshed_id, refreshed = graph.attach_proposals('reference', [updated], 2, incumbent_metric=best)[0]
    assert refreshed_id == proposal_id
    assert refreshed.parent_variant_id == 'reference'
    assert list(graph.graph.edges) == edges
    reloaded = ExperimentPathGraph(tmp_path / 'graph.json')
    assert reloaded.graph.nodes[proposal_id]['iteration'] == 1
    assert reloaded.graph.nodes[proposal_id]['estimate_iteration'] == 2
    candidate = candidate.model_copy(update={'expected_gain': 0.004})
    assert reloaded.rank([candidate], 600, ValueWeights(), maximize_metric=maximize)[0][0].expected_gain == 0.004


def test_initial_forecast_does_not_become_incremental_gain_after_first_result(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / 'graph.json')
    change = ChangeRequestArtifact(
        title='initial alternative', mutation_class=MutationClass.IMPLEMENTATION,
        research_question='initial design', rationale='no measured baseline', expected_gain=0.02,
        method=MethodDescriptor(family='unmeasured', components={'features': 'alternative'}),
    )
    proposal_id = graph.attach_proposals(None, [change], 1)[0][0]
    candidate = CandidatePath(variant_id=proposal_id, title=change.title, relation='explore',
                              expected_gain=0.02, information_gain=0.6, estimated_seconds=60,
                              failure_risk=0, method=change.method)
    # A cold-start forecast has no comparison reference even before the first
    # result. Arbitrary numerical optimism must not change its priority.
    ranked, priority = graph.rank([candidate], 600, ValueWeights())[0]
    assert ranked.expected_gain == 0
    optimistic = candidate.model_copy(update={'expected_gain': 200.0})
    assert graph.rank([optimistic], 600, ValueWeights())[0][1] == priority
    assert graph.graph.nodes[proposal_id]['expected_gain'] == 0.02
    graph.add_node(PathNode(variant_id='best', title='measured', mutation_class=MutationClass.IMPLEMENTATION,
                            question='test', evidence_summary='measurement', metric=0.024, status='adopted'))
    assert graph.rank([candidate], 600, ValueWeights())[0][0].expected_gain == 0
    assert graph.frontier_changes()[0][0] == proposal_id


def test_common_component_field_names_do_not_transfer_unrelated_scores(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    historical = MethodDescriptor(
        family="family-a", components={"features": "representation-a", "classifier": "model-a"},
        changed_factors=["factor-a"],
    )
    graph.add_node(PathNode(
        variant_id="parent", title="reference", mutation_class=MutationClass.IMPLEMENTATION,
        question="test", evidence_summary="reference", metric=0.3, method=historical, status="adopted",
    ))
    for index in range(4):
        graph.add_node(PathNode(
            variant_id=f"bad-{index}", parent_variant_id="parent", relation="deepen",
            title="measured worse", mutation_class=MutationClass.IMPLEMENTATION,
            question="test", evidence_summary="worse", metric=0.5, wall_seconds=300, method=historical, status="deferred",
        ))
    candidate = CandidatePath(
        variant_id="new", title="independent method", relation="deepen",
        expected_gain=0.1, information_gain=0.3, estimated_seconds=50, failure_risk=0.2,
        method=MethodDescriptor(
            family="family-b", components={"features": "representation-b", "classifier": "model-b"},
            changed_factors=["factor-b"],
        ),
    )
    calibrated = graph.calibrate(candidate, maximize_metric=False)
    assert calibrated.expected_gain == candidate.expected_gain
    assert calibrated.estimated_seconds == candidate.estimated_seconds
    assert calibrated.failure_risk == candidate.failure_risk


def test_shared_component_value_can_transfer_across_families(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    method = MethodDescriptor(family="family-a", components={"features": "same representation"}, changed_factors=["factor-a"])
    graph.add_node(PathNode(variant_id="parent", title="parent", mutation_class=MutationClass.IMPLEMENTATION,
                            question="test", evidence_summary="reference", metric=0.5, method=method, status="adopted"))
    graph.add_node(PathNode(variant_id="better", parent_variant_id="parent", relation="deepen", title="better",
                            mutation_class=MutationClass.IMPLEMENTATION, question="test", evidence_summary="gain",
                            metric=0.3, wall_seconds=20, method=method, status="adopted"))
    candidate = CandidatePath(
        variant_id="new", title="new family sharing a representation", relation="deepen",
        expected_gain=0.01, information_gain=0.2, estimated_seconds=30, failure_risk=0.1,
        method=MethodDescriptor(family="family-b", components={"features": "same representation"}, changed_factors=["factor-b"]),
    )
    assert graph.calibrate(candidate, maximize_metric=False).expected_gain > candidate.expected_gain


def test_path_graph_transfers_shared_factor_evidence_across_families(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="base",
            title="probability blend",
            mutation_class=MutationClass.COMPOSITION,
            relation="combine",
            question="blend components",
            evidence_summary="measured",
            metric=0.50,
            status="adopted",
            method=MethodDescriptor(
                family="probability_blend",
                components={"word": "word model", "character": "character model"},
                changed_factors=["probability-level composition"],
            ),
        )
    )
    graph.add_node(
        PathNode(
            variant_id="stack",
            title="stacked probabilities",
            parent_variant_id="base",
            relation="combine",
            mutation_class=MutationClass.COMPOSITION,
            question="stack components",
            evidence_summary="measured",
            metric=0.40,
            status="adopted",
            method=MethodDescriptor(
                family="oof_stacking",
                components={"word": "word model", "character": "character model"},
                changed_factors=["probability-level composition", "OOF meta-model"],
            ),
        )
    )
    candidate = CandidatePath(
        variant_id="new-stack",
        title="new probability meta-model",
        relation="combine",
        expected_gain=0.01,
        information_gain=0.1,
        estimated_seconds=100,
        failure_risk=0.2,
        method=MethodDescriptor(
            family="classwise_meta_model",
            components={"word": "word model", "character": "character model"},
            changed_factors=["probability-level composition"],
        ),
    )
    calibrated = graph.calibrate(candidate, maximize_metric=False)
    assert calibrated.expected_gain > candidate.expected_gain


def test_unmeasured_family_is_context_not_an_automatic_priority_bonus(tmp_path: Path) -> None:
    graph = ExperimentPathGraph(tmp_path / "graph.json")
    graph.add_node(
        PathNode(
            variant_id="base",
            title="base",
            mutation_class=MutationClass.IMPLEMENTATION,
            question="base",
            evidence_summary="base",
            metric=0.3,
            status="adopted",
            method=MethodDescriptor(family="linear", components={"x": "base"}),
        )
    )
    for index, metric in enumerate([0.4, 0.5], 1):
        graph.add_node(
            PathNode(
                variant_id=f"bad-{index}",
                title=f"bad {index}",
                parent_variant_id="base",
                relation="deepen",
                mutation_class=MutationClass.CONFIGURATION,
                question="linear change",
                evidence_summary="regression",
                metric=metric,
                status="needs_evidence",
                method=MethodDescriptor(
                    family="linear", components={"x": str(index)}, changed_factors=["x"]
                ),
            )
        )
    repeated = CandidatePath(
        variant_id="repeat",
        title="another linear change",
        relation="explore",
        expected_gain=0.05,
        information_gain=0.5,
        estimated_seconds=30,
        failure_risk=0.1,
        method=MethodDescriptor(family="linear", components={"x": "3"}, changed_factors=["x"]),
    )
    fresh = repeated.model_copy(
        update={
            "variant_id": "fresh",
            "title": "new tree family",
            "method": MethodDescriptor(family="tree", components={"depth": "4"}, changed_factors=["depth"]),
        }
    )
    repeated = repeated.model_copy(update={'failure_risk':0})
    fresh = fresh.model_copy(update={'failure_risk':0})
    ranked = graph.rank([repeated, fresh], 300, ValueWeights(), maximize_metric=False)
    # These relations have no comparable change credit. Family history stays
    # visible to the LLM instead of silently multiplying its estimates.
    assert ranked[0][1] == pytest.approx(ranked[1][1])
    assert graph.selection_signal(repeated,300,maximize_metric=False)['family_unproductive_count']==2
    assert graph.selection_signal(fresh,300,maximize_metric=False)['family_outcome_count']==0


def test_workspace_verifier_and_executor(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        allow_self_reported_metric=True,
    )
    plan = CodePlanArtifact(
        summary="write a runnable toy solution",
        expected_test="writes metric and predictions",
        edits=[
            FileEdit(
                operation="create",
                path="solution.py",
                purpose="toy solution",
                new_text=(
                    "import json\n"
                    "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n"
                    "json.dump({'score': 0.75}, open('metrics.json', 'w', encoding='utf-8'))\n"
                ),
            )
        ],
    )
    change = ChangeRequestArtifact(
        title="toy",
        mutation_class=MutationClass.IMPLEMENTATION,
        research_question="can it run?",
        allowed_files=["solution.py"],
        rationale="test",
    )
    workspace = WorkspaceManager(tmp_path / "runs").create(template)
    WorkspaceManager(tmp_path / "runs").apply_plan(workspace, plan, contract, change)
    assert Verifier().verify(workspace, contract).passed
    run = Executor().run(workspace, contract)
    assert run.return_code == 0
    assert run.metric == 0.75
    assert run.output_files == ["predictions.csv"]


def test_executor_does_not_treat_legacy_timeout_as_single_run_kill(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="long-toy",
        description="long toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[
            sys.executable,
            "-c",
            "import time, json; time.sleep(2); open('predictions.csv','w').write('x\\n'); json.dump({'score': 1}, open('metrics.json','w'))",
        ],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=1,
        execution_check_interval_seconds=1,
        allow_self_reported_metric=True,
    )
    workspace = WorkspaceManager(tmp_path / "runs").create(template)
    run = Executor().run(workspace, contract)
    assert run.return_code == 0
    assert run.metric == 1.0
    assert run.timed_out is False
    assert run.execution_checkpoints


def test_executor_monitor_can_stop_an_abnormal_long_run(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="monitor-toy",
        description="monitor toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[sys.executable, "-c", "import time; time.sleep(10)"],
        metric_name="resolved",
        execution_check_interval_seconds=1,
    )
    workspace = WorkspaceManager(tmp_path / "runs").create(template)
    run = Executor().run(
        workspace,
        contract,
        progress_callback=lambda checkpoint: {
            "action": "terminate",
            "reason": "test monitor observed no progress",
        },
    )
    assert run.return_code != 0
    assert run.timed_out is False
    assert run.termination_reason == "test monitor observed no progress"


def test_workspace_applies_only_a_unique_local_replacement(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "solution.py").write_text(
        "def score(x):\n    return x + 1\n\nprint(score(2))\n", encoding="utf-8"
    )
    contract = TaskContract(
        task_id="patch-toy",
        description="toy",
        workspace_template=str(workspace),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        editable_paths=["solution.py"],
    )
    change = ChangeRequestArtifact(
        title="local replacement",
        mutation_class=MutationClass.IMPLEMENTATION,
        research_question="change one return value",
        allowed_files=["solution.py"],
        rationale="test precise edit",
    )
    plan = CodePlanArtifact(
        summary="change one local statement",
        expected_test="score changes",
        edits=[
            FileEdit(
                operation="replace",
                path="solution.py",
                old_text="    return x + 1\n",
                new_text="    return x + 2\n",
                purpose="adjust score",
            )
        ],
    )
    WorkspaceManager(tmp_path / "runs").apply_plan(workspace, plan, contract, change)
    assert "return x + 2" in (workspace / "solution.py").read_text(encoding="utf-8")


def test_workspace_rejects_full_rewrite_for_child_or_repair_candidate(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "solution.py").write_text("print('parent')\n", encoding="utf-8")
    contract = TaskContract(
        task_id="rewrite-guard-toy",
        description="toy",
        workspace_template=str(workspace),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        editable_paths=["solution.py"],
    )
    change = ChangeRequestArtifact(
        title="child rewrite",
        mutation_class=MutationClass.IMPLEMENTATION,
        parent_variant_id="parent-variant",
        research_question="change one local behavior",
        allowed_files=["solution.py"],
        rationale="test the child rewrite guard",
    )
    plan = CodePlanArtifact(
        summary="invalid whole-file rewrite",
        expected_test="never runs",
        edits=[
            FileEdit(
                operation="rewrite",
                path="solution.py",
                new_text="print('rewritten')\n",
                purpose="should be rejected",
            )
        ],
    )
    try:
        WorkspaceManager(tmp_path / "runs").apply_plan(workspace, plan, contract, change)
    except ValueError as exc:
        assert "local patch" in str(exc)
    else:
        raise AssertionError("child full rewrite should have been rejected")


def test_workspace_rejects_data_file_edits(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    contract = TaskContract(
        task_id="data-protection-toy",
        description="toy",
        workspace_template=str(workspace),
        allowed_data_paths=["train.csv"],
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
    )
    change = ChangeRequestArtifact(
        title="bad data edit",
        mutation_class=MutationClass.IMPLEMENTATION,
        research_question="should be rejected",
        allowed_files=["train.csv"],
        rationale="test data protection",
    )
    plan = CodePlanArtifact(
        summary="bad plan",
        expected_test="never runs",
        edits=[
            FileEdit(
                operation="replace",
                path="train.csv",
                old_text="x,y\n1,0\n",
                new_text="x,y\n1,1\n",
                purpose="invalid data modification",
            )
        ],
    )
    try:
        WorkspaceManager(tmp_path / "runs").apply_plan(workspace, plan, contract, change)
    except PermissionError as exc:
        assert "task data cannot be edited" in str(exc)
    else:
        raise AssertionError("data edit should have been rejected")


class FakeLLM:
    """Provides typed role outputs to test orchestration without an external API."""

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is HypothesisArtifact:
            return HypothesisArtifact(
                observation="no previous result",
                hypothesis="a minimal implementation can produce a valid score",
                evidence_needed=["metric file"],
                comparison_plan="run the solution",
                adoption_condition="score is present",
                fallback_condition="inspect failure",
            )
        if response_model is CandidateProposalArtifact:
            return CandidateProposalArtifact(
                candidates=[
                    ChangeRequestArtifact(
                        title="write toy solution",
                        mutation_class=MutationClass.IMPLEMENTATION,
                        research_question="can a generated program complete the task?",
                        allowed_files=["solution.py"],
                        expected_gain=0.1,
                        information_gain=0.5,
                        estimated_seconds=10,
                        failure_risk=0.1,
                        rationale="establishes a runnable baseline",
                    )
                ]
            )
        if response_model is CandidateSelectionArtifact:
            return CandidateSelectionArtifact(
                selected_index=0,
                reason="the only candidate establishes a runnable baseline",
            )
        if response_model is CodePlanArtifact:
            return CodePlanArtifact(
                summary="write a valid solution",
                expected_test="metric and prediction file exist",
                edits=[
                    FileEdit(
                        operation="create",
                        path="solution.py",
                        purpose="generated toy solution",
                        new_text=(
                            "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n"
                        ),
                    )
                ],
            )
        if response_model is AssessmentArtifact:
            return AssessmentArtifact(
                decision="adopt",
                reason="the measured result is valid",
                reusable_conclusion="minimal implementation produced a valid result",
                applicable_conditions=["toy workspace"],
                next_question="try a stronger feature",
            )
        raise AssertionError(f"unexpected response type: {response_model}")


def test_five_rounds_persist_paired_evidence_and_feed_it_to_next_decision(tmp_path):
    """Exercise the real executor, memory and graph without paid model/training runs."""
    class EvolvingLLM(FakeLLM):
        def __init__(self):
            self.step = 0
            self.compared_contexts = []

        def complete(self, system, user, response_model):
            if response_model is CandidateProposalArtifact:
                self.step += 1
                if self.step > 2:
                    self.compared_contexts.append('whole_declared_change' in user)
                return CandidateProposalArtifact(candidates=[ChangeRequestArtifact(
                    title=f'change {self.step}-{i}', mutation_class=MutationClass.IMPLEMENTATION,
                    research_question='test a measured change', allowed_files=['solution.py'],
                    rationale='compare unchanged evaluation units', expected_gain=0.1,
                    estimated_seconds=1,
                    method=MethodDescriptor(family='test', components={'value': f'{self.step}-{i}'}))
                    for i in range(4)])
            if response_model is CodePlanArtifact:
                return CodePlanArtifact(summary='change output', expected_test='independent evaluation', edits=[
                    FileEdit(operation='create' if self.step == 1 else 'replace', path='solution.py',
                             purpose='one changed value',
                             old_text=None if self.step == 1 else str((self.step-1)/10),
                             new_text=(f"open('predictions.csv','w').write('{self.step/10}')\n"
                                       if self.step == 1 else str(self.step/10)))])
            return super().complete(system, user, response_model)

    public, private = tmp_path/'template', tmp_path/'private'
    public.mkdir()
    private.mkdir()
    (private/'evaluate.py').write_text(
        "import json\nv=float(open('predictions.csv').read())\n"
        "json.dump({'score':v, '_evidence':{'context':{'protocol_id':'test'},'metric_name':'score',"
        "'units':[{'unit_id':'a','block':'first','value':v-0.01},"
        "{'unit_id':'b','block':'second','value':v+0.01}]}},open('metrics.json','w'))\n",
        encoding='utf8')
    contract = TaskContract(task_id='paired-test', description='test', workspace_template=str(public),
        allowed_data_paths=[], run_command=[sys.executable, 'solution.py'],
        private_evaluator_dir=str(private), private_evaluation_command=[sys.executable, 'evaluate.py'],
        metric_name='score', required_outputs=['predictions.csv'], editable_paths=['solution.py'],
        evaluation_context={'protocol_id': 'test'}, finalization_reserve_seconds=0)
    llm = EvolvingLLM()
    trail = GraphEvolve(tmp_path/'state', llm)
    results = trail.run_research(contract, 120, 5)
    assert len(results) == 5 and all(r.completed_research for r in results)
    for result in results[1:]:
        comparison = result.run.comparison
        assert comparison['status'] == 'paired' and comparison['gain'] == pytest.approx(0.1)
        card = trail.experiment_memory.for_variant(result.artifact_ids['variant'])
        assert card.comparison == comparison and card.run_artifact_id == result.artifact_ids['run']
        assert trail.graph.graph.nodes[card.variant_id]['comparison'] == comparison
    assert llm.compared_contexts and all(llm.compared_contexts)


def test_coding_clarification_revises_same_round_then_executes(tmp_path) -> None:
    class ClarifyThenImplement(FakeLLM):
        supports_coding_tools = True

        def __init__(self):
            self.calls = 0
            self.proposals = 0

        def complete(self, system, user, response_model):
            if response_model is CandidateProposalArtifact:
                self.proposals += 1
                if self.proposals > 1:
                    assert "the fold protocol is ambiguous" in user
                    proposal = super().complete(system, user, response_model)
                    proposal.candidates[0].required_invariants = ["use a 3-fold chronological protocol"]
                    return proposal
            return super().complete(system, user, response_model)

        def coding_tool_turn(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                name, args = "request_replan", {"issue": "the fold protocol is ambiguous",
                    "evidence": "two fold counts", "suggested_resolution": "select one protocol"}
            elif self.calls == 2:
                name, args = "create_file", {"path": "solution.py", "purpose": "predict",
                    "content": "open('predictions.csv', 'w').write('prediction\\n1\\n')\n"}
            else:
                name, args = "finish", {"summary": "implementation", "expected_test": "run"}
            return {"role": "assistant", "tool_calls": [{"id": str(self.calls), "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}

    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w'))\n", encoding="utf-8")
    contract = TaskContract(task_id="clarify-round", description="test", workspace_template=str(template),
                            allowed_data_paths=[], run_command=[sys.executable, "solution.py"],
                            evaluation_command=[sys.executable, "evaluate.py"], metric_name="score",
                            editable_paths=["solution.py"], required_outputs=["predictions.csv"])
    trail = GraphEvolve(tmp_path / "state", ClarifyThenImplement())
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert [result.completed_research for result in results] == [False, True]
    assert [result.iteration for result in results] == [1, 1]
    assert results[0].run is None
    feedback = trail.store.get(results[0].artifact_ids["coding_replan_request"])
    assert feedback["payload"]["evidence"] == "two fold counts"
    assert results[-1].run.metric == 0.8


def test_tool_coder_repairs_execution_failure_using_actual_feedback(tmp_path) -> None:
    class RepairingToolLLM(FakeLLM):
        supports_coding_tools = True

        def __init__(self):
            self.calls = 0

        def coding_tool_turn(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                name, args = "create_file", {"path": "solution.py", "purpose": "predict",
                    "content": "raise RuntimeError('repair me')\n"}
            elif self.calls in (2, 5):
                name, args = "finish", {"summary": "implementation", "expected_test": "run"}
            elif self.calls == 3:
                assert "repair me" in messages[1]["content"]
                name, args = "read_file", {"path": "solution.py"}
            else:
                name, args = "edit_file", {"path": "solution.py", "old_string": "raise RuntimeError('repair me')",
                    "new_string": "open('predictions.csv', 'w').write('prediction\\n1\\n')", "purpose": "repair"}
            return {"role": "assistant", "tool_calls": [{"id": str(self.calls), "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}

    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w'))\n", encoding="utf-8")
    contract = TaskContract(task_id="tool-repair", description="test", workspace_template=str(template),
                            allowed_data_paths=[], run_command=[sys.executable, "solution.py"],
                            evaluation_command=[sys.executable, "evaluate.py"], metric_name="score",
                            editable_paths=["solution.py"], required_outputs=["predictions.csv"])
    trail = GraphEvolve(tmp_path / "state", RepairingToolLLM())
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 1 and results[0].completed_research
    assert results[0].run.metric == 0.8
    assert results[0].artifact_ids["repair"]


class DeadlineDuringMemoryFakeLLM(FakeLLM):
    """Simulates the shared budget expiring during post-run memory writing."""

    def __init__(self) -> None:
        self.assessment_calls = 0

    def set_deadline(self, deadline: float | None) -> None:
        self.deadline = deadline

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is AssessmentArtifact:
            self.assessment_calls += 1
            if self.assessment_calls == 2:
                raise LLMDeadlineExceeded("research budget exhausted during memory write")
            return AssessmentArtifact(decision="adopt", reason="valid result")
        return super().complete(system, user, response_model)


class RepairingFakeLLM(FakeLLM):
    """First implementation fails; the coding role repairs it from the failure record."""

    def __init__(self) -> None:
        self.code_plan_calls = 0

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is RecoveryArtifact:
            return RecoveryArtifact(
                failure_class="runtime",
                diagnosis="the solution raises before writing predictions",
                repair_directions=["replace the failing body with prediction output"],
                preserve_question=True,
                return_to_reflection_reason="repair the current implementation",
            )
        if response_model is CodePlanArtifact:
            self.code_plan_calls += 1
            content = (
                "raise RuntimeError('intentional first-pass failure')\n"
                if self.code_plan_calls == 1
                else "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n"
            )
            return CodePlanArtifact(
                summary="first attempt or autonomous repair",
                expected_test="prediction file exists",
                edits=[
                    FileEdit(
                        operation="create" if self.code_plan_calls == 1 else "replace",
                        path="solution.py",
                        purpose="solution",
                        old_text=None if self.code_plan_calls == 1 else "raise RuntimeError('intentional first-pass failure')\n",
                        new_text=content,
                    )
                ],
            )
        return super().complete(system, user, response_model)


class SemanticRetryFakeLLM(FakeLLM):
    """Keeps repairing through more than the legacy three-review threshold."""

    supports_implementation_review = True

    def __init__(self) -> None:
        self.code_plan_calls = 0
        self.review_calls = 0
        self.seen_markers: list[int] = []

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is ImplementationReviewArtifact:
            self.review_calls += 1
            context = json.loads(user.split("Context:\n", 1)[1])
            # Every review must see the complete delta from the original
            # parent, including changes made before the latest local repair.
            actual_diff = ''.join(segment['diff'] for segment in context['review_segment']['segments'])
            assert "predictions.csv" in actual_diff
            assert f"# marker {self.review_calls - 1}" in actual_diff
            assert context["change"]["mutation_class"] == "implementation"
            assert all("new_text" not in edit and "old_text" not in edit
                       for edit in context["plan"]["edits"])
            passed = self.review_calls >= 5
            return ImplementationReviewArtifact(
                passed=passed,
                summary="review passed" if passed else "repairable review issue",
                checks=["the current source is inspected"],
                issues=[] if passed else ["fix the current implementation locally"],
            )
        if response_model is RecoveryArtifact:
            return RecoveryArtifact(
                failure_class="implementation_review",
                diagnosis="the current source has one repairable issue",
                repair_directions=["apply the next local marker update"],
                preserve_question=True,
                return_to_reflection_reason="continue repairing the same candidate",
            )
        if response_model is CodePlanArtifact:
            self.code_plan_calls += 1
            if self.code_plan_calls > 1:
                expected_marker = self.code_plan_calls - 2
                assert f"# marker {expected_marker}" in user
                self.seen_markers.append(expected_marker)
            if self.code_plan_calls == 1:
                edit = FileEdit(
                    operation="create",
                    path="solution.py",
                    purpose="initial valid toy implementation",
                    new_text=(
                        "# marker 0\n"
                        "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n"
                    ),
                )
            else:
                old_marker = self.code_plan_calls - 2
                new_marker = self.code_plan_calls - 1
                edit = FileEdit(
                    operation="replace",
                    path="solution.py",
                    old_text=f"# marker {old_marker}\n",
                    purpose="apply the next local repair",
                    new_text=f"# marker {new_marker}\n",
                )
            return CodePlanArtifact(
                summary="initial plan or local repair",
                expected_test="prediction file exists",
                edits=[edit],
            )
        return super().complete(system, user, response_model)


class ReplanReviewFakeLLM(FakeLLM):
    """The review identifies a candidate contract that source cannot satisfy."""

    supports_implementation_review = True

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is ImplementationReviewArtifact:
            return ImplementationReviewArtifact(
                passed=False,
                decision="replan",
                replan_required=True,
                summary="the candidate asks source code to report a private score",
                issues=["move the private-score comparison to the controller"],
                candidate_adjustments=[
                    "remove the private-score output invariant",
                    "retain only prediction validity and public validation checks",
                ],
            )
        return super().complete(system, user, response_model)


class ChurningReplanFakeLLM(ReplanReviewFakeLLM):
    """Paraphrased infeasible contracts must not consume the whole run budget."""

    def __init__(self) -> None:
        self.proposal_calls = 0

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        proposal = super().complete(system, user, response_model)
        if response_model is not CandidateProposalArtifact:
            return proposal
        self.proposal_calls += 1
        change = proposal.candidates[0].model_copy(
            update={
                "required_invariants": [
                    f"solution reports private score using strategy {self.proposal_calls}"
                ],
                "method": MethodDescriptor(
                    family="toy",
                    components={"predictor": f"strategy {self.proposal_calls}"},
                    changed_factors=["implementation"],
                ),
            }
        )
        return proposal.model_copy(update={"candidates": [change]})


class ReplanThenPassFakeLLM(FakeLLM):
    supports_implementation_review = True

    def __init__(self) -> None:
        self.proposal_calls = 0
        self.review_calls = 0

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is CandidateProposalArtifact:
            self.proposal_calls += 1
            if self.proposal_calls == 2:
                assert "remove the private-score output invariant" in user
            required_invariant = (
                "solution code reports the private score"
                if self.proposal_calls == 1
                else "solution code writes valid predictions"
            )
            return CandidateProposalArtifact(
                candidates=[
                    ChangeRequestArtifact(
                        title="write toy solution",
                        mutation_class=MutationClass.IMPLEMENTATION,
                        research_question="can a generated program complete the task?",
                        allowed_files=["solution.py"],
                        required_invariants=[required_invariant],
                        expected_gain=0.1,
                        information_gain=0.5,
                        estimated_seconds=10,
                        failure_risk=0.1,
                        rationale="establishes a runnable baseline",
                        method=MethodDescriptor(
                            family="toy",
                            components={
                                "predictor": (
                                    "constant with private-score reporting"
                                    if self.proposal_calls == 1
                                    else "constant with prediction-only output"
                                )
                            },
                            changed_factors=["implementation"],
                        ),
                    )
                ]
            )
        if response_model is ImplementationReviewArtifact:
            self.review_calls += 1
            if self.review_calls == 1:
                return ImplementationReviewArtifact(
                    passed=False,
                    decision="replan",
                    replan_required=True,
                    summary="private score is unavailable to solution code",
                    candidate_adjustments=["remove the private-score output invariant"],
                )
            return ImplementationReviewArtifact(
                passed=True, decision="pass", summary="candidate is executable"
            )
        return super().complete(system, user, response_model)


class AssessmentFailureFakeLLM(FakeLLM):
    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is AssessmentArtifact:
            raise RuntimeError("assessment provider is unavailable")
        return super().complete(system, user, response_model)


class PreflightRepairingFakeLLM(FakeLLM):
    """The first plan targets an existing file with create; repair must recover it."""

    def __init__(self) -> None:
        self.code_plan_calls = 0

    def complete(self, system: str, user: str, response_model):  # type: ignore[no-untyped-def]
        if response_model is RecoveryArtifact:
            return RecoveryArtifact(
                failure_class="edit",
                diagnosis="the requested file operation does not match the current workspace",
                repair_directions=["replace the existing entrypoint locally"],
                preserve_question=True,
                return_to_reflection_reason="repair the current implementation",
            )
        if response_model is CodePlanArtifact:
            self.code_plan_calls += 1
            if self.code_plan_calls == 1:
                edit = FileEdit(
                    operation="create",
                    path="solution.py",
                    purpose="intentionally exercises preflight repair",
                    new_text="open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n",
                )
            else:
                old = "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n0\\n')\n"
                edit = FileEdit(
                    operation="replace",
                    path="solution.py",
                    old_text=old,
                    purpose="repair the existing entrypoint",
                    new_text="open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n",
                )
            return CodePlanArtifact(
                summary="initial edit or preflight repair",
                expected_test="prediction file exists",
                edits=[edit],
            )
        return super().complete(system, user, response_model)


def test_preflight_repair_does_not_consume_research_round(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "solution.py").write_text(
        "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n0\\n')\n",
        encoding="utf-8",
    )
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="preflight-repair-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    llm = PreflightRepairingFakeLLM()
    trail = GraphEvolve(tmp_path / "project", llm)
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 1
    assert results[0].completed_research
    assert results[0].run is not None and results[0].run.metric == 0.8
    assert llm.code_plan_calls == 2
    bug_paths = list((tmp_path / "project").rglob("bugs.jsonl"))
    assert bug_paths
    assert len(BugMemory(bug_paths[0].parent).read()) >= 1
    card_paths = list((tmp_path / "project").rglob("cards.jsonl"))
    assert card_paths and card_paths[0].read_text(encoding="utf-8").strip()


def test_semantic_review_retries_until_recovery_succeeds(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="semantic-retry-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        max_semantic_review_retries=3,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    llm = SemanticRetryFakeLLM()
    trail = GraphEvolve(tmp_path / "project", llm)
    result = trail.run_iteration(contract, remaining_seconds=120)
    assert result.completed_research
    assert result.run is not None and result.run.metric == 0.8
    variant_id = result.artifact_ids['variant']
    report = result.run.implementation_summary
    assert report.startswith('Coding report (not metric evidence):')
    assert trail.graph.graph.nodes[variant_id]['implementation_summary'] == report
    card = trail.experiment_memory.for_variant(variant_id)
    assert card is not None and card.implementation_summary == report
    assert trail.experiment_memory.graph.nodes[card.card_id]['implementation_summary'] == report
    context = _context('next decision', state={'graph_context': [dict(trail.graph.graph.nodes[variant_id])],
                                             'memory_context': [card.model_dump()]}, run=result.run)
    payload = json.loads(context.split('Context:\n', 1)[1])
    assert report in payload['run']['implementation_summary']
    assert report in payload['state']['graph_context'][0]['implementation_summary']
    assert payload['state']['memory_context'][0]['method_reference'] == variant_id
    assert llm.review_calls == 5
    assert llm.code_plan_calls == 5
    assert llm.seen_markers == [0, 1, 2, 3]


def test_review_replans_unsatisfiable_candidate_without_repair_loop(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="replan-review-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    result = GraphEvolve(tmp_path / "project", ReplanReviewFakeLLM()).run_iteration(
        contract, remaining_seconds=120
    )
    assert not result.completed_research
    assert result.assessment is None
    assert result.resume_mode == "replan"
    assert result.run is not None and result.run.return_code == -8


def test_replanned_candidate_runs_in_same_research_round(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="replanned-candidate-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    llm = ReplanThenPassFakeLLM()
    trail = GraphEvolve(tmp_path / "project", llm)
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 2
    assert [result.completed_research for result in results] == [False, True]
    assert [result.iteration for result in results] == [1, 1]
    assert results[-1].run is not None and results[-1].run.metric == 0.8
    assert llm.proposal_calls == llm.review_calls == 2
    assert sorted(
        node.get("status")
        for _, node in trail.graph.graph.nodes(data=True)
        if node.get("node_type") == "proposal"
    ) == ["adopted_outcome", "replan_rejected"]
    revision_edges = [
        (source, target)
        for source, target, edge in trail.graph.graph.edges(data=True)
        if edge.get("edge_type") == "replan"
    ]
    assert len(revision_edges) == 1
    assert trail.graph.graph.nodes[revision_edges[0][0]]["status"] == "replan_rejected"
    assert trail.graph.graph.nodes[revision_edges[0][1]]["status"] == "adopted_outcome"


def test_resumed_session_keeps_round_limit_and_replan_feedback(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="resumed-replan-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    llm = ReplanThenPassFakeLLM()
    root = tmp_path / "project"
    initial = GraphEvolve(root, llm, project_id="resumed-replan-toy")
    first = initial.run_iteration(contract, remaining_seconds=120)
    assert first.resume_mode == "replan"
    assert initial.session is not None
    session_id = initial.session.session_id
    # An interrupted process may have started the next attempt without finishing it.
    assert initial.project is not None
    initial.projects.append_event(
        initial.project, session_id, "research_state", {"iteration": 1}
    )

    resumed = GraphEvolve(
        root, llm, session_id=session_id, project_id="resumed-replan-toy"
    )
    results = resumed.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 1
    assert results[0].completed_research
    assert results[0].iteration == 1
    assert llm.proposal_calls == llm.review_calls == 2

    already_complete = GraphEvolve(
        root, llm, session_id=session_id, project_id="resumed-replan-toy"
    )
    assert already_complete.run_research(
        contract, total_seconds=120, max_iterations=1
    ) == []
    assert llm.proposal_calls == llm.review_calls == 2


def test_repeated_unsatisfiable_candidate_stops_without_loop(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="replan-repeat-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
    )
    trail = GraphEvolve(tmp_path / "project", ReplanReviewFakeLLM())
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 1
    assert not results[0].completed_research
    assert trail.project is not None and trail.session is not None
    stop_events = [
        event
        for event in trail.projects.events(trail.project, trail.session.session_id)
        if event["kind"] == "research_stop"
    ]
    assert len(stop_events) == 1
    assert "no new or revisitable executable node" in stop_events[0]["payload"]["reason"]


def test_distinct_unsatisfiable_replans_hit_separate_safety_cap(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="replan-churn-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        max_replan_steps=3,
        max_repair_steps=100,
    )
    llm = ChurningReplanFakeLLM()
    trail = GraphEvolve(tmp_path / "project", llm)
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == llm.proposal_calls == 3
    assert all(result.resume_mode == "replan" for result in results)
    assert all(result.iteration == 1 and not result.completed_research for result in results)
    assert trail.project is not None and trail.session is not None
    stop_events = [
        event
        for event in trail.projects.events(trail.project, trail.session.session_id)
        if event["kind"] == "research_stop"
    ]
    assert stop_events[-1]["payload"]["consecutive_replans"] == 3


def test_valid_metric_survives_assessment_provider_failure(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="assessment-outage-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        protected_paths=["evaluate.py", "metrics.json"],
    )
    trail = GraphEvolve(tmp_path / "project", AssessmentFailureFakeLLM())
    try:
        trail.run_iteration(contract, remaining_seconds=120)
    except RuntimeError as error:
        assert "assessment provider" in str(error)
    else:
        raise AssertionError("assessment provider failure should remain visible")
    assert trail.project is not None and trail.session is not None
    assert trail.project.incumbent_metric == 0.8
    assert trail.session.status == "interrupted"
    assert any(
        node.get("metric") == 0.8
        for _, node in trail.graph.graph.nodes(data=True)
        if node.get("node_type") == "outcome"
    )
    assert any(
        node.get("metric") == 0.8
        for node in trail.experiment_memory.graph.nodes.values()
    )


@pytest.mark.parametrize('planning', ['legacy', 'joint', 'resume'])
def test_orchestrator_runs_a_full_adopted_iteration(tmp_path: Path, planning: str) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="orchestration-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    calls = []

    class PlanningLLM(FakeLLM):
        supports_joint_research_planning = planning != 'legacy'

        def complete(self, system, user, response_model):
            calls.append(response_model)
            if response_model is ResearchPlanArtifact:
                return ResearchPlanArtifact(
                    hypothesis=super().complete(system, user, HypothesisArtifact),
                    proposals=super().complete(system, user, CandidateProposalArtifact),
                )
            return super().complete(system, user, response_model)

    trail = GraphEvolve(tmp_path / "project", PlanningLLM())
    original_verify = trail.verifier.verify
    verification_calls = []

    def verify_once(*args, **kwargs):
        verification_calls.append(1)
        return original_verify(*args, **kwargs)

    trail.verifier.verify = verify_once
    hypothesis = FakeLLM().complete('', '', HypothesisArtifact) if planning == 'resume' else None
    result = trail.run_iteration(contract, remaining_seconds=120, hypothesis_override=hypothesis)
    assert result.assessment is not None
    assert result.assessment.decision == "adopt"
    assert result.run is not None and result.run.metric == 0.8
    assert len(verification_calls) == 1
    assert any(node["status"] == "adopted" for node in trail.graph.latest_nodes())
    if planning == 'joint':
        assert calls[:2] == [ResearchPlanArtifact, CandidateSelectionArtifact]
        assert HypothesisArtifact not in calls and CandidateProposalArtifact not in calls
    elif planning == 'resume':
        assert ResearchPlanArtifact not in calls and HypothesisArtifact not in calls
        assert calls[0] is CandidateProposalArtifact


def test_budget_interruption_does_not_call_recovery_or_penalize_the_method(tmp_path, monkeypatch):
    from graphevolve.schemas import RunArtifact

    template = tmp_path/'template'
    template.mkdir()
    contract = TaskContract(task_id='budget-interrupt', description='test', workspace_template=str(template),
        allowed_data_paths=[], run_command=[sys.executable, 'solution.py'], metric_name='score',
        allow_self_reported_metric=True)
    trail = GraphEvolve(tmp_path/'project', FakeLLM())
    monkeypatch.setattr(trail.executor, 'run', lambda *a, **kw: RunArtifact(
        command=contract.run_command, return_code=-4, timed_out=True, wall_seconds=1,
        stdout='', stderr='research budget deadline reached', budget_exhausted=True))

    def unexpected_recovery(*args, **kwargs):
        raise AssertionError('Budget interruption must not invoke an LLM repair diagnosis')

    monkeypatch.setattr(trail.recovery, 'diagnose', unexpected_recovery)
    results = trail.run_research(contract, total_seconds=120, max_iterations=5)
    assert len(results) == 1 and results[0].resume_mode == 'budget'
    assert not results[0].completed_research
    outcomes = [n for n in trail.graph.latest_nodes() if n.get('node_type') == 'outcome']
    assert outcomes and outcomes[0]['status'] == 'needs_evidence' and outcomes[0]['metric'] is None
    assert trail.session.status == 'completed'


def test_budget_deadline_stops_cleanly_after_valid_run(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="budget-stop-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    trail = GraphEvolve(tmp_path / "project", DeadlineDuringMemoryFakeLLM())
    results = trail.run_research(contract, total_seconds=120, max_iterations=20)

    assert results == []
    assert trail.session is not None and trail.session.status == "completed"
    assert trail.project is not None and trail.project.incumbent_metric == 0.8
    candidates = trail.projects.session_candidates(trail.project, trail.session.session_id)
    assert candidates and candidates[0].metric == 0.8
    events = trail.projects.events(trail.project, trail.session.session_id, limit=100)
    assert any(event["kind"] == "budget_interruption" for event in events)
    assert any(event["kind"] == "budget_stop" for event in events)
    dashboard = (
        trail.projects.project_path(trail.project)
        / "sessions"
        / trail.session.session_id
        / "dashboard.html"
    )
    assert dashboard.exists()


def test_dashboard_shows_brand_score_series_and_candidate_comparison(tmp_path: Path) -> None:
    from graphevolve.dashboard import write_dashboard

    target = write_dashboard(
        tmp_path / "dashboard.html",
        {
            "project": {"project_id": "toy-dashboard"},
            "session": {"session_id": "session", "status": "completed"},
            "events": [
                {"kind": "iteration_finished", "payload": {"iteration": 1, "metric": 0.8, "completed_research": True}},
                {"kind": "iteration_finished", "payload": {"iteration": 2, "metric": 0.6, "completed_research": True}},
            ],
            "artifacts": [
                {
                    "kind": "candidate_priorities",
                    "created_at": "2026-01-01T00:00:00Z",
                    "payload": {
                        "iteration": 2,
                        "ranked": [
                            {"priority": 0.9, "candidate": {"variant_id": "p", "title": "candidate"}, "graph_signal": {"feasible": True}}
                        ],
                    },
                }
            ],
            "method_graph": {"nodes": [], "edges": []},
            "memory_graph": {"nodes": [], "edges": []},
        },
    )
    html = target.read_text(encoding="utf-8")
    assert "GraphEvolve v" in html
    assert "每轮主指标变化" in html
    assert "每轮候选方法排序" in html
    assert "__BRAND__" not in html
    assert 'role="status">已结束</strong>' in html
    assert 'data-state="completed"' in html
    assert 'session.json' in html and 'syncRunStatus' in html


def test_dashboard_is_available_immediately_after_session_creation(tmp_path: Path, monkeypatch) -> None:
    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="initial-dashboard-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        protected_paths=[],
    )
    trail = GraphEvolve(tmp_path / "project", FakeLLM(), project_id="initial-dashboard")
    trail._ensure_project_session(contract)

    assert trail.project is not None and trail.session is not None
    dashboard = (
        trail.projects.project_path(trail.project)
        / "sessions"
        / trail.session.session_id
        / "dashboard.html"
    )
    assert dashboard.exists()
    assert "GraphEvolve v" in dashboard.read_text(encoding="utf-8")
    first = trail.session_id
    trail.projects.append_event(trail.project, first, 'research_action_started',
                                {'action_id': 'first-action', 'action': 'probe', 'action_index': 1})
    second = trail.projects.start_session(trail.project)
    trail.projects.append_event(trail.project, second.session_id, 'research_action_started',
                                {'action_id': 'second-action', 'action': 'stop', 'action_index': 1})
    project_path = trail.projects.project_path(trail.project)
    (project_path/'stream_progress.json').write_text(
        json.dumps({'status': 'completed'}), encoding='utf8')
    captured = []
    monkeypatch.setattr('graphevolve.orchestrator.write_dashboard',
                        lambda target, payload: captured.append(payload) or Path(target))
    trail.export_dashboard(project_path/'dashboard.html', session_id=second.session_id)
    project_actions = [event for event in captured[-1]['events']
                       if event['kind'] == 'research_action_started']
    assert [event['payload']['action_id'] for event in project_actions] == ['first-action', 'second-action']
    assert [event['stage_index'] for event in project_actions] == [1, 2]
    assert captured[-1]['event_scope'] == 'project'
    trail.export_dashboard(dashboard, session_id=first)
    assert captured[-1]['event_scope'] == 'session'
    assert not any(event['payload'].get('action_id') == 'second-action' for event in captured[-1]['events'])


def test_orchestrator_repairs_a_failed_generated_program(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="repair-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        max_repair_attempts=1,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    trail = GraphEvolve(tmp_path / "project", RepairingFakeLLM())
    result = trail.run_iteration(contract, remaining_seconds=120)
    assert result.assessment is not None and result.assessment.decision == "adopt"
    assert result.run is not None and result.run.metric == 0.8
    assert trail.coding.llm.code_plan_calls == 2


def test_invalid_repair_response_recovers_without_reapplying_or_counting_a_round(tmp_path: Path) -> None:
    class InvalidRepairLLM(RepairingFakeLLM):
        invalid_returned = False

        def complete(self, system, user, response_model):
            if response_model is CodePlanArtifact and self.code_plan_calls == 1:
                if not self.invalid_returned:
                    self.invalid_returned = True
                    raise LLMOutputValidationError("replace requires old_text and no symbol")
                assert "repair plan validation failed" in user
                assert "intentional first-pass failure" in user
            return super().complete(system, user, response_model)

    template = tmp_path / "template"
    template.mkdir()
    (template / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.8}, open('metrics.json', 'w'))\n", encoding="utf-8",
    )
    contract = TaskContract(
        task_id="invalid-patch", description="toy", workspace_template=str(template),
        allowed_data_paths=[], run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"], metric_name="score",
        required_outputs=["predictions.csv"], protected_paths=["evaluate.py", "metrics.json"],
        timeout_seconds=30,
    )
    trail = GraphEvolve(tmp_path / "project", InvalidRepairLLM())
    results = trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert len(results) == 1 and results[0].completed_research
    assert results[0].run.metric == 0.8
    assert trail.session.status == "completed"
    bug_path = trail.projects.project_path(trail.project) / "memory" / "bugs.jsonl"
    bugs = [json.loads(line) for line in bug_path.read_text(encoding="utf-8").splitlines()]
    assert sum(bug["phase"] == "planning" for bug in bugs) == 1
    assert sum(bug["phase"] == "execution" for bug in bugs) == 1


def test_unexpected_planning_error_marks_session_interrupted(tmp_path: Path) -> None:
    class BrokenPlanner(FakeLLM):
        def set_deadline(self, deadline):
            self.deadline = deadline

        def complete(self, system, user, response_model):
            if response_model is CodePlanArtifact:
                raise RuntimeError("unexpected planning failure")
            return super().complete(system, user, response_model)

    template = tmp_path / "template"
    template.mkdir()
    contract = TaskContract(
        task_id="broken-planner", description="toy", workspace_template=str(template),
        allowed_data_paths=[], run_command=[sys.executable, "solution.py"], metric_name="score",
    )
    llm = BrokenPlanner()
    trail = GraphEvolve(tmp_path / "project", llm)
    with pytest.raises(RuntimeError, match="unexpected planning failure"):
        trail.run_research(contract, total_seconds=120, max_iterations=1)
    assert trail.session.status == "interrupted"
    assert llm.deadline is None
    session_dir = trail.projects.project_path(trail.project) / "sessions" / trail.session.session_id
    assert json.loads((session_dir / "session.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    events = [json.loads(line) for line in (session_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event["kind"] == "research_interrupted" for event in events)
    assert not any(event["kind"] == "iteration_finished" for event in events)
    assert (session_dir / "dashboard.html").exists()


def test_external_evaluator_overwrites_model_reported_metric(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "solution.py").write_text(
        "import json\n"
        "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n"
        "json.dump({'score': 0.1}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    (workspace / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.9}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="evaluated-toy",
        description="toy",
        workspace_template=str(workspace),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["evaluate.py", "metrics.json"],
    )
    assert Verifier().verify(workspace, contract).passed
    result = Executor().run(workspace, contract)
    assert result.return_code == 0
    assert result.evaluation_return_code == 0
    assert result.metric == 0.9


def test_executor_collects_auxiliary_metrics_and_constraints(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "solution.py").write_text(
        "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n",
        encoding="utf-8",
    )
    (workspace / "evaluate.py").write_text(
        "import json\njson.dump({'score': 0.9, 'stability': 0.72}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="multi-metric-toy",
        description="toy",
        workspace_template=str(workspace),
        allowed_data_paths=[],
        run_command=[sys.executable, "solution.py"],
        evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        auxiliary_metric_names=["stability"],
        metric_constraints={"stability": 0.8},
        required_outputs=["predictions.csv"],
        protected_paths=["evaluate.py", "metrics.json"],
    )
    result = Executor().run(workspace, contract)
    assert result.metrics == {"score": 0.9, "stability": 0.72}
    assert result.metric == 0.9
    assert result.metric_constraints_passed is False


def test_private_evaluator_keeps_labels_out_of_public_workspace(tmp_path: Path) -> None:
    public = tmp_path / "public"
    private = tmp_path / "private"
    public.mkdir()
    private.mkdir()
    (public / "solution.py").write_text(
        "open('predictions.csv', 'w', encoding='utf-8').write('prediction\\n1\\n')\n",
        encoding="utf-8",
    )
    (private / "labels.txt").write_text("1\n", encoding="utf-8")
    (private / "evaluate.py").write_text(
        "import json\n"
        "assert open('labels.txt', encoding='utf-8').read().strip() == '1'\n"
        "assert open('predictions.csv', encoding='utf-8').read().strip().endswith('1')\n"
        "json.dump({'score': 0.9}, open('metrics.json', 'w', encoding='utf-8'))\n",
        encoding="utf-8",
    )
    contract = TaskContract(
        task_id="private-eval-toy",
        description="toy",
        workspace_template=str(public),
        allowed_data_paths=[],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        private_evaluator_dir=str(private),
        private_evaluation_command=[sys.executable, "evaluate.py"],
        metric_name="score",
        required_outputs=["predictions.csv"],
        timeout_seconds=30,
        protected_paths=["metrics.json"],
    )
    public_context = contract.llm_context()
    assert "private_evaluator_dir" not in public_context
    assert "private_evaluation_command" not in public_context
    assert str(private) not in str(public_context)
    assert "independent evaluator" in public_context["metric_boundary"]
    assert "unavailable to solution code" in public_context["metric_boundary"]
    result = Executor().run(public, contract)
    assert result.return_code == 0
    assert result.metric == 0.9
    assert not (public / "labels.txt").exists()
    assert not (public / "metrics.json").exists()


def test_project_candidate_can_be_adopted_and_reused(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    (template / "train.csv").write_text("feature,target\n1,0\n", encoding="utf-8")
    (template / "evaluate.py").write_text("print('ok')\n", encoding="utf-8")
    contract = TaskContract(
        task_id="versioned-toy",
        description="toy",
        workspace_template=str(template),
        allowed_data_paths=["train.csv"],
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        metric_name="score",
    )
    manager = ProjectManager(tmp_path / "state")
    project = manager.ensure_project(contract, project_id="toy-primary")
    sibling = manager.ensure_project(contract, project_id="toy-alternative")
    assert project.repository != sibling.repository
    session = manager.start_session(project)
    candidate = manager.create_candidate(project, session, contract, None)
    workspace = Path(candidate.workspace)
    assert (workspace / "train.csv").exists()
    (workspace / "solution.py").write_text("print('first')\n", encoding="utf-8")
    adopted = manager.adopt_candidate(
        project, candidate, ["solution.py"], "first solution", 0.8
    )
    assert adopted.status == "adopted"
    assert adopted.commit
    child = manager.create_candidate(project, session, contract, adopted.variant_id)
    assert "first" in (Path(child.workspace) / "solution.py").read_text(
        encoding="utf-8"
    )
    manager.set_incumbent(project, adopted.variant_id)
    assert manager.load_project("toy-primary").incumbent_commit == adopted.commit
    # A measured, unadopted legacy branch must remain a real code parent.
    (Path(child.workspace) / "solution.py").write_text("print('alternative')\n", encoding="utf-8")
    (Path(child.workspace) / "generated-output.txt").write_text("not source", encoding="utf-8")
    manager.record_candidate(project, child, status="deferred", metric=0.7)
    grandchild = manager.create_candidate(project, session, contract, child.variant_id)
    assert "alternative" in (Path(grandchild.workspace) / "solution.py").read_text(encoding="utf-8")
    assert grandchild.parent_commit != adopted.commit
    assert not (Path(grandchild.workspace) / "generated-output.txt").exists()
    assert manager.load_project("toy-primary").incumbent_commit == adopted.commit
    checkpointed = manager.get_candidate(project, child.variant_id)
    assert checkpointed.commit == grandchild.parent_commit
    # Adopting already frozen sources with untracked outputs must not try an empty commit.
    manager.adopt_candidate(project, checkpointed, ["solution.py"], "promote frozen branch", 0.9)
    assert manager.load_project("toy-primary").incumbent_commit == grandchild.parent_commit
    manager.update_session(project, session, status="paused", next_question="try a child")
    resumed = manager.start_session(project, session.session_id)
    assert resumed.status == "active"
    assert resumed.next_question == "try a child"


def test_memory_graph_links_related_cards_and_exposes_profile(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "memory")
    memory.add(
        MemoryCard(
            task_id="task",
            session_id="session",
            variant_id="v1",
            question="word features",
            conclusion="word reference",
            relation="explore",
            decision="evidence",
            tags=["text"],
            method_family="sparse",
            changed_factors=["word"],
        )
    )
    memory.add(
        MemoryCard(
            task_id="task",
            session_id="session",
            variant_id="v2",
            parent_variant_id="v1",
            question="character features",
            conclusion="combination helps",
            relation="combine",
            decision="adopt",
            tags=["text"],
            method_family="sparse",
            changed_factors=["character"],
        )
    )
    profile = memory.graph_profile("task")
    assert profile["card_count"] == 2
    assert profile["linked_card_count"] >= 1
    edges = memory.graph.edges
    v1_card = next(card_id for card_id, node in memory.graph.nodes.items() if node["variant_id"] == "v1")
    v2_card = next(card_id for card_id, node in memory.graph.nodes.items() if node["variant_id"] == "v2")
    assert any(
        edge["source"] == v1_card and edge["target"] == v2_card and edge["relation"] == "follows"
        for edge in edges
    )
    assert all(edge["source"] != edge["target"] for edge in edges)
    results = memory.search("task", "word reference")
    assert results and results[0]["variant_id"] == "v1"
    assert results[0]["memory_graph_trace"]["card_id"] == results[0]["card_id"]
    assert any(
        edge["relation"] == "follows"
        and edge["direction"] == "descendant"
        for edge in results[0]["memory_graph_trace"]["edges"]
    )
    connected = [row for row in results if row.get("retrieval_source") == "memory_graph"]
    assert connected
    assert connected[0]["memory_graph_trace"]["edges"][0]["relation"] == "follows"
    fallback = memory.search("task", "unseen vocabulary")
    assert fallback and any(
        row["retrieval_source"] == "memory_graph_seed" for row in fallback
    )
    anchored = memory.search(
        "task", "unseen vocabulary", seed_variant_ids=["v2"]
    )
    assert anchored and anchored[0]["variant_id"] == "v2"
    assert anchored[0]["retrieval_source"] == "graph_anchor"
    assert any(
        edge["relation"] == "follows" and edge["direction"] == "ancestor"
        for edge in anchored[0]["memory_graph_trace"]["edges"]
    )


def test_memory_retrieval_keeps_anchored_path_before_lexical_matches(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "memory")
    memory.add(MemoryCard(task_id="task", session_id="s", variant_id="parent",
                          question="earlier", conclusion="parent evidence", decision="evidence", relation="explore"))
    memory.add(MemoryCard(task_id="task", session_id="s", variant_id="child", parent_variant_id="parent",
                          question="current", conclusion="current evidence", decision="adopt", relation="deepen"))
    memory.add(MemoryCard(task_id="task", session_id="s", variant_id="other",
                          question="alpha beta gamma delta", conclusion="alpha beta gamma delta",
                          decision="evidence", relation="explore"))
    result = memory.search("task", "alpha beta gamma delta", limit=2, seed_variant_ids=["child"])
    assert [row["variant_id"] for row in result] == ["child", "parent"]
    assert result[1]["memory_graph_trace"]["edges"][0]["direction"] == "ancestor"


def test_memory_retrieves_multiple_explicit_evidence_parents(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "memory")
    for variant in ("a", "b"):
        memory.add(MemoryCard(task_id="task", session_id="s", variant_id=variant,
                              question=variant, conclusion=f"evidence {variant}",
                              decision="evidence", relation="explore"))
    memory.add(MemoryCard(task_id="task", session_id="s", variant_id="child", parent_variant_id="a",
                          evidence_parent_ids=["b"], question="combine", conclusion="combined",
                          decision="evidence", relation="combine"))
    result = memory.search("task", "unrelated query", limit=3, seed_variant_ids=["child"])
    assert {row["variant_id"] for row in result} == {"a", "b", "child"}
    for row in result:
        if row["variant_id"] != "child":
            assert row["memory_graph_trace"]["edges"][0]["direction"] == "ancestor"


def test_experiment_memory_returns_relevant_cards(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "memory")
    memory.add(
        MemoryCard(
            task_id="task",
            session_id="session",
            variant_id="v1",
            question="does categorical one hot encoding improve accuracy",
            conclusion="one hot encoding improved the validation result",
            relation="deepen",
            decision="adopt",
            tags=["categorical", "encoding"],
        )
    )
    memory.add(
        MemoryCard(
            task_id="task",
            session_id="session",
            variant_id="v2",
            question="does a large neural network fit in memory",
            conclusion="the run exceeded the memory budget",
            relation="recover",
            decision="defer",
            tags=["neural", "memory"],
        )
    )
    results = memory.search("task", "categorical encoding experiment")
    assert results and results[0]["variant_id"] == "v1"
def test_project_specific_key_precedes_shared_environment(tmp_path, monkeypatch):
    import graphevolve.llm as llm

    fake_module = tmp_path / "src" / "graphevolve" / "llm.py"
    fake_module.parent.mkdir(parents=True)
    (tmp_path / ".env").write_text("GRAPHEVOLVE_LLM_API_KEY=project-secret\n", encoding="utf-8")
    monkeypatch.setattr(llm, "__file__", str(fake_module))
    monkeypatch.setenv("GRAPHEVOLVE_LLM_API_KEY", "different-secret")
    monkeypatch.setenv("LLM_API_KEY", "other-project-secret")
    assert llm._api_key_from_project("GRAPHEVOLVE_LLM_API_KEY") == "project-secret"
    assert llm._api_key_from_project("LLM_API_KEY") == "other-project-secret"


def test_coding_request_trace_preserves_context_and_redacts_credentials(tmp_path, monkeypatch):
    llm = object.__new__(OpenAICompatibleLLM)
    llm.log_path = tmp_path / "llm_calls.jsonl"
    llm.client = SimpleNamespace(api_key="local-test-credential")
    monkeypatch.setenv("OTHER_API_KEY", "different-test-credential")
    request = {"model": "test", "messages": [{"role": "user", "content":
               "task local-test-credential different-test-credential"}], "tools": [{"name": "read"}]}
    llm._log_coding_request("call-1", request)
    text = (tmp_path / "coding_requests.jsonl").read_text(encoding="utf-8")
    assert "local-test-credential" not in text
    assert "different-test-credential" not in text
    saved = json.loads(text)
    assert saved["call_id"] == "call-1"
    assert saved["request"]["tools"] == [{"name": "read"}]
    assert saved["request"]["messages"][0]["content"] == "task [REDACTED] [REDACTED]"

