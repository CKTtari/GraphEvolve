"""Integration coverage for autonomous actions, policy history and directed context."""

import json
import sys

import pytest

from graphevolve.orchestrator import GraphEvolve
from graphevolve.research_actions import ResearchController, trace_graph
from graphevolve.schemas import (
    ChangeRequestArtifact,
    CodePlanArtifact,
    ContextPolicy,
    ContextQuery,
    FileEdit,
    ProbeSpec,
    RecoveryArtifact,
    ResearchActionArtifact,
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
        if response_model is ResearchActionArtifact:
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


def test_probe_never_updates_best_and_stop_works_without_candidates(tmp_path):
    contract = make_contract(tmp_path)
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
    engine = GraphEvolve(tmp_path / "state", llm, project_id="clock")
    engine.run_research(contract, 35)
    finished = [
        e
        for e in engine.projects.events(engine.project, engine.session_id)
        if e["kind"] == "research_action_finished"
    ]
    assert len(llm.contexts) == 2 and len(finished) == 2
    assert llm.contexts[1]["remaining_seconds"] == 15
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
            ResearchActionArtifact(action="stop", reason="Done"),
        ]
    )
    engine = GraphEvolve(tmp_path / "state", llm, project_id="no-invented-method")
    results = engine.run_research(contract, 120)
    assert len(results) == 1 and results[0].run.metric is None
    assert results[0].run.return_code == 0 and "schema checked" in results[0].run.stdout
    assert engine.project.incumbent_metric is None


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
