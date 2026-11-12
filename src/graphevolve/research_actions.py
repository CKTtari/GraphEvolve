"""Budgeted research actions with project-local, versioned decision/context policies."""

from __future__ import annotations

import fnmatch
import json
from collections import deque
from pathlib import Path
from typing import Any

from .agents import SYSTEM, _compact_node, _compact_run
from .llm import (
    LLMDeadlineExceeded,
    LLMOutputValidationError,
    LLMRequestTimeout,
    LLMTransientError,
)
from .memory import MemoryCard
from .schemas import (
    CandidatePath,
    ChangeRequestArtifact,
    ContextQuery,
    PathNode,
    ResearchActionArtifact,
    ResearchPolicy,
)

ACTION_INSTRUCTION = """You direct this project. Choose the next action from the actual evidence and domain knowledge.
query retrieves more context; probe implements and runs a scoped diagnostic; experiment implements and fully evaluates
a method; adjust revises this project's research/context policy; stop ends research with the best valid checkpoint.
You may deepen, backtrack, combine, revisit or retire a direction. A probe need not produce the primary metric.
For execution, propose candidates and select one by selected_index, or use an archived proposal's candidate_id.
An existing measured code version is selected via the candidate's parent_variant_id. Evidence citations are distinct.
Each candidate owns its question and intended additions/replacements/removals. Invariants state necessary comparison
boundaries, not permanent choices for later experiments. Representation and preprocessing are revisable method
choices. Before repeating additions or pruning, consider whether an earlier transform discarded useful information.
An evaluation metric's invariance on predictions does not imply the same transform is lossless on model inputs.
A joint-change result is evidence about the whole change; individual component explanations remain hypotheses.
Probe specifies a command, scope, observation to examine, and optional files. Use the task's Python for
Python commands. Set probe.requires_implementation=false to run a diagnostic command directly on a snapshot
without code edits. Outputs and actual checks return to you; interpret them before choosing another action.
All local work and token costs share the budget. API waiting is excluded. Query/adjust are also budgeted actions.
Predicted gains, information values and proposed explanations are estimates. Use the advisory ranking as one input.
An unexecuted candidate's expected_gain=0 may mean an unknown forecast, not measured zero benefit.
You can pause, retire or reopen unexecuted proposals with candidate_updates and a reason, alongside any action.
You can change policy guidance, ranking weights and automatic graph retrieval, request specific graph paths, read
allowed text files, or inspect referenced artifacts. Policy versions and evidence references are recorded.
Task/evaluator contracts define permissions and evaluation. Full evaluations alone update the best checkpoint.
Do useful work without requiring a fixed sequence of questions, diagnostics, candidates or complete evaluations.
Return one concise ResearchActionArtifact. Explain the consequential choice, including a policy revision's purpose."""


def _bounded(value: Any, limit: int) -> Any:
    """Bound optional detail without converting graph records to JSON fragments."""

    def size(item):
        return len(json.dumps(item, ensure_ascii=False))

    if size(value) <= limit:
        return value
    if isinstance(value, str):
        marker = "[truncated]"
        result = value[: max(0, limit - len(marker) - 2)] + marker
        while size(result) > limit and len(result) > len(marker):
            result = result[: max(0, (len(result) - len(marker)) // 2)] + marker
        return result
    if isinstance(value, list):
        result = []
        for index, row in enumerate(value):
            omitted = {"omitted": len(value) - index, "next_offset": index}
            ids = [
                item.get("node_id") or item.get("candidate_id")
                for item in value[index:]
                if isinstance(item, dict)
            ]
            if any(ids):
                omitted["node_ids"] = [identifier for identifier in ids if identifier][
                    :8
                ]
            tail = [omitted] if index < len(value) - 1 else []
            available = limit - size([*result, *tail]) - 4
            # Share capacity across neighbors instead of letting the first
            # verbose node consume the space needed for its parent/path.
            row_limit = available // (len(value) - index)
            packed = _bounded(row, row_limit) if row_limit >= 120 else row
            if size([*result, packed, *tail]) > limit:
                result.append(omitted)
                break
            result.append(packed)
        return result
    if isinstance(value, dict):
        # Identity and provenance remain exact. Optional prose/components can shrink;
        # a caller omits an oversized node rather than damaging its directed trace.
        protected = {
            "id",
            "parent_ids",
            "node_id",
            "candidate_id",
            "variant_id",
            "parent_variant_id",
            "evidence_parent_ids",
            "source",
            "target",
            "edge_trace",
            "artifact_ids",
            "seeds",
            "action_id",
            "policy_version",
            "metric",
            "result_kind",
            "iteration",
            "status",
            "omitted",
            "next_offset",
            "node_ids",
        }
        result = dict(value)
        blocked = set(protected)
        shortened = []
        result["truncated_fields"] = shortened
        blocked.add("truncated_fields")
        while size(result) > limit:
            keys = [
                key
                for key, item in result.items()
                if key not in blocked
                and isinstance(item, (str, list, dict))
                and size(item) > 20
            ]
            if not keys:
                break
            key = max(keys, key=lambda k: size(result[k]))
            old = result[key]
            target = max(20, size(old) - max(64, size(result) - limit))
            new = _bounded(old, target)
            if size(new) >= size(old):
                blocked.add(key)
                continue
            result[key] = new
            if key not in shortened:
                shortened.append(key)
        return result
    return value


def trace_graph(
    nodes: dict,
    edges: list[dict],
    seeds: list[str],
    *,
    direction: str,
    edge_types: list[str],
    depth: int,
    limit: int,
) -> list[dict]:
    """Bounded directed BFS. Traversal direction never changes an edge's meaning."""
    incoming: dict[str, list[dict]] = {}
    outgoing: dict[str, list[dict]] = {}
    for edge in edges:
        if str(edge.get("source")) not in nodes or str(edge.get("target")) not in nodes:
            continue
        if edge.get("edge_type") not in edge_types:
            continue
        outgoing.setdefault(str(edge["source"]), []).append(edge)
        incoming.setdefault(str(edge["target"]), []).append(edge)
    queue = deque((seed, []) for seed in seeds if seed in nodes)
    visited: set[str] = set()
    result = []
    while queue and len(result) < limit:
        identifier, path = queue.popleft()
        if identifier in visited:
            continue
        visited.add(identifier)
        row = _compact_node({**nodes[identifier], "node_id": identifier})
        row["edge_trace"] = path
        result.append(row)
        if len(path) >= depth:
            continue
        if direction in ("ancestors", "both"):
            for edge in incoming.get(identifier, []):
                queue.append(
                    (str(edge["source"]), [*path, _trace_edge(edge, "ancestor")])
                )
        if direction in ("descendants", "both"):
            for edge in outgoing.get(identifier, []):
                queue.append(
                    (str(edge["target"]), [*path, _trace_edge(edge, "descendant")])
                )
    return result


def _trace_edge(edge: dict, direction: str) -> dict:
    return {
        **{
            k: edge[k]
            for k in ("source", "target", "relation", "edge_type")
            if k in edge
        },
        "direction": direction,
    }


class ResearchController:
    def __init__(self, engine, contract, initial_parent: str | None = None):
        self.engine = engine
        self.contract = contract
        engine._ensure_project_session(contract)
        if (
            initial_parent
            and engine.graph.graph.nodes.get(initial_parent, {}).get("node_type")
            != "outcome"
        ):
            raise ValueError("Initial parent must be an outcome in this project")
        self.parent = initial_parent
        self.policy = ResearchPolicy()
        self.policy_id = ""
        self.last_observation: dict = {}
        events = self.events()
        revisions = [e for e in events if e["kind"] == "policy_changed"]
        if revisions:
            self.policy_id = revisions[-1]["payload"]["policy_version"]
            artifact = engine.store.get(self.policy_id)
            if artifact is None:
                raise ValueError("Recorded research policy artifact is missing")
            self.policy = ResearchPolicy.model_validate(artifact["payload"]["policy"])
        else:
            self.change_policy(self.policy, "Initial project policy", [])
        finished = [e for e in events if e["kind"] == "research_action_finished"]
        if finished:
            artifact = engine.store.get(finished[-1]["payload"]["result_id"])
            if artifact:
                self.last_observation = artifact["payload"]["observation"]
                self.parent = (
                    artifact["payload"].get("working_variant_id") or self.parent
                )
        done_ids = {e["payload"]["action_id"] for e in finished}
        unfinished = [
            e["payload"]
            for e in events
            if e["kind"] == "research_action_started"
            and e["payload"]["action_id"] not in done_ids
        ]
        if unfinished:
            self.last_observation = {
                "unfinished_actions": unfinished[-3:],
                "instruction": "Inspect saved artifacts before retrying incomplete work.",
            }

    def events(self) -> list[dict]:
        return self.engine.projects.events(
            self.engine.project, self.engine.session_id, limit=100000
        )

    def event(self, kind: str, payload: dict) -> None:
        self.engine.projects.append_event(
            self.engine.project, self.engine.session_id, kind, payload
        )

    def change_policy(
        self, policy: ResearchPolicy, reason: str, evidence_ids: list[str]
    ) -> str:
        known = set(self.engine.graph.graph.nodes) | set(
            self.engine.experiment_memory.graph.nodes
        )
        if any(identifier not in known for identifier in evidence_ids):
            raise ValueError("Policy evidence must name a node in this project")
        parent = self.policy_id
        self.policy_id = self.engine.store.put(
            "research_policy",
            {
                "project_id": self.engine.project.project_id,
                "session_id": self.engine.session_id,
                "policy": policy.model_dump(mode="json"),
                "reason": reason,
                "evidence_ids": evidence_ids,
            },
            [parent] if parent else [],
        )
        self.policy = policy
        self.event(
            "policy_changed",
            {
                "policy_version": self.policy_id,
                "previous_version": parent,
                "reason": reason,
                "evidence_ids": evidence_ids,
            },
        )
        return self.policy_id

    def query(self, query: ContextQuery) -> dict:
        engine = self.engine
        if query.kind in ("methods", "memory"):
            if query.kind == "methods":
                graph = engine.graph.graph
                nodes = dict(graph.nodes(data=True))
                edges = [
                    {"source": a, "target": b, **d}
                    for a, b, d in graph.edges(data=True)
                ]
                seeds = query.ids or [
                    self.parent or engine.project.incumbent_variant_id
                ]
            else:
                nodes = engine.experiment_memory.graph.nodes
                edges = engine.experiment_memory.graph.edges
                seeds = [
                    key
                    for key, node in nodes.items()
                    if key in query.ids or node.get("variant_id") in query.ids
                ]
                if not seeds:
                    anchor = self.parent or engine.project.incumbent_variant_id
                    seeds = [
                        key
                        for key, node in nodes.items()
                        if node.get("variant_id") == anchor
                    ]
            if not query.ids and not any(seed in nodes for seed in seeds):
                # An empty graph has no path. Expose identifiers as a bounded entry point.
                seeds = list(nodes)[-query.limit :]
            if query.query:
                terms = query.query.casefold().split()
                matches = sorted(
                    nodes,
                    key=lambda key: sum(
                        term in json.dumps(nodes[key], ensure_ascii=False).casefold()
                        for term in terms
                    ),
                    reverse=True,
                )
                seeds = list(dict.fromkeys([*seeds, *matches[: query.limit]]))
            result = trace_graph(
                nodes,
                edges,
                seeds,
                direction=query.direction,
                edge_types=query.edge_types,
                depth=query.depth,
                limit=query.limit,
            )
            return {
                "kind": query.kind,
                "seeds": seeds,
                "nodes": result,
                "query": query.model_dump(mode="json"),
            }
        if query.kind == "artifact":
            # The store can serve multiple projects. Only referenced IDs from this session are readable.
            permitted: set[str] = set()
            reference_keys = {
                "artifact_id",
                "action_id",
                "policy_version",
                "previous_version",
                "result_id",
                "run_id",
            }
            for event in self.events():
                payload = event["payload"]
                permitted.update(
                    value
                    for key, value in payload.items()
                    if key in reference_keys and isinstance(value, str)
                )
                for value in (payload.get("artifact_ids") or {}).values():
                    if isinstance(value, str):
                        permitted.add(value)
                    elif isinstance(value, list):
                        permitted.update(
                            item for item in value if isinstance(item, str)
                        )
            permitted.update(
                card.get("run_artifact_id")
                for card in engine.experiment_memory.graph.nodes.values()
            )
            artifacts = []
            for identifier in query.ids:
                if identifier not in permitted:
                    raise PermissionError(
                        "Artifact must be referenced by this project session"
                    )
                artifact = engine.store.get(identifier)
                if artifact is None:
                    raise ValueError("Artifact ID does not exist")
                artifacts.append(_bounded(artifact, 12000))
            return {"artifacts": artifacts[: query.limit]}
        relative = query.path or ""
        allowed = [*self.contract.allowed_data_paths, *self.contract.editable_paths]
        if not relative or not any(
            fnmatch.fnmatch(relative, pattern) for pattern in allowed
        ):
            raise PermissionError(
                "File queries must address task inputs or editable sources"
            )
        file_parent = (
            query.ids[0]
            if query.ids
            else self.parent or engine.project.incumbent_variant_id
        )
        if (
            file_parent
            and engine.graph.graph.nodes.get(file_parent, {}).get("node_type")
            != "outcome"
        ):
            raise ValueError("File source must identify a project outcome")
        parent = engine.projects.get_candidate(engine.project, file_parent)
        workspace = Path(
            parent.workspace if parent else engine.project.repository
        ).resolve()
        if parent is None and relative in self.contract.allowed_data_paths:
            workspace = Path(self.contract.workspace_template).resolve()
        path = (workspace / relative).resolve()
        if workspace not in path.parents or ".git" in Path(relative).parts:
            raise PermissionError("File query escapes the selected workspace")
        if path.suffix.lower() in {
            ".parquet",
            ".npz",
            ".npy",
            ".pkl",
            ".pickle",
            ".sqlite",
        }:
            return {
                "path": relative,
                "bytes": path.stat().st_size,
                "instruction": "Use a scoped probe to inspect this binary input.",
            }
        lines = []
        with path.open(encoding="utf8") as handle:
            for number, line in enumerate(handle, 1):
                if number >= query.offset:
                    lines.append(f"{number}: {line.rstrip()[:2000]}")
                if len(lines) >= query.lines:
                    break
        return {
            "path": relative,
            "lines": lines,
            "next_offset": query.offset + len(lines),
        }

    def progress(self) -> dict:
        measured = [event['payload'] for event in self.events()
                    if event['kind'] == 'iteration_finished'
                    and event['payload'].get('completed_research', True)
                    and event['payload'].get('metric') is not None]
        best = self.engine.project.incumbent_variant_id
        best_index = next((i for i, row in enumerate(measured) if row.get('variant_id') == best), None)
        return {
            'completed_experiments': len(measured),
            'experiments_since_best': len(measured) - best_index - 1 if best_index is not None else None,
            'best_iteration': measured[best_index].get('iteration') if best_index is not None else None,
            'recent_results': [{key: row.get(key) for key in ('iteration', 'variant_id', 'metric', 'decision')}
                               for row in measured[-6:]],
        }

    def context(self, remaining: int) -> dict:
        engine = self.engine
        policy = self.policy.context
        common = {
            "direction": policy.direction,
            "edge_types": policy.edge_types,
            "depth": policy.depth,
        }
        methods = self.query(
            ContextQuery(kind="methods", limit=policy.method_limit, **common)
        )
        memory = (
            self.query(ContextQuery(kind="memory", limit=policy.memory_limit, **common))
            if policy.memory_limit
            else {"nodes": []}
        )
        frontier = engine.graph.frontier_changes(limit=50)
        candidates = [
            CandidatePath(
                variant_id=identifier,
                parent_variant_id=change.parent_variant_id,
                title=change.title,
                relation=change.relation,
                expected_gain=change.expected_gain,
                information_gain=change.information_gain,
                estimated_seconds=change.estimated_seconds,
                failure_risk=change.failure_risk,
                method=change.method,
                evaluation_context=self.contract.evaluation_context,
            )
            for identifier, change in frontier
        ]
        ranked = engine.graph.rank(
            candidates,
            remaining,
            self.policy.weights,
            maximize_metric=self.contract.maximize_metric,
        )
        # Ranking remains advisory. No forecast-based feasibility filter prevents a selected short probe.
        pending = [
            {
                "candidate_id": c.variant_id,
                "advisory_priority": score,
                "change": dict(frontier)[c.variant_id].model_dump(mode="json"),
            }
            for c, score in ranked[: policy.method_limit]
        ]
        for row in pending:
            if not isinstance(row["advisory_priority"], (int, float)) or abs(
                row["advisory_priority"]
            ) == float("inf"):
                row["advisory_priority"] = None
        counts = {}
        for event in self.events():
            if event["kind"] == "research_action_finished":
                kind = event["payload"]["action"]
                counts[kind] = counts.get(kind, 0) + 1
        return {
            "remaining_seconds": remaining,
            "best_metric": engine.project.incumbent_metric,
            "working_variant_id": self.parent,
            "best_variant_id": engine.project.incumbent_variant_id,
            "action_counts": counts,
            "progress": self.progress(),
            "policy_version": self.policy_id,
            "policy": self.policy.model_dump(mode="json"),
            "methods": methods,
            "memory": memory,
            "pending": pending,
            "last_observation": self.last_observation,
        }

    def decide(self, remaining: int) -> ResearchActionArtifact:
        context = self.context(remaining)
        # Fixed instructions/contract precede mutable policy and working memory.
        fixed = (
            ACTION_INSTRUCTION
            + "\nTask:\n"
            + json.dumps(self.contract.llm_context(), ensure_ascii=False)
        )
        limit = self.policy.context.context_characters
        if len(fixed) >= limit:
            raise ValueError("Context policy cannot hold the complete task contract")
        variable_keys = ("methods", "memory", "pending", "last_observation")
        required = {k: v for k, v in context.items() if k not in variable_keys}
        available = (
            limit - len(fixed) - len(json.dumps(required, ensure_ascii=False)) - 300
        )
        if available < 800:
            raise ValueError(
                "Context policy cannot hold its own policy and required state"
            )
        for key in variable_keys:
            context[key] = _bounded(context[key], available // len(variable_keys))
        packed = json.dumps(context, ensure_ascii=False)
        if len(fixed) + len(packed) > limit:
            raise ValueError(
                "Context policy is too small for current policy and required state"
            )
        context_id = self.engine.store.put(
            "research_context",
            {
                "project_id": self.engine.project.project_id,
                "session_id": self.engine.session_id,
                "policy_version": self.policy_id,
                "context": context,
                "characters": len(fixed) + len(packed),
            },
        )
        self.event(
            "research_context",
            {"artifact_id": context_id, "policy_version": self.policy_id},
        )
        return self.engine.question_agent.llm.complete(
            SYSTEM, fixed + "\nContext:\n" + packed, ResearchActionArtifact
        )

    def choose_change(self, action: ResearchActionArtifact) -> ChangeRequestArtifact:
        engine = self.engine
        if (
            action.action == "probe"
            and not action.candidates
            and action.candidate_id is None
        ):
            # A read-only diagnostic needs an observation and command, not an
            # invented method-selection decision. Preserve it as scoped evidence.
            return ChangeRequestArtifact(
                title=action.probe.observation[:120],
                research_question=action.probe.observation,
                mutation_class="implementation",
                rationale=action.reason,
                parent_variant_id=self.parent or engine.project.incumbent_variant_id,
                allowed_files=self.contract.editable_paths,
                method={
                    "family": "diagnostic",
                    "components": {
                        "scope": action.probe.scope,
                        "command": json.dumps(action.probe.command, ensure_ascii=False),
                    },
                    "changed_factors": [],
                },
            )
        for index, change in enumerate(action.candidates):
            self.validate_references(change)
            # The execution service attaches the selected method. Register only
            # alternatives here so repeat_reason cannot duplicate one action.
            if index == action.selected_index:
                continue
            engine.graph.attach_proposals(
                change.parent_variant_id or engine.project.incumbent_variant_id,
                [change],
                engine._state(self.contract, 1, self.parent).iteration,
                incumbent_metric=engine.project.incumbent_metric,
                result_kind=action.action,
            )
        if action.candidate_id:
            frontier = dict(engine.graph.frontier_changes(limit=100000))
            if action.candidate_id not in frontier:
                raise ValueError(
                    "candidate_id must identify an executable archived proposal"
                )
            change = frontier[action.candidate_id]
        else:
            change = action.candidates[action.selected_index]
        self.validate_references(change)
        return change.model_copy(
            update={
                "allowed_files": self.contract.editable_paths,
                "parent_variant_id": change.parent_variant_id
                or engine.project.incumbent_variant_id,
            }
        )

    def validate_references(self, change: ChangeRequestArtifact) -> None:
        for identifier in [change.parent_variant_id, *change.evidence_parent_ids]:
            if identifier is None:
                continue
            node = self.engine.graph.graph.nodes.get(identifier)
            if node is None or node.get("node_type") != "outcome":
                raise ValueError(
                    "Parent and evidence references must identify existing project outcomes"
                )

    def update_candidates(self, updates, *, validate_only=False) -> list[dict]:
        graph = self.engine.graph.graph
        # Validate the complete batch before mutating any node.
        for update in updates:
            node = graph.nodes.get(update.candidate_id, {})
            executed = update.candidate_id in graph and any(
                graph.edges[update.candidate_id, target].get("edge_type") == "execution"
                for target in graph.successors(update.candidate_id)
            )
            if node.get("node_type") != "proposal" or (executed and update.status == "active"):
                raise ValueError(
                    "Only project proposals can be updated; an executed proposal cannot be reopened as unexecuted"
                )
        if validate_only:
            return []
        changes = []
        for update in updates:
            node = graph.nodes[update.candidate_id]
            changes.append(
                {
                    "candidate_id": update.candidate_id,
                    "previous_status": node["status"],
                    "status": update.status,
                    "reason": update.reason,
                }
            )
            node.update(
                status="proposed" if update.status == "active" else update.status,
                disposition_reason=update.reason,
            )
        if changes:
            self.engine.graph._save()
            self.event("candidate_dispositions", {"updates": changes})
        return changes


def record_probe(
    engine,
    contract,
    state,
    change,
    candidate,
    run,
    run_id,
    proposal_id,
    repairs,
    hypothesis,
):
    from .orchestrator import IterationResult

    engine.projects.checkpoint_candidate(engine.project, candidate, contract)
    engine.projects.record_candidate(engine.project, candidate, status="probed")
    evidence = f"Probe command exited {run.return_code}. Scope: {contract.description}\n{run.stdout}\n{run.stderr}"
    engine.graph.add_node(
        PathNode(
            variant_id=candidate.variant_id,
            iteration=state.iteration,
            title=change.title,
            parent_variant_id=change.parent_variant_id,
            evidence_parent_ids=change.evidence_parent_ids,
            relation=change.relation,
            mutation_class=change.mutation_class,
            question=change.research_question,
            change_logic=change.rationale,
            evidence_summary=evidence[:2500],
            status="promising",
            wall_seconds=run.wall_seconds,
            method=change.method,
            result_kind="probe",
            action_id=change.action_id,
            policy_version=change.policy_version,
            implementation_summary=run.implementation_summary,
            evaluation_context=contract.evaluation_context,
        )
    )
    engine.graph.record_outcome(proposal_id, candidate.variant_id, "probe_completed")
    card = engine.experiment_memory.add(
        MemoryCard(
            task_id=contract.task_id,
            session_id=engine.session_id,
            variant_id=candidate.variant_id,
            parent_variant_id=change.parent_variant_id,
            evidence_parent_ids=change.evidence_parent_ids,
            question=change.research_question,
            conclusion="Scoped probe completed; inspect actual observations.",
            measured_facts=[
                f"return_code={run.return_code}",
                f"wall_seconds={run.wall_seconds}",
            ],
            evidence=[evidence[:3000]],
            applicable_conditions=[contract.description],
            relation=change.relation,
            decision="probe",
            result_kind="probe",
            title=change.title,
            iteration=state.iteration,
            action_id=change.action_id,
            policy_version=change.policy_version,
            method_family=change.method.family,
            changed_factors=change.method.changed_factors,
            method_components=change.method.components,
            implementation_summary=run.implementation_summary,
            run_artifact_id=run_id,
            evaluation_context=contract.evaluation_context,
        )
    )
    result = IterationResult(
        state.iteration,
        Path(candidate.workspace),
        change,
        run,
        None,
        None,
        {
            "variant": candidate.variant_id,
            "run": run_id,
            "memory": card.card_id,
            "repair": repairs,
        },
        hypothesis=hypothesis,
        completed_research=False,
    )
    engine.projects.append_event(
        engine.project,
        engine.session_id,
        "probe_finished",
        {
            "variant_id": candidate.variant_id,
            "run_id": run_id,
            "question": change.research_question,
            "completed_research": False,
        },
    )
    return result


def run_readonly_probe(engine, contract, change, remaining: int):
    """A command-only probe needs no invented source edit or semantic patch review."""
    from .clock import active_monotonic
    from .orchestrator import IterationResult

    state = engine._state(contract, remaining, change.parent_variant_id)
    attached = engine.graph.attach_proposals(
        change.parent_variant_id,
        [change],
        state.iteration,
        incumbent_metric=engine.project.incumbent_metric,
    )
    if not attached:
        from .path_graph import method_signature

        attached = [
            (identifier, saved)
            for identifier, saved in engine.graph.frontier_changes(limit=100000)
            if method_signature(saved) == method_signature(change)
        ]
    if not attached:
        raise ValueError(
            "This diagnostic method already has a recorded outcome; declare the reason for a repeat"
        )
    candidate = engine.projects.create_candidate(
        engine.project,
        engine.session,
        contract,
        change.parent_variant_id or engine.project.incumbent_variant_id,
    )
    probe_contract = contract.model_copy(update={"solution_entrypoint": ""})
    workspace = Path(candidate.workspace)

    def source_snapshot() -> dict[str, bytes]:
        return {
            p.relative_to(workspace).as_posix(): p.read_bytes()
            for pattern in contract.editable_paths
            for p in workspace.glob(pattern)
            if p.is_file()
        }

    original_sources = source_snapshot()
    run = engine.executor.run(
        Path(candidate.workspace),
        probe_contract,
        deadline_monotonic=active_monotonic() + remaining,
    )
    if source_snapshot() != original_sources:
        run.return_code = -8
        run.stderr += "\nCommand-only probe changed implementation files. Submit these edits through an implementation probe."
    run.action_id, run.policy_version = change.action_id, change.policy_version
    run_id = engine.store.put(
        "probe_run", run, [change.action_id] if change.action_id else []
    )
    if run.return_code == 0 and not run.timed_out:
        return record_probe(
            engine,
            probe_contract,
            state,
            change,
            candidate,
            run,
            run_id,
            attached[0][0],
            [],
            None,
        )
    engine.projects.record_candidate(engine.project, candidate, status="failed")
    engine._record_failed_outcome(contract, change, candidate, run, attached[0][0])
    engine._record_bug(contract, change, candidate, run, "probe_execution", 0)
    return IterationResult(
        state.iteration,
        Path(candidate.workspace),
        change,
        run,
        None,
        "Inspect and correct the failed diagnostic command; no research finding was established.",
        {"variant": candidate.variant_id, "run": run_id},
        resume_mode="budget" if run.budget_exhausted else "technical",
    )


def run_actions(
    engine, contract, total_seconds: int, max_iterations: int | None, parent: str | None
):
    from .orchestrator import BudgetExhausted, NoExecutableCandidate

    started = engine._budget_now()
    controller = ResearchController(engine, contract, parent)
    engine._research_budget_seconds = total_seconds
    results = []
    stop_reason = "budget_exhausted"
    completed = False

    def remaining() -> int:
        return max(0, int(total_seconds - (engine._budget_now() - started)))

    try:
        finished = sum(
            e["kind"] == "research_action_finished" for e in controller.events()
        )
        while remaining() > 0 and (max_iterations is None or finished < max_iterations):
            if (
                engine.projects.load_session(engine.project, engine.session_id).status
                == "paused"
            ):
                stop_reason = "paused"
                break
            decision_started = engine._budget_now()
            try:
                action = controller.decide(remaining())
            except LLMOutputValidationError as exc:
                controller.last_observation = {"schema_error": str(exc)[:1000]}
                continue
            except (LLMRequestTimeout, LLMTransientError) as exc:
                import time

                from .clock import active_monotonic

                controller.event(
                    "service_wait", {"reason": type(exc).__name__, "retry_seconds": 60}
                )
                wait_started = active_monotonic()
                try:
                    time.sleep(60)
                finally:
                    engine.question_agent.llm.api_wait_seconds += (
                        active_monotonic() - wait_started
                    )
                continue
            action_id = engine.store.put(
                "research_action",
                {
                    "project_id": engine.project.project_id,
                    "session_id": engine.session_id,
                    "policy_version": controller.policy_id,
                    "decision": action.model_dump(mode="json"),
                },
            )
            controller.event(
                "research_action_started",
                {
                    "action_id": action_id,
                    "action": action.action,
                    "policy_version": controller.policy_id,
                    "reason": action.reason,
                    "action_index": finished + 1,
                },
            )
            observation = {}
            candidate_updates = []
            action_started = decision_started
            version_used = controller.policy_id
            try:
                if remaining() > 0 and action.candidate_updates:
                    try:
                        candidate_updates = controller.update_candidates(action.candidate_updates)
                    except ValueError as exc:
                        # Optional pool bookkeeping is independent of a valid
                        # experiment. Invalid references mutate no candidate.
                        candidate_updates = [{"error": str(exc), "applied": False}]
                if remaining() <= 0:
                    observation = {"budget_exhausted_before_execution": True}
                elif action.action == "stop":
                    stop_reason = action.reason
                elif action.action == "query":
                    observation.update(controller.query(action.query))
                elif action.action == "adjust":
                    if action.policy is not None:
                        fixed_size = len(ACTION_INSTRUCTION) + len(
                            json.dumps(contract.llm_context(), ensure_ascii=False)
                        )
                        policy_size = len(
                            json.dumps(
                                action.policy.model_dump(mode="json"),
                                ensure_ascii=False,
                            )
                        )
                        if (
                            action.policy.context.context_characters
                            < fixed_size + policy_size + 2500
                        ):
                            raise ValueError(
                                "Policy context capacity cannot hold the complete task and working state"
                            )
                        version = controller.change_policy(
                            action.policy, action.reason, action.evidence_ids
                        )
                        observation = {
                            "new_policy_version": version,
                            "policy": action.policy.model_dump(mode="json"),
                        }
                else:
                    change = controller.choose_change(action).model_copy(
                        update={
                            "action_id": action_id,
                            "policy_version": controller.policy_id,
                        }
                    )
                    execution_contract = contract
                    if action.action == "probe":
                        if not all(
                            isinstance(arg, str) and arg for arg in action.probe.command
                        ):
                            raise ValueError(
                                "Probe command must contain nonempty argument strings"
                            )
                        execution_contract = contract.model_copy(
                            update={
                                "execution_mode": "probe",
                                "run_command": action.probe.command,
                                "smoke_command": [],
                                "test_command": [],
                                "required_outputs": action.probe.required_outputs,
                                "private_evaluator_dir": None,
                                "private_evaluation_command": [],
                                "evaluation_command": [],
                                "description": contract.description
                                + "\nProbe scope: "
                                + action.probe.scope
                                + "\nObservation sought: "
                                + action.probe.observation,
                                "evaluation_context": {
                                    **contract.evaluation_context,
                                    "result_kind": "probe",
                                    "action_id": action_id,
                                },
                            }
                        )
                    if (
                        action.action == "probe"
                        and not action.probe.requires_implementation
                    ):
                        result = run_readonly_probe(
                            engine, execution_contract, change, remaining()
                        )
                    else:
                        result = engine.run_iteration(
                            execution_contract,
                            remaining(),
                            parent_variant_id=change.parent_variant_id,
                            change_override=change,
                        )
                    results.append(result)
                    run_summary = (
                        _compact_run(result.run.model_dump(mode="json"))
                        if result.run
                        else None
                    )
                    if run_summary:
                        for name in (
                            "stdout",
                            "stderr",
                            "evaluation_stdout",
                            "evaluation_stderr",
                        ):
                            if name in run_summary:
                                run_summary[name] = _bounded(run_summary[name], 1200)
                        run_summary["implementation_summary"] = _bounded(
                            run_summary.get("implementation_summary", ""), 1800
                        )
                    observation = {
                        "kind": action.action,
                        "artifact_ids": result.artifact_ids,
                        "run": run_summary,
                        "feedback": result.next_hypothesis,
                        "resume_mode": result.resume_mode,
                    }
                    variant = result.artifact_ids.get("variant")
                    if result.run and result.run.return_code == 0:
                        controller.parent = variant
                    if variant in engine.graph.graph:
                        engine.graph.graph.nodes[variant].update(
                            action_id=action_id, policy_version=controller.policy_id
                        )
                        engine.graph.graph.nodes[variant]["resource_seconds"] = (
                            engine._budget_now() - action_started
                        )
                        engine.graph._save()
                    if result.run and result.run.metric is not None:
                        engine.projects.update_session(
                            engine.project,
                            engine.session,
                            last_metric=result.run.metric,
                            consecutive_non_improving=controller.progress()['experiments_since_best'] or 0,
                        )
                    if result.run and result.run.budget_exhausted:
                        stop_reason = "budget_exhausted"
                    engine._refresh_dashboard()
            except (
                ValueError,
                PermissionError,
                FileNotFoundError,
                NoExecutableCandidate,
            ) as exc:
                observation = {
                    "action_error": type(exc).__name__,
                    "detail": str(exc)[:1500],
                }
            if candidate_updates:
                observation["candidate_updates"] = candidate_updates
            controller.last_observation = observation
            result_id = engine.store.put(
                "research_action_result",
                {
                    "action_id": action_id,
                    "project_id": engine.project.project_id,
                    "working_variant_id": controller.parent,
                    "policy_version": version_used,
                    "observation": observation,
                },
                [action_id],
            )
            controller.event(
                "research_action_finished",
                {
                    "action_id": action_id,
                    "action": action.action,
                    "policy_version": version_used,
                    "result_id": result_id,
                    "action_index": finished + 1,
                    "reason": action.reason,
                    "resource_seconds": engine._budget_now() - action_started,
                    "status": "error"
                    if observation.get("action_error")
                    else "completed",
                },
            )
            finished += 1
            engine._refresh_dashboard()
            if action.action == "stop" or (
                results and results[-1].run and results[-1].run.budget_exhausted
            ):
                break
        else:
            if max_iterations is not None and finished >= max_iterations:
                stop_reason = "action_limit"
        completed = stop_reason != "paused"
    except (BudgetExhausted, LLMDeadlineExceeded):
        completed = True
        stop_reason = "budget_exhausted"
    finally:
        controller.event(
            "research_stop",
            {
                "reason": stop_reason
                if completed or stop_reason == "paused"
                else "unexpected_error",
                "completed_actions": sum(
                    e["kind"] == "research_action_finished" for e in controller.events()
                ),
                "policy_version": controller.policy_id,
            },
        )
        engine.projects.update_session(
            engine.project,
            engine.session,
            status="paused"
            if stop_reason == "paused"
            else "completed"
            if completed
            else "interrupted",
        )
        engine._refresh_dashboard()
    return results
