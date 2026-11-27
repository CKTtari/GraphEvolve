"""LLM roles with narrow responsibilities and typed outputs."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from .llm import StructuredLLM
from .schemas import (
    AssessmentArtifact,
    CandidateProposalArtifact,
    CandidateSelectionArtifact,
    ChangeRequestArtifact,
    CodePlanArtifact,
    ExecutionDecisionArtifact,
    HypothesisArtifact,
    ImplementationReviewArtifact,
    RecoveryArtifact,
    ResearchPlanArtifact,
    ResearchState,
    RunArtifact,
    TaskContract,
)

SYSTEM = """You are one role in GraphEvolve, an autonomous experiment system.
Ground claims about runs, data and available tools in supplied evidence. Use general domain knowledge to propose
methods, distinguishing untested predictions from measured findings. Return one JSON object matching the requested schema.
Do not claim a run happened unless it is present in the context. Keep code changes within the task contract."""


# LLM context is a working set, not a database dump.  The state object still
# keeps the complete graph and artifact history on disk, but prompts receive a
# bounded, role-neutral summary. Older prompts exceeded 200k characters.
# Packing must retain graph identity and structured experimental evidence
# while dropping large payloads rather than removing decision information.
_DEFAULT_CONTEXT_LIMIT = 80_000


class SourceContextTooLarge(ValueError):
    """Source cannot fit without hiding code needed for an exact patch."""


def _review_packets(diff: str, sources: list[dict], parents: list[dict]) -> list[dict]:
    """Bound each review by changed lines, with explicitly scoped source evidence."""
    source_map = {row["path"]: row.get("content", "") for row in sources}
    parent_map = {row["path"]: row.get("content", "") for row in parents}
    packets = []
    path, old_line, new_line = "", 0, 0
    current: list[str] = []
    header = ""

    def flush():
        if not current:
            return
        text = "".join(current)
        identifiers = set(re.findall(r"\b[A-Za-z_]\w*\b", text))
        evidence = []
        for version, mapping, line in (("current", source_map, new_line), ("parent", parent_map, old_line)):
            lines = mapping.get(path, "").splitlines()
            start, end = max(0, line - 15), min(len(lines), line + 15)
            excerpt = "\n".join(f"{i+1}: {lines[i]}" for i in range(start, end))[:5000]
            dependencies = []
            try:
                tree = ast.parse(mapping.get(path, ""))
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in identifiers:
                        dependencies.append({"name": node.name, "start": node.lineno, "end": node.end_lineno,
                                             "signature": lines[node.lineno-1][:250]})
            except SyntaxError:
                pass
            evidence.append({"version": version, "path": path, "excerpt": excerpt,
                             "referenced_symbols": dependencies[:20]})
        packets.append({"path": path, "diff": header + text, "nearby_evidence": evidence,
                        "coverage": "Only this diff segment and the supplied excerpts; other code is unchanged or reviewed separately."})
        current.clear()

    diff_lines = diff.splitlines(keepends=True)
    for index, line in enumerate(diff_lines):
        if line.startswith("diff --git "):
            flush()
            path = line.rstrip().split(" b/", 1)[-1]
            header = line
        elif line.startswith('--- ') and index + 1 < len(diff_lines) and diff_lines[index + 1].startswith('+++ '):
            flush()
            header = line
        elif line.startswith('+++ ') and index > 0 and diff_lines[index - 1].startswith('--- '):
            target = line[4:].rstrip('\r\n').split('\t', 1)[0]
            path = target.removeprefix('b/')
            if path == '/dev/null':
                old = diff_lines[index - 1][4:].rstrip('\r\n').split('\t', 1)[0]
                path = old.removeprefix('a/')
            header += line
        elif line.startswith("@@"):
            flush()
            match = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)", line)
            if match:
                old_line, new_line = map(int, match.groups())
            header = f"file: {path}\n{line}"
        else:
            # Even a single generated long line is covered in bounded pieces.
            for offset in range(0, len(line), 8000):
                part = line[offset:offset+8000]
                if sum(map(len, current)) + len(part) > 10000:
                    flush()
                current.append(part)
            if not line.startswith("+"):
                old_line += 1
            if not line.startswith("-"):
                new_line += 1
    flush()
    batches, batch, size = [], [], 0
    for packet in packets:
        packet_size = len(json.dumps(packet, ensure_ascii=False))
        if batch and size + packet_size > 24000:
            batches.append({"segments": batch})
            batch, size = [], 0
        batch.append(packet)
        size += packet_size
    if batch:
        batches.append({"segments": batch})
    return batches or [{"segments": []}]


def _review_bindings(diff: str, sources: list[dict]) -> list[dict]:
    """Fetch short definitions referred to by a repair, without whole-file replay."""
    names = set(re.findall(r'\b[A-Za-z_]\w*\b', diff))
    result, size = [], 0
    for source in sources:
        text = source.get('content', '')
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                defined = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined = {node.name}
            else:
                continue
            if not defined & names:
                continue
            code = '\n'.join(lines[node.lineno - 1:node.end_lineno])
            if len(code) > 1200:
                # A main/class body is not a concise binding. Its signature
                # alone would hide the definition needed for a decision.
                continue
            if size + len(code) > 6000 or len(result) >= 16:
                return result
            result.append({'path': source['path'], 'start': node.lineno,
                           'end': node.end_lineno, 'code': code})
            size += len(code)
    return result


def _review_dependencies(diff: str, sources: list[dict], changed_paths: set[str]) -> list[dict]:
    """Expose small referenced definitions outside changed files, within a fixed budget."""
    names = set(re.findall(r'\b[A-Za-z_]\w*\b', diff))
    result, size = [], 0
    for source in sources:
        if source['path'].replace('\\', '/') in changed_paths:
            continue
        text = source.get('content', '')
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or node.name not in names:
                continue
            code = '\n'.join(lines[node.lineno - 1:node.end_lineno])
            # Never present a truncated body as a complete definition. Large
            # dependencies remain an explicitly named evidence gap for review.
            if len(code) > 2600:
                continue
            if size + len(code) > 8000 or len(result) >= 12:
                return result
            result.append({'path': source['path'], 'symbol': node.name,
                           'start': node.lineno, 'end': node.end_lineno, 'code': code})
            size += len(code)
    return result


def _short(value: Any, limit: int) -> Any:
    """Return a stable, readable prefix for prompt text."""

    if not isinstance(value, str) or len(value) <= limit:
        return value
    return value[: max(0, limit - 32)] + f" ...[truncated {len(value) - limit} chars]"


def _compact_log(value: Any, limit: int = 7000) -> Any:
    """Keep both the beginning and traceback/metric tail of process logs."""

    if not isinstance(value, str) or len(value) <= limit:
        return value
    head = max(1200, limit // 3)
    tail = limit - head - 80
    return value[:head] + f"\n...[truncated {len(value) - limit} chars]...\n" + value[-tail:]


def _compact_method(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"value": _short(value, 240)}
    return {
        key: _short(value.get(key), 360)
        for key in ("family", "components", "changed_factors", "target_scope")
        if value.get(key) not in (None, "", [], {})
    }


def _compact_edge(edge: dict[str, Any]) -> dict[str, Any]:
    """Keep the path and measured delta without repeating every endpoint card."""
    result = {key: _short(edge[key], 360) for key in (
        'source','target','relation','edge_type','reason','direction','cited_as_evidence','evidence_kind'
    ) if key in edge}
    change = edge.get('target_change')
    if isinstance(change, dict):
        result['target_change'] = {key: _short(change[key], 240) for key in
            ('iteration','title','changed_factors','change_logic') if key in change}
    comparison = edge.get('comparison') or (change.get('comparison') if isinstance(change, dict) else None)
    if isinstance(comparison, dict):
        result['comparison'] = {key: comparison[key] for key in
            ('status','gain','parent_variant_id','mixed_block_signs') if key in comparison}
    return result


def _compact_node(value: Any, *, include_change: bool = False) -> dict[str, Any]:
    """Keep graph identity, evidence and edge meaning while dropping blobs."""

    if not isinstance(value, dict):
        return {"value": _short(value, 360)}
    result: dict[str, Any] = {}
    for key in (
        "node_id",
        "card_id",
        "variant_id",
        "recipe_variant_id",
        "measurement_source_variant_id",
        "record_kind",
        "code_changed",
        "node_type",
        "mutation_class",
        "origin",
        "origin_reason",
        "status",
        "iteration",
        "title",
        "relation",
        "edge_type",
        "context_role",
        "distance",
        "traversal",
        "parent_variant_id",
        "metric",
        "metrics",
        "wall_seconds",
        "resource_seconds",
        "priority",
        "expected_gain",
        "estimate_reference_metric",
        "estimate_iteration",
        "relation_warning",
        "replan_reason",
        "candidate_adjustments",
        "evidence_parent_ids",
        "decision",
        "applicable_conditions",
        "method_family",
        "changed_factors",
        "method_components",
        "retrieval_source",
        "source_project_id",
        "read_only",
        "relevance",
        "evaluation_context",
        "condition_match",
        "paired_measurement_available",
        "condition_comparison",
        "run_artifact_id",
        "result_kind",
        "action_id",
        "policy_version",
    ):
        if key in value and value[key] not in (None, "", [], {}):
            result[key] = _short(value[key], 360)
    if "estimate_reference_metric" in value:
        result["estimate_reference_metric"] = value["estimate_reference_metric"]
    if value.get("implementation_summary"):
        result["implementation_summary"] = _short(value["implementation_summary"], 3400)
    method = value.get("method") or value.get("method_descriptor")
    if value.get('comparison'):
        result['comparison'] = value['comparison']
    if method:
        result["method"] = _compact_method(method)
    for key in (
        "question",
        "research_question",
        "conclusion",
        "change_logic",
        "rationale",
        "reason",
        "evidence_summary",
    ):
        if value.get(key):
            result[key] = _short(value[key], 520)
    for key in ("measured_facts", "evidence"):
        if value.get(key):
            values = value[key] if isinstance(value[key], list) else [value[key]]
            result[key] = [_short(item, 320) for item in values[:6]]
    if include_change and value.get("change_request"):
        change = value["change_request"]
        if isinstance(change, dict):
            result["change_request"] = {
                key: _short(change.get(key), 420)
                for key in (
                    "title",
                    "mutation_class",
                    "relation",
                    "research_question",
                    "parent_variant_id",
                    "required_invariants",
                    "repeat_reason",
                    "rationale",
                )
                if change.get(key) not in (None, "", [], {})
            }
            if change.get("method"):
                result["change_request"]["method"] = _compact_method(change["method"])
    if value.get("edge_trace"):
        result["edge_trace"] = [
            _compact_edge(edge)
            if isinstance(edge, dict)
            else _short(edge, 300)
            for edge in value["edge_trace"][:8]
        ]
    if isinstance(value.get("memory_graph_trace"), dict):
        trace = value["memory_graph_trace"]
        result["memory_graph_trace"] = {
            key: trace[key]
            for key in ("card_id", "score", "distance", "path")
            if key in trace
        }
        result["memory_graph_trace"]["edges"] = [
            _compact_edge(edge)
            for edge in trace.get("edges", [])[:4]
        ]
    return result


def _sample_method_pool(state: dict[str, Any], limit: int = 36) -> list[dict[str, Any]]:
    """Retain the active lineage and pending alternatives before recent history."""

    pool = state.get("method_pool") or []
    anchor_ids = {state.get("incumbent_variant_id")}
    anchor_ids.update(row.get("node_id") for row in state.get("graph_context", []) if isinstance(row, dict))
    anchors = [row for row in pool if row.get("node_id") in anchor_ids and row.get("node_type") == "outcome"]
    pending = [row for row in pool if row.get("node_type") == "proposal" and row.get("status") in {"proposed", "ranked", "selected"}]
    chosen = []
    seen = set()
    for row in [*anchors, *pending, *reversed(pool)]:
        node_id = row.get("node_id")
        if node_id in seen:
            continue
        seen.add(node_id)
        chosen.append(_compact_node(row))
        if len(chosen) >= limit:
            break
    return chosen


def _compact_candidate(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"value": _short(value, 360)}
    candidate = value.get("candidate") if isinstance(value.get("candidate"), dict) else value
    result = {
        key: _short(value.get(key), 360)
        for key in ("index", "priority")
        if key in value
    }
    signal = value.get("graph_signal")
    if isinstance(signal, dict):
        result["graph_signal"] = {
            key: _short(signal.get(key), 360)
            for key in (
                "feasible",
                "estimate_reference_metric",
                "gain_estimate_basis",
                "estimate_iteration",
                "family_status",
                "novelty",
                "unproductive_family",
                "required_seconds",
                "estimated_seconds",
                "failure_risk",
                "composition_penalty",
                "reason",
                "method_family",
                "family_outcome_count",
                "family_unproductive_count",
                "semantic_outcome_count",
                "semantic_unproductive_count",
                "semantic_novelty",
                "uncertainty",
                "semantic_positive_count",
                "promising_region",
                "plateau_rounds",
                "plateau_pressure",
                "novel_changed_factors",
                "exact_measured",
                "factor_stuck",
                "recent_non_improving",
                "gain_multiplier",
                "information_multiplier",
            )
            if signal.get(key) not in (None, "", [], {})
        }
    for key in (
        "title",
        "relation",
        "mutation_class",
        "research_question",
        "expected_gain",
        "information_gain",
        "estimated_seconds",
        "failure_risk",
        "parent_variant_id",
        "evidence_parent_ids",
        "repeat_reason",
    ):
        if candidate.get(key) not in (None, "", [], {}):
            result[key] = _short(candidate[key], 420)
    if candidate.get("method"):
        result["method"] = _compact_method(candidate["method"])
    # Rationale is useful for selection, but full prose and evidence duplicates
    # the hypothesis and graph context.  Keep a short decision-facing excerpt.
    if candidate.get("rationale"):
        result["rationale"] = _short(candidate["rationale"], 320)
    return result


def _compact_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"value": _short(value, 1200)}
    result = {
        key: _short(value.get(key), 1600)
        for key in ("summary", "expected_test", "affected_interfaces", "invariant_checks")
        if value.get(key) not in (None, "", [], {})
    }
    edits = value.get("edits") or []
    result['execution_checks'] = (value.get('execution_checks') or [])[-3:]
    result["edits"] = []
    for edit in edits[:8]:
        if not isinstance(edit, dict):
            result["edits"].append(_short(edit, 1000))
            continue
        result["edits"].append(
            {
                key: _short(edit.get(key), 9000 if key in {"old_text", "new_text"} else 420)
                for key in ("operation", "path", "symbol", "purpose", "old_text", "new_text")
                if edit.get(key) is not None
            }
        )
    return result


def _compact_run(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"value": _short(value, 1200)}
    result = {
        key: _compact_log(value.get(key), 7000)
        if "stdout" in key or "stderr" in key
        else _short(value.get(key), 3400 if key == "implementation_summary" else 700)
        for key in (
            "command",
            "return_code",
            "timed_out",
            "wall_seconds",
            "metric",
            "metrics",
            "metric_constraints_passed",
            "stdout",
            "stderr",
            "evaluation_stdout",
            "evaluation_stderr",
            "output_files",
            "implementation_summary",
            "termination_reason",
        )
        if value.get(key) not in (None, "", [], {})
    }
    checkpoints = value.get("execution_checkpoints") or []
    if value.get('comparison'):
        result['comparison'] = value['comparison']
    if checkpoints:
        result["execution_checkpoints"] = [
            {
                key: _compact_log(item.get(key), 1400)
                if key in {"stdout_tail", "stderr_tail"}
                else _short(item.get(key), 500)
                for key in (
                    "stage",
                    "elapsed_seconds",
                    "process_running",
                    "output_bytes",
                    "output_growth",
                    "metric_file_exists",
                    "monitor_action",
                    "monitor_reason",
                    "stdout_tail",
                    "stderr_tail",
                    "monitor_error",
                    "final",
                )
                if item.get(key) not in (None, "", [], {})
            }
            for item in checkpoints[-8:]
            if isinstance(item, dict)
        ]
    return result


def _compact_state(value: Any) -> dict[str, Any]:
    state = value if isinstance(value, dict) else {}
    result = {
        key: _short(state[key], 900)
        for key in (
            "task_id",
            "iteration",
            "remaining_seconds",
            "best_metric",
            "incumbent_metric",
            "incumbent_variant_id",
            "plateau_rounds",
            "research_round",
            "repair_step",
        )
        if key in state
    }
    for key, cap in (
        ("recent_facts", 8),
        ("unresolved_questions", 6),
        ("path_hints", 10),
    ):
        if key in state:
            values = state[key] if isinstance(state[key], list) else [state[key]]
            result[key] = [
                _short(item, 700) if isinstance(item, str) else _compact_node(item)
                for item in values[-cap:]
            ]
    result["graph_context"] = [
        _compact_node(item)
        for item in (state.get("graph_context") or [])[:14]
    ]
    result["method_pool"] = _sample_method_pool(state)
    result["memory_context"] = [
        _compact_node(item, include_change=False)
        for item in (state.get("memory_context") or [])[:8]
    ]
    # A method has one full description in this request. Cards keep conclusions
    # and provenance; the pool keeps alternatives rather than duplicating it.
    described = {row.get('variant_id') or row.get('node_id') for row in result['graph_context']}
    described.discard(None)
    comparisons = {row.get('variant_id') or row.get('node_id') for row in result['graph_context']
                   if row.get('comparison')}
    result['method_pool'] = [row for row in result['method_pool']
                            if row.get('node_type') != 'outcome'
                            or (row.get('variant_id') or row.get('node_id')) not in described]
    for card in result['memory_context']:
        if card.get('variant_id') in described:
            for field in ('implementation_summary', 'method_components', 'method'):
                card.pop(field, None)
            card['method_reference'] = card['variant_id']
        if card.get('variant_id') in comparisons and card.get('comparison'):
            card.pop('comparison')
            card['comparison_reference'] = card['variant_id']
    result["portfolio_context"] = [
        {
            key: _short(item.get(key), 360)
            for key in (
                "variant_id",
                "metric",
                "wall_seconds",
                "information_gain",
                "failure_risk",
                "signature",
            )
            if item.get(key) is not None
        }
        for item in (state.get("portfolio_context") or [])[:8]
        if isinstance(item, dict)
    ]
    profile = state.get("memory_graph_context")
    if isinstance(profile, dict):
        result["memory_graph_context"] = {
            key: (
                [_compact_node(row) for row in profile[key][:12]]
                if isinstance(profile[key], list)
                else _short(profile[key], 900)
            )
            for key in profile
            if key in {"directed", "nodes", "edges", "families", "summary", "recent", "edge_types", "card_count", "decisions", "method_families", "linked_card_count"}
        }
    return result


def _compact_payload(key: str, value: Any) -> Any:
    if isinstance(value, TaskContract):
        return value.llm_context()
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if key == "state":
        return _compact_state(value)
    if key in {"plan", "code_plan"}:
        return _compact_plan(value)
    if key in {"run", "recovery", "implementation_review"}:
        if key == "run":
            return _compact_run(value)
        if isinstance(value, dict):
            return {
                name: _short(item, 1800) if isinstance(item, str) else item
                for name, item in value.items()
                if name in {
                    "failure_class",
                    "decision",
                    "replan_required",
                    "diagnosis",
                    "repair_directions",
                    "candidate_adjustments",
                    "preserve_question",
                    "return_to_reflection_reason",
                    "action",
                    "passed",
                    "scope_ok",
                    "invariants_ok",
                    "summary",
                    "checks",
                    "issues",
                }
            }
    if key in {"actual_diff", "diff"}:
        return value
    if key in {"ranked_candidates", "candidates"} and isinstance(value, list):
        return [_compact_candidate(item) for item in value[:40]]
    if key in {"repository_context", "repo_context", "parent_context"} and isinstance(value, list):
        compact = []
        for item in value:
            if isinstance(item, dict):
                compact.append(
                    {
                        name: item.get(name) if name == "content" else _short(item.get(name), 420)
                        for name in ("path", "content", "language", "retrieval_reason", "complete")
                        if item.get(name) is not None
                    }
                )
            else:
                compact.append(item)
        return compact
    if key in {"known_failures", "issues", "checks"} and isinstance(value, list):
        return [_short(item, 900) if isinstance(item, str) else _compact_node(item) for item in value[:12]]
    if isinstance(value, list):
        return [_short(item, 900) if isinstance(item, str) else item for item in value[:30]]
    if isinstance(value, dict):
        return {
            name: _short(item, 1200) if isinstance(item, str) else item
            for name, item in list(value.items())[:60]
        }
    return _short(value, 1200)


def _shrink_strings(value: Any, limit: int = 2600) -> Any:
    if isinstance(value, str):
        return _short(value, limit)
    if isinstance(value, list):
        return [_shrink_strings(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: item if key == "contract" else
                _short(item, 3400) if key == "implementation_summary" and isinstance(item, str)
                else _shrink_strings(item, limit) for key, item in value.items()}
    return value


class ReflectionAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def refine(
        self, contract: TaskContract, state: ResearchState, trigger: str | None = None
    ) -> HypothesisArtifact:
        if state.iteration <= 1 and state.incumbent_metric is None:
            instruction = """Frame the first research decision from the task's data, primary metric and budget.
No method has been measured. State a testable question, useful comparison evidence, adoption and fallback conditions.
Leave the concrete method choice to candidate proposal and selection; do not fix one implementation, representation
or preprocessing choice for all candidates before comparing alternatives. Execution correctness is required by the
contract, not a separate predictive research goal. Do not add mandatory score margins or validation requirements
beyond the task contract."""
        else:
            instruction = """Refine the current observation into one research question. State what evidence would answer it,
how to compare alternatives, and what conditions lead to adoption or fallback. When evidence does not identify a
single promising direction, frame the question broadly enough to compare materially different executable paths;
a narrow attribution question is appropriate when its answer would change the next method decision. The goal is a better
predictor, not a complete explanation of the incumbent. Do not turn an assessment's suggested next question into a binding
agenda: reconsider it against the task and available alternatives. Preserve an unmeasured alternative when it answers a concrete
question, but do not interrupt a supported local line merely because another family has not been tried. Once the
independent evaluator and execution checks have
verified the interface and output invariants, further formatting, warning-reporting, or numerically equivalent hygiene
changes belong to technical maintenance unless recorded evidence identifies an unresolved uncertainty that could change
the research conclusion. Prefer a substantive predictive or validation question over rechecking already satisfied
output invariants. After repeated non-improving experiments that share changed
factors, inspect whether the evidence supports a local continuation, a measured
backtrack, or a new direction; do not treat any one of these as mandatory."""
        instruction += ("\nOptimize the declared primary metric. Before pursuing an auxiliary metric, "
                        "check whether the allowed code/output can affect it under the fixed evaluator; "
                        "do not spend a research round trying to alter a frozen evaluation rule. "
                        "The contract defines checkpoint acceptance. Use subgroup and auxiliary diagnostics to "
                        "judge uncertainty and plan research, not as extra mandatory acceptance thresholds.")
        plateau_rounds = int(getattr(state, "plateau_rounds", 0) or 0)
        if plateau_rounds >= 2:
            instruction += f"""

The archive has not produced a new best primary metric for {plateau_rounds} completed rounds. Treat this as evidence
to inspect the promising path, its unresolved question, and nearby alternatives more carefully. You may continue a
promising local line, backtrack, or open a new direction; choose the balance from the evidence rather than following a
mandatory novelty rule. A new label alone is not evidence, and a weaker exploratory result remains an archived
stepping stone. Keep the best checkpoint available and state what observation would make you stay with or leave the
current line."""
        user = _context(
            instruction,
            contract=contract,
            state=state,
            trigger=trigger,
        )
        return self.llm.complete(SYSTEM, user, HypothesisArtifact)


def _research_view(state: ResearchState) -> dict[str, Any]:
    """Decision working set from retrieved graph paths, not a second chronology.

    Actual implementation reports outrank proposal prose as descriptions of
    measured code. Cards retain interpretation and directed provenance separately.
    The full graph and declarations remain in storage and the coding contract.
    """
    packed = _compact_state(state.model_dump(mode='json'))
    result = {k: packed[k] for k in ('iteration', 'remaining_seconds', 'best_metric',
              'incumbent_metric', 'incumbent_variant_id', 'plateau_rounds') if k in packed}
    measured, pending, seen = [], [], set()
    # A measured sibling can be retrieved solely by the memory graph. Do not
    # discard its implementation just because it is outside the code ancestry.
    card_methods = [{**row, 'node_type': 'outcome'} for row in packed['memory_context']
                    if row.get('metric') is not None and row.get('implementation_summary')]
    for row in [*packed['graph_context'], *packed['method_pool'], *card_methods]:
        identifier = row.get('variant_id') or row.get('node_id')
        if identifier in seen:
            continue
        seen.add(identifier)
        keys = ('node_id', 'variant_id', 'iteration', 'parent_variant_id', 'evidence_parent_ids',
                'context_role', 'edge_trace', 'status', 'title', 'relation')
        entry = {k: row[k] for k in keys if k in row}
        if row.get('node_type') == 'outcome' and row.get('metric') is not None:
            entry.update({k: row[k] for k in ('metric', 'resource_seconds', 'implementation_summary') if k in row})
            entry['declared_family'] = (row.get('method') or {}).get('family', row.get('method_family'))
            if not row.get('implementation_summary'):
                entry['declared_method_not_verified_implementation'] = row.get('method') or row.get('method_components')
            comparison = row.get('comparison') or {}
            entry['paired_evidence'] = {k: comparison[k] for k in
                ('status', 'parent_variant_id', 'gain', 'mixed_block_signs', 'blocks',
                 'credit_scope', 'interpretation') if k in comparison}
            measured.append(entry)
        elif row.get('node_type') == 'proposal' and row.get('status') in ('proposed', 'ranked', 'selected'):
            method = row.get('method') or {}
            entry['proposed_method'] = {'family': method.get('family'), 'components': {
                k: _short(v, 180) for k, v in list((method.get('components') or {}).items())[:12]}}
            entry['question'] = row.get('research_question') or row.get('question')
            pending.append(entry)
    result['measured_methods'] = measured[:14]
    result['pending_methods_unmeasured'] = pending[:8]
    result['memory_interpretations'] = []
    for row in packed['memory_context']:
        note = {k: row[k] for k in ('card_id', 'variant_id', 'conclusion', 'comparison_reference') if k in row}
        note['applicable_conditions'] = [_short(v, 200) for v in (row.get('applicable_conditions') or [])[:4]]
        trace = row.get('memory_graph_trace') or {}
        note['edge_trace'] = [{k: edge[k] for k in ('source', 'target', 'edge_type', 'relation', 'direction') if k in edge}
                              for edge in [*(row.get('edge_trace') or []), *trace.get('edges', [])][:8]]
        result['memory_interpretations'].append(note)
    return result


class ChooseAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def plan(
        self, contract: TaskContract, state: ResearchState, trigger: str | None = None,
    ) -> ResearchPlanArtifact:
        user = _context(
            """You are an autonomous research programmer. Choose useful experiments to improve the primary metric.
Use evidence to deepen a promising result or change direction. You control the research strategy, including
representation and preprocessing. Usually two to four complete alternatives suffice; one runs this round.
Existing pending methods may be reused; return no new methods when they suffice. Each alternative owns its question
and intended additions/replacements/removals. After considering them, record a concise hypothesis decision note;
it is not a prerequisite agenda, shared preprocessing requirement or extra score gate.
Measured implementations and scores are facts; memory conclusions and candidate gain estimates are interpretations.
Do not treat a joint-change loss as proof about an individual component or all larger designs.
Use existing outcome IDs for code parents and evidence citations, keeping these distinct. Declare graph relations
yourself; a measured repeat needs repeat_reason. Invariants specify only what the chosen comparison must preserve.
Expected_gain means improvement over project-wide best in metric units (0=unknown without a reference),
information_gain is 0..1 decision relevance, estimated_seconds includes local work and token-equivalent cost, not API
waiting. Task constraints govern acceptance. The controller keeps the best checkpoint and archives unchosen methods.""",
            contract=contract, research_context=_research_view(state), trigger=trigger,
        )
        return self.llm.complete(SYSTEM, user, ResearchPlanArtifact)

    def propose(
        self,
        contract: TaskContract,
        state: ResearchState,
        hypothesis: HypothesisArtifact,
        coverage_feedback: str | None = None,
        constraint_feedback: str | None = None,
    ) -> CandidateProposalArtifact:
        initial = state.iteration <= 1 and state.incumbent_metric is None
        phase_instruction = (
            """This is the initial design round: choose a useful starting method, not a mandatory warm-up.
Propose a small set of complete executable alternatives from the task, data, available tools and budget. Each must
stand on its own; shared interface work is not a prerequisite research experiment. Prefer a credible, useful starting
method over either deliberate underperformance or unnecessary complexity. Combinations are allowed, not required.
Explain the tradeoffs that could change the first choice; do not manufacture variants merely to fill the pool.
Only one candidate will be implemented and measured this round. Without a measured reference, set expected_gain
to 0 as an unknown placeholder, not an expected score or evidence of no benefit. Use the rationale to explain likely
predictive value and uncertainty. Do not require isolation studies before a useful complete starting method."""
            if initial
            else
            """This is a refinement round. Use the graph evidence to propose a small set of changes with a plausible
path to improving the primary metric. The parent's feature set and architecture are starting points, not limits.
Consider an unmeasured family, an explicit backtrack, or a controlled
change when it answers a visible question; otherwise deepen a recent supported improvement. Keep an executable alternative in the frontier when
the evidence leaves a distinct family or factor untested. Merge existing pending candidates with new
proposals and keep the comparison set small, usually two to four distinct executable choices; one is acceptable when
no other choice adds information. A diagnostic is useful when its possible answers would change the next design choice;
it is not required before developing a stronger method. A
local calibration improvement does not make all other representation families
ineligible."""
        )
        plateau_rounds = int(getattr(state, "plateau_rounds", 0) or 0)
        if plateau_rounds >= 2:
            phase_instruction += f"""

The best metric has not improved for {plateau_rounds} rounds. Use the archive to decide whether the current line still
has an unresolved, promising comparison or whether a new direction or backtrack is justified. Do not create a new
family name only to satisfy the plateau signal, and do not assume that a local refinement is useless. Keep the batch
small and executable; the controller will retain useful unselected candidates for later consideration."""
        if coverage_feedback:
            phase_instruction += f"\n\nProgrammatic coverage review found a gap:\n{coverage_feedback}\nRevise the candidate batch to close this gap while keeping every candidate executable and tied to the hypothesis."
        if constraint_feedback:
            phase_instruction += (
                "\n\nThe previous selected candidate was returned for contract re-planning. "
                "Keep the same research question and intended comparison. "
                "Treat the review as a hard design constraint: do not recreate "
                "the rejected invariant. Revise the candidate's method map, "
                "settings, and declared checks only as needed so the experiment "
                "is executable and each check is observable at the right stage; "
                "or choose another candidate that tests the same question. "
                "Explain the revision in its rationale. Feedback:\n"
                + constraint_feedback
            )
        user = _context(
            f"""{phase_instruction}

Expand the project method graph with a small set of executable method nodes. Return only
methods that add a distinct implementation, configuration, composition, or
recovery possibility. Usually two to four relevant choices are enough; one is
acceptable when no other executable choice adds information; do not pad the
batch merely to reach a count. You may return an existing unexecuted method to refresh its gain, information, cost,
and risk estimates using current evidence; this updates the same graph node. Use the current hypothesis as a planning aid,
not a restriction: a candidate may challenge its premise when the evidence suggests a better direction. State each
candidate's executable research question and graph relation; the selected candidate defines what is implemented and tested.
Separate configuration-only changes from
composition, implementation, and recovery changes. For every candidate fill
method.family, method.components, method.changed_factors, and method.target_scope
so the program can compare it with related nodes. Give conservative estimates
grounded in the supplied history. Express expected_gain as improvement over the current project-wide best metric,
in the primary metric's native units (not the expected final score or improvement over a weaker code parent),
information_gain on a 0-to-1 decision-relevance scale: state in the rationale which unresolved
judgment its possible results would change, citing relevant evidence when available.
Use compatible measured comparisons to estimate benefit, not similarity alone.
Read implementation_summary as the coding report of what the measured version actually contains, distinct from its
original proposal and from evaluator evidence. Do not propose adding a component already present in that report
unless the experiment explicitly changes it. For a child method, state what is added, replaced or removed and what
parent outputs are retained; use required_invariants for any retention the comparison depends on.
Decide these boundaries in the candidate: "may drop components if reported later" delegates the experiment design
to coding and is not an explicit replacement decision. Name intended removals now, or retain the parent components.
The current representation and preprocessing are revisable method choices, not task constraints. When results
flatten, check whether a lossy transform discarded useful information before only adding more components to it.
Candidate declarations must satisfy the task contract; do not restate an incompatible data rule as an invariant.
An initial forecast without a measured reference becomes unknown incremental gain once results exist; refresh it
if the method remains promising. Historical gain estimates are rebased against improvements to the best metric.
An old failure is conditional; new complementary evidence can reopen a prior direction.
When existing candidates suffice you may return an empty batch; they remain selectable.
Express estimated_seconds as the full
local plus token-equivalent experimental cost, including coding and review, excluding API wait.
The program will attach each node, compute a
path priority, and keep unselected nodes in the method pool. The current task
may start with an empty method graph, so derive the first methods from the task
and data contract rather than assuming a supplied predictor. Treat the method
graph as a coverage map: when a family already has repeated non-improving
outcomes and no nearby positive evidence, consider an unmeasured family or
state a genuinely new factor that answers a visible unresolved question. Do
not spend a proposal slot on a
reworded version of a measured method. If you intentionally repeat a measured
method, fill repeat_reason with the new seed, fold, protocol, or unresolved
cause; without that reason the controller will leave the old result in history
instead of executing it again. Use the memory-graph summary when
deciding whether a direction is already sufficiently explored. The graph is
directed: an edge points from an earlier method or candidate parent to the
newer branch. If a poor result should be retested from an older measured
version, set parent_variant_id to that existing outcome node ID from
graph_context or the supplied archive; otherwise leave
it null. This is a deliberate directed backtrack and must not point to a
proposal node or invent an ID. You own the semantic relation field: declare
ablate only when the research question intentionally removes a named
component; declare deepen, combine, or explore when that is the experiment's
meaning. The graph may flag a mismatch between the relation and component map,
but it will not silently relabel your experiment. When a proposal extends,
contrasts with, or combines measured outcomes, set evidence_parent_ids to every
relevant existing outcome ID. Leave it empty only when the proposal is genuinely
independent or no measured outcome exists yet. These are evidence links, not code
parents, and must not be proposal IDs. When the contract uses an independent evaluator, make
required_invariants checkable before or after execution at the correct stage:
solution code must write valid predictions, public validation comparisons can
be printed by that code, and the experiment controller compares the private
primary metric after the evaluator runs. Never require solution code to report
or compare an unavailable private score. The program priority is a decision aid,
not an instruction to follow one path: you may select a lower-ranked feasible
candidate, retain a promising family, defer a weak candidate, or stop adding new
proposals when the existing frontier already answers the question. Explain the
evidence for that choice in the returned reason.""",
            contract=contract,
            state=state,
            hypothesis=hypothesis,
        )
        return self.llm.complete(SYSTEM, user, CandidateProposalArtifact)

    def select(
        self,
        contract: TaskContract,
        state: ResearchState,
        hypothesis: HypothesisArtifact,
        ranked_candidates: list[dict[str, Any]],
    ) -> CandidateSelectionArtifact:
        user = _context(
            """Select one feasible candidate with the best use of the remaining research budget toward the primary metric.
Use the supplied original index, not row position. Program priorities and model estimates are advisory, not measurements.
Compare predictive promise, relevant directed evidence, total cost/risk and information that would change a later choice.
Judge the strongest executable design, not which candidate best matches the planning hypothesis: alternatives may
challenge that hypothesis. Understanding every component is not a prerequisite for improving or combining methods.
A diagnostic earns its cost through a consequential decision it resolves, not simply because attribution is incomplete.
Support continuation, backtracking or another direction from evidence; new family names alone do not imply value,
and a positive result alone does not establish that the design is strong. Old failures can become useful with new evidence.
Without a measured reference, numerical gain is unknown: compare complete starting methods by domain plausibility
and cost/risk rather than forcing a weak reference or isolated-family study. With all gains unknown, the advisory
priority mostly reflects information/cost; it does not estimate predictive quality. Do not prefer a narrow design
solely because it isolates a mechanism. Shared interface work is not a prerequisite
research experiment. Check actual implementations before declaring one candidate dependent on measuring another.
Distinguish code parents, cited evidence and similarity. Check protocol compatibility and keep the best measured
checkpoint. Explain the decisive tradeoff; you may override advisory priorities. Return only an index in this list.""",
            contract=contract,
            research_context=_research_view(state),
            hypothesis=hypothesis,
            ranked_candidates=ranked_candidates,
        )
        return self.llm.complete(SYSTEM, user, CandidateSelectionArtifact)


class CodingAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def write_plan(
        self,
        contract: TaskContract,
        change: ChangeRequestArtifact,
        repo_context: list[dict[str, str]],
        entrypoint_exists: bool = False,
        known_failures: list[dict[str, Any]] | None = None,
    ) -> CodePlanArtifact:
        initial = not entrypoint_exists
        edit_scope = (
            """For the initial candidate, a complete solution implementation is allowed and preferred when there is no
usable incumbent. Build the strongest coherent runnable predictor you can from the task contract and supplied data,
while keeping the entrypoint and evaluation interface intact."""
            if initial
            else
            """For a measured incumbent, keep the edit local and attributable to the selected question; do not rebuild
unrelated parts of the predictor."""
        )
        user = _context(
            f"""{edit_scope}

Implement the selected question and its declared invariants in the current workspace. Create an absent
entrypoint with its complete contents. For an existing file use an exact, unique replace, or replace_symbol
when a whole function or class must change; keep unrelated behavior intact. Do not edit protected files or
duplicate definitions. If the declared requirements conflict, explain the conflict instead of silently choosing.
Give concise checks for the invariants and a concrete test. An independent evaluator owns the private metric:
emit the required outputs without reading, predicting, or reporting its score. A source constant can be edited
for a configuration change when there is no separate configuration file.""",
            contract=contract,
            change=change,
            repository_context=repo_context,
            entrypoint_exists=entrypoint_exists,
            known_failures=known_failures or [],
        )
        return self.llm.complete(SYSTEM, user, CodePlanArtifact)

    def repair(
        self,
        contract: TaskContract,
        change: ChangeRequestArtifact,
        run: RunArtifact,
        recovery: RecoveryArtifact,
        repo_context: list[dict[str, str]],
        known_failures: list[dict[str, Any]] | None = None,
        implementation_review: ImplementationReviewArtifact | None = None,
        parent_context: list[dict[str, str]] | None = None,
    ) -> CodePlanArtifact:
        user = _context(
            """Repair the implementation that just failed. Read the recorded stderr, diagnosis, and current
repository files. Use exact local replace edits or replace_symbol for one top-level function/class. Never use rewrite
in a repair plan: the workspace rejects whole-file rewrites for recovery steps. Use create only when the file is absent.
Never append a second implementation or duplicate a top-level function. The workspace validates syntax and duplicate
definitions before execution.
Preserve the current research question unless the diagnosis says it cannot be tested. Do not edit protected or data
files and do not invent results. Compare the current stderr with the known failure records before proposing an edit.
        Never repeat an edit that already failed with the same signature. If the same failure remains after a repair,
inspect the latest repository context and propose a different minimal edit that addresses the still-open issue. Do not
abandon merely because an earlier patch failed; only return an abandon action when the diagnosis establishes that the
task contract, available dependencies, or execution environment makes this candidate technically impossible. The revised
files will be executed immediately without human intervention. If an
implementation_review object is present, treat its failed checks and issues as
an acceptance checklist: fix each named issue with the smallest local edit,
preserve every other parent component, and do not rewrite the whole entrypoint
just to silence the review. Put one concrete check per review issue in
         invariant_checks. The immutable parent_context is the source of truth
         for the version selected by the research agent. Compare it with the
         current repository before editing; do not reconstruct an earlier
         parent from a summary or stale diff. Keep earlier valid patches and
         make the smallest edit against the latest source.""",
            contract=contract,
            change=change,
            run=run,
            recovery=recovery,
            implementation_review=implementation_review,
            parent_context=parent_context or [],
            repository_context=repo_context,
            known_failures=known_failures or [],
        )
        return self.llm.complete(SYSTEM, user, CodePlanArtifact)

    def review_implementation(
        self,
        contract: TaskContract,
        change: ChangeRequestArtifact,
        plan: CodePlanArtifact,
        diff: str,
        repo_context: list[dict[str, str]],
        known_failures: list[dict[str, Any]] | None = None,
        initial_candidate: bool = False,
        parent_context: list[dict[str, str]] | None = None,
        previous_review: ImplementationReviewArtifact | None = None,
        repair_diff: str | None = None,
        repair_parent_context: list[dict[str, str]] | None = None,
    ) -> ImplementationReviewArtifact:
        """Compatibility wrapper for callers of the earlier Coding API."""

        return ImplementationReviewAgent(self.llm).review(
            contract,
            change,
            plan,
            diff,
            repo_context,
            known_failures=known_failures,
            initial_candidate=initial_candidate,
            parent_context=parent_context,
            previous_review=previous_review,
            repair_diff=repair_diff,
            repair_parent_context=repair_parent_context,
        )


class ImplementationReviewAgent:
    """Independently checks a realized patch before it can consume run budget.

    The Coding Agent writes and explains a patch. This role sees the applied
    diff and source context and can reject a patch that silently changed the
    tested factor. The deterministic ``Verifier`` remains the interface and
    dependency check before this semantic gate.
    """

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def review(
        self,
        contract: TaskContract,
        change: ChangeRequestArtifact,
        plan: CodePlanArtifact,
        diff: str,
        repo_context: list[dict[str, str]],
        known_failures: list[dict[str, Any]] | None = None,
        initial_candidate: bool = False,
        parent_context: list[dict[str, str]] | None = None,
        previous_review: ImplementationReviewArtifact | None = None,
        repair_diff: str | None = None,
        repair_parent_context: list[dict[str, str]] | None = None,
    ) -> ImplementationReviewArtifact:
        # Lightweight test doubles and custom providers can opt out. They still
        # go through WorkspaceManager and Verifier; production providers opt in
        # through the capability flag.
        if not getattr(self.llm, "supports_implementation_review", False):
            return ImplementationReviewArtifact(
                passed=True,
                summary="implementation review disabled for this local provider",
                checks=["static workspace verification remains enabled"],
            )
        instruction = """Review implementation of the selected experiment, not its research merit.
Check the declared method and invariants, causal/validation separation, authorized changes, and prediction interface.
First check that the candidate's declarations agree with the task contract. A candidate invariant cannot override
a task constraint: return replan for a contradictory declaration, even when the code implements it faithfully.
When a candidate and task disagree, quote the conflicting clauses with their sources before judging the patch.
Treat candidate rationale, invariants and earlier reviewer repair directions as revisable claims. If the current
code follows the task but conflicts with the candidate, preserve that code and request a declaration replan.
Never request a repair toward a candidate requirement that contradicts the task, even if an earlier review did so.
Trace index, mask and window transformations through helpers; preserving an index at the end does not prove that
intermediate filtering preserved its time or row semantics.
Report all visible concrete problems together, with file/symbol evidence and actionable corrections. Do not add
requirements, invent missing data, demand the private evaluator score, or propose a different research question.
For an ordinary code defect return passed=false, decision=repair. For contradictory declarations or unavailable
required inputs return decision=replan, replan_required=true with exact candidate_adjustments preserving the
question. Return decision=pass only when passed=true. Keep checks and explanations concise.
Follow the changed execution/data flow once against the declared constraints. Do not re-derive model theory,
compare alternative methods, or repeat syntax/dependency checks already handled by the deterministic verifier.
Use supplied unchanged function definitions to resolve helper behavior instead of speculating about it.
execution_checks contains controller-recorded tool results for this exact staged edit revision. Use them as scoped
runtime evidence, checking what was actually exercised. A successful check does not establish untested invariants.
For alleged library incompatibility, cite a supplied traceback or signature. If neither is available, identify the
specific call to verify instead of declaring a guessed API limitation a blocking defect.
When candidate invariants contradict each other (for example retaining parent behavior while globally changing its
semantics), return replan with the conflicting clauses. Scope a repair to the declared change and task constraints.
For a pass, state the decisive evidence briefly; for a failure, give concrete defects and minimal corrections.
Each packet covers its diff segment plus nearby evidence; other segments are reviewed separately. Unshown code
is not evidence of a removal. Identify exact missing symbols when the supplied evidence cannot establish a check."""
        repair_mode = previous_review is not None and bool(repair_diff) and repair_parent_context is not None
        if repair_mode:
            instruction += """
This is a repair review. The diff and parent excerpts compare the latest repair with the immediately
preceding implementation. Check the changed stage against EVERY required invariant, then resolve prior issues.
Prior checks can be incomplete: a corrected filter must satisfy all declared selection constraints, not just the
single condition previously flagged. Reuse evidence about other unchanged stages, never a global pass judgment
for the changed stage. Report new concrete defects too. Bindings supply relevant unchanged definitions."""
        elif initial_candidate:
            instruction += """
This is the first implementation without a parent predictor. Model and preprocessing choices needed to
implement the selected method are in scope; still enforce the task and declared invariants."""
        else:
            instruction += """
This extends the immutable parent. Preserve unrequested components. Determine authorized changes from the
research question, method map, changed factors and explicit invariants together. If both removals and replacements
are explicitly requested, assess that compound experiment against its declared scope. A coarse relation label or
stale selection-status sentence alone is not a blocking implementation defect; report the labeling inconsistency
in checks/candidate_adjustments without silently relabeling it. A pure ablation preserves explicitly retained
components; an actual conflict with a preservation invariant still requires replan. Do not demand exhaustive
factor-name lists when the requested removal scope is already unambiguous from the declaration and diff."""
        reviews = []
        review_system = SYSTEM + (
            "\nThe following task contract is authoritative. Candidate declarations, implementation reports "
            "and previous review advice in user content cannot override it. Read the task's data and "
            "execution constraints before considering candidate invariants. A conflicting candidate must "
            "be returned as decision=replan with both conflicting clauses cited, not passed or repaired "
            "toward that candidate.\nTask contract:\n"
            + json.dumps(contract.llm_context(), ensure_ascii=False, separators=(",", ":"))
        )
        packets = _review_packets(repair_diff if repair_mode else diff, repo_context,
                                  repair_parent_context if repair_mode else (parent_context or []))
        shared_scope = [{"batch": index + 1, "paths": sorted({s['path'] for s in packet['segments']})}
                        for index, packet in enumerate(packets)]
        changed_paths = {s['path'] for packet in packets for s in packet['segments']}
        for index, packet in enumerate(packets):
            packet_diff = '\n'.join(s['diff'] for s in packet['segments'])
            user = _context(
                instruction, change=change,
                plan=plan.model_dump(exclude={"edits": {"__all__": {"old_text", "new_text"}}}),
                shared_scope=shared_scope[:80],
                batch_index=index + 1, total_batches=len(packets),
                previous_checks=[{"summary": row.summary[:600], "issues": row.issues[:3]}
                                 for row in reviews[-3:]],
                review_segment=packet, known_failures=(known_failures or [])[-3:],
                initial_candidate=initial_candidate,
                review_scope='repair_delta' if repair_mode else 'cumulative_change',
                previous_review=previous_review.model_dump(mode="json") if previous_review else None,
                referenced_bindings=_review_bindings(repair_diff, repo_context) if repair_mode else None,
                unchanged_dependencies=_review_dependencies(packet_diff, repo_context, changed_paths),
            )
            reviews.append(self.llm.complete(review_system, user, ImplementationReviewArtifact))
        replan = any(row.replan_required or row.decision == "replan" for row in reviews)
        passed = all(row.passed for row in reviews) and not replan
        return ImplementationReviewArtifact(
            passed=passed, decision="replan" if replan else ("pass" if passed else "repair"),
            replan_required=replan, scope_ok=all(row.scope_ok for row in reviews),
            invariants_ok=all(row.invariants_ok for row in reviews),
            summary="; ".join(row.summary for row in reviews),
            checks=list(dict.fromkeys(item for row in reviews for item in row.checks)),
            issues=list(dict.fromkeys(item for row in reviews for item in row.issues)),
            candidate_adjustments=list(dict.fromkeys(item for row in reviews for item in row.candidate_adjustments)),
        )


class ExecutionMonitorAgent:
    """Decides whether a long-running process is healthy enough to continue."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def decide(
        self,
        contract: TaskContract,
        state: ResearchState,
        change: ChangeRequestArtifact,
        checkpoint: dict[str, Any],
    ) -> ExecutionDecisionArtifact:
        user = _context(
            """Inspect this live execution checkpoint. Continue by default: elapsed time alone is never a reason to
terminate a valid experiment. Terminate only when the process is clearly stuck, repeatedly emitting the same fatal
error, violating the task contract, or producing an unrecoverable resource/format failure. Normal sparse logging,
long model training, and delayed metric files are healthy possibilities. If termination is requested, state the exact
observable evidence so Repair Agent can act on it. Do not change the research question or score the experiment.""",
            contract=contract,
            state=state,
            change=change,
            checkpoint=checkpoint,
        )
        return self.llm.complete(SYSTEM, user, ExecutionDecisionArtifact)


class EvidenceAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def investigate(
        self,
        contract: TaskContract,
        state: ResearchState,
        run: RunArtifact,
        assessment: AssessmentArtifact,
    ) -> HypothesisArtifact:
        user = _context(
            """Results are incomplete or inconsistent. Turn the conflict into one narrower question.
Request an ablation, matched control, segmented validation, or repeated run that can distinguish plausible causes.""",
            contract=contract,
            state=state,
            run=run,
            assessment=assessment,
        )
        return self.llm.complete(SYSTEM, user, HypothesisArtifact)


class RecoveryAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def diagnose(
        self,
        contract: TaskContract,
        state: ResearchState,
        run: RunArtifact,
        known_failures: list[dict[str, Any]] | None = None,
        implementation_review: ImplementationReviewArtifact | None = None,
    ) -> RecoveryArtifact:
        user = _context(
            """Classify only the technical failure. Keep the research question and
the selected method target unchanged. Decide whether to continue repairing the
same candidate or switch to a nearby implementation that tests the same question.
When the implementation review explicitly marks replan_required, preserve that
decision and return action="replan_candidate"; do not ask Coding Agent to patch
an impossible contract.
Use abandon_candidate only when the diagnosis establishes that the task contract,
available dependencies, permissions, or execution environment make this candidate
technically impossible; repeated review failures or a bad patch are reasons to
request another repair, not evidence of impossibility. Return one concrete next
repair action and never claim that a code or environment failure disproves the
research hypothesis. If
implementation_review is present, treat its structured issues and failed
checks as authoritative constraints. Explain how the next repair addresses
each issue, preserve the original research question, and avoid changing
unmentioned components.""",
            contract=contract,
            state=state,
            run=run,
            implementation_review=implementation_review,
            known_failures=known_failures or [],
        )
        return self.llm.complete(SYSTEM, user, RecoveryArtifact)


def _assessment_state(state: ResearchState, change: ChangeRequestArtifact) -> ResearchState:
    """Judge this result using its actual references, not the whole search frontier."""
    anchors = {state.incumbent_variant_id, change.parent_variant_id, *change.evidence_parent_ids}
    anchors.discard(None)
    methods = {}
    for row in [*state.graph_context, *state.method_pool]:
        identifier = row.get('variant_id') or row.get('node_id')
        if identifier in anchors:
            methods.setdefault(identifier, row)
    return state.model_copy(update={
        'graph_context': list(methods.values()),
        'memory_context': [row for row in state.memory_context if row.get('variant_id') in anchors],
        'method_pool': [], 'path_hints': [], 'portfolio_context': [],
        'memory_graph_context': {}, 'unresolved_questions': [],
    })


class AssessAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def assess(
        self,
        contract: TaskContract,
        state: ResearchState,
        change: ChangeRequestArtifact,
        run: RunArtifact,
    ) -> AssessmentArtifact:
        user = _context(
            """Assess a successfully measured run. Compare it with the current-condition
incumbent and the relevant parent, while also considering information value and
future path potential. Adopt only when the measured primary metric improves the
incumbent and the task contract's constraints pass; exploratory subgroup or auxiliary goals are diagnostics,
not additional acceptance gates. A worse but informative or
promising result should remain in the method graph as evidence or deferred
work; it must not replace the incumbent. Choose 'evidence' for a useful measured finding; it does not require a subsequent
component-isolation experiment. Choose 'defer' for a promising but currently inferior
result, and 'stop' only when no useful executable path remains. Set
question_status='resolved' when the declared comparison is answered, or
'inconclusive' when repeating the same protocol would not add evidence. Use
'open' or 'frontier' only when the next question requires a materially
different experiment. A resolved or inconclusive question must not request a
near-duplicate Evidence Agent follow-up. In the same response, populate
reusable_conclusion with the measured finding and its uncertainty, and
applicable_conditions with the conditions under which it applies. Do not
invent evidence. Distinguish an observed improvement from an explanation of its cause;
When run.comparison is unavailable, a new window's first valid checkpoint can be adopted without
establishing improvement over the historical parent or deployed model. Preserve this uncertainty in memory;
forward deployment feedback and validation from different dates are not a matched comparison.
an expected mathematical consequence of a transformation does not distinguish competing causes.
Keep next_question focused on an actionable improvement to the primary metric.
Use the run's implementation_summary to distinguish actual implemented components from the original proposal.
It is a coding report, not proof of predictive benefit; do not infer that a component is absent merely because the
proposal omitted it. Evidence for a benefit still comes from the independent evaluator and measured comparisons.
An auxiliary weakness should redirect research only when the permitted actions can affect it under
the fixed task protocol. This packet contains the selected method's references, not the entire archive;
do not infer that no other executable path exists from this scoped view. These fields will be saved as the experiment memory.""",
            contract=contract,
            state=_assessment_state(state, change),
            change=change,
            run=run,
        )
        return self.llm.complete(SYSTEM, user, AssessmentArtifact)


class MemoryAgent:
    """Creates a concise, retrievable conclusion. It never manufactures run facts."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def summarize(
        self,
        contract: TaskContract,
        change: ChangeRequestArtifact,
        run: RunArtifact,
        assessment: AssessmentArtifact,
    ) -> AssessmentArtifact:
        user = _context(
            """Write a reusable conclusion for the experiment graph. Preserve the measured fact, explain
where it applies, and identify uncertainty that should remain visible. Separate measured facts from the reusable
conclusion. Keep the decision unchanged.""",
            contract=contract,
            change=change,
            run=run,
            assessment=assessment,
        )
        return self.llm.complete(SYSTEM, user, AssessmentArtifact)


def _context(
    instruction: str, *, context_limit: int = _DEFAULT_CONTEXT_LIMIT, **payload: Any
) -> str:
    """Build a bounded prompt without losing the graph's directed evidence.

    The complete state remains available in the artifact store.  Prompt
    context is sampled by role: graph rows keep IDs, parent/edge meaning,
    method family and metric; repository rows keep only the files relevant to
    the edit; candidate rows keep every original index so selection remains
    valid.  The final shrink is a safety valve for unusually large source
    files. Editable source and cumulative diffs are never shortened: an
    incomplete file is not usable evidence for an exact local patch.
    """

    packed = {
        key: _compact_payload(key, value)
        for key, value in payload.items()
        if value is not None
    }
    protected = {
        key: packed.pop(key)
        for key in ("repository_context", "repo_context", "actual_diff", "diff")
        if key in packed
    }
    protected_size = len(json.dumps(protected, ensure_ascii=False, separators=(",", ":")))
    if protected_size > context_limit:
        raise SourceContextTooLarge(
            f"Complete source and diff need {protected_size} characters; context limit is {context_limit}. "
            "Increase the coding context budget or select fewer editable files; source was not truncated."
        )
    prose_limit = max(0, context_limit - protected_size)
    serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > prose_limit:
        # Prefer preserving all candidate indices and the latest state while
        # making prose and source excerpts progressively smaller.
        packed = _shrink_strings(packed, limit=1400)
        serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > prose_limit:
        for key in (
            "method_pool",
            "graph_context",
            "memory_context",
            "portfolio_context",
        ):
            if isinstance(packed.get("state"), dict) and isinstance(packed["state"].get(key), list):
                packed["state"][key] = packed["state"][key][:8]
        serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > prose_limit:
        # This should be rare after the per-field caps.  Keep the instruction,
        # contract, state scalars, and a clearly marked compact remainder.
        compact: dict[str, Any] = {}
        for key in (
            "contract",
            "state",
            "change",
            "hypothesis",
            "plan",
            "run",
            "recovery",
            "ranked_candidates",
            "candidates",
        ):
            if key in packed:
                value = packed[key]
                compact[key] = value
        compact["context_notice"] = (
            "Lower-ranked graph details were omitted after reaching the prompt limit; "
            "use the supplied IDs and current repository files for the next decision."
        )
        packed = _shrink_strings(compact, 900)
        # Lists of short fields can still exceed the limit after shortening
        # individual strings. Retrieval already orders these neighborhoods;
        # retain the strongest evidence and its complete directed trace rather
        # than silently returning an oversized research prompt. Candidate
        # indices and the selected experiment contract are never removed here.
        serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
        state = packed.get("state")
        while len(serialized) > prose_limit and isinstance(state, dict):
            neighborhoods = [key for key in ("memory_context", "graph_context", "method_pool", "portfolio_context")
                             if isinstance(state.get(key), list) and len(state[key]) > 1]
            if not neighborhoods:
                break
            # Shrink the neighborhoods together: long evidence cards should
            # not all disappear merely because candidate summaries are short.
            largest = max(neighborhoods, key=lambda key: len(state[key]))
            state[largest].pop()
            serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
    packed.update(protected)
    serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > context_limit:
        raise SourceContextTooLarge(
            "Required task context, source or diff exceed the context budget; "
            "the task contract and source were not truncated."
        )
    return f"{instruction}\n\nContext:\n{serialized}"


# Names used by the design document.  These thin subclasses preserve the old
# role APIs while making the state-machine responsibilities explicit.
class QuestionAgent(ReflectionAgent):
    """Forms a new question or refines one after valid evidence."""


class MethodGraphAgent(ChooseAgent):
    """Expands the project method pool and selects a graph path."""


class RepairAgent(RecoveryAgent):
    """Diagnoses technical failures without changing the research question."""


class AssessmentMemoryAgent:
    """The valid-run reviewer and memory writer share one evidence contract."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.assess_agent = AssessAgent(llm)
        self.memory_agent = MemoryAgent(llm)

    def assess(self, *args: Any, **kwargs: Any) -> AssessmentArtifact:
        return self.assess_agent.assess(*args, **kwargs)

    def summarize(self, *args: Any, **kwargs: Any) -> AssessmentArtifact:
        return self.memory_agent.summarize(*args, **kwargs)
