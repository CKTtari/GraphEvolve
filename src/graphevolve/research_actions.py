"""Budgeted research actions with project-local, versioned decision/context policies."""

from __future__ import annotations

import fnmatch
import json
from collections import deque
from datetime import date
from pathlib import Path
from typing import Any, Literal

from .agents import SYSTEM, _compact_node, _compact_run
from .evidence import (
    compare_runs,
    condition_facts,
    find_measurement,
    measurement_source,
)
from .llm import (
    LLMDeadlineExceeded,
    LLMOutputValidationError,
    LLMRequestTimeout,
    LLMTransientError,
)
from .memory import MemoryCard
from .path_graph import method_signature
from .schemas import (
    CandidatePath,
    ChangeRequestArtifact,
    ContextQuery,
    PathNode,
    ResearchActionArtifact,
    ResearchDecisionSelection,
    ResearchDecisionSlate,
    ResearchPolicy,
    RunArtifact,
)

ACTION_INSTRUCTION = """You direct this project. Choose the next action from the actual evidence and domain knowledge.
query retrieves more context; probe implements and runs a scoped diagnostic; experiment implements and fully evaluates
a method; adjust revises this project's research/context policy; stop ends research with the best valid checkpoint.
In a staged task, stop completes the CURRENT stage and advances to the next data reveal, carrying unspent
shared budget forward; it does not terminate the stream. resource_allocation is live.
Weigh further research here against research after later feedback becomes available.
At a staged task boundary, stop may choose selected_version_id from this project's complete measured versions;
When research_stream.clock=trading_day, stop hands control back to daily prediction. Specify
next_review_after_sessions and/or review_trigger (a trailing mature daily RankIC condition); the earlier
event resumes research. These are your choices, not fixed update rules. deployment_update=retain keeps
an already fitted model for the selected recipe; refit fits that recipe on currently mature labels.
When offered, promote_shadow continues the exact observed shadow fit without retraining it. Its paired
forward evidence applies to that action and the active reference fit, within the observed window.
Without selected_version_id, refit selects the best current measured checkpoint, not the most recent
research branch; retain selects the current deployed recipe. Select an explicit ID to choose otherwise.
Inspect deployment state in the live context. Waiting keeps producing predictions and gathering feedback;
it uses local compute but makes no research API calls. A new measurement need not require new code.
Experiments change the working research version. You can still retain the current fitted model at handoff.
otherwise the best checkpoint under the current evaluation conditions is used. Earlier-period scores retain
their original conditions. New data and matured feedback can justify retaining, retraining or revising a version.
Missing current-window measurements are an evidence gap, not a prerequisite for continuing a deployed recipe
or developing a new one. Repeating a comparison is useful when its possible outcomes could change a decision;
previous inconclusive comparisons can instead motivate a different hypothesis. Recipe-search history spans
stage boundaries; a new window does not reset the research already done. Choose how to spend the shared
research allowance across current experiments and later feedback, without requiring a fixed action mix.
compare compares 2-4 existing outcome versions listed in comparison_variant_ids under the current task.
It reuses complete measurements under identical evaluation conditions; changed conditions require frozen-code reruns.
evaluate measures one existing version (or up to four) using comparison_variant_ids, with no coding or code review.
The evidence workspace links immutable recipes to measurements by window and shows missing current measurements.
recipe_variant_id identifies code; a frozen_measurement node has code_changed=false and does not introduce
a new method. A read_only_probe is evidence about its source recipe, when one exists.
Different windows of the same recipe are measurements, not implementation gains.
recipe_aliases explicitly maps requested IDs to immutable code. same_recipe means there are no different
methods in that comparison; another measurement ID cannot resolve a head-to-head between identical code.
Its action costs are observations, not deadlines or forecasts: initialization, a small edit and a frozen-code
measurement can cost very different amounts. A median is not a minimum feasible cost. Estimate the actual
proposed work, including its follow-up; retaining a positive incumbent does not settle whether a better recipe exists.
Decide what uncertainty matters for deployment,
then choose to measure, modify, diagnose or retain. A changed window alone does not establish a method's failure.
decision_evidence separates current validation comparisons from forward monitoring. A score in another window
cannot establish edit benefit or regression. For the first deployment, select a measured recipe with
selection_basis=initial; comparisons with a deployed recipe apply once one exists. A later recipe switch declares:
measured_superiority cites a verified positive paired gain in current validation or from a same-date
historical refit comparison against the exact active fit; exploratory permits a switch without one.
continuation keeps the recipe. You choose whether a comparison is worth its cost; exploration is not blocked.
Incremental forward cards are newly matured fragments, not a recipe's full record; use the stated date coverage.
Choose comparison, a scoped probe, a new method or direct continuation according to what helps the next decision.
For a consequential diagnostic you may record decision_test: the question, current_choice, and outcome_actions
describing which observations would support which subsequent actions. Interpretation and follow-up remain yours.
You may deepen, backtrack, combine, revisit or retire a direction. A probe need not produce the primary metric.
For execution, propose candidates and select one by selected_index, or use an archived proposal's candidate_id.
An existing measured code version is selected via the candidate's parent_variant_id. Evidence citations are distinct.
For an independent implementation, set start_from_template=true and leave parent_variant_id null.
Earlier results can motivate that branch through evidence_parent_ids without imposing their code.
Each candidate owns its question and intended additions/replacements/removals. Invariants state necessary comparison
boundaries, not permanent choices for later experiments. Representation and preprocessing are revisable method
choices. Before repeating additions or pruning, inspect whether an earlier transform discards information. When
the current method applies a potentially lossy transform and no evidence establishes it as lossless, include one
controlled alternative that distinguishes retaining the pre-transform signal from using the transform alone.
This is a diagnostic requirement, not a preference for raw inputs or a domain-specific recipe. An evaluation
metric's invariance on predictions does not imply the same transform is lossless on model inputs.
A joint-change result is evidence about the whole change; individual component explanations remain hypotheses.
Probe specifies a command, scope, observation to examine, and optional files. Use the task's Python for
Python commands. Set probe.requires_implementation=false to run a diagnostic command directly on a snapshot
of committed sources and authorized task inputs, without code edits. Generated outputs from earlier workspaces
are not copied; regenerate any needed files with that version's code inside the diagnostic command.
Outputs and actual checks return to you; interpret them before choosing another action.
All local work and token costs share the budget. API waiting is excluded. Query/adjust are also budgeted actions.
Predicted gains, cost and information values are forecasts. Null means no estimate was supplied.
Use any advisory ranking as one input and prefer measured evidence where available.
You can pause, retire or reopen unexecuted proposals with candidate_updates and a reason, alongside any action.
You can change policy guidance, ranking weights and automatic graph retrieval, request specific graph paths, read
allowed text files, or inspect referenced artifacts. Policy versions and evidence references are recorded.
When evidence changes how you would conduct later research, you may attach policy_revision to stop for the next
review. A rule alone updates guidance and preserves existing weights and retrieval settings. Supply policy only
to change those settings too, or use adjust when the change must take effect now. Cite measured recipe or memory
card IDs, describe the conditional rule, and state when to reconsider. Keep the existing policy if no rule changes.
Task/evaluator contracts define permissions and evaluation. Full evaluations alone update the best checkpoint.
Do useful work without requiring a fixed sequence of questions, diagnostics, candidates or complete evaluations.
Return one concise ResearchActionArtifact. Explain the consequential choice, including a policy revision's purpose."""

SLATE_INSTRUCTION = """Propose 2–4 genuinely different viable next actions. Each alternative is one concrete
ResearchActionArtifact including the question it would answer or deployment it would make. Put each competing
implementation in its own alternative; its selected_index is 0 for its single candidate. Consider options such as
deepening a branch, testing an alternative explanation, measuring an older recipe, or handing off predictions
when justified by the current evidence. Reuse a pending candidate with candidate_id alone; this keeps its
original code base. To test the same idea on another parent, submit a new one-candidate draft with that
parent_variant_id and omit candidate_id. If selector_replan_request is present, address the missing choice
with an executable alternative or explain why the evidence or resources rule it out. For evidence acquisition,
state which later choice could change. There is no required action mix. If a mechanical next step, hard
constraint, or clear stopping point leaves only one viable action, explain why. The system will retrieve and
score evidence before selection. For code alternatives, estimate relative information value when you can
explain what each test would teach. If a diagnostic suggests a component-level explanation, include a
comparison that can distinguish that explanation from other simultaneous changes. A controlled representation
comparison is one possible alternative when preprocessing may discard useful information; weigh it against
other plausible actions and the available evidence. Return the alternatives without selecting a preferred action."""

SELECT_INSTRUCTION = """Select exactly one existing option by option_id. Compare credible alternatives using
their evidence, current measurement gaps, cost and what the result would change. Advisory priority compares
code candidates with estimates and is uncertain. Null forecasts are unknown. Cite the actual IDs you relied on and explain why the stronger
alternative was passed over. You may return option_id=replan if an important alternative is missing.
Name the missing test and how it could change the decision. A failed addition measures a change to its
parent recipe. Check whether a proposed replacement or different branch tests the same hypothesis
before ruling it out. Check whether diagnostic dates and measurement
type support a candidate’s premise. Marginal association measures one feature in isolation. For deployment,
distinguish keeping a fitted model from refitting a recipe. Use active-fit monitoring to assess the current
model and recipe-level monitoring to assess the recipe across fits. Weak monitoring alone leaves the cause
open. On a handoff, use historical_action_comparison to compare each refit with keeping the exact active fit.
The two rolling-refit scores only compare recipes; the active model is a separate reference.
Return a concise choice."""

SKILL_HANDOFF_INSTRUCTION = (
    'If you choose a stop option, consider what you learned about conducting the next review. '
    'A failed test can change which hypothesis is worth testing next even if the deployed model stays in use. '
    'If the observations justify a reusable change in research procedure, include skill_revision '
    'with an add, replace or retire skill_edit and cite visible card IDs. State where it applies and '
    'what evidence would invalidate it. Omit the revision if the evidence does not justify one. '
    'This optional edit does not change the selected deployment.'
)


class ResearchActionWithoutRemeasurement(ResearchActionArtifact):
    """A matched action-space control; other research capabilities are unchanged."""

    action: Literal['query', 'probe', 'experiment', 'adjust', 'stop']


class ResearchReplan(Exception):
    """The selector requests another slate before committing to an action."""


def flat_records(nodes: dict, seeds: list[str], query: str, limit: int) -> list[dict]:
    """Read the same record store by recency/text, without traversing relations."""
    terms = query.casefold().split()
    order = {key: index for index, key in enumerate(nodes)}
    ranked = sorted(nodes, key=lambda key: (
        sum(term in json.dumps(nodes[key], ensure_ascii=False).casefold() for term in terms),
        order[key]), reverse=True)
    identifiers = list(dict.fromkeys([*(key for key in seeds if key in nodes), *ranked]))[:limit]
    return [{**_compact_node({**nodes[key], 'node_id': key}), 'edge_trace': []} for key in identifiers]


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
            "card_id",
            "candidate_id",
            "variant_id",
            "recipe_variant_id",
            "measurement_source_variant_id",
            "record_kind",
            "code_changed",
            "parent_variant_id",
            "reference_variant_id",
            "alternative_variant_id",
            "favored_variant_id",
            "gain_definition",
            "favored_version_role",
            "source_variant_id",
            "measured_variant_id",
            "parent_run_id",
            "recipe_aliases",
            "evidence_parent_ids",
            "source",
            "target",
            "edge_trace",
            "artifact_ids",
            "run_artifact_id",
            "run_id",
            "evaluation_context",
            "relation",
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


def pack_graph_context(value: dict, limit: int) -> dict:
    """Pack actual BFS neighbors before optional prose; share condition records.

    Oversized free-form nodes used to defeat equal sharing and erase the whole
    node list. Prefer fewer readable neighbors, preserving their directed traces
    and explicit retrieval IDs, over a list containing only an omission marker.
    Full records remain available through query; stored graph data is unchanged.
    """
    if len(json.dumps(value, ensure_ascii=False)) <= limit:
        return value
    nodes = value.get('nodes', [])
    result = {key: item for key, item in value.items() if key != 'nodes'}
    result.update(nodes=[], conditions={}, content_form='bounded excerpts; query node IDs for details')
    for index, source in enumerate(nodes):
        node = {key: source[key] for key in (
            'node_id', 'card_id', 'variant_id', 'recipe_variant_id', 'parent_variant_id',
            'measurement_source_variant_id', 'run_artifact_id', 'record_kind', 'code_changed',
            'node_type', 'result_kind', 'iteration', 'metric', 'status', 'relation',
            'edge_trace', 'condition_match', 'condition_mismatches', 'decision',
            'evidence_parent_ids', 'paired_measurement_available') if key in source}
        for key in ('variant_id', 'recipe_variant_id'):
            if node.get(key) == node.get('node_id'):
                node.pop(key, None)
        for key in ('title', 'question', 'conclusion', 'implementation_summary'):
            if source.get(key):
                node[key] = str(source[key])[:140]
        for key in ('evidence', 'measured_facts'):
            if source.get(key):
                node[key] = [str(item)[:160] for item in source[key][:2]]
        if source.get('applicable_conditions') and not source.get('evaluation_context'):
            node['applicable_conditions'] = source['applicable_conditions'][:2]
        if source.get('comparison'):
            comparison = source['comparison']
            node['comparison'] = {key: comparison[key] for key in
                ('status', 'gain', 'parent_variant_id', 'parent_run_id', 'mixed_block_signs', 'credit_scope')
                if key in comparison}
        if source.get('edge_trace'):
            node['edge_trace'] = [{key: edge[key] for key in
                ('source', 'target', 'edge_type', 'relation', 'direction') if key in edge}
                for edge in source['edge_trace']]
        method = source.get('method') or ({'family': source.get('method_family', ''),
            'components': source.get('method_components', {}),
            'changed_factors': source.get('changed_factors', [])} if source.get('method_components') else None)
        if isinstance(method, dict):
            node['method'] = {
                'family': str(method.get('family', ''))[:120],
                'components': {key: str(item)[:80] for key, item in
                               list(method.get('components', {}).items())[:8]},
                'changed_factors': [str(item)[:80] for item in method.get('changed_factors', [])[:2]]}
        conditions = dict(result['conditions'])
        if source.get('evaluation_context'):
            condition = source['evaluation_context']
            reference = next((key for key, item in conditions.items() if item == condition), None)
            if reference is None:
                reference = f'condition-{len(conditions)+1}'
                conditions[reference] = condition
            node['evaluation_context_ref'] = reference
        # Reserve a compact list of omitted IDs, rather than duplicating their cards.
        omitted = [item.get('node_id') for item in nodes[index+1:] if item.get('node_id')]
        trial = {**result, 'nodes': [*result['nodes'], node], 'conditions': conditions,
                 'omitted_node_ids': omitted}
        if len(json.dumps(trial, ensure_ascii=False)) > limit:
            # Keep a measured neighbor's identity, condition and path before
            # asking the Agent to retrieve its longer explanation separately.
            detail = {'method', 'question', 'conclusion', 'implementation_summary',
                      'evidence', 'measured_facts'}
            trial['nodes'][-1] = {key: value for key, value in node.items() if key not in detail}
            if not result['nodes'] and len(json.dumps(trial, ensure_ascii=False)) > limit:
                trial['nodes'][-1].pop('title', None)
            if len(json.dumps(trial, ensure_ascii=False)) > limit:
                result['omitted_node_ids'] = [item.get('node_id') for item in nodes[index:]
                                              if item.get('node_id')]
                break
        result = trial
    return _bounded(result, limit)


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
            # Under a bounded packet the actual implementation parent should
            # precede auxiliary evidence links, regardless of insertion order.
            ancestors = sorted(incoming.get(identifier, []), key=lambda edge: (
                str(edge['source']) != str(nodes[identifier].get('parent_variant_id', '')),
                edge.get('edge_type') != 'lineage'))
            for edge in ancestors:
                queue.append(
                    (str(edge["source"]), [*path, _trace_edge(edge, "ancestor")])
                )
        if direction in ("descendants", "both"):
            for edge in outgoing.get(identifier, []):
                queue.append(
                    (str(edge["target"]), [*path, _trace_edge(edge, "descendant")])
                )
    return result


def pack_evidence_context(workspace: dict, limit: int, *, current_context: dict | None = None) -> dict:
    """Bound measurements as whole facts, sharing conditions rather than cutting IDs.

    Repeated protocols previously consumed the allowance and recursive string
    shortening erased the recipe identity or the comparison itself. Full run
    artifacts remain the source of truth; this is only their decision view.
    """
    def oriented(edge, row):
        row = dict(row)
        if row.get('status') == 'paired' and row.get('gain') is not None:
            row['gain_definition'] = 'signed improvement of alternative over reference; positive favors alternative'
            row['favored_variant_id'] = (edge['alternative_variant_id'] if row['gain'] > 0
                else edge['reference_variant_id'] if row['gain'] < 0 else None)
            row.pop('favored_version_role', None)
        return row

    workspace = {**workspace, 'paired_effects': [
        {**edge, 'measurements': [oriented(edge, row) for row in edge.get('measurements', [])]}
        for edge in workspace.get('paired_effects', [])]}
    if len(json.dumps(workspace, ensure_ascii=False)) <= limit:
        return workspace
    current = workspace.get('current_evaluation_context', {})
    conditions: dict[str, dict] = {}

    def condition_ref(context):
        if context == current:
            return 'current'
        for key, existing in conditions.items():
            if existing == context:
                return key
        key = f'history_{len(conditions) + 1}'
        conditions[key] = context
        return key

    def measurement(row):
        if row is None:
            return None
        return {**{key: row[key] for key in
                   ('measured_variant_id', 'run_id', 'metric', 'measurement_kind', 'units', 'window_role') if key in row},
                'evaluation_context_ref': condition_ref(row.get('evaluation_context', {}))}

    result = {key: workspace[key] for key in
              ('unmeasured_current_version_ids', 'observed_action_costs', 'observed_program_seconds',
               'measurement_execution', 'current_evaluation_context') if key in workspace}
    result.update(versions=[], paired_effects=[], conditions=conditions,
                  content_form='Complete measurements; context_ref=current uses current_evaluation_context. Other conditions inherit current with overrides/removed_keys; query run IDs for full records',
                  omitted={'historical_measurements': 0, 'comparisons': 0, 'versions': 0})
    if current_context == current:
        result.pop('current_evaluation_context', None)
        result['current_evaluation_context_ref'] = 'Task.evaluation_context'
        result['content_form'] = 'Complete measurements; context_ref=current uses Task.evaluation_context. Other conditions inherit current with overrides/removed_keys; query run IDs for full records'
    for row in workspace.get('versions', []):
        result['versions'].append({
            'variant_id': row['variant_id'], 'title': row.get('title', '')[:80],
            'current_measurement': measurement(row.get('current_measurement')),
            'historical_measurements': [measurement(item) for item in row.get('historical_measurements', [])]})
    for edge in workspace.get('paired_effects', []):
        measurements = []
        for row in edge.get('measurements', []):
            item = {key: value for key, value in row.items()
                    if key not in ('context', 'interpretation', 'parent_variant_id')}
            if 'context' in row:
                item['evaluation_context_ref'] = condition_ref(row['context'])
            measurements.append(item)
        result['paired_effects'].append({
            'reference_variant_id': edge['reference_variant_id'],
            'alternative_variant_id': edge['alternative_variant_id'], 'measurements': measurements})

    def size():
        refs = set()
        def collect(value):
            if isinstance(value, dict):
                if 'evaluation_context_ref' in value:
                    refs.add(value['evaluation_context_ref'])
                for item in value.values():
                    collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)
        collect(result['versions'])
        collect(result['paired_effects'])
        result['conditions'] = {
            key: {'overrides': {field: value for field, value in context.items()
                                if field not in current or current[field] != value},
                  'removed_keys': [field for field in current if field not in context]}
            for key, context in conditions.items() if key in refs}
        return len(json.dumps(result, ensure_ascii=False))

    # Historical score rows duplicate comparisons; preserve current scores and
    # complete paired differences before spending space on those duplicates.
    while size() > limit:
        historical = [(len(row.get('historical_measurements', [])), index)
                      for index, row in enumerate(result['versions']) if row.get('historical_measurements')]
        if historical:
            _, index = max(historical)
            result['versions'][index]['historical_measurements'].pop()
            result['omitted']['historical_measurements'] += 1
            continue
        # Readable identities and numeric comparisons outrank decorative titles
        # and repeated null/empty fields under a tight decision allowance.
        redundant = False
        for row in result['versions']:
            if row.pop('title', None) is not None:
                redundant = True
            if row.get('current_measurement', True) is None:
                row.pop('current_measurement')
                redundant = True
            if row.get('historical_measurements', True) == []:
                row.pop('historical_measurements')
                redundant = True
        if redundant:
            continue
        paired = [(len(row['measurements']), index)
                  for index, row in enumerate(result['paired_effects']) if row['measurements']]
        if paired:
            if sum(count for count, _ in paired) == 1 and result['versions']:
                result['versions'].pop()
                result['omitted']['versions'] += 1
                continue
            _, index = max(paired)
            edge = result['paired_effects'][index]
            edge['measurements'].pop()
            result['omitted']['comparisons'] += 1
            if not edge['measurements']:
                result['paired_effects'].pop(index)
            continue
        if result['versions']:
            result['versions'].pop()
            result['omitted']['versions'] += 1
            continue
        # Tiny policies must never imply that omitted records were unmeasured.
        return {'omitted': 'evidence workspace exceeds this section allowance; query graph/run IDs'} if limit >= 100 else {}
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


def option_graph_evidence(packet: dict) -> dict:
    """Prioritize IDs, score conditions and paths over duplicate option prose."""
    nodes = []
    for row in packet['nodes']:
        node = {key: row[key] for key in (
            'node_id', 'recipe_variant_id', 'parent_variant_id', 'record_kind', 'code_changed', 'relation',
            'metric', 'condition_match', 'evaluation_context', 'edge_trace', 'comparison',
        ) if key in row}
        if 'comparison' in node:
            node['comparison'] = {key: node['comparison'][key] for key in (
                'status', 'gain', 'parent_variant_id', 'parent_run_id', 'mixed_block_signs', 'recent_months',
            ) if key in node['comparison']}
        node['title'] = str(row.get('title') or row.get('conclusion') or '')[:130]
        nodes.append(node)
    return pack_graph_context({'kind':packet['kind'], 'nodes':nodes}, 3000)


def probe_diagnostic_coverage(command: list[str], diagnostic_interface: dict) -> dict:
    fit_end = diagnostic_interface.get('fit_labels_available_through')
    if '--fit-diagnostics' not in command or not fit_end:
        return {}
    return {'fit_labels_through': fit_end, 'partition': 'labeled research fit',
            'observes': 'Marginal factor IC through the cutoff. A later validation or live window '
                        'requires matched evaluation or mature forward feedback.'}


class ResearchController:
    def __init__(self, engine, contract, initial_parent: str | None = None):
        self.engine = engine
        self.contract = contract
        engine._ensure_project_session(contract)
        self.variant = getattr(engine, 'research_variant', 'full')
        self.decision_mode = getattr(engine, 'research_decision_mode', 'direct')
        skill_enabled = bool(contract.public_context.get('research_skill_enabled'))
        condition_path = engine.projects.project_path(engine.project) / 'research_condition.json'
        if condition_path.exists():
            saved = json.loads(condition_path.read_text(encoding='utf8'))
            if saved['research_variant'] != self.variant:
                raise ValueError('A project cannot change research variant between stages or resumes')
            if saved.get('decision_mode', 'direct') != self.decision_mode:
                raise ValueError('A project cannot change decision mode between stages or resumes')
            if saved.get('research_skill_enabled', False) != skill_enabled:
                raise ValueError('A project cannot change its research skill condition between stages or resumes')
        else:
            if self.variant != 'full' and any(
                row.get('node_type') == 'outcome' for _, row in engine.graph.graph.nodes(data=True)
            ):
                raise ValueError('An ablation must start from an empty project')
            condition_path.write_text(json.dumps({'research_variant': self.variant,
                                                   'decision_mode': self.decision_mode,
                                                   'research_skill_enabled': skill_enabled}), encoding='utf8')
        if (
            initial_parent
            and engine.graph.graph.nodes.get(initial_parent, {}).get("node_type")
            != "outcome"
        ):
            raise ValueError("Initial parent must be an outcome in this project")
        self.parent = initial_parent
        self.policy = ResearchPolicy()
        self.policy_id = ""
        self.skill_rules: dict[str, dict] = {}
        self.last_observation: dict = {}
        self.replan_request: str | None = None
        events = self.events()
        revisions = [e for e in events if e["kind"] == "policy_changed"]
        if revisions:
            self.policy_id = revisions[-1]["payload"]["policy_version"]
            artifact = engine.store.get(self.policy_id)
            if artifact is None:
                raise ValueError("Recorded research policy artifact is missing")
            self.policy = ResearchPolicy.model_validate(artifact["payload"]["policy"])
            self.skill_rules = artifact["payload"].get("skill_rules", {})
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
        llm = self.engine.question_agent.llm
        resource_started = getattr(llm, 'resource_started', None)
        if kind == 'research_action_finished' and resource_started is not None:
            snapshot = getattr(llm, 'research_budget_snapshot', None)
            if callable(snapshot):
                payload['resource_budget'] = snapshot()
                self.engine.projects.append_event(
                    self.engine.project, self.engine.session_id, kind, payload)
                return
            tokens = getattr(llm, 'token_budget', None)
            composite = max(0.0, self.engine._budget_now() - resource_started)
            payload['resource_budget'] = {
                'local_seconds': max(0.0, composite - (tokens.seconds if tokens else 0)),
                'api_wait_seconds': float(getattr(llm, 'api_wait_seconds', 0)),
                'tokens': tokens.snapshot() if tokens else None,
                'composite_seconds': composite,
                'limit_seconds': getattr(llm, 'resource_limit_seconds', None),
            }
        self.engine.projects.append_event(
            self.engine.project, self.engine.session_id, kind, payload
        )

    def change_policy(
        self, policy: ResearchPolicy, reason: str, evidence_ids: list[str], revision=None,
    ) -> str:
        known = set(self.engine.graph.graph.nodes) | set(
            self.engine.experiment_memory.graph.nodes
        )
        if any(identifier not in known for identifier in evidence_ids):
            raise ValueError("Policy evidence must name a node in this project")
        revision_cards = []
        evidence_roles = {}
        as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
        for identifier in dict.fromkeys([*evidence_ids, *(revision.supporting_ids if revision else []),
                                       *(revision.challenging_ids if revision else [])]):
            card = self.engine.experiment_memory.graph.nodes.get(identifier)
            if card is None:
                candidates = [node for node in self.engine.experiment_memory.graph.nodes.values()
                              if node.get('variant_id') == identifier and
                              (not as_of or node.get('evaluation_context', {}).get('available_at', '') <= as_of)]
                card = candidates[-1] if candidates else None
            if card is None:
                if revision:
                    raise ValueError('Policy revisions must cite observed cards or versions with observed cards')
                continue
            if as_of and card.get('evaluation_context', {}).get('available_at', '') > as_of:
                raise ValueError('Policy evidence is not yet available at this research date')
            if revision:
                if card.get('result_kind') == 'research_revision' or not (
                    card.get('run_artifact_id') or card.get('comparison')
                ):
                    raise ValueError('A research rule must cite observations, not another rule or unmeasured opinion')
                role = ('supports_rule' if identifier in revision.supporting_ids else
                        'challenges_prior_rule' if identifier in revision.challenging_ids else 'informed_by')
                previous_role = evidence_roles.get(card['card_id'], 'informed_by')
                if previous_role != 'informed_by' and role != 'informed_by' and previous_role != role:
                    raise ValueError('The same observation cannot have conflicting evidence roles')
                if role != 'informed_by' or card['card_id'] not in evidence_roles:
                    evidence_roles[card['card_id']] = role
            revision_cards.append(card)
        parent = self.policy_id
        rules = dict(self.skill_rules)
        edit = revision.skill_edit if revision else None
        if edit:
            if not self.contract.public_context.get('research_skill_enabled'):
                raise ValueError('Incremental research skill edits are unavailable for this task')
            exists = edit.rule_id in rules
            if (edit.operation == 'add') == exists:
                raise ValueError('Use a new ID to add a rule, or an existing ID to replace or retire it')
            if edit.operation == 'retire':
                del rules[edit.rule_id]
            else:
                rules[edit.rule_id] = {
                    'rule': revision.revised_rule,
                    'applies_when': revision.applies_when,
                    'reconsider_when': revision.reconsider_when,
                    'evidence_card_ids': list(dict.fromkeys(card['card_id'] for card in revision_cards)),
                }
            if len(rules) > 4 or len(json.dumps(rules, ensure_ascii=False)) > 4500:
                raise ValueError('Keep the active research skill compact; replace or retire a rule first')
        if rules:
            reserved = (len(ACTION_INSTRUCTION)
                        + len(json.dumps(self.contract.llm_context(), ensure_ascii=False))
                        + len(policy.model_dump_json()) + len(json.dumps(rules, ensure_ascii=False)))
            if policy.context.context_characters < reserved + 3800:
                raise ValueError('The research skill must fit alongside the task and working state')
        self.policy_id = self.engine.store.put(
            "research_policy",
            {
                "project_id": self.engine.project.project_id,
                "session_id": self.engine.session_id,
                "policy": policy.model_dump(mode="json"),
                "reason": reason,
                "evidence_ids": evidence_ids,
                "revision": revision.model_dump(mode='json') if revision else None,
                "skill_rules": rules,
                "evaluation_context": self.contract.evaluation_context,
            },
            [parent] if parent else [],
        )
        self.policy = policy
        self.skill_rules = rules
        if revision:
            previous_cards = [node for node in self.engine.experiment_memory.graph.nodes.values()
                              if node.get('variant_id') == f'policy:{parent}']
            cards = [*revision_cards, *previous_cards]
            self.engine.experiment_memory.add(MemoryCard(
                result_kind='research_revision', task_id=self.contract.task_id,
                session_id=self.engine.session_id, variant_id=f'policy:{self.policy_id}',
                policy_version=self.policy_id,
                parent_variant_id=f'policy:{parent}' if previous_cards else None,
                evidence_parent_ids=list(dict.fromkeys(card['variant_id'] for card in cards)),
                evidence_card_ids=list(dict.fromkeys(card['card_id'] for card in cards)),
                evidence_roles=evidence_roles,
                question=revision.prior_expectation, conclusion=revision.revised_rule,
                applicable_conditions=[revision.applies_when],
                evidence=[f'Reconsider when: {revision.reconsider_when}'],
                title='Conditional research revision', relation='revises_research_rule',
                decision='provisional', evaluation_context=self.contract.evaluation_context,
                change_logic=reason))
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

    def apply_action_policy(self, action: ResearchActionArtifact) -> str:
        policy = action.policy
        revision = action.policy_revision
        if revision and revision.skill_edit:
            if policy is not None:
                raise ValueError('Send a skill edit or a full policy change in one action')
            policy = self.policy
        elif policy is None and action.action == 'stop' and revision is not None:
            policy = self.policy.model_copy(update={'guidance': revision.revised_rule})
        if policy is None:
            raise ValueError('A policy revision needs a research policy')
        fixed_size = len(ACTION_INSTRUCTION) + len(json.dumps(self.contract.llm_context(), ensure_ascii=False))
        policy_size = len(json.dumps(policy.model_dump(mode="json"), ensure_ascii=False))
        if policy.context.context_characters < fixed_size + policy_size + 2500:
            raise ValueError('Policy context capacity cannot hold the complete task and working state')
        return self.change_policy(policy, action.reason, action.evidence_ids, revision)

    def policy_evidence_context(self) -> dict:
        """Trace the active rule to its exact sources; no unbounded policy transcript."""
        artifact = self.engine.store.get(self.policy_id)
        revision = (artifact or {}).get('payload', {}).get('revision')
        if not revision:
            return {}
        references = []
        for role in ('supporting_ids', 'challenging_ids'):
            for identifier in revision.get(role, []):
                node = self.engine.experiment_memory.graph.nodes.get(identifier)
                if node is None:
                    # Resolve with the exact linked card, rather than a later card
                    # for the same recipe that could change the original rationale.
                    linked = next((n for n in self.engine.experiment_memory.graph.nodes.values()
                                   if n.get('variant_id') == f'policy:{self.policy_id}'), {})
                    node = next((self.engine.experiment_memory.graph.nodes[key]
                                 for key in linked.get('evidence_card_ids', [])
                                 if self.engine.experiment_memory.graph.nodes[key].get('variant_id') == identifier), None)
                if node:
                    references.append({'role': role.removesuffix('_ids'), 'requested_id': identifier,
                        'card_id': node['card_id'], 'variant_id': node['variant_id'],
                        'metric': node.get('metric'), 'condition': node.get('evaluation_context', {}),
                        'comparison': node.get('comparison', {}), 'conclusion': node.get('conclusion', '')[:400]})
        return {'policy_version': self.policy_id, 'status': 'provisional',
                'revision': revision, 'sources': references,
                'instruction': 'Judge applicability and alternatives; changing a rule alone is not evidence of benefit.'}

    def skill_handoff_evidence(self) -> list[dict]:
        """Show the latest distinct measurement types without loading a transcript."""
        as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
        records = {}
        for card in reversed(self.engine.experiment_memory.graph.nodes.values()):
            conditions = card.get('evaluation_context') or {}
            available_at = conditions.get('available_at')
            comparison = card.get('comparison') or {}
            if (card.get('task_id') != self.contract.task_id or card.get('result_kind') == 'research_revision'
                    or not card.get('run_artifact_id') or (card.get('metric') is None and not comparison)
                    or (as_of and (not available_at or available_at > as_of))):
                continue
            kind = ('forward_pair' if comparison.get('status') == 'paired_forward_monitoring' else
                    'forward' if card.get('relation') == 'forward_evaluation' else
                    'paired' if comparison.get('status') == 'paired' else 'measurement')
            if kind in records:
                continue
            records[kind] = {'card_id': card['card_id'], 'variant_id': card['variant_id'],
                             'source_run_id': card['run_artifact_id'], 'kind': kind, 'metric': card.get('metric'),
                             'as_of': available_at, 'conclusion': (card.get('conclusion') or '')[:240]}
            window = {key: conditions[key] for key in ('evaluation_start', 'evaluation_end') if key in conditions}
            if window:
                records[kind]['window'] = window
            if kind in {'paired', 'forward_pair'}:
                records[kind]['paired_gain'] = comparison.get('gain')
                records[kind]['reference_variant_id'] = comparison.get('parent_variant_id')
            if kind == 'forward_pair':
                records[kind]['units'] = comparison['units']
                records[kind]['scope'] = 'Same dates, frozen fits. Evidence about these fits, not a newly refitted recipe.'
            if len(records) == 3:
                break
        return list(records.values())

    def query(self, query: ContextQuery) -> dict:
        engine = self.engine
        if query.kind == 'deployment':
            compare = getattr(engine, 'compare_deployments', None)
            if compare is None or self.variant == 'no-remeasurement':
                raise ValueError('Deployment comparison is unavailable for this task')
            return {'kind': 'deployment', **compare(query.ids)}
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
                if not query.ids:
                    anchor = self.parent or engine.project.incumbent_variant_id
                    seeds = [
                        key
                        for key, node in nodes.items()
                        if node.get("variant_id") == anchor
                    ]
            as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
            if as_of:
                nodes = {key: node for key, node in nodes.items()
                         if node.get('evaluation_context', {}).get('available_at', '') <= as_of}
            if query.ids and not query.query and not any(seed in nodes for seed in seeds):
                return {"kind": query.kind, "seeds": seeds, "nodes": [],
                        "query": query.model_dump(mode="json")}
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
            if self.variant in ('flat-retrieval', f'flat-{query.kind}'):
                # No fallback through trace_graph, including explicit Agent queries.
                result = flat_records(nodes, seeds, query.query, query.limit)
            else:
                result = trace_graph(
                    nodes, edges, seeds, direction=query.direction,
                    edge_types=query.edge_types, depth=query.depth, limit=query.limit)
            for row in result:
                recorded = nodes[row['node_id']]
                identifier = recorded.get('variant_id', row['node_id'])
                code_node = engine.graph.graph.nodes.get(identifier, {})
                if code_node.get('node_type') == 'outcome':
                    frozen = (bool(code_node.get('measurement_source_variant_id'))
                              or (query.kind == 'memory' and recorded.get('relation') == 'forward_evaluation'))
                    if code_node.get('result_kind') == 'probe' and code_node.get('code_changed') is False:
                        source = code_node.get('parent_variant_id')
                        row.update(record_kind='read_only_probe', code_changed=False)
                        if source:
                            row['recipe_variant_id'] = measurement_source(engine.graph.graph, source)
                    else:
                        row.update(recipe_variant_id=measurement_source(engine.graph.graph, identifier),
                                   record_kind='frozen_measurement' if frozen else 'implemented_version',
                                   code_changed=not frozen)
                    if code_node.get('measurement_source_variant_id'):
                        row['measurement_source_variant_id'] = code_node['measurement_source_variant_id']
                if self.contract.evaluation_context:
                    row.update(condition_facts(recorded.get('evaluation_context', {}),
                                               self.contract.evaluation_context))
                    row['paired_measurement_available'] = (
                        (recorded.get('comparison') or {}).get('status') == 'paired')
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
                if not self.contract.public_context.get('research_stage', {}).get('as_of')
                or card.get('evaluation_context', {}).get('available_at', '')
                <= self.contract.public_context['research_stage']['as_of']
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
        graph = self.engine.graph.graph
        recipes = [identifier for identifier, node in graph.nodes(data=True)
                   if node.get('node_type') == 'outcome'
                   and node.get('result_kind', 'experiment') == 'experiment'
                   and not node.get('measurement_source_variant_id')
                   and node.get('metric') is not None]
        # The session scoreboard is condition-specific. Recipe identities and
        # their measured development history survive a new evaluation window.
        recipe_history = []
        for identifier in recipes[-6:]:
            node = graph.nodes[identifier]
            recipe_history.append({'recipe_variant_id': identifier,
                'parent_variant_id': node.get('parent_variant_id'),
                'question': node.get('question', '')[:350],
                'metric': node.get('metric'), 'status': node.get('status'),
                'evaluation_context': node.get('evaluation_context', {})})
        return {
            'scoreboard_scope': 'current evaluation stage only; historical scores keep their own conditions',
            'project_recipe_experiments': len(recipes),
            'recent_recipe_experiments': recipe_history,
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
        frontier_changes = dict(frontier)
        ranked = engine.graph.rank(
            candidates,
            remaining,
            self.policy.weights,
            maximize_metric=self.contract.maximize_metric,
        ) if len(candidates) > 1 and self.variant != 'no-priority' else [(candidate, None) for candidate in candidates]
        # Ranking remains advisory. No forecast-based feasibility filter prevents a selected short probe.
        pending = [
            {
                "candidate_id": c.variant_id,
                "advisory_priority": score,
                "change": {**frontier_changes[c.variant_id].model_dump(mode="json"),
                           **frontier_changes[c.variant_id].research_estimates()},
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
        context = {
            "remaining_seconds": remaining,
            "best_metric": engine.project.incumbent_metric,
            "working_variant_id": self.parent,
            "best_variant_id": engine.project.incumbent_variant_id,
            "action_counts": counts,
            "progress": self.progress(),
            "policy_version": self.policy_id,
            "policy": self.policy.model_dump(mode="json"),
            "policy_evidence": self.policy_evidence_context(),
            "methods": methods,
            "memory": memory,
            "comparative_evidence": self.comparative_evidence(methods),
            "evidence_workspace": self.evidence_workspace(methods),
            "pending": pending,
            "last_observation": compact_observation(self.last_observation),
        }
        if self.replan_request:
            context['selector_replan_request'] = self.replan_request
        allocation = getattr(engine, 'research_resource_context', None)
        if allocation is not None:
            context['resource_allocation'] = allocation()
            context['current_research_allowance_seconds'] = context.pop('remaining_seconds')
        resource = context.get('resource_allocation', {})
        deployed = (resource.get('current_deployment') or {}).get('recipe_variant_id')
        # Keep the immediate decision's exact facts outside the optional history
        # packer. Their size depends on at most three anchors, not project length.
        context['decision_evidence'] = self.decision_evidence(context['evidence_workspace'], deployed,
            resource.pop('mature_forward_by_recipe', []), resource.pop('active_fit_monitoring', None))
        probe = self.last_observation.get('probe_evidence')
        if probe:
            context['latest_probe_evidence'] = probe
        deployment_comparisons = getattr(engine, 'deployment_comparisons', {})
        if deployment_comparisons:
            context['deployment_comparisons'] = list(deployment_comparisons.values())[-2:]
        if self.contract.public_context.get('research_skill_enabled'):
            context['research_skill'] = self.skill_rules
        return context

    def decision_evidence(self, workspace: dict, deployed: str | None, monitoring: list | None = None,
                          active_fit: dict | None = None) -> dict:
        graph = self.engine.graph.graph
        anchors = {}
        for role, identifier in [('deployed', deployed), ('working', self.parent),
                                 ('best_current_validation', self.engine.project.incumbent_variant_id)]:
            if identifier:
                source = measurement_source(graph, identifier)
                anchors.setdefault(source, []).append(role)
        versions = {row['variant_id']: row for row in workspace.get('versions', [])}
        comparisons, history = [], []
        for edge in workspace.get('paired_effects', []):
            for row in edge['measurements']:
                if row.get('status') != 'paired':
                    continue
                condition = row['context']
                pair = {**{key: row[key] for key in ('parent_run_id', 'run_id', 'gain', 'units')},
                        'reference_variant_id': edge['reference_variant_id'],
                        'alternative_variant_id': edge['alternative_variant_id'],
                        'comparison_scope': 'Research validation compares recipes fitted for this validation window; '
                                            'it does not compare against the exact currently deployed fit.'}
                if condition == self.contract.evaluation_context:
                    comparisons.append({**pair, **{key: row[key] for key in (
                        'mixed_block_signs', 'recent_months') if key in row}})
                elif deployed and row.get('paired_research_validation') and condition.get('available_at'):
                    history.append({**pair, 'reference_metric': row['parent_metric'],
                                    'alternative_metric': row['current_metric'],
                                    'window': {key: condition.get(key) for key in (
                                        'train_end', 'evaluation_start', 'evaluation_end', 'available_at')}})
        # Give a graph-backed rival one compact slot even if score tables are
        # removed by packing. Its older gain does not justify a live switch.
        previous = max(history, key=lambda row: (row['window']['available_at'], row['gain']), default=None)
        if previous:
            current = self.contract.evaluation_context
            try:
                a, b = (date.fromisoformat(current[key]) for key in ('evaluation_start', 'evaluation_end'))
                c, d = (date.fromisoformat(previous['window'][key]) for key in ('evaluation_start', 'evaluation_end'))
                start, end = max(a, c), min(b, d)
                previous['overlap_with_current'] = {
                    'start': start.isoformat() if start <= end else None,
                    'end': end.isoformat() if start <= end else None,
                    'calendar_days': max(0, (end - start).days + 1),
                    'note': 'Overlapping evaluation dates are not independent replications; training windows may also overlap.'}
            except (TypeError, ValueError, KeyError):
                pass
        return {'scope': 'Validation gains compare alternative over reference and apply only to the stated window. '
                         'Forward feedback monitors actual predictions.',
            'evaluation_window': {key: self.contract.evaluation_context.get(key) for key in
                                  ('train_end', 'evaluation_start', 'evaluation_end', 'available_at')},
            'versions': [{'recipe_variant_id': identifier, 'roles': roles,
                'current_validation': ({key: value for key, value in measurement.items()
                    if key in ('metric', 'run_id', 'measured_variant_id')} if measurement else None)}
                for identifier, roles in anchors.items()
                for measurement in [versions.get(identifier, {}).get('current_measurement')]],
            'paired_current_comparisons': comparisons[:3],
            'previous_paired_research_validation': previous,
            'active_fit_monitoring': active_fit,
            'forward_monitoring': monitoring or [],
            'unpaired_switch': 'Allowed as exploratory, not as a measured improvement or regression.'}

    def deployment_evidence(self, action, selected: str) -> dict:
        """Check a measured claim, not whether an autonomous switch is wise."""
        resource = self.engine.research_resource_context()
        current = resource.get('current_deployment') or {}
        deployed = current.get('recipe_variant_id')
        graph = self.engine.graph.graph
        source = measurement_source(graph, selected)
        reference = measurement_source(graph, deployed) if deployed else None
        if reference is None:
            if action.deployment_update == 'promote_shadow':
                raise ValueError('Shadow promotion requires a live reference fit')
            # A first handoff can be supported by research comparisons, but
            # there is no live deployment that it could replace.
            return {'selection_basis': 'initial', 'reference_recipe_id': None,
                    'selected_recipe_id': source, 'recipe_changed': False}
        switched = source != reference
        validate_handoff_basis(action.selection_basis, switched)
        result = {'selection_basis': action.selection_basis or 'continuation',
                  'reference_recipe_id': reference, 'selected_recipe_id': source, 'recipe_changed': switched}
        if action.deployment_update == 'promote_shadow':
            forward_pair = shadow_handoff_comparison(resource, source)
            if forward_pair is None:
                raise ValueError('promote_shadow requires a matched observation of the currently available shadow fit')
            if action.selection_basis == 'measured_superiority' and forward_pair['rank_ic_gain'] <= 0:
                raise ValueError('The available shadow fit has no positive paired forward gain')
            return {**result, 'forward_action_comparison': forward_pair}
        observed = handoff_comparison(
            list(getattr(self.engine, 'deployment_comparisons', {}).values()),
            source, action.deployment_update, current)
        if observed:
            result['historical_action_comparison'] = observed
        if action.selection_basis == 'measured_superiority':
            historical = (observed or {}).get('versus_keeping_live_fit', {})
            as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
            if (action.deployment_update == 'refit' and as_of and observed
                    and observed['available_at'] == as_of and historical.get('days', 0) > 0
                    and historical.get('rank_ic_gain', 0) > 0):
                return result
            before = find_measurement(self.engine.experiment_memory, self.engine.store, graph,
                                      reference, self.contract.evaluation_context)
            after = find_measurement(self.engine.experiment_memory, self.engine.store, graph,
                                     source, self.contract.evaluation_context)
            paired = (compare_runs(before[2], after[2], parent_variant_id=reference,
                                   parent_run_id=before[1].run_artifact_id,
                                   maximize=self.contract.maximize_metric) if before and after else
                      {'status': 'unavailable', 'reason': 'missing_current_window_measurement'})
            if paired.get('status') != 'paired' or paired.get('gain', 0) <= 0:
                guidance = ('Choose exploratory to switch under uncertainty, or retain/refit the deployed recipe.'
                            if self.variant == 'no-remeasurement' else
                            'Choose compare/evaluate to obtain evidence, choose exploratory to switch under '
                            'uncertainty, or retain/refit the deployed recipe.')
                raise ValueError('measured_superiority has no positive matched comparison: '
                                 + json.dumps(paired) + '. ' + guidance)
            result['comparison'] = {**paired, 'run_id': after[1].run_artifact_id}
        return result

    def evidence_workspace(self, methods: dict) -> dict:
        """Join graph-reachable code versions with bounded, time-visible measurements."""
        graph = self.engine.graph.graph
        as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
        allocation = getattr(self.engine, 'research_resource_context', None)
        resource = allocation() if allocation else {}
        deployed = (resource.get('current_deployment') or {}).get('recipe_variant_id')
        seeds = [deployed, self.parent, self.engine.project.incumbent_variant_id,
                 *(row['node_id'] for row in methods.get('nodes', []))]
        sources = []
        for identifier in seeds:
            node = graph.nodes.get(identifier, {})
            if (not identifier or node.get('node_type') != 'outcome'
                    or node.get('result_kind', 'experiment') != 'experiment'
                    or node.get('metric') is None or node.get('status') == 'failed'
                    or (as_of and node.get('evaluation_context', {}).get('available_at', '') > as_of)):
                continue
            source = measurement_source(graph, identifier)
            if source not in sources:
                sources.append(source)
        sources = sources[:self.policy.context.method_limit]
        rows = {source: {'variant_id': source, 'title': graph.nodes[source].get('title', '')[:160],
                         'current_measurement': None, 'historical_measurements': []}
                for source in sources}
        measured_runs = {source: {} for source in sources}
        execution_costs = []
        for card in reversed(self.engine.experiment_memory._read()):
            if (card.metric is None or not card.run_artifact_id
                    or (as_of and card.evaluation_context.get('available_at', '') > as_of)):
                continue
            row = rows.get(measurement_source(graph, card.variant_id))
            if row is None:
                continue
            current = card.evaluation_context == self.contract.evaluation_context
            forward = card.relation == 'forward_evaluation'
            history_count = sum((item['measurement_kind'] == 'forward_evaluation') == forward
                                for item in row['historical_measurements'])
            if (current and row['current_measurement']) or (not current and history_count >= (1 if forward else 2)):
                continue
            artifact = self.engine.store.get(card.run_artifact_id)
            if not artifact:
                continue
            run = RunArtifact.model_validate(artifact['payload'])
            if (run.return_code or run.timed_out or run.metric is None
                    or not run.evaluation_evidence or not run.evaluation_evidence.units
                    or run.evaluation_evidence.context != card.evaluation_context):
                continue
            execution_costs.append(run.wall_seconds)
            context_key = json.dumps(card.evaluation_context, sort_keys=True)
            measured_runs[measurement_source(graph, card.variant_id)].setdefault(context_key, (card, run))
            measurement = {'measured_variant_id': card.variant_id, 'run_id': card.run_artifact_id,
                           'metric': card.metric, 'evaluation_context': card.evaluation_context,
                           'measurement_kind': card.relation, 'units': len(run.evaluation_evidence.units),
                           'window_role': 'newly_matured_fragment' if forward else 'research_validation',
                           'comparison': card.comparison}
            if current:
                row['current_measurement'] = measurement
            elif not any(item['evaluation_context'] == card.evaluation_context
                         for item in row['historical_measurements']):
                row['historical_measurements'].append(measurement)
        costs = {}
        project = self.engine.projects.project_path(self.engine.project)
        # Persisted measurements survive stage changes. Inspect only a bounded recent sample.
        for session in sorted((project / 'sessions').iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
            events = self.engine.projects.events(self.engine.project, session.name, limit=200)
            stage = next((event['payload'] for event in events if event['kind'] == 'research_stage_started'), {})
            if as_of and stage.get('evaluation_context', {}).get('available_at', '') > as_of:
                continue
            for event in reversed(events):
                payload = event['payload']
                if (event['kind'] != 'research_action_finished' or payload.get('status') == 'error'
                        or payload.get('resource_seconds') is None):
                    continue
                samples = costs.setdefault(payload['action'], [])
                if len(samples) < 8:
                    samples.append(payload['resource_seconds'])
            if sum(map(len, costs.values())) >= 24:
                break
        from statistics import median

        paired_effects = []
        if sources:
            reference = sources[0]
            for alternative in sources[1:]:
                contrasts = []
                shared = measured_runs[reference].keys() & measured_runs[alternative].keys()
                for context_key in sorted(shared, reverse=True)[:3]:
                    before_card, before = measured_runs[reference][context_key]
                    after_card, after = measured_runs[alternative][context_key]
                    difference = compare_runs(before, after, parent_variant_id=reference,
                        parent_run_id=before_card.run_artifact_id, maximize=self.contract.maximize_metric)
                    contrasts.append({**difference, 'run_id': after_card.run_artifact_id,
                                      'paired_research_validation': all(card.relation != 'forward_evaluation'
                                                                       for card in (before_card, after_card)),
                                      'credit_scope': 'version_comparison'})
                if contrasts:
                    paired_effects.append({'reference_variant_id': reference,
                                           'alternative_variant_id': alternative, 'measurements': contrasts})
        return {'versions': list(rows.values()),
                'paired_effects': paired_effects,
                'unmeasured_current_version_ids': [source for source, row in rows.items()
                                                    if row['current_measurement'] is None],
                'observed_action_costs': {action: {'samples': len(values),
                    'median_composite_seconds': median(values),
                    'minimum_composite_seconds': min(values),
                    'maximum_composite_seconds': max(values),
                    'most_recent_composite_seconds': values[0]} for action, values in costs.items()},
                'observed_program_seconds': median(execution_costs) if execution_costs else None,
                'measurement_execution': (
                    'Automatic frozen-version remeasurement is unavailable; existing results and normal experiment feedback remain available'
                    if self.variant == 'no-remeasurement' else
                    'evaluate/compare reuse exact-condition runs or execute frozen code; no coding/review'),
                'current_evaluation_context': self.contract.evaluation_context}

    def comparative_evidence(self, methods: dict) -> list[dict]:
        """Keep related measured disagreements visible within a fixed working set."""
        anchors = {node['node_id'] for node in methods.get('nodes', [])}
        anchors.update(key for key in (self.parent, self.engine.project.incumbent_variant_id) if key)
        as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
        positive, other = [], []
        for card in reversed(self.engine.experiment_memory._read()):
            comparison = card.comparison
            if (comparison.get('status') != 'paired' or comparison.get('gain') is None
                    or card.parent_variant_id not in anchors
                    or (as_of and card.evaluation_context.get('available_at', '') > as_of)):
                continue
            row = _compact_node(card.model_dump(mode='json'))
            row['card_id'] = card.card_id
            row['comparison_source'] = {
                'parent_variant_id': comparison.get('parent_variant_id'),
                'parent_run_id': comparison.get('parent_run_id'),
                'run_id': card.run_artifact_id}
            row.update(condition_facts(card.evaluation_context, self.contract.evaluation_context))
            group = positive if comparison['gain'] > 0 else other
            if len(group) < 2:
                group.append(row)
            if len(positive) == 2 and len(other) == 2:
                break
        return positive + other

    def decide(self, remaining: int) -> ResearchActionArtifact:
        context = self.context(remaining)
        instruction = ACTION_INSTRUCTION
        response_model = ResearchActionArtifact
        if self.variant == 'no-remeasurement':
            instruction = instruction.replace(
                'compare compares 2-4 existing outcome versions listed in comparison_variant_ids under the current task.\n'
                'It reuses complete measurements under identical evaluation conditions; changed conditions require frozen-code reruns.\n'
                'evaluate measures one existing version (or up to four) using comparison_variant_ids, with no coding or code review.',
                'Available actions: query, probe, experiment, adjust, stop. The automatic frozen-version\n'
                'remeasurement service is unavailable. Existing observed results and normal experiment feedback remain available.')
            instruction = instruction.replace(
                'Choose comparison, a scoped probe, a new method or direct continuation according to what helps the next decision.',
                'Choose a scoped probe, a new method or direct continuation according to what helps the next decision.')
            response_model = ResearchActionWithoutRemeasurement
        if getattr(self, 'decision_mode', 'direct') == 'slate':
            instruction = instruction.replace(
                'For execution, propose candidates and select one by selected_index, or use an archived proposal\'s candidate_id.',
                'Specify one executable candidate or one archived candidate ID per implementation alternative.',
            ).replace(
                'Return one concise ResearchActionArtifact. Explain the consequential choice, including a policy revision\'s purpose.',
                SLATE_INSTRUCTION)
            response_model = ResearchDecisionSlate
        if self.contract.public_context.get('research_skill_enabled'):
            instruction += (
                '\nTreat research_skill as provisional, scoped guidance. Apply entries only when their '
                'conditions fit. With new observed evidence, use policy_revision.skill_edit to add, replace '
                'or retire one named rule at adjust or stop. Preserve other rules and omit policy on a skill edit. '
                'Describe what later observation would make you reconsider. Edit only if it will help a future decision.\n')
        # Fixed instructions/contract precede mutable policy and working memory.
        fixed = (
            instruction
            + "\nTask:\n"
            + json.dumps(self.contract.llm_context(), ensure_ascii=False)
        )
        limit = self.policy.context.context_characters
        if len(fixed) >= limit:
            raise ValueError("Context policy cannot hold the complete task contract")
        variable_keys = ("methods", "memory", "comparative_evidence", "evidence_workspace", "pending", "last_observation", "policy_evidence")
        required = {k: v for k, v in context.items() if k not in variable_keys}
        available = (
            limit - len(fixed) - len(json.dumps(required, ensure_ascii=False)) - 300
        )
        if available < 800:
            raise ValueError(
                "Context policy cannot hold its own policy and required state"
            )
        # Empty/small sections must not reserve space while reachable evidence is
        # omitted. Water-fill the bounded sections under the same total limit.
        limits = {}
        unassigned = list(variable_keys)
        while unassigned:
            share = available // len(unassigned)
            small = [key for key in unassigned
                     if len(json.dumps(context[key], ensure_ascii=False)) <= share]
            if not small:
                limits.update({key: share for key in unassigned})
                break
            for key in small:
                limits[key] = len(json.dumps(context[key], ensure_ascii=False))
                available -= limits[key]
                unassigned.remove(key)
        for key in variable_keys:
            graph_packet = (isinstance(context[key], dict)
                            and context[key].get('kind') in ('methods', 'memory')
                            and 'nodes' in context[key])
            if graph_packet:
                context[key] = pack_graph_context(context[key], limits[key])
            elif key == 'evidence_workspace':
                context[key] = pack_evidence_context(context[key], limits[key],
                                                     current_context=self.contract.evaluation_context)
            else:
                context[key] = _bounded(context[key], limits[key])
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
        self.context_id = context_id
        self.event(
            "research_context",
            {"artifact_id": context_id, "policy_version": self.policy_id},
        )
        response = self.engine.question_agent.llm.complete(
            SYSTEM, fixed + "\nContext:\n" + packed, response_model
        )
        if response_model is ResearchDecisionSlate:
            return self.select_slate(response, context, remaining)
        return response

    def select_slate(self, slate: ResearchDecisionSlate, context: dict, remaining: int) -> ResearchActionArtifact:
        """Expose alternative-specific evidence before the Agent commits one action."""
        engine = self.engine
        graph = engine.graph
        pending = dict(graph.frontier_changes(limit=100000))
        anchor = self.parent or engine.project.incumbent_variant_id
        as_of = self.contract.public_context.get('research_stage', {}).get('as_of')
        daily = self.contract.public_context.get('research_stream', {}).get('clock') == 'trading_day'
        prepared = []
        rejected = [*slate._rejected_alternatives]
        keys = set()
        resource = context.get('resource_allocation', {})
        deployed = (resource.get('current_deployment') or {}).get('recipe_variant_id')
        def describe(action):
            if self.variant == 'no-remeasurement' and action.action in {'compare', 'evaluate'}:
                raise LLMOutputValidationError('Replace the unavailable automatic remeasurement alternative')
            revision = action.policy_revision
            skill_edit = revision.skill_edit if revision else None
            if skill_edit and not self.contract.public_context.get('research_skill_enabled'):
                raise LLMOutputValidationError('Incremental research skill edits are unavailable for this task')
            change = pending.get(action.candidate_id) if action.candidate_id else (
                action.candidates[0] if action.candidates else None)
            if change and change.start_from_template and (change.parent_variant_id or action.action != 'experiment'):
                raise LLMOutputValidationError('An independent branch is an experiment without a code parent')
            if action.candidate_id and change is None:
                raise LLMOutputValidationError('An alternative references an inactive candidate')
            if action.candidate_id and graph.graph.nodes[action.candidate_id].get(
                'result_kind', 'experiment') != action.action:
                raise LLMOutputValidationError('Use a pending proposal with the correct execution mode')
            anchors = list(action.comparison_variant_ids)
            if action.selected_version_id:
                anchors.append(action.selected_version_id)
            if action.shadow_variant_id:
                anchors.append(action.shadow_variant_id)
                if not self.contract.public_context.get('shadow_review_enabled'):
                    raise LLMOutputValidationError('Shadow review is unavailable for this task')
            if change:
                code_parent = change.parent_variant_id if action.candidate_id or change.start_from_template else (
                    change.parent_variant_id or anchor)
                anchors += [identifier for identifier in [code_parent,
                                                           *change.evidence_parent_ids] if identifier]
            if any(graph.graph.nodes.get(identifier, {}).get('node_type') != 'outcome'
                   or (as_of and graph.graph.nodes[identifier].get('evaluation_context', {}).get(
                       'available_at', '') > as_of) for identifier in anchors):
                raise LLMOutputValidationError('Use only visible project outcomes in an alternative')
            if action.action == 'stop' and daily:
                if not (anchor or action.selected_version_id):
                    raise LLMOutputValidationError('Daily deployment requires a measured recipe before stop')
                if action.next_review_after_sessions is None and action.review_trigger is None:
                    raise LLMOutputValidationError('A deployment alternative needs a next review time or trigger')
                if action.deployment_update == 'retain':
                    selected = action.selected_version_id or (resource.get('current_deployment') or {}).get(
                        'recipe_variant_id')
                    if not selected or measurement_source(graph.graph, selected) not in resource.get(
                        'available_fitted_recipe_ids', []):
                        raise LLMOutputValidationError('Retain needs an available fitted model; consider refit')
                try:
                    deploy_target = deployment_choice(engine, action, self.parent)
                    validate_shadow_choice(self.contract, graph.graph, action.shadow_variant_id, deploy_target)
                    if deployed:
                        validate_handoff_basis(
                            action.selection_basis,
                            measurement_source(graph.graph, deploy_target) != measurement_source(graph.graph, deployed),
                        )
                    if action.deployment_update == 'promote_shadow':
                        self.deployment_evidence(action, deploy_target)
                except ValueError as exc:
                    raise LLMOutputValidationError(str(exc)) from exc
                anchors = list(dict.fromkeys([*anchors, deploy_target]))
            if change:
                target = (code_parent, method_signature(change))
            elif action.action == 'stop':
                target = (measurement_source(graph.graph, deploy_target) if daily else
                          measurement_source(graph.graph, action.selected_version_id or anchor)
                          if action.selected_version_id or anchor else None, action.deployment_update,
                          action.shadow_variant_id, skill_edit.rule_id if skill_edit else None,
                          skill_edit.operation if skill_edit else None)
            elif action.action == 'probe':
                parent = (change.parent_variant_id or engine.project.incumbent_variant_id) if change else anchor
                try:
                    self.validate_probe_sources(action.probe, parent)
                except ValueError as exc:
                    raise LLMOutputValidationError(str(exc)) from exc
                target = (parent, tuple(action.probe.command))
            elif action.action == 'query':
                target = action.query.model_dump_json(exclude_defaults=True)
            elif action.action == 'adjust' and action.policy_revision and action.policy_revision.skill_edit:
                edit = action.policy_revision.skill_edit
                target = (edit.rule_id, edit.operation, action.policy_revision.revised_rule)
            else:
                target = tuple(sorted(measurement_source(graph.graph, identifier) for identifier in anchors))
            kind = 'measurement' if action.action in {'compare', 'evaluate'} else action.action
            identity = (kind, target)
            return change, list(dict.fromkeys(anchors or ([anchor] if anchor else []))), identity

        for index, action in enumerate(slate.alternatives, 1):
            option_id = f'option-{index}'
            if daily and action.action == 'stop' and not deployed:
                action = action.model_copy(update={'selection_basis': 'initial'})
            try:
                referenced_id = slate._referenced_draft_ids.get(index)
                if referenced_id:
                    old = pending.get(referenced_id)
                    if old is None or (method_signature(old) != method_signature(action.candidates[0])):
                        raise LLMOutputValidationError('Referenced candidate and new draft must identify the same method')
                change, anchors, identity = describe(action)
                if identity in keys:
                    raise LLMOutputValidationError('Equivalent action already offered')
            except LLMOutputValidationError as exc:
                rejected.append({'option_id': option_id, 'reason': str(exc)})
                continue
            keys.add(identity)
            prepared.append((option_id, action, change, anchors))

        slate_id = engine.store.put('research_decision_slate', slate, [self.context_id])
        handoffs = [action for _, action, _, _ in prepared
                    if action.action == 'stop' and action.deployment_update == 'refit']
        proposed_stop = next((action for _, action, _, _ in prepared if action.action == 'stop'), None)
        shadow_pair = shadow_handoff_comparison(resource) if daily and proposed_stop else None
        if shadow_pair and shadow_pair['rank_ic_gain'] > 0:
            promotion = ResearchActionArtifact(action='stop',
                reason='Continue the observed shadow fit with the proposed review schedule.',
                selected_version_id=shadow_pair['shadow']['recipe_variant_id'], deployment_update='promote_shadow',
                selection_basis='measured_superiority', next_review_after_sessions=proposed_stop.next_review_after_sessions,
                review_trigger=proposed_stop.review_trigger)
            change, anchors, identity = describe(promotion)
            if identity not in keys:
                prepared.append(('promote-shadow', promotion, change, anchors))
        compare_deployments = getattr(engine, 'compare_deployments', None)
        refit_schedule = next((action for action in slate.alternatives
                               if action.action == 'stop' and action.deployment_update == 'refit'
                               and (action.next_review_after_sessions is not None or action.review_trigger)), None)
        if daily and deployed and refit_schedule and compare_deployments is not None:
            deployed_source = measurement_source(graph.graph, deployed)
            handoff = next((action for action in handoffs
                           if measurement_source(graph.graph, deployment_choice(engine, action, self.parent))
                           != deployed_source), handoffs[0] if handoffs else None)
            schedule = handoff or refit_schedule
            # These are consequences of the same proposed schedule, not extra
            # experiments. The selector still chooses exactly one action.
            controls = [
                ('keep-fitted', 'retain', 'Keep the deployed recipe and its currently fitted model.'),
                ('refit-current', 'refit', 'Keep the deployed recipe and refit on currently mature labels.'),
            ]
            for option_id, update, reason in controls:
                control = ResearchActionArtifact(action='stop', reason=reason,
                    selected_version_id=deployed, deployment_update=update, selection_basis='continuation',
                    next_review_after_sessions=schedule.next_review_after_sessions,
                    review_trigger=schedule.review_trigger)
                change, anchors, identity = describe(control)
                if identity not in keys:
                    prepared.append((option_id, control, change, anchors))
                    keys.add(identity)
            challenger = (measurement_source(graph.graph, deployment_choice(engine, handoff, self.parent))
                          if handoff else deployed_source)
            completed = getattr(engine, 'deployment_comparisons', {})
            if challenger not in completed and self.variant != 'no-remeasurement':
                reason = ('Compare rolling refits of the current recipe with keeping the exact active fit.'
                          if challenger == deployed_source else
                          'Compare rolling refits of the proposed and current recipes with keeping the exact active fit. '
                          'This also tests refitting the current recipe versus keeping its existing fit, '
                          'even when the alternative recipe is ruled out.')
                test = ResearchActionArtifact(action='query', reason=reason + ' Use only already mature dates.',
                    query=ContextQuery(kind='deployment', ids=[challenger]))
                change, anchors, identity = describe(test)
                if identity not in keys:
                    prepared.append(('compare-deployment', test, change, anchors))
        elif daily and handoffs and compare_deployments is not None and self.variant != 'no-remeasurement':
            # A fixed research train/validation split does not measure the rolling fit used after deployment.
            selected = measurement_source(graph.graph, deployment_choice(engine, handoffs[0], self.parent))
            measured = [node for node, data in graph.graph.nodes(data=True)
                        if data.get('node_type') == 'outcome' and data.get('metric') is not None
                        and data.get('status') != 'failed' and data.get('result_kind', 'experiment') == 'experiment'
                        and data.get('evaluation_context') == self.contract.evaluation_context
                        and measurement_source(graph.graph, node) != selected]
            if measured:
                runner_up = max(measured, key=lambda node: graph.graph.nodes[node]['metric'] *
                                (1 if self.contract.maximize_metric else -1))
                pair = sorted({selected, measurement_source(graph.graph, runner_up)})
                if tuple(pair) not in getattr(engine, 'deployment_comparisons', {}):
                    test = ResearchActionArtifact(action='query', reason=(
                        'Compare the proposed initial recipe and another measured recipe on identical '
                        'mature dates using rolling fits, matching the deployment training procedure.'),
                        query=ContextQuery(kind='deployment', ids=pair))
                    change, anchors, identity = describe(test)
                    if identity not in keys:
                        prepared.append(('compare-initial-fits', test, change, anchors))
        options, executable, candidates = [], {}, []
        diagnostic_interface = self.contract.public_context.get('diagnostic_interface', {})
        iteration = None
        graph_changed = False
        for option_id, action, change, anchors in prepared:
            candidate_id = action.candidate_id
            if change is not None and action.action == 'experiment':
                parent = change.parent_variant_id
                if not candidate_id and not change.start_from_template:
                    parent = parent or anchor
                if not candidate_id:
                    if iteration is None:
                        iteration = engine._state(self.contract, remaining, self.parent).iteration
                    registered = graph.attach_proposals(parent, [change], iteration,
                                                        incumbent_metric=engine.project.incumbent_metric)
                    if registered:
                        _, change = registered[0]
                    matches = [(identifier, saved) for identifier, saved in graph.frontier_changes(limit=100000)
                               if method_signature(saved) == method_signature(change) and saved.parent_variant_id == parent]
                    registered_id = registered[0][0] if registered else None
                    match = next((row for row in matches if row[0] == registered_id), matches[0] if matches else None)
                    if match is None:
                        rejected.append({'option_id': option_id,
                            'reason': 'Method and parent have no active executable proposal; consider remeasurement'})
                        continue
                    candidate_id, change = match
                    graph.graph.nodes[candidate_id]['evaluation_context'] = self.contract.evaluation_context
                    graph_changed = True
                if {'expected_gain', 'information_gain'} & change.model_fields_set:
                    candidates.append(CandidatePath(
                        variant_id=candidate_id, parent_variant_id=parent, title=change.title, relation=change.relation,
                        expected_gain=change.expected_gain, information_gain=change.information_gain,
                        estimated_seconds=change.estimated_seconds, failure_risk=change.failure_risk,
                        method=change.method, evaluation_context=self.contract.evaluation_context))
                action = action.model_copy(update={'candidates': [], 'selected_index': None, 'candidate_id': candidate_id})
            executable[option_id] = action
            option = {'option_id': option_id, 'action': action.action, 'rationale': action.reason[:460]}
            if action.action == 'probe':
                coverage = probe_diagnostic_coverage(action.probe.command, diagnostic_interface)
                if coverage:
                    option['diagnostic_coverage'] = coverage
            if change:
                option['candidate'] = {
                    'id': candidate_id, 'parent_variant_id': parent if action.action == 'experiment'
                    else change.parent_variant_id, 'title': change.title, 'question': change.research_question[:260],
                    'method': _bounded(change.method.model_dump(mode='json'), 720),
                    **change.research_estimates(),
                }
                if change.start_from_template:
                    option['candidate']['start_from_template'] = True
            else:
                option['target'] = _bounded(action.model_dump(mode='json', exclude_defaults=True,
                                                               exclude={'reason'}), 1000)
            if action.policy_revision and action.policy_revision.skill_edit:
                revision = action.policy_revision
                option['skill_edit'] = {**revision.skill_edit.model_dump(),
                                        'rule': revision.revised_rule[:280],
                                        'applies_when': revision.applies_when[:200]}
            policy = self.policy.context
            proposal_seed = candidate_id if action.action == 'experiment' else None
            for kind, count in [('methods', policy.method_limit), ('memory', policy.memory_limit)]:
                seed = proposal_seed if kind == 'methods' else None
                ids = list(dict.fromkeys([seed, *anchors])) if seed else anchors
                if not ids or not count:
                    continue
                # Proposal-specific paths connect to related methods even
                # when all alternatives are based on the same version.
                edge_types = (list(dict.fromkeys([*policy.edge_types, 'related']))
                              if seed else policy.edge_types)
                limit = min(4, count)
                packet = self.query(ContextQuery(kind=kind, ids=ids, depth=policy.depth,
                    direction=policy.direction, edge_types=edge_types, limit=limit + int(seed is not None)))
                packet['nodes'] = [node for node in packet['nodes'] if node['node_id'] != seed][:limit]
                option[kind] = option_graph_evidence(packet)
            options.append(option)
            if action.action == 'stop' and daily:
                option['deployment_update'] = action.deployment_update
                selected = measurement_source(graph.graph, deployment_choice(engine, action, self.parent))
                if action.deployment_update == 'promote_shadow':
                    option['forward_action_comparison'] = shadow_handoff_comparison(resource, selected)
                else:
                    observed = handoff_comparison(context.get('deployment_comparisons', []),
                                                 selected, action.deployment_update, resource.get('current_deployment'))
                    if observed:
                        option['historical_action_comparison'] = observed
        if graph_changed:
            graph._save()
        if (self.variant != 'no-priority' and len(candidates) > 1
                and any(c.expected_gain or c.information_gain for c in candidates)):
            scores = {c.variant_id: score for c, score in graph.rank(
                candidates, remaining, self.policy.weights, maximize_metric=self.contract.maximize_metric)}
            for option in options:
                score = scores.get(option.get('candidate', {}).get('id'))
                if score is not None and abs(score) != float('inf'):
                    option['advisory_priority'] = score

        decision_evidence = dict(context.get('decision_evidence', {}))
        handoff_evidence = {key: value for key in ('evaluation_window', 'versions', 'paired_current_comparisons',
                                                   'previous_paired_research_validation', 'active_fit_monitoring')
                            if (value := decision_evidence.pop(key, None))}
        # Current paired results and their window are decision-critical: generic
        # packing can otherwise retain an older result while dropping these rows.
        # Keep the most recent monthly differences: aggregate gains can hide
        # a reversal, which is relevant to a time-varying decision.
        if 'paired_current_comparisons' in handoff_evidence:
            handoff_evidence['paired_current_comparisons'] = [
                {**{key: row[key] for key in ('reference_variant_id', 'alternative_variant_id',
                    'parent_run_id', 'run_id', 'gain', 'units', 'mixed_block_signs', 'comparison_scope') if key in row},
                 **({'recent_months': row['recent_months'][-3:]} if row.get('recent_months') else {})}
                for row in handoff_evidence['paired_current_comparisons']]
        decision_evidence = _bounded(decision_evidence, max(0, 3300 - len(json.dumps(handoff_evidence, ensure_ascii=False))))
        selection_context = {
            'metric': self.contract.metric_name,
            'maximize_metric': self.contract.maximize_metric,
            'remaining_research_seconds': remaining,
            'decision_evidence': {**decision_evidence, **handoff_evidence},
            'options': options,
            'only_viable_reason': slate.only_viable_reason,
            'excluded_options': rejected,
        }
        workspace = context.get('evidence_workspace', {})
        resource = context.get('resource_allocation', {})
        latest = context.get('last_observation', {})
        run = latest.get('run') or {}
        facts = {
            'observed_action_costs': _bounded(workspace.get('observed_action_costs', {}), 1200),
            'latest_observation': _bounded({**{key: latest[key] for key in (
                'kind', 'artifact_ids', 'resume_mode', 'comparisons', 'measurements', 'action_error', 'detail')
                if key in latest}, 'run': {key: run[key] for key in ('metric', 'return_code', 'wall_seconds')
                                                if key in run}}, 1300),
            'current_resources': {key: resource[key] for key in (
                'current_deployment', 'input_tokens_remaining', 'output_tokens_remaining',
                'remaining_prediction_sessions', 'review_reason', 'shadow_review')
                if key in resource and resource[key] is not None},
        }
        selection_context['working_facts'] = facts
        if context.get('research_skill'):
            selection_context['research_skill'] = context['research_skill']
        if context.get('latest_probe_evidence'):
            selection_context['latest_probe_evidence'] = context['latest_probe_evidence']
        if context.get('deployment_comparisons'):
            selection_context['deployment_comparisons'] = context['deployment_comparisons']
        if daily:
            selection_context['evaluation_scope'] = {
                'research_validation': 'Recipe comparison under the research fit cutoff in decision_evidence.',
                'experiment_effect': 'Tests create a research version; only the handoff changes the live model. '
                                     'Consider decision value, time, and remaining opportunities independently '
                                     'of whether the live model is healthy.',
                'deployment_refit': 'A new model fitted through the review date with labels mature then.',
                'deployment_comparison': 'Historical rolling refits and matched predictions already issued.',
                'handoff_comparison_scope': 'Each action-level gain uses the named observed reference and only '
                                            'known dates. No score for a fit through today is observed in advance.',
            }
        if diagnostic_interface and any(option['action']=='probe' for option in options):
            selection_context['diagnostic_interface'] = _bounded(diagnostic_interface, 1000)
        skill_review = (self.contract.public_context.get('research_skill_enabled')
                        and (len(options) > 1 or rejected)
                        and any(option['action'] == 'stop' for option in options))
        if skill_review:
            evidence = self.skill_handoff_evidence()
            if evidence:
                selection_context['skill_handoff_evidence'] = evidence
            else:
                skill_review = False
        offered_id = engine.store.put('research_decision_options', selection_context, [slate_id])
        if not options:
            reasons = '; '.join(dict.fromkeys(row['reason'] for row in rejected))
            raise LLMOutputValidationError('No executable option remains: '+reasons[:600])
        if len(options) == 1 and not rejected:
            action = executable['option-1']
            self.context_id = offered_id
            return action
        instruction = SELECT_INSTRUCTION + ('\n' + SKILL_HANDOFF_INSTRUCTION if skill_review else '')
        selection = engine.question_agent.llm.complete(
            SYSTEM, instruction + '\nContext:\n' + json.dumps(selection_context, ensure_ascii=False),
            ResearchDecisionSelection)
        if selection.option_id == 'replan':
            self.context_id = engine.store.put('research_decision_selection', selection, [offered_id])
            raise ResearchReplan(selection.reason)
        if selection.option_id not in executable:
            raise LLMOutputValidationError('Selection must name one of the displayed option IDs')
        self.context_id = engine.store.put('research_decision_selection', selection, [offered_id])
        action = executable[selection.option_id]
        revision = selection.skill_revision
        if (skill_review and action.action == 'stop' and action.policy_revision is None and action.policy is None
                and revision and revision.skill_edit):
            action = action.model_copy(update={'policy_revision': revision})
        return action.model_copy(update={'reason': selection.reason})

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
            if change.start_from_template and (change.parent_variant_id or action.action != 'experiment'):
                raise ValueError('An independent branch is an experiment without a code parent')
            # The execution service attaches the selected method. Register only
            # alternatives here so repeat_reason cannot duplicate one action.
            if index == action.selected_index:
                continue
            engine.graph.attach_proposals(
                None if change.start_from_template else change.parent_variant_id or engine.project.incumbent_variant_id,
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
        if change.start_from_template and (change.parent_variant_id or action.action != 'experiment'):
            raise ValueError('An independent branch is an experiment without a code parent')
        exact_parent = self.decision_mode == 'slate' and action.action == 'experiment' and action.candidate_id
        return change.model_copy(
            update={
                "allowed_files": self.contract.editable_paths,
                "parent_variant_id": (change.parent_variant_id if exact_parent or change.start_from_template
                                      else change.parent_variant_id or engine.project.incumbent_variant_id),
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

    def validate_probe_sources(self, probe, parent: str | None) -> None:
        if probe.requires_implementation:
            return
        diagnostics = self.contract.public_context.get('diagnostic_interface', {})
        requirements = diagnostics.get('command_prerequisites', {})
        paths = sorted({path for flag in probe.command for path in requirements.get(flag, [])})
        if not paths:
            return
        missing = self.engine.projects.missing_source_files(self.engine.project, parent, paths)
        if missing:
            raise ValueError('Command-only probe requires existing sources: ' + ', '.join(missing)
                             + '. Choose a version with these files or implement a recipe first.')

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
    # Store observations before task prose: long task contracts previously consumed
    # the graph/card excerpt and silently hid the diagnostic's actual output.
    evidence = (f"Probe command exited {run.return_code}.\n"
                f"Observed stdout:\n{run.stdout[:1800]}\n"
                f"Observed stderr:\n{run.stderr[:400]}\n"
                f"Question: {change.research_question[:500]}\n"
                f"Scope: {contract.description[:500]}\nFull output: run artifact {run_id}")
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


def compact_observation(observation: dict) -> dict:
    """Keep actionable measurement identities before optional duplicated prose."""
    if observation.get('kind') not in {'compare', 'evaluate'}:
        return observation
    result = {key: observation[key] for key in
              ('kind', 'comparison_artifact_id', 'comparison_status', 'recipe_aliases', 'note',
               'action_error', 'detail') if key in observation}
    result['measurements'] = [{key: row[key] for key in
        ('source_variant_id', 'measured_variant_id', 'recipe_variant_id', 'run_id',
         'metric', 'return_code', 'reused_measurement', 'record_kind', 'code_changed', 'verification')
        if key in row} for row in observation.get('measurements', [])]
    result['comparisons'] = [{key: row[key] for key in
        ('status', 'reason', 'parent_variant_id', 'parent_run_id', 'variant_id', 'run_id',
         'parent_metric', 'current_metric', 'gain', 'units', 'blocks', 'recent_months', 'mixed_block_signs',
         'credit_scope')
        if key in row} for row in observation.get('comparisons', [])]
    if observation.get('measurements'):
        result['evaluation_context'] = observation['measurements'][0].get('evaluation_context', {})
    # Complete contracts, outcome branches and repeated condition dictionaries
    # stay in the immutable comparison artifact, accessible by ID.
    if observation.get('decision_test'):
        test = observation['decision_test']
        result['decision_test'] = {'question': test.get('question', '')[:500],
            'current_choice': test.get('current_choice', '')[:300],
            'outcome_actions': [text[:250] for text in test.get('outcome_actions', [])[:4]]}
    return result


def probe_working_evidence(stdout: str, run_id: str | None) -> dict:
    """Keep observations separate from a candidate's reading of those observations."""
    try:
        raw = json.loads(stdout)
    except ValueError:
        raw = None
    if isinstance(raw, dict) and isinstance(raw.get('scope'), str):
        facts = {key: raw[key] for key in ('scope', 'status', 'fit_start', 'fit_end',
                 'scored_from', 'scored_through', 'matched_fit_rows') if key in raw}
        monthly = raw.get('monthly')
        if isinstance(monthly, dict) and monthly and all(isinstance(x, dict) for x in monthly.values()):
            months = sorted(monthly)
            names = sorted(set().union(*(row.keys() for row in monthly.values())))
            rows = []
            for name in names:
                values = [monthly[m].get(name, {}) for m in months]
                if all(isinstance(value, dict) and 'rank_ic' in value and 'dates' in value for value in values):
                    rows.append([name, [value['rank_ic'] for value in values],
                                 [value['dates'] for value in values]])
            if rows:
                facts.update(months=months, columns=['factor', 'marginal_rank_ic_by_month', 'days_by_month'],
                             factors=_bounded(rows, 1400))
        return {'run_id': run_id, **_bounded(facts, 2200)}
    return {'run_id': run_id, 'stdout_excerpt': _bounded(stdout, 1100)}


def run_comparison(engine, contract, action, action_id, policy_id, remaining):
    """Measure immutable project versions without asking the coding service for a patch."""
    from .clock import active_monotonic

    identifiers = list(dict.fromkeys(action.comparison_variant_ids))
    sources = []
    recipe_aliases = {}
    # Validate all references before creating worktrees or running a program.
    for identifier in identifiers:
        node = engine.graph.graph.nodes.get(identifier, {})
        candidate = engine.projects.get_candidate(engine.project, identifier)
        as_of = contract.public_context.get('research_stage', {}).get('as_of')
        if (node.get('node_type') != 'outcome' or node.get('result_kind', 'experiment') != 'experiment'
                or node.get('metric') is None or node.get('status') == 'failed' or not candidate
                or (as_of and node.get('evaluation_context', {}).get('available_at', '') > as_of)):
            raise ValueError('compare references must be fully evaluated versions in this project')
        source = measurement_source(engine.graph.graph, identifier)
        recipe_aliases[identifier] = source
        if source not in {recipe_aliases[item] for item, _ in sources}:
            sources.append((identifier, node))
    measurements = []
    runs = []
    evidence_cards = []
    for identifier, node in sources:
        if remaining() <= 0:
            break
        found = find_measurement(engine.experiment_memory, engine.store, engine.graph.graph,
                                 identifier, contract.evaluation_context) if contract.evaluation_context else None
        reused = found is not None
        measured_id = identifier
        run_id = None
        if reused:
            measured_id, card, run = found
            run_id = card.run_artifact_id
            if run.metric_constraints_passed is not False and engine._metric_improves_incumbent(contract, run.metric):
                candidate = engine.projects.get_candidate(engine.project, measured_id)
                engine.projects.adopt_candidate(engine.project, candidate, [], 'Reuse exact-condition measurement', run.metric)
        if not reused:
            candidate = engine.projects.create_candidate(engine.project, engine.session, contract, identifier)
            workspace = Path(candidate.workspace)
            verified = engine.verifier.verify(workspace, contract)
            if not verified.passed:
                engine.projects.record_candidate(engine.project, candidate, status='failed')
                measurements.append({'source_variant_id': identifier, 'verification': verified.model_dump(mode='json')})
                continue
            run = engine.executor.run(workspace, contract,
                                      deadline_monotonic=active_monotonic() + remaining())
            run.action_id, run.policy_version = action_id, policy_id
            try:
                engine.projects.verify_frozen_candidate(candidate, contract)
            except ValueError as exc:
                engine.projects.record_candidate(engine.project, candidate, status='failed')
                run.return_code, run.metric = -8, None
                run.stderr = f'{run.stderr}\n{exc}'
                run_id = engine.store.put('comparison_run', run, [action_id])
                measurements.append({'source_variant_id': identifier, 'run_id': run_id, 'return_code': run.return_code,
                                     'verification': {'passed': False, 'issues': [str(exc)]}})
                continue
            run_id = engine.store.put('comparison_run', run, [action_id])
            measured_id = candidate.variant_id
            valid = run.return_code == 0 and not run.timed_out and run.metric is not None
            adopted = (valid and run.metric_constraints_passed is not False
                       and engine._metric_improves_incumbent(contract, run.metric))
            if adopted:
                engine.projects.adopt_candidate(engine.project, candidate, [], 'Re-evaluate frozen version', run.metric)
            else:
                engine.projects.record_candidate(engine.project, candidate,
                                                status='evaluated' if valid else 'failed', metric=run.metric)
            engine.graph.add_node(PathNode(
                variant_id=measured_id, iteration=engine._state(contract, remaining(), identifier).iteration,
                title=node.get('title', identifier), parent_variant_id=identifier,
                measurement_source_variant_id=measurement_source(engine.graph.graph, identifier),
                mutation_class='implementation', question=action.reason, relation='recover',
                change_logic='Frozen-code measurement under the current task conditions.',
                evidence_summary=f'Independent re-evaluation: {run.metric}',
                metric=run.metric, metrics=run.metrics, wall_seconds=run.wall_seconds,
                status='adopted' if adopted else 'deferred' if valid else 'failed',
                method=node.get('method') or {}, evaluation_context=contract.evaluation_context,
                action_id=action_id, policy_version=policy_id))
            card = engine.experiment_memory.add(MemoryCard(
                task_id=contract.task_id, session_id=engine.session_id, variant_id=measured_id,
                parent_variant_id=identifier, question=action.reason,
                conclusion='Frozen-code re-evaluation; inspect current measurements.',
                decision='adopt' if adopted else 'evidence', relation='recover',
                metric=run.metric, metrics=run.metrics, run_artifact_id=run_id,
                evaluation_context=contract.evaluation_context, action_id=action_id, policy_version=policy_id))
        runs.append((measured_id, run_id, run))
        evidence_cards.append(card.card_id)
        measurements.append({'source_variant_id': identifier, 'measured_variant_id': measured_id,
                             'recipe_variant_id': measurement_source(engine.graph.graph, identifier),
                             'record_kind': 'frozen_measurement', 'code_changed': False,
                             'run_id': run_id, 'reused_measurement': reused,
                             'metric': run.metric, 'return_code': run.return_code,
                             'evaluation_context': contract.evaluation_context})
    comparisons = []
    if runs:
        baseline_id, baseline_run_id, baseline = runs[0]
        for identifier, run_id, run in runs[1:]:
            paired = compare_runs(baseline, run, parent_variant_id=baseline_id,
                                  parent_run_id=baseline_run_id, maximize=contract.maximize_metric)
            paired.update(variant_id=identifier, run_id=run_id, credit_scope='version_comparison')
            comparisons.append(paired)
    observation = {'kind': action.action, 'measurements': measurements, 'comparisons': comparisons,
                   'recipe_aliases': recipe_aliases}
    if len(identifiers) > 1 and len(sources) == 1:
        observation.update(comparison_status='same_recipe',
            note='All requested IDs resolve to the same immutable recipe; this is one measurement, '
                 'not evidence comparing different methods. Repeating these aliases cannot test a new contrast.')
    record_id = engine.store.put('version_comparison', observation,
                                [action_id, *[identifier for _, identifier, _ in runs]])
    engine.experiment_memory.add(MemoryCard(
        task_id=contract.task_id, session_id=engine.session_id,
        variant_id=f'comparison:{record_id}', result_kind='probe',
        evidence_parent_ids=[identifier for identifier, _, _ in runs],
        evidence_card_ids=evidence_cards,
        question=action.decision_test.question if action.decision_test else action.reason,
        conclusion='Independent version comparison; interpret measurements before choosing the next action.',
        evidence=[f'version_comparison artifact={record_id}'],
        relation=action.action, decision='evidence', method_family='version_comparison',
        comparison={'status': 'version_comparison', 'pairs': comparisons},
        evaluation_context=contract.evaluation_context, action_id=action_id, policy_version=policy_id))
    engine.projects.append_event(engine.project, engine.session_id, 'comparison_finished',
                                 {'artifact_id': record_id, 'action_id': action_id,
                                  'source_variant_ids': identifiers})
    observation['comparison_artifact_id'] = record_id
    return observation


def validate_shadow_choice(contract, graph, challenger, deployed):
    if not challenger:
        return
    node = graph.nodes.get(challenger, {})
    as_of = contract.public_context.get('research_stage', {}).get('as_of')
    if (not contract.public_context.get('shadow_review_enabled') or node.get('node_type') != 'outcome'
            or node.get('result_kind', 'experiment') != 'experiment' or node.get('metric') is None
            or node.get('status') == 'failed'
            or (as_of and node.get('evaluation_context', {}).get('available_at', '') > as_of)
            or measurement_source(graph, challenger) == measurement_source(graph, deployed)):
        raise ValueError('Shadow review requires a different, already measured, visible recipe in an enabled task')


def shadow_handoff_comparison(resource: dict, selected: str | None = None) -> dict | None:
    """Bind observed forward evidence to the exact still-available shadow fit."""
    current = resource.get('current_deployment') or {}
    evidence = (resource.get('shadow_review') or {}).get('evidence') or {}
    live, shadow = evidence.get('live', {}), evidence.get('challenger', {})
    available = (resource.get('shadow_review') or {}).get('available_shadow_fit')
    pairs = evidence.get('pairs') or []
    as_of = resource.get('market_date')
    if (not pairs or not as_of or evidence.get('mean_gain') is None
            or not shadow or shadow != available or live != current
            or not shadow.get('recipe_variant_id') or not shadow.get('deployment_id')
            or (selected is not None and shadow['recipe_variant_id'] != selected)
            or any(row['available_at'] > as_of for row in pairs)):
        return None
    return {'live': live, 'shadow': shadow, 'card_id': evidence.get('card_id'), 'days': len(pairs),
            'signal_start': pairs[0]['signal_date'], 'signal_end': pairs[-1]['signal_date'],
            'available_at': max(row['available_at'] for row in pairs), 'rank_ic_gain': evidence['mean_gain'],
            'five_day_gains': evidence.get('five_day_gains', [])}


def handoff_comparison(comparisons, selected, update, current):
    """Resolve a rolling observation to the exact deployment action it can inform."""
    if not current:
        return None
    recipe = current['recipe_variant_id']
    for comparison in reversed(comparisons):
        reference = comparison.get('retained_deployment', {})
        if (comparison.get('status') != 'paired_rolling_refits'
                or not current.get('deployment_id')
                or reference.get('deployment_id') != current['deployment_id']):
            continue
        matched = comparison['retained_comparison']
        retained = matched.get('rank_ic')
        if update == 'retain':
            if selected != recipe or retained is None:
                return None
            score = retained
        else:
            score = matched['refit_rank_ic_on_same_dates'].get(selected)
            if selected not in comparison['refit_rank_ic_by_recipe']:
                continue
        result = {'available_at': comparison['as_of'], 'active_deployment_id': current['deployment_id']}
        if retained is not None and score is not None:
            result['versus_keeping_live_fit'] = {'days': matched['days'], 'rank_ic': score,
                                               'live_fit_rank_ic': retained,
                                               'rank_ic_gain': score - retained}
        if update == 'refit':
            rolling = comparison['refit_rank_ic_by_recipe']
            result['versus_refitting_live_recipe'] = {'days': comparison['refit_days'],
                                                     'rank_ic': rolling[selected],
                                                     'live_recipe_refit_rank_ic': rolling[recipe],
                                                     'rank_ic_gain': rolling[selected] - rolling[recipe]}
        return result
    return None


def validate_handoff_basis(basis, switched):
    if basis == 'initial':
        raise ValueError('An existing deployment requires a continuation or a stated basis for switching recipes')
    if switched and basis is None:
        raise ValueError('A recipe switch needs selection_basis=measured_superiority or exploratory. '
                         'Exploratory switches are allowed without a paired measurement.')
    if switched and basis == 'continuation':
        raise ValueError('continuation keeps the deployed recipe; a different recipe is an exploratory or measured switch')


def deployment_choice(engine, action, working_parent):
    """Resolve deployment independently of the most recently edited research branch."""
    if action.selected_version_id:
        return action.selected_version_id
    if action.deployment_update == 'retain':
        resource = engine.research_resource_context()
        current = resource.get('current_deployment') or {}
        selected = current.get('recipe_variant_id')
        if not selected:
            raise ValueError('No current fitted deployment to retain; choose a fitted recipe explicitly or request refit')
        return selected
    selected = engine.project.incumbent_variant_id or working_parent
    if not selected:
        raise ValueError('Create and measure an executable recipe before daily prediction')
    return selected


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
            except ResearchReplan as exc:
                controller.replan_request = str(exc)[:600]
                controller.event('research_replan', {'selection_id': controller.context_id,
                    'reason': controller.replan_request})
                continue
            except LLMOutputValidationError as exc:
                controller.last_observation = {"schema_error": str(exc)[:1000]}
                continue
            except (LLMRequestTimeout, LLMTransientError) as exc:
                import time

                from .clock import active_monotonic

                retry_seconds = 0 if callable(getattr(
                    engine.question_agent.llm, 'request_remaining_seconds', None)) else 60
                controller.event(
                    "service_wait", {"reason": type(exc).__name__, "retry_seconds": retry_seconds}
                )
                wait_started = active_monotonic()
                try:
                    if retry_seconds:
                        time.sleep(retry_seconds)
                finally:
                    engine.question_agent.llm.api_wait_seconds += (
                        active_monotonic() - wait_started
                    )
                continue
            controller.replan_request = None
            action_id = engine.store.put(
                "research_action",
                {
                    "project_id": engine.project.project_id,
                    "session_id": engine.session_id,
                    "policy_version": controller.policy_id,
                    "decision": action.model_dump(mode="json"),
                },
                [controller.context_id],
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
                    if contract.public_context.get('research_stream', {}).get('clock') == 'trading_day':
                        if action.next_review_after_sessions is None and action.review_trigger is None:
                            raise ValueError('Daily streams require next_review_after_sessions or review_trigger on stop')
                        selected = deployment_choice(engine, action, controller.parent)
                        validate_shadow_choice(contract, engine.graph.graph, action.shadow_variant_id, selected)
                        observation['selection_evidence'] = controller.deployment_evidence(action, selected)
                        if action.deployment_update == 'retain':
                            resource = engine.research_resource_context()
                            if measurement_source(engine.graph.graph, selected) not in resource.get('available_fitted_recipe_ids', []):
                                raise ValueError('No fitted model for this recipe: request refit or select an available fitted recipe')
                        observation.update(
                            selected_version_id=selected,
                            shadow_variant_id=action.shadow_variant_id,
                            next_review_after_sessions=action.next_review_after_sessions,
                            review_trigger=action.review_trigger.model_dump(mode='json') if action.review_trigger else None,
                            deployment_update=action.deployment_update)
                        if action.deployment_update == 'promote_shadow':
                            observation['selected_deployment_id'] = observation['selection_evidence'][
                                'forward_action_comparison']['shadow']['deployment_id']
                    if action.selected_version_id:
                        node = engine.graph.graph.nodes.get(action.selected_version_id, {})
                        if (node.get('node_type') != 'outcome' or node.get('metric') is None
                                or node.get('status') == 'failed'
                                or node.get('result_kind', 'experiment') != 'experiment'):
                            raise ValueError('selected_version_id must be a measured executable project version')
                        observation['selected_version_id'] = action.selected_version_id
                    if action.policy is not None or action.policy_revision is not None:
                        try:
                            if action.policy_revision is None:
                                raise ValueError('A stop-time policy change must cite observed evidence')
                            version = controller.apply_action_policy(action)
                            observation['policy_update'] = {'applied': True, 'policy_version': version}
                        except ValueError as exc:
                            # A provisional rule should not invalidate a valid deployment.
                            observation['policy_update'] = {'applied': False, 'detail': str(exc)}
                    stop_reason = action.reason
                elif action.action == "query":
                    observation.update(controller.query(action.query))
                elif action.action in {'compare', 'evaluate'}:
                    if controller.variant == 'no-remeasurement':
                        raise ValueError('Automatic frozen-version remeasurement is unavailable in this research condition')
                    observation = run_comparison(engine, contract, action, action_id, controller.policy_id, remaining)
                    # Re-measuring the same immutable recipe changes its condition-specific
                    # code parent, while comparisons of other branches leave the chosen path intact.
                    for measurement in observation['measurements']:
                        if (controller.parent and measurement.get('return_code') == 0
                                and measurement.get('metric') is not None
                                and measurement_source(engine.graph.graph, measurement['source_variant_id'])
                                == measurement_source(engine.graph.graph, controller.parent)):
                            controller.parent = measurement['measured_variant_id']
                elif action.action == "adjust":
                    if action.policy is not None or action.policy_revision is not None:
                        version = controller.apply_action_policy(action)
                        observation = {
                            "new_policy_version": version,
                            "policy": controller.policy.model_dump(mode="json"),
                        }
                        if action.policy_revision and action.policy_revision.skill_edit:
                            observation['active_skill_rule_ids'] = list(controller.skill_rules)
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
                        controller.validate_probe_sources(action.probe, change.parent_variant_id)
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
                            **({'selected_proposal_id': action.candidate_id}
                               if controller.decision_mode == 'slate' and action.action == 'experiment'
                               and action.candidate_id else {}),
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
                    if action.action == 'probe' and result.run:
                        if result.run.return_code != 0 or result.run.timed_out:
                            observation['action_error'] = 'ProbeExecutionError'
                        elif result.run.stdout.strip():
                            observation['probe_evidence'] = probe_working_evidence(
                                result.run.stdout, result.artifact_ids.get('run'))
                    variant = result.artifact_ids.get("variant")
                    readonly_probe = action.action == 'probe' and not action.probe.requires_implementation
                    if (result.run and result.run.return_code == 0 and not result.run.timed_out
                            and not readonly_probe):
                        controller.parent = variant
                    if variant in engine.graph.graph:
                        engine.graph.graph.nodes[variant].update(
                            action_id=action_id, policy_version=controller.policy_id
                        )
                        if readonly_probe:
                            engine.graph.graph.nodes[variant]['code_changed'] = False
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
            if action.decision_test is not None:
                observation['decision_test'] = action.decision_test.model_dump(mode='json')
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
            if (action.action == "stop" and not observation.get('action_error')) or (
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
