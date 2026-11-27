"""Measured, condition-matched comparisons; no model-invented attribution."""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date
from statistics import fmean

from .schemas import RunArtifact


def measurement_source(graph, identifier: str) -> str:
    """Follow explicit frozen-code measurement links, never ordinary edit ancestry."""
    visited = set()
    while identifier not in visited:
        visited.add(identifier)
        source = graph.nodes.get(identifier, {}).get('measurement_source_variant_id')
        if not source:
            return identifier
        identifier = source
    raise ValueError('Frozen measurement provenance contains a cycle')


def find_measurement(memory, store, graph, identifier: str, context: dict):
    """Find a complete independent run for this immutable recipe and exact conditions."""
    source = measurement_source(graph, identifier)
    for card in reversed(memory._read()):
        if (card.evaluation_context != context or not card.run_artifact_id
                or measurement_source(graph, card.variant_id) != source):
            continue
        artifact = store.get(card.run_artifact_id)
        if not artifact:
            continue
        run = RunArtifact.model_validate(artifact['payload'])
        if (run.return_code == 0 and not run.timed_out and run.metric is not None
                and run.evaluation_evidence and run.evaluation_evidence.units
                and run.evaluation_evidence.context == context):
            return card.variant_id, card, run
    return None


def condition_facts(recorded: dict, current: dict) -> dict:
    """Expose observed context differences without prescribing a research decision."""
    shared = set(recorded) & set(current)
    return {
        'condition_match': recorded == current,
        'condition_comparison': {
            'same': {key: recorded[key] for key in sorted(shared) if recorded[key] == current[key]},
            'different': {key: {'recorded': recorded[key], 'current': current[key]}
                          for key in sorted(shared) if recorded[key] != current[key]},
            'recorded_only': {key: recorded[key] for key in sorted(set(recorded) - set(current))},
            'current_only': {key: current[key] for key in sorted(set(current) - set(recorded))},
        },
    }


def compare_runs(parent: RunArtifact, current: RunArtifact, *, parent_variant_id: str,
                 parent_run_id: str, maximize: bool) -> dict:
    """Compare exactly aligned evaluation units, preserving joint-change credit.

    No intersection-only comparison: that could silently select an easier cohort.
    Summaries are small; full units stay in the immutable run artifacts.
    """
    before, after = parent.evaluation_evidence, current.evaluation_evidence
    reason = None
    if any(r.return_code or r.timed_out or r.metric is None for r in (parent, current)):
        reason = 'unsuccessful_or_unmeasured_run'
    elif before is None or after is None:
        reason = 'missing_evaluator_units'
    elif not before.context or before.context != after.context or before.metric_name != after.metric_name:
        reason = 'evaluation_context_mismatch'
    else:
        a = {u.unit_id: u for u in before.units}
        b = {u.unit_id: u for u in after.units}
        if len(a) != len(before.units) or len(b) != len(after.units) or a.keys() != b.keys():
            reason = 'evaluation_units_mismatch'
        elif any(a[k].block != b[k].block for k in a):
            reason = 'evaluation_blocks_mismatch'
        elif not all(math.isclose(fmean(u.value for u in ev.units), run.metric,
                                  abs_tol=1e-10, rel_tol=1e-8)
                     for ev, run in ((before, parent), (after, current))):
            reason = 'unit_mean_does_not_match_primary_metric'
    base = {'parent_variant_id': parent_variant_id, 'parent_run_id': parent_run_id}
    if reason:
        return {**base, 'status': 'unavailable', 'reason': reason}
    direction = 1 if maximize else -1
    blocks = defaultdict(list)
    months = defaultdict(list)
    for key in sorted(a):
        delta = direction * (b[key].value - a[key].value)
        blocks[a[key].block].append(delta)
        if len(key) == 10 and key[4] == key[7] == '-':
            try:
                day = date.fromisoformat(key)
            except ValueError:
                continue
            months[day.strftime('%Y-%m')].append(delta)
    block_rows = [{'block': block, 'units': len(values), 'gain': fmean(values)}
                  for block, values in sorted(blocks.items())]
    dated = {'recent_months': [{'month': month, 'units': len(months[month]), 'gain': fmean(months[month])}
                               for month in sorted(months)[-3:]]} if sum(map(len, months.values())) == len(a) and a else {}
    return {**base, 'status': 'paired', 'metric_name': after.metric_name,
            'context': after.context, 'units': len(a), 'parent_metric': parent.metric,
            'current_metric': current.metric, 'gain': direction * (current.metric - parent.metric),
            'gain_definition': 'signed improvement of current over parent; positive favors current',
            'favored_version_role': ('current' if direction*(current.metric-parent.metric) > 0
                                     else 'parent' if direction*(current.metric-parent.metric) < 0 else 'tie'),
            'blocks': block_rows[:8], 'block_count': len(block_rows),
            'mixed_block_signs': any(r['gain'] > 0 for r in block_rows)
                                  and any(r['gain'] < 0 for r in block_rows),
            **dated,
            'credit_scope': 'whole_declared_change',
            'interpretation': 'Observed paired difference; not causal attribution to individual factors.'}
