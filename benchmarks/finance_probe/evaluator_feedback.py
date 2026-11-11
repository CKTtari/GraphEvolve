"""Bounded common evaluator facts for native financial search adapters."""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean


def evaluator_feedback(metrics: dict) -> dict:
    """Expose the same measured metrics and time-block means, without a strategy."""
    result = {'metrics': {k: v for k, v in metrics.items()
                          if not k.startswith('_') and isinstance(v, (int, float)) and math.isfinite(v)}}
    evidence = metrics.get('_evidence') or {}
    if not evidence:
        return result
    units = evidence.get('units', [])
    if len({r['unit_id'] for r in units}) != len(units):
        raise ValueError('duplicate evaluator units')
    if evidence.get('metric_name') != 'rank_ic' or evidence.get('aggregation') != 'mean':
        raise ValueError('expected mean daily rank_ic evidence')
    if not units or not all(math.isfinite(r['value']) for r in units):
        raise ValueError('expected finite nonempty evaluator units')
    if not math.isclose(fmean(r['value'] for r in units), metrics['rank_ic'], abs_tol=1e-10, rel_tol=1e-8):
        raise ValueError('evaluator units disagree with rank_ic')
    blocks = defaultdict(list)
    for row in units:
        blocks[row['block']].append(row['value'])
    # One row per block in the fixed evaluation window, not per search iteration.
    result.update(evaluation_context=evidence.get('context', {}),
                  evaluation_blocks=[{'block': k, 'units': len(v), 'rank_ic': fmean(v)}
                                     for k, v in sorted(blocks.items())])
    return result
