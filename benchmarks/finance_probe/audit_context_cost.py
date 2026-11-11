"""Offline, provider-reported context and budget audit; no API requests."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def audit(folder: Path) -> dict:
    budget = json.loads((folder / 'budget.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (folder / 'llm_calls.jsonl').read_text(encoding='utf-8').splitlines() if line]
    groups = defaultdict(list)
    for row in rows:
        usage = row.get('usage') or {}
        if not usage:
            continue
        groups[row.get('response_model') or 'native_formula_generation'].append(usage)
    roles = {}
    for role, usages in groups.items():
        measured = [u for u in usages if 'prompt_tokens' in u]
        inputs = [int(u.get('prompt_tokens') or 0) for u in measured]
        cached = [min(i, int((u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0))
                  for i, u in zip(inputs, measured, strict=True)]
        incoming, hit = sum(inputs), sum(cached)
        outgoing = sum(int(u.get('completion_tokens') or 0) for u in usages)
        roles[role] = {'usage_reported_calls': len(measured), 'input': incoming, 'cached': hit,
                       'uncached': incoming-hit, 'output': outgoing,
                       'raw_total': incoming+outgoing,
                       'equivalent': incoming-.9*hit+3*outgoing,
                       'input_median': float(np.median(inputs)) if inputs else None,
                       'input_p95': float(np.percentile(inputs, 95)) if inputs else None,
                       'input_max': max(inputs, default=0),
                       'uncached_max': max((i-c for i, c in zip(inputs, cached, strict=True)), default=0)}
    tokens = budget.get('tokens', budget.get('token_budget'))
    local = budget['local_seconds']
    api = budget['api_wait_seconds']
    return {'folder': str(folder), 'budget': budget,
            'raw_total': tokens['input_tokens']+tokens['output_tokens'],
            'uncached_input': tokens['input_tokens']-tokens['cached_tokens'],
            'cache_fraction': tokens['cached_tokens']/max(1, tokens['input_tokens']),
            'total_equivalent_minutes': (local+tokens['equivalent_seconds'])/60,
            'active_elapsed_minutes': (local+api)/60,
            'roles': roles,
            'errors': [{'role': r.get('response_model'), 'error': r['error']}
                       for r in rows if r.get('error')]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = [audit(folder) for folder in args.folders]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for row in result:
        print(json.dumps({key: row[key] for key in ('folder', 'raw_total', 'uncached_input', 'cache_fraction',
                                                    'total_equivalent_minutes', 'roles')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
