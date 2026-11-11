"""Prepare an independent finance task with evaluator-owned paired evidence."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path


def prepare(source: Path, target: Path, *, refresh_components: bool = False) -> dict:
    source, target = source.resolve(), target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError('output must be a new directory outside the source')
    if not (source/'private_evaluator/rank_eval.py').is_file():
        raise ValueError('expected the existing rank+portfolio finance evaluator')
    # This common OHLCV task is ~15 MB. Independent copies keep public editable
    # sources and protected evaluation files separate from historical runs.
    shutil.copytree(source, target)
    private = target/'private_evaluator'
    here = Path(__file__).parent
    if refresh_components:
        shutil.copy2(here/'components/finance_components.py', target/'task/finance_components.py')
        spec = importlib.util.spec_from_file_location('finance_components', target/'task/finance_components.py')
        components = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(components)
        (target/'task/component_catalog.json').write_text(
            json.dumps(components.component_catalog(), ensure_ascii=False, indent=2), encoding='utf8')
    shutil.copy2(here/'evaluate_alpha158.py', private/'rank_eval.py')
    shutil.copy2(here/'evaluate_alpha158_portfolio.py', private/'evaluate.py')
    files = [target/'task'/name for name in ('train.parquet', 'test.parquet', 'history.parquet')]
    files += [private/name for name in ('test_labels.csv', 'rank_eval.py', 'evaluate.py',
                                      'portfolio_config.json', 'portfolio_eval.py', 'signal_rows.parquet')]
    hashes = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    protocol_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest_path = target/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if refresh_components:
        manifest['optional_components_sha256'] = hashlib.sha256(
            (target/'task/finance_components.py').read_bytes()).hexdigest()
    context = {'protocol_id': protocol_id, 'universe': str(manifest.get('universe', '')),
               'label': 'open_t+2 / open_t+1 - 1', 'primary_metric': 'mean_daily_rank_ic'}
    (private/'evidence_context.json').write_text(json.dumps(context, indent=2), encoding='utf8')
    manifest['paired_evidence'] = {'context': context, 'source_hashes': hashes, 'blocks': 'calendar_quarters'}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return context


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--refresh-components', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.target, refresh_components=args.refresh_components)))
