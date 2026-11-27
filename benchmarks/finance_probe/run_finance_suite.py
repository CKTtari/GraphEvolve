"""Run a finite finance comparison queue with explicit memory and failure states."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from finance_process import available_memory_bytes


def run(manifest):
    plan = json.loads(manifest.read_text(encoding='utf8'))
    state_path = manifest.with_name(manifest.stem+'.status.json')
    state = {'status': 'running', 'jobs': [], 'manifest': str(manifest.resolve())}

    def publish():
        state['updated_at'] = datetime.now(UTC).isoformat()
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2), encoding='utf8')
        for attempt in range(6):
            try:
                temporary.replace(state_path)
                break
            except PermissionError:
                # Windows readers can briefly deny replacement of a live status file.
                if os.name != 'nt' or attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))

    if plan.get('wait_for_existing_process'):
        import psutil
        state['status'] = 'waiting_for_existing_process'
        while True:
            try:
                process = psutil.Process(plan['wait_for_existing_process'])
                if plan['expected_process_fragment'] not in ' '.join(process.cmdline()):
                    break
            except psutil.NoSuchProcess:
                break
            publish()
            time.sleep(15)
        prerequisite = json.loads(Path(plan['prerequisite_result']).read_text(encoding='utf8')) if (
            Path(plan['prerequisite_result']).exists()) else None
        if not prerequisite or prerequisite.get('status') != 'completed':
            state['status'] = 'needs_diagnosis'
            publish()
            return
        state['status'] = 'running'

    for job in plan['jobs']:
        row = {'name': job['name'], 'status': 'waiting_for_memory', 'command': job['command']}
        state['jobs'].append(row)
        required = job.get('minimum_headroom_gb', 2.5)*2**30
        while True:
            row['available_headroom_gb'] = available_memory_bytes()/2**30
            publish()
            if row['available_headroom_gb']*2**30 >= required:
                break
            time.sleep(15)
        environment = {**os.environ, **plan.get('environment', {}), **job.get('environment', {})}
        out = Path(job['log'])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('w', encoding='utf8') as handle:
            launched = time.monotonic()
            process = subprocess.Popen(job['command'], cwd=plan['root'], env=environment,
                stdout=handle, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            row.update(status='running', pid=process.pid, started_at=datetime.now(UTC).isoformat())
            publish()
            while process.poll() is None:
                time.sleep(15)
            row.update(exit_code=process.returncode, ended_at=datetime.now(UTC).isoformat())
            row['real_elapsed_seconds'] = time.monotonic()-launched
        result_path = job.get('result')
        result = json.loads(Path(result_path).read_text(encoding='utf8')) if (
            result_path and Path(result_path).exists()) else None
        row['result'] = result
        if (process.returncode or (result_path and result is None)
                or (result and result.get('status') not in (None, 'completed'))):
            row['status'] = state['status'] = 'needs_diagnosis'
            publish()
            return
        row['status'] = 'completed'
        publish()
    state['status'] = 'completed'
    publish()

    # Completion is separate from winning: require full common date coverage.
    if plan.get('comparison'):
        import numpy as np
        from continual_finance import summarize

        spec = plan['comparison']
        methods = {}
        feedback = {}
        for name, directory in spec['methods'].items():
            directory = Path(directory)
            result = json.loads((directory/'results.json').read_text(encoding='utf8'))
            rows = [json.loads(line) for line in (directory/'feedback.jsonl').read_text(
                encoding='utf8').splitlines()]
            feedback[name] = rows
            cost = result['budget']
            tokens = cost['tokens']
            methods[name] = {'status': result['status'], 'aggregate': summarize(rows), 'budget': cost,
                'token_details': {'input': tokens['input_tokens'], 'cached_input': tokens['cached_tokens'],
                    'uncached_input': tokens['input_tokens']-tokens['cached_tokens'],
                    'output_including_reasoning': tokens['output_tokens'],
                    'raw_total': tokens['input_tokens']+tokens['output_tokens'],
                    'equivalent': tokens['equivalent_tokens']}}
        dates = set.intersection(*[{row['signal_date'] for row in rows} for rows in feedback.values()])
        target = spec['target']
        for name, rows in feedback.items():
            methods[name]['common_dates'] = summarize([r for r in rows if r['signal_date'] in dates])
        target_rows = {r['signal_date']: r['rank_ic'] for r in feedback[target]}
        paired = {}
        for name, rows in feedback.items():
            if name == target:
                continue
            gains = [target_rows[r['signal_date']]-r['rank_ic'] for r in rows if r['signal_date'] in dates]
            paired[name] = {'mean_daily_gain': float(np.mean(gains)) if gains else None,
                            'paired_dates': len(gains)}
        expected_dates = spec['expected_dates']
        complete = len(dates) == expected_dates and all(
            len(rows) == expected_dates and methods[name]['status'] == 'completed'
            for name, rows in feedback.items())
        expected_protocol = spec.get('budget_protocol')
        compatible = not expected_protocol or all(
            row['budget'].get('protocol') == expected_protocol
            for row in methods.values() if row['token_details']['raw_total'] > 0)
        wins = complete and compatible and all(row['mean_daily_gain'] > 0 for row in paired.values())
        report = {'status': ('incomplete_date_coverage' if not complete else
                            'incompatible_budget_protocol' if not compatible else
                            'all_selected_baselines_beaten' if wins else 'needs_method_iteration'),
            'budget_protocol': expected_protocol, 'compatible_budget_protocol': compatible,
            'full_coverage': complete, 'common_dates': len(dates), 'methods': methods, 'paired': paired,
            'scope': 'development comparison on this stream; no automatic transfer of evidence to other projects'}
        Path(spec['output']).write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    run(parser.parse_args().manifest)
