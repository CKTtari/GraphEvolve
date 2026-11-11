"""Replay saved implementation reviews in memory, without research/training runs."""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import time
from pathlib import Path

from run_alpha158 import make_contract

from graphevolve.agents import ImplementationReviewAgent
from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.schemas import (
    ChangeRequestArtifact,
    CodePlanArtifact,
    ImplementationReviewArtifact,
)
from graphevolve.workspace import WorkspaceManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-root', type=Path, required=True)
    parser.add_argument('--project-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-output-tokens', type=int, default=4096)
    parser.add_argument('--cases', type=int, nargs='+')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    project_path = args.state_root/'projects'/args.project_id
    project = json.loads((project_path/'project.json').read_text(encoding='utf8'))
    manifest = json.loads((project_path/'runtime_manifest.json').read_text(encoding='utf8'))
    contract = make_contract(Path(project['template']).parent)
    session = next((project_path/'sessions').iterdir())
    events = [json.loads(s) for s in (session/'trajectory.jsonl').read_text(encoding='utf8').splitlines()]
    attempt = next(e['payload'] for e in events if e['kind'] in ('technical_attempt', 'iteration_finished'))
    candidate_id = attempt['variant_id']
    with sqlite3.connect(f'file:{(args.state_root/"artifacts.sqlite").as_posix()}?mode=ro', uri=True) as conn:
        artifacts = {r[0]: {'kind': r[1], 'payload': json.loads(r[2]), 'parents': json.loads(r[3])}
                     for r in conn.execute('select id,kind,payload,parent_ids from artifacts order by created_at')}
    change = ChangeRequestArtifact.model_validate(artifacts[attempt['artifact_ids']['change']]['payload'])
    implementations = [(key, row) for key, row in artifacts.items() if row['kind'] == 'implementation'
                       and row['payload'].get('variant_id') == candidate_id]
    original = {}
    paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', project['baseline_commit']],
                                    cwd=project['repository'], text=True).splitlines()
    for path in paths:
        if path.endswith('.py'):
            original[path] = subprocess.check_output(['git', 'show', f'{project["baseline_commit"]}:{path}'],
                                                     cwd=project['repository']).decode('utf8')

    class ReplayLLM(OpenAICompatibleLLM):
        def _log_coding_request(self, call_id, kwargs, trace_name='coding_requests.jsonl'):
            kwargs['max_tokens'] = args.max_output_tokens
            super()._log_coding_request(call_id, kwargs, trace_name)

        def _request(self, **kwargs):
            kwargs['max_tokens'] = args.max_output_tokens
            response = super()._request(**kwargs)
            self.responses.append({'usage': response.usage.model_dump() if response.usage else {},
                                   'finish_reason': response.choices[0].finish_reason,
                                   'reasoning_chars': len(getattr(response.choices[0].message, 'reasoning_content', '') or '')})
            if response.choices[0].finish_reason == 'length':
                raise RuntimeError('Local review probe reached its output cap; no automatic probe retry')
            return response

    llm = ReplayLLM(manifest['model'], 'GRAPHEVOLVE_LLM_API_KEY', 'https://yuzapi.fun/v1',
                    log_path=args.output/'llm_calls.jsonl',
                    reasoning_effort_by_role={'ImplementationReviewArtifact': 'low'})
    llm.responses = []
    sources, previous_review, results = dict(original), None, []
    for number, (implementation_id, implementation) in enumerate(implementations):
        before = dict(sources)
        plan = CodePlanArtifact.model_validate(artifacts[implementation['parents'][0]]['payload'])
        for edit in plan.edits:
            old = sources.get(edit.path, '')
            if edit.operation in ('create', 'rewrite'):
                sources[edit.path] = edit.new_text
            elif edit.operation == 'replace':
                assert old.count(edit.old_text) == 1
                sources[edit.path] = old.replace(edit.old_text, edit.new_text, 1)
            else:
                sources[edit.path] = WorkspaceManager._replace_symbol(old, edit.symbol, edit.new_text, edit.path)
        historical = next(row['payload'] for row in artifacts.values()
                          if row['kind'] in ('implementation_review', 'repair_implementation_review')
                          and implementation_id in row['parents'])
        if args.cases is not None and number not in args.cases:
            previous_review = ImplementationReviewArtifact.model_validate(historical)
            continue
        started, response_start = time.monotonic(), len(llm.responses)
        try:
            review = ImplementationReviewAgent(llm).review(
                contract, change, plan, implementation['payload']['cumulative_diff'],
                [{'path': path, 'content': text} for path, text in sources.items()], initial_candidate=True,
                parent_context=[{'path': path, 'content': text} for path, text in original.items()],
                previous_review=previous_review,
                repair_diff=implementation['payload']['diff'] if number else None,
                repair_parent_context=[{'path': path, 'content': text} for path, text in before.items()] if number else None)
            row = {'case': number, 'expected_passed': historical['passed'],
                   'matched': review.passed == historical['passed'], 'review': review.model_dump(mode='json')}
            previous_review = review
        except RuntimeError as exc:
            row = {'case': number, 'error': str(exc), 'matched': False}
            previous_review = ImplementationReviewArtifact.model_validate(historical)
        row.update(seconds=time.monotonic()-started, responses=llm.responses[response_start:])
        results.append(row)
        (args.output/'results.json').write_text(json.dumps(results, indent=2), encoding='utf8')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
