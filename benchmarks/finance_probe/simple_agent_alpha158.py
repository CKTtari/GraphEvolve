"""Flat-history research decisions using GraphEvolve's exact coding executor."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluator_feedback import evaluator_feedback
from pydantic import BaseModel, Field
from run_alpha158 import configure_cpu_affinity, make_contract, runtime_manifest

from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic
from graphevolve.coding_tools import CodingNeedsReplan, build_plan_with_tools
from graphevolve.evidence import compare_runs
from graphevolve.llm import LLMDeadlineExceeded, OpenAICompatibleLLM
from graphevolve.orchestrator import BudgetExhausted, GraphEvolve, resolve_state_root
from graphevolve.schemas import (
    ChangeRequestArtifact,
    MethodDescriptor,
    MutationClass,
    ResearchState,
    RunArtifact,
)


class Decision(BaseModel):
    question: str
    rationale: str
    parent_iteration: int | None = None
    required_invariants: list[str] = Field(default_factory=list)
    method: MethodDescriptor = Field(default_factory=MethodDescriptor)
    estimated_seconds: int = Field(default=180, ge=1)
    stop: bool = False


def flat_history(history: list[dict]) -> list[dict]:
    """Recent eight measured experiments plus best; no graph traversal."""
    selected = list(history[-8:])
    valid = [row for row in history if row['valid']]
    if valid:
        best = max(valid, key=lambda row: row['metric'])
        if best not in selected:
            selected.insert(0, best)
    return [{key: (value[:3400 if key == 'implementation_summary' else 480] if isinstance(value, str) else value)
             for key, value in row.items()
             if key in {'iteration', 'question', 'rationale', 'metric', 'method',
                        'feedback', 'comparison', 'valid', 'implementation_summary'}} for row in selected]


def run(args, *, llm=None, contract=None) -> list[dict]:
    started = active_monotonic()
    configure_cpu_affinity(args.cpu_affinity)
    args.output.mkdir(parents=True, exist_ok=False)
    contract = contract or make_contract(args.prepared, args.primary_metric)
    log = resolve_state_root(args.state_dir, args.project_id) / 'projects' / args.project_id / 'llm_calls.jsonl'
    roles = {role: args.reasoning_effort for role in
             ('Decision', 'CodingToolTurn', 'ImplementationReviewArtifact', 'ExecutionDecisionArtifact')}
    llm = llm or OpenAICompatibleLLM(args.model, args.api_key_env, args.base_url,
                                   log_path=log, reasoning_effort_by_role=roles)
    llm.token_budget = TokenBudget(args.equivalent_tokens_per_minute)
    llm.resource_started = started
    llm.resource_limit_seconds = args.budget_seconds
    engine = GraphEvolve(args.state_dir, llm, project_id=args.project_id)
    engine._ensure_project_session(contract)
    manifest = runtime_manifest(args.prepared, args.model, args.budget_seconds,
                                args.max_iterations, args.primary_metric)
    manifest.update(research_policy='flat_recent_8_plus_best',
                    implementation_executor='GraphEvolve._execute_with_repairs',
                    reasoning_effort_by_role=roles,
                    token_accounting={'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
                                      'weights': {'uncached_input': 1., 'cached_input': .1, 'output': 3.},
                                      'api_wait_excluded': True})
    for source in (Path(__file__), Path(__file__).with_name('evaluator_feedback.py')):
        manifest.setdefault('source_sha256', {})[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (log.parent / 'runtime_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    history: list[dict] = []
    feedback = None
    stop_reason = 'iteration_limit'
    completed = False

    def remaining() -> float:
        return args.budget_seconds - (active_monotonic() - started - llm.api_wait_seconds) - llm.token_budget.seconds

    def check_budget() -> None:
        if remaining() <= 0:
            raise BudgetExhausted('combined local and token budget exhausted')

    try:
        while args.max_iterations is None or len(history) < args.max_iterations:
            if remaining() <= engine._budget_reserve(contract, int(remaining())):
                stop_reason = 'finalization_reserve'
                break
            decision = llm.complete(
                'You are an autonomous research programmer. Choose one useful experiment. '
                'Use evidence to deepen a promising result or change direction. You control the research strategy. '
                'Return a concise decision matching the requested schema; coding is handled by the execution agent.',
                json.dumps({'task': contract.llm_context(), 'history': flat_history(history),
                            'iteration': len(history) + 1, 'remaining_seconds': int(remaining()),
                            'feedback': feedback,
                            'parent_rule': 'Select a measured iteration; null inherits the current best, or the empty template before the first result.'},
                           ensure_ascii=False), Decision)
            check_budget()
            if decision.stop:
                stop_reason = 'researcher_stop'
                break
            parents = {row['iteration']: row for row in history if row['valid']}
            if decision.parent_iteration is not None and decision.parent_iteration not in parents:
                feedback = {'error': 'parent_iteration must identify a measured valid result'}
                continue
            parent = (parents.get(decision.parent_iteration) if decision.parent_iteration is not None
                      else max(parents.values(), key=lambda row: row['metric'], default=None))
            if decision.estimated_seconds + engine._budget_reserve(contract, int(remaining())) > remaining():
                stop_reason = 'experiment_does_not_fit'
                break
            change = ChangeRequestArtifact(
                title=decision.question[:120], research_question=decision.question,
                mutation_class=MutationClass.IMPLEMENTATION, rationale=decision.rationale,
                required_invariants=decision.required_invariants, method=decision.method,
                parent_variant_id=parent['variant_id'] if parent else None,
                allowed_files=contract.editable_paths, estimated_seconds=decision.estimated_seconds)
            candidate = engine.projects.create_candidate(engine.project, engine.session, contract,
                                                          change.parent_variant_id)
            workspace = Path(candidate.workspace)
            state = ResearchState(task_id=contract.task_id, iteration=len(history) + 1,
                                  research_round=len(history) + 1, remaining_seconds=int(remaining()),
                                  best_metric=engine.project.incumbent_metric,
                                  incumbent_metric=parent['metric'] if parent else None,
                                  incumbent_variant_id=change.parent_variant_id)
            try:
                plan = build_plan_with_tools(llm, workspace, contract, change, check_budget,
                                             known_failures=engine.bug_memory.guidance(contract.task_id, limit=12))
            except CodingNeedsReplan as exc:
                feedback = {'issue': exc.issue, 'evidence': exc.evidence,
                            'suggested_resolution': exc.suggested_resolution}
                engine.projects.record_candidate(engine.project, candidate, status='deferred')
                continue
            candidate.source_files = sorted({edit.path for edit in plan.edits})
            plan_id = engine.store.put('code_plan', plan)
            result, run_id, repairs, recovery = engine._execute_with_repairs(
                contract, state, change, candidate, workspace, plan, plan_id, int(remaining()))
            if recovery is not None and recovery.action == 'replan_candidate':
                feedback = recovery.model_dump(mode='json')
                engine.projects.record_candidate(engine.project, candidate, status='deferred')
                continue
            if result.budget_exhausted:
                stop_reason = 'budget_exhausted'
                break
            if result.return_code != 0 or result.metric is None:
                feedback = {'technical_failure': result.stderr[-1500:]}
                engine.projects.record_candidate(engine.project, candidate, status='failed')
                continue
            valid = result.metric_constraints_passed is not False
            comparison = (compare_runs(RunArtifact.model_validate(parent['run']), result,
                                       parent_variant_id=parent['variant_id'], parent_run_id=parent['run_id'],
                                       maximize=contract.maximize_metric) if parent else None)
            adopted = valid and (engine.project.incumbent_metric is None
                                 or result.metric > engine.project.incumbent_metric)
            if adopted:
                engine.projects.adopt_candidate(engine.project, candidate, candidate.source_files,
                                                 decision.question[:120], result.metric)
            else:
                engine.projects.record_candidate(engine.project, candidate, status='deferred', metric=result.metric)
            row = {'iteration': len(history) + 1, 'question': decision.question, 'rationale': decision.rationale,
                   'parent_iteration': parent['iteration'] if parent else None,
                   'variant_id': candidate.variant_id, 'run_id': run_id, 'run': result.model_dump(mode='json'),
                   'metric': result.metric, 'valid': valid, 'adopted': adopted,
                   'method': decision.method.model_dump(mode='json'),
                   'implementation_summary': result.implementation_summary,
                   'feedback': evaluator_feedback(result.metrics), 'comparison': comparison,
                   'repair_ids': repairs, 'workspace': str(workspace)}
            history.append(row)
            (args.output / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
            engine.projects.append_event(engine.project, engine.session_id, 'iteration_finished',
                                          {'iteration': row['iteration'], 'metric': result.metric,
                                           'variant_id': candidate.variant_id, 'completed_research': True})
            print(json.dumps({'iteration': row['iteration'], 'metric': result.metric, 'adopted': adopted}), flush=True)
            feedback = None
        completed = True
    except (BudgetExhausted, LLMDeadlineExceeded):
        stop_reason = 'budget_exhausted'
        completed = True
    except Exception:
        stop_reason = 'unexpected_error'
        raise
    finally:
        budget = {'local_seconds': active_monotonic() - started - llm.api_wait_seconds,
                  'api_wait_seconds': llm.api_wait_seconds, 'limit_seconds': args.budget_seconds,
                  'tokens': llm.token_budget.snapshot(), 'stop_reason': stop_reason,
                  'completed_rounds': len(history)}
        for folder in (args.output, log.parent):
            (folder / 'budget.json').write_text(json.dumps(budget, indent=2), encoding='utf-8')
        engine.projects.update_session(engine.project, engine.session,
                                        status='completed' if completed else 'interrupted')
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--project-id', required=True)
    parser.add_argument('--model', default='deepseek-v4.1-flash')
    parser.add_argument('--base-url', default='https://yuzapi.fun/v1')
    parser.add_argument('--api-key-env', default='GRAPHEVOLVE_LLM_API_KEY')
    parser.add_argument('--reasoning-effort', choices=['low', 'high', 'max'], default='low')
    parser.add_argument('--budget-seconds', type=int, default=3600)
    parser.add_argument('--equivalent-tokens-per-minute', type=float, default=30000)
    parser.add_argument('--max-iterations', type=int, default=None)
    parser.add_argument('--cpu-affinity', nargs='+', type=int)
    parser.add_argument('--primary-metric', choices=['rank_ic'], default='rank_ic')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
