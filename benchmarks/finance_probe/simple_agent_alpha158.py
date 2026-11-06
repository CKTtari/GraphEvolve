"""A same-model coding-agent research baseline without GraphEvolve's graphs."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from pydantic import BaseModel
from run_alpha158 import configure_cpu_affinity, make_contract, runtime_manifest

from graphevolve.clock import active_monotonic
from graphevolve.coding_tools import CodingNeedsReplan, build_plan_with_tools
from graphevolve.execution import Executor, Verifier
from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.schemas import ChangeRequestArtifact, MutationClass
from graphevolve.workspace import WorkspaceManager


class Decision(BaseModel):
    question: str
    rationale: str
    parent_iteration: int | None = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://yuzapi.fun/v1")
    parser.add_argument("--api-key-env", default="GRAPHEVOLVE_LLM_API_KEY")
    parser.add_argument("--budget-seconds", type=int, default=7200)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--initial-feedback", default=None)
    parser.add_argument("--cpu-affinity", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--primary-metric", choices=["rank_ic", "net_total_return"], default="rank_ic")
    args = parser.parse_args()
    started = active_monotonic()
    configure_cpu_affinity(args.cpu_affinity)
    if args.resume:
        if not (args.output / "history.json").is_file():
            raise FileNotFoundError("resume requires an existing history.json")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    contract = make_contract(args.prepared, args.primary_metric)
    manifest_name = f"resume_manifest_{time.time_ns()}.json" if args.resume else "runtime_manifest.json"
    (args.output / manifest_name).write_text(
        json.dumps(runtime_manifest(args.prepared, args.model, args.budget_seconds, args.max_iterations,
                                    args.primary_metric),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    llm = OpenAICompatibleLLM(args.model, args.api_key_env, args.base_url,
                              log_path=args.output / "llm_calls.jsonl")
    history: list[dict] = (json.loads((args.output / "history.json").read_text(encoding="utf-8"))
                           if args.resume else [])
    feedback: dict | None = ({"issue": args.initial_feedback} if args.initial_feedback else None)
    iteration = max((row["iteration"] for row in history), default=0) + 1

    def remaining() -> float:
        return args.budget_seconds - (active_monotonic() - started - llm.api_wait_seconds)

    def check_budget() -> None:
        if remaining() <= 0:
            raise TimeoutError("research budget exhausted")

    while iteration <= args.max_iterations and remaining() > contract.finalization_reserve_seconds:
        prompt = ("Choose one experiment to improve the task. You may select an earlier successful version "
                  "as the parent or start from scratch. Use the observed history and avoid repeating a "
                  "failed technical change. Do not invent results.\n" + json.dumps({
                      "task": contract.llm_context(), "history": history,
                      "current_iteration": iteration, "feedback": feedback,
                  }, ensure_ascii=False))
        decision = llm.complete("You are an autonomous research programmer.", prompt, Decision)
        parents = {row["iteration"]: row for row in history if row.get("metric") is not None}
        if decision.parent_iteration is not None and decision.parent_iteration not in parents:
            feedback = {"error": "requested parent is not a measured version", "question": decision.question}
            continue
        work = args.output / f"iteration_{iteration}_{time.time_ns()}"
        shutil.copytree(args.prepared / "task", work)
        if decision.parent_iteration is not None:
            shutil.copy2(Path(parents[decision.parent_iteration]["workspace"]) / "solution.py", work / "solution.py")
        change = ChangeRequestArtifact(
            title=decision.question[:120], mutation_class=MutationClass.IMPLEMENTATION,
            research_question=decision.question, rationale=decision.rationale,
            allowed_files=["solution.py"], parent_variant_id=(str(decision.parent_iteration)
                                                                if decision.parent_iteration is not None else None),
        )
        technical_feedback = None
        restart_decision = False
        budget_exhausted = False
        for _ in range(contract.max_repair_steps):
            if remaining() <= 0:
                budget_exhausted = True
                break
            try:
                plan = build_plan_with_tools(llm, work, contract, change, check_budget,
                                             repair_feedback=technical_feedback)
            except TimeoutError:
                budget_exhausted = True
                break
            except CodingNeedsReplan as exc:
                feedback = {"issue": exc.issue, "evidence": exc.evidence,
                            "suggested_resolution": exc.suggested_resolution,
                            "original_question": decision.question}
                restart_decision = True
                break
            try:
                WorkspaceManager(args.output / "scratch").apply_plan(work, plan, contract, change)
                verification = Verifier().verify(work, contract)
                if not verification.passed:
                    technical_feedback = {"verification": verification.model_dump(mode="json")}
                    continue
                result = Executor().run(work, contract, deadline_monotonic=active_monotonic() + max(0, remaining()))
            except (OSError, ValueError, PermissionError) as exc:
                technical_feedback = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            if result.return_code != 0 or result.metric is None:
                technical_feedback = {"run": result.model_dump(mode="json")}
                continue
            row = {"iteration": iteration, "question": decision.question, "rationale": decision.rationale,
                   "parent_iteration": decision.parent_iteration, "metric": result.metric,
                   "metrics": result.metrics, "execution_seconds": result.wall_seconds,
                   "workspace": str(work.resolve())}
            history.append(row)
            (args.output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(row, ensure_ascii=False), flush=True)
            feedback = None
            iteration += 1
            break
        else:
            raise RuntimeError("technical repair limit reached")
        if budget_exhausted:
            break
        if restart_decision:
            continue
    if history:
        best = max(history, key=lambda row: row["metric"])
        shutil.copy2(Path(best["workspace"]) / "solution.py", args.output / "best_solution.py")
    print(json.dumps({"completed": len(history), "research_seconds": round(args.budget_seconds - remaining(), 3),
                      "api_wait_seconds": round(llm.api_wait_seconds, 3)}), flush=True)


if __name__ == "__main__":
    main()
