"""Lightweight same-model agent baseline for the retrospective pilot."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from pydantic import BaseModel

from graphevolve.execution import Executor
from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.schemas import TaskContract


class Proposal(BaseModel):
    rationale: str
    code: str


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://yuzapi.fun/v1")
    parser.add_argument("--budget-seconds", type=int, default=1800)
    parser.add_argument("--max-iterations", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    contract = TaskContract(
        task_id="finance-retrospective-rank-ic-pilot",
        description="Predict next-session close return rank from trailing return features.",
        workspace_template=str((args.prepared / "task").resolve()),
        allowed_data_paths=["train.csv", "test.csv"], run_command=["python", "solution.py"],
        private_evaluator_dir=str((args.prepared / "private_evaluator").resolve()),
        private_evaluation_command=["python", "evaluate.py"],
        required_outputs=["predictions.csv"], metric_name="rank_ic", maximize_metric=True,
        allowed_dependencies=["numpy", "pandas", "scikit-learn"],
        editable_paths=["solution.py"], protected_paths=["train.csv", "test.csv", "metrics.json"],
    )
    llm = OpenAICompatibleLLM(args.model, "GRAPHEVOLVE_LLM_API_KEY", args.base_url,
                              log_path=args.output / "llm_calls.jsonl")
    start = time.monotonic()
    history = []
    for iteration in range(1, args.max_iterations + 1):
        active = time.monotonic() - start - llm.api_wait_seconds
        remaining = args.budget_seconds - active
        if remaining <= 0:
            break
        prompt = (
            "Develop a Python solution for the following task using one experiment per iteration. "
            "Read train.csv with date, symbol, return_5, return_20, target and test.csv "
            "without target. Write predictions.csv with columns id,score in original test order. "
            "Predict next-session close return; score is mean daily Spearman rank IC. "
            "Use only numpy, pandas and scikit-learn. Avoid future information. "
            "Return complete executable Python in code; use past results to decide whether "
            "to improve or explore. The independent evaluator does not expose its labels.\n"
            "Previous experiments: " + json.dumps(history, ensure_ascii=False)
        )
        proposal = llm.complete("You are an autonomous machine learning research programmer.",
                                prompt, Proposal)
        work = args.output / f"iteration_{iteration}"
        shutil.copytree(args.prepared / "task", work)
        (work / "solution.py").write_text(proposal.code, encoding="utf-8")
        active = time.monotonic() - start - llm.api_wait_seconds
        remaining = args.budget_seconds - active
        if remaining <= 0:
            break
        result = Executor().run(work, contract, deadline_monotonic=time.monotonic() + remaining)
        row = {"iteration": iteration, "rationale": proposal.rationale, "code": proposal.code,
               "metric": result.metric, "return_code": result.return_code,
               "stderr": result.stderr[-3000:], "execution_seconds": result.wall_seconds}
        history.append(row)
        (args.output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
        print(json.dumps({k: v for k, v in row.items() if k not in ("code", "stderr")}), flush=True)
    print(json.dumps({"active_seconds": round(time.monotonic() - start - llm.api_wait_seconds, 2),
                      "api_wait_seconds": round(llm.api_wait_seconds, 2),
                      "completed": len(history)}), flush=True)


if __name__ == "__main__":
    main()
