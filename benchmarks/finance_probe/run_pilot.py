"""Run a cold-start GraphEvolve engineering pilot on retrospective financial data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.orchestrator import GraphEvolve
from graphevolve.project import resolve_state_root
from graphevolve.schemas import TaskContract


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://yuzapi.fun/v1")
    parser.add_argument("--budget-seconds", type=int, default=1800)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--review-reasoning-effort", choices=("low", "high", "max", "default"),
                        default="low", help="Review effort for this pilot; default uses the provider setting")
    args = parser.parse_args()
    contract = TaskContract(
        task_id="finance-retrospective-rank-ic-pilot",
        description=(
            "Write solution.py: read train.csv with date, symbol, return_5, return_20, "
            "target and test.csv without target. Predict a finite score for each test row "
            "into predictions.csv with columns id,score in original order. Target is "
            "next-session close return; features are trailing close returns. The "
            "independent evaluator scores mean daily cross-sectional Spearman rank IC "
            "on historical validation. Avoid future information and preserve row order."
        ),
        workspace_template=str((args.prepared / "task").resolve()),
        allowed_data_paths=["train.csv", "test.csv"],
        solution_entrypoint="solution.py",
        run_command=["python", "solution.py"],
        private_evaluator_dir=str((args.prepared / "private_evaluator").resolve()),
        private_evaluation_command=["python", "evaluate.py"],
        required_outputs=["predictions.csv"], metric_name="rank_ic", maximize_metric=True,
        allowed_dependencies=["numpy", "pandas", "scikit-learn"],
        editable_paths=["solution.py"], protected_paths=["train.csv", "test.csv", "metrics.json"],
    )
    llm_log = (resolve_state_root(args.state_dir, args.project_id) / "projects"
               / args.project_id / "llm_calls.jsonl")
    effort = ({} if args.review_reasoning_effort == "default" else
              {"ImplementationReviewArtifact": args.review_reasoning_effort})
    llm = OpenAICompatibleLLM(args.model, "GRAPHEVOLVE_LLM_API_KEY", args.base_url, log_path=llm_log,
                              reasoning_effort_by_role=effort)
    trail = GraphEvolve(args.state_dir, llm, project_id=args.project_id)
    results = trail.run_research(contract, args.budget_seconds, args.max_iterations)
    print(json.dumps([{"iteration": r.iteration, "metric": r.run.metric if r.run else None,
                       "completed_research": r.completed_research} for r in results]))


if __name__ == "__main__":
    main()
