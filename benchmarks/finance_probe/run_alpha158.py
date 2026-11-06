"""Cold-start GraphEvolve on the common open-to-open Alpha158 research task."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

from graphevolve.clock import active_monotonic
from graphevolve.llm import OpenAICompatibleLLM
from graphevolve.orchestrator import GraphEvolve
from graphevolve.project import resolve_state_root
from graphevolve.schemas import TaskContract

DESCRIPTION = (
    "Build solution.py for a daily cross-sectional equity forecasting task. "
    "train.parquet contains date, symbol, 158 Qlib Alpha158 price/volume features, "
    "and target; test.parquet has id, date, symbol and the same features but no target. "
    "Features use information available after the signal-day close. Target is the return "
    "from the following trading session's open to the next session's open. "
    "Every performance diagnostic and validation must train only on earlier dates with matured labels; "
    "do not fit on later periods and score earlier periods, including in exploratory commands. "
    "Any early-stopping or tuning validation block must be disjoint from model fitting data and later than it. "
    "Respect the two-session label maturity between training and evaluation blocks. "
    "Write predictions.csv with id,score, one finite score per test row in original order. "
    "The independent evaluator reports mean daily cross-sectional Spearman Rank IC, "
    "Pearson IC and Rank ICIR. Higher Rank IC is better. Preserve data and evaluator boundaries. "
    "Rank IC measures within-day ordering; consider whether the training objective and date weighting "
    "are aligned with this evaluation. "
    "Use seed 42 for stochastic components and avoid future information."
)


def configure_cpu_affinity(cpus: list[int] | None) -> None:
    if cpus is not None:
        import psutil

        psutil.Process().cpu_affinity(cpus)


def make_contract(prepared: Path, primary_metric: str = "rank_ic") -> TaskContract:
    portfolio_feedback = (prepared / "private_evaluator" / "portfolio_config.json").is_file()
    if primary_metric not in {"rank_ic", "net_total_return"}:
        raise ValueError(f"unsupported primary metric: {primary_metric}")
    if primary_metric == "net_total_return" and not portfolio_feedback:
        raise ValueError("net_total_return requires the portfolio-feedback evaluator")
    portfolio_metrics = ["net_total_return", "net_annualized_return", "max_drawdown",
                         "excess_information_ratio", "mean_daily_turnover", "total_cost_fraction"]
    description = DESCRIPTION
    if portfolio_feedback:
        description += (" The evaluator also reports cost-adjusted return, drawdown and turnover for a fixed "
                        "portfolio: at each open it sells prior holdings and buys the prior close's top 50 "
                        "scores, even when a stock remains in the top 50. The signal cannot directly change "
                        "this daily exit-and-reentry rule; consider this when forming hypotheses about turnover.")
    if primary_metric == "net_total_return":
        description += " The primary optimization metric is cost-adjusted net total return; higher is better."
    return TaskContract(
        task_id="finance-alpha158-open-to-open", description=description,
        workspace_template=str((prepared / "task").resolve()),
        allowed_data_paths=["train.parquet", "test.parquet"], solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        private_evaluator_dir=str((prepared / "private_evaluator").resolve()),
        private_evaluation_command=[sys.executable, "evaluate.py"],
        required_outputs=["predictions.csv"], metric_name=primary_metric, maximize_metric=True,
        auxiliary_metric_names=(["rank_ic"] if primary_metric != "rank_ic" else [])
                               + ["ic", "rank_icir", "scored_dates", "unobserved_labels"]
                               + ([name for name in portfolio_metrics if name != primary_metric]
                                  if portfolio_feedback else []),
        allowed_dependencies=["numpy", "pandas", "sklearn", "scikit-learn", "lightgbm", "pyarrow", "scipy"],
        editable_paths=["solution.py"], protected_paths=["train.parquet", "test.parquet", "metrics.json"],
    )


def runtime_manifest(prepared: Path, model: str, budget_seconds: int, max_iterations: int,
                     primary_metric: str = "rank_ic") -> dict:
    try:
        import psutil

        cpu_affinity = psutil.Process().cpu_affinity()
    except (ImportError, OSError, AttributeError):
        cpu_affinity = None

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    root = Path(__file__).resolve().parents[2]
    paths = [prepared / "manifest.json", prepared / "task" / "train.parquet",
             prepared / "task" / "test.parquet", prepared / "private_evaluator" / "evaluate.py",
             prepared / "private_evaluator" / "test_labels.csv"]
    for name in ("rank_eval.py", "portfolio_eval.py", "signal_rows.parquet", "portfolio_config.json"):
        path = prepared / "private_evaluator" / name
        if path.is_file():
            paths.append(path)
    sources = [root / "src" / "graphevolve" / name for name in
               ("agents.py", "clock.py", "coding_tools.py", "execution.py", "llm.py", "orchestrator.py", "path_graph.py", "memory.py", "workspace.py", "schemas.py")]
    sources.append(Path(__file__).resolve())
    return {"model": model, "seed": 42, "research_budget_seconds": budget_seconds,
            "primary_metric": primary_metric,
            "max_iterations": max_iterations, "python": sys.version.split()[0],
            "cpu_affinity": cpu_affinity,
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "lightgbm", "pyarrow")},
            "threads": {name: os.environ.get(name) for name in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "data_sha256": {str(path): sha256(path) for path in paths},
            "source_sha256": {path.name: sha256(path) for path in sources}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://yuzapi.fun/v1")
    parser.add_argument("--api-key-env", default="GRAPHEVOLVE_LLM_API_KEY")
    parser.add_argument("--budget-seconds", type=int, default=7200)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--cpu-affinity", nargs="+", type=int)
    parser.add_argument("--primary-metric", choices=["rank_ic", "net_total_return"], default="rank_ic")
    args = parser.parse_args()
    started = active_monotonic()
    configure_cpu_affinity(args.cpu_affinity)
    contract = make_contract(args.prepared, args.primary_metric)
    log = resolve_state_root(args.state_dir, args.project_id) / "projects" / args.project_id / "llm_calls.jsonl"
    llm = OpenAICompatibleLLM(args.model, args.api_key_env, args.base_url, log_path=log,
                              reasoning_effort_by_role={"ImplementationReviewArtifact": "low"})
    manifest_name = (f"resume_manifest_{time.time_ns()}.json" if args.session_id else "runtime_manifest.json")
    (log.parent / manifest_name).write_text(
        json.dumps(runtime_manifest(args.prepared, args.model, args.budget_seconds, args.max_iterations,
                                    args.primary_metric),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    trail = GraphEvolve(args.state_dir, llm, project_id=args.project_id, session_id=args.session_id)
    startup_seconds = active_monotonic() - started
    remaining = max(0, int(args.budget_seconds - startup_seconds))
    if not remaining:
        raise TimeoutError("research budget exhausted during startup")
    results = trail.run_research(contract, remaining, args.max_iterations)
    print(json.dumps([{"iteration": result.iteration, "metric": result.run.metric if result.run else None,
                       "completed_research": result.completed_research} for result in results]), flush=True)


if __name__ == "__main__":
    main()
