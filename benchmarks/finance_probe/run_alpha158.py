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

from graphevolve import __version__
from graphevolve.budget import TokenBudget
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
    optional_components = (prepared / "task" / "finance_components.py").is_file()
    if primary_metric not in {"rank_ic", "net_total_return"}:
        raise ValueError(f"unsupported primary metric: {primary_metric}")
    if primary_metric == "net_total_return" and not portfolio_feedback:
        raise ValueError("net_total_return requires the portfolio-feedback evaluator")
    portfolio_metrics = ["net_total_return", "net_annualized_return", "max_drawdown",
                         "excess_information_ratio", "mean_daily_turnover", "total_cost_fraction"]
    description = DESCRIPTION
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest.get('task_kind') == 'factor_discovery':
        if primary_metric != 'rank_ic':
            raise ValueError('fixed factor task optimizes rank_ic')
        from prepare_factor_task import make_contract as factor_contract

        return factor_contract(prepared)
    if manifest.get("feature_mode") == "common_ohlcv":
        description = DESCRIPTION.replace(
            "158 Qlib Alpha158 price/volume features, ",
            "open_, high, low, close and volume fields, ",
        ).replace("the same features but no target", "the same OHLCV fields but no target")
        if (prepared / "task/history.parquet").is_file():
            description += (" history.parquet contains earlier unlabeled OHLCV rows for causal rolling "
                            "features; preserve the signal-date and label-maturity rules. "
                            "Rows are restricted to signal-date constituents, so a symbol can have missing market sessions. "
                            "A row shift is not necessarily a trading-session shift. Supplied target labels are authoritative; "
                            "any reconstructed multi-session label must respect actual session dates and missing observations.")
        if (prepared / "task/seed_factors.json").is_file():
            description += (" seed_factors.json contains optional public AlphaMemo seed formulas; "
                            "they are available as a reference and do not prescribe a model or method.")
    if portfolio_feedback:
        description += (" The evaluator also reports cost-adjusted return, drawdown and turnover for a fixed "
                        "portfolio: at each open it sells prior holdings and buys the prior close's top 50 "
                        "scores, even when a stock remains in the top 50. The signal cannot directly change "
                        "this daily exit-and-reentry rule; consider this when forming hypotheses about turnover.")
    if primary_metric == "net_total_return":
        description += " The primary optimization metric is cost-adjusted net total return; higher is better."
    if optional_components:
        description += (" The optional editable finance_components.py provides independent date split, "
                        "cross-sectional rank, output validation and individual regression constructors. "
                        "Inspect, use, modify, combine or replace them as appropriate; no model is required.")
        if 'def align_trading_sessions(' in (prepared/'task/finance_components.py').read_text(encoding='utf8'):
            description += (" align_trading_sessions accepts an explicit session calendar and inserts missing "
                            "per-symbol sessions without filling observations; subsequent per-symbol lags "
                            "then respect session gaps. Join derived features back using symbol/date keys.")
    if (prepared/'task/component_catalog.json').is_file():
        description += (" component_catalog.json lists the available optional transforms, native estimator "
                        "parameter defaults and fit signatures. Read the small catalog before reimplementing "
                        "a needed operation; existing components may be composed, edited or replaced.")
    evidence_path = prepared/'private_evaluator/evidence_context.json'
    evaluation_context = json.loads(evidence_path.read_text(encoding='utf8')) if evidence_path.is_file() else {}
    if evaluation_context and primary_metric != 'rank_ic':
        raise ValueError('paired units currently implement mean daily RankIC; prepare another adapter for return')
    return TaskContract(
        task_id="finance-alpha158-open-to-open", description=description,
        workspace_template=str((prepared / "task").resolve()),
        allowed_data_paths=["train.parquet", "test.parquet"] + (
            ["history.parquet"] if manifest.get("feature_mode") == "common_ohlcv" and
            (prepared / "task/history.parquet").is_file() else []) + (
            ["seed_factors.json"] if manifest.get("feature_mode") == "common_ohlcv" and
            (prepared / "task/seed_factors.json").is_file() else []) + (
            ['component_catalog.json'] if (prepared/'task/component_catalog.json').is_file() else []),
        solution_entrypoint="solution.py",
        run_command=[sys.executable, "solution.py"],
        private_evaluator_dir=str((prepared / "private_evaluator").resolve()),
        private_evaluation_command=[sys.executable, "evaluate.py"],
        required_outputs=["predictions.csv"], metric_name=primary_metric, maximize_metric=True,
        auxiliary_metric_names=(["rank_ic"] if primary_metric != "rank_ic" else [])
                               + ["ic", "rank_icir", "scored_dates", "unobserved_labels"]
                               + ([name for name in portfolio_metrics if name != primary_metric]
                                  if portfolio_feedback else []),
        allowed_dependencies=["numpy", "pandas", "sklearn", "scikit-learn", "lightgbm", "pyarrow", "scipy"],
        editable_paths=["solution.py"] + (["finance_components.py"] if optional_components else []),
        protected_paths=["train.parquet", "test.parquet", "history.parquet", "seed_factors.json",
                         "component_catalog.json", "metrics.json"],
        evaluation_context=evaluation_context,
    )


def runtime_manifest(prepared: Path, model: str, budget_seconds: int, max_iterations: int | None,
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
    if (prepared / "task" / "finance_components.py").is_file():
        paths.append(prepared / "task" / "finance_components.py")
    if (prepared/'task/component_catalog.json').is_file():
        paths.append(prepared/'task/component_catalog.json')
    if (prepared / "task" / "history.parquet").is_file():
        paths.append(prepared / "task" / "history.parquet")
    if (prepared / "task" / "seed_factors.json").is_file():
        paths.append(prepared / "task" / "seed_factors.json")
    for name in ("rank_eval.py", "portfolio_eval.py", "signal_rows.parquet", "portfolio_config.json", "evidence_context.json",
                 "score_predictions.py", "fixed_learner.json", "training_labels.npz"):
        path = prepared / "private_evaluator" / name
        if path.is_file():
            paths.append(path)
    sources = [root / "src" / "graphevolve" / name for name in
               ("agents.py", "budget.py", "clock.py", "coding_tools.py", "evidence.py", "execution.py", "llm.py", "orchestrator.py", "path_graph.py", "memory.py", "project.py", "workspace.py", "schemas.py", "research_actions.py")]
    sources.append(Path(__file__).resolve())
    if (prepared/'task/fixed_learner.json').is_file():
        paths.append(prepared/'task/fixed_learner.json')
        sources.append(Path(__file__).with_name('prepare_factor_task.py'))
    manifest = {"model": model, "framework_version": __version__, "seed": 42, "research_budget_seconds": budget_seconds,
            "primary_metric": primary_metric,
            "max_iterations": max_iterations, "python": sys.version.split()[0],
            "cpu_affinity": cpu_affinity,
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "lightgbm", "pyarrow")},
            "threads": {name: os.environ.get(name) for name in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "data_sha256": {str(path): sha256(path) for path in paths},
            "source_sha256": {path.name: sha256(path) for path in sources}}
    reference_path = Path(__file__).with_name('historical_reference.json')
    if reference_path.is_file():
        reference = json.loads(reference_path.read_text(encoding='utf8'))
        current_hashes = {Path(path).name: value for path, value in manifest['data_sha256'].items()}
        if (primary_metric == reference['metric']
                and all(current_hashes.get(name) == value for name, value in reference['data_sha256'].items())):
            manifest['historical_reference'] = reference
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://yuzapi.fun/v1")
    parser.add_argument("--api-key-env", default="GRAPHEVOLVE_LLM_API_KEY")
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    parser.add_argument("--budget-seconds", type=int, default=3600)
    parser.add_argument("--equivalent-tokens-per-minute", type=float, default=10000)
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Optional research-action limit; default uses the shared budget and Agent stop.")
    parser.add_argument("--cpu-affinity", nargs="+", type=int)
    parser.add_argument("--primary-metric", choices=["rank_ic", "net_total_return"], default="rank_ic")
    args = parser.parse_args()
    started = active_monotonic()
    configure_cpu_affinity(args.cpu_affinity)
    contract = make_contract(args.prepared, args.primary_metric)
    log = resolve_state_root(args.state_dir, args.project_id) / "projects" / args.project_id / "llm_calls.jsonl"
    role_effort = {role: args.reasoning_effort for role in (
        'ResearchActionArtifact', 'HypothesisArtifact', 'ResearchPlanArtifact', 'CandidateProposalArtifact', 'CandidateSelectionArtifact',
        'CodingToolTurn', 'ImplementationReviewArtifact', 'AssessmentArtifact')}
    llm = OpenAICompatibleLLM(args.model, args.api_key_env, args.base_url, log_path=log,
                              reasoning_effort_by_role=role_effort)
    llm.token_budget = TokenBudget(args.equivalent_tokens_per_minute)
    llm.resource_started = started
    llm.resource_limit_seconds = args.budget_seconds
    manifest_name = (f"resume_manifest_{time.time_ns()}.json" if args.session_id else "runtime_manifest.json")
    manifest = runtime_manifest(args.prepared, args.model, args.budget_seconds, args.max_iterations,
                                args.primary_metric)
    manifest['reasoning_effort_by_role'] = role_effort
    manifest['token_accounting'] = {
        'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'weights': {'uncached_input': 1.0, 'cached_input': 0.1, 'output': 3.0},
        'api_wait_excluded': True,
    }
    (log.parent / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    trail = GraphEvolve(args.state_dir, llm, project_id=args.project_id, session_id=args.session_id)
    startup_seconds = active_monotonic() - started
    remaining = max(0, int(args.budget_seconds - startup_seconds))
    if not remaining:
        raise TimeoutError("research budget exhausted during startup")
    try:
        results = trail.run_research(contract, remaining, args.max_iterations)
    finally:
        (log.parent / 'budget.json').write_text(json.dumps({
            'local_seconds': active_monotonic() - started - llm.api_wait_seconds,
            'api_wait_seconds': llm.api_wait_seconds,
            'limit_seconds': args.budget_seconds, 'tokens': llm.token_budget.snapshot(),
        }, indent=2), encoding='utf-8')
    print(json.dumps([{"iteration": result.iteration, "metric": result.run.metric if result.run else None,
                       "completed_research": result.completed_research} for result in results]), flush=True)


if __name__ == "__main__":
    main()
