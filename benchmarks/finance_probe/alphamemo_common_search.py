"""Run AlphaMemo's native search on the aligned CSI300 training panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from alphamemo_alignment import aligned_targets, load_csi300_panel, load_settlement_open
from evaluator_feedback import evaluator_feedback
from run_alpha158 import runtime_manifest
from run_alphamemo_strict import StrictGenerator
from sspm.core.types import SearchEvent
from sspm.evaluation.formula_eval import FormulaEvaluator
from sspm.evaluation.synthetic import MarketData
from sspm.runner import RunConfig, _build_payload, _is_success, make_strategy
from sspm.seeds import default_seed_formulas

from graphevolve.budget import TokenBudget
from graphevolve.clock import active_monotonic


class FeedbackGenerator(StrictGenerator):
    """Add shared evaluator feedback to the native AlphaMemo prompt."""

    feedback: list[dict]

    def generate(self, request):
        if self.feedback:
            history = json.dumps(self.feedback[-5:], ensure_ascii=False)
            context = (request.context + "\n" if request.context else "") + (
                "Common evaluator facts for recent accepted factor archives: metrics and time-block means. "
                "Higher rank_ic is better; time-block differences can reveal conditional improvements. " + history
            )
            request = replace(request, context=context)
        return super().generate(request)


def training_market(prepared: Path, provider: Path) -> MarketData:
    rows = pd.read_parquet(prepared / "task/train.parquet", columns=["date", "symbol", "target"])
    calendar = pd.DatetimeIndex(pd.to_datetime((provider / "calendars/day.txt").read_text(
        encoding="utf-8").splitlines()))
    last = calendar.get_indexer([pd.Timestamp(rows.date.max())])[0]
    if last < 0 or last + 2 >= len(calendar):
        raise ValueError("provider lacks settlement sessions")
    first = pd.Timestamp(rows.date.min()) - pd.Timedelta(days=180)
    panel = load_csi300_panel(provider, str(first), str(calendar[last + 2]))
    labels = aligned_targets(panel, rows, load_settlement_open(panel, provider))
    reference = rows.target.to_numpy(float)
    if not np.allclose(labels, reference, atol=1e-6, rtol=0, equal_nan=True):
        raise ValueError("AlphaMemo training labels differ from the common task")
    final = panel.dates.searchsorted(pd.Timestamp(rows.date.max()), side="right")
    target = np.full((final, len(panel.instruments)), np.nan)
    date_idx = panel.dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.date)))
    sym_idx = pd.Index(panel.instruments).get_indexer(rows.symbol.astype(str))
    target[date_idx, sym_idx] = labels
    return MarketData(features={name: values[:final] for name, values in panel.features.items()}, target=target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("provider", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    parser.add_argument('--equivalent-tokens-per-minute', type=float, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-affinity", nargs="+", type=int)
    parser.add_argument("--reserve-seconds", type=int, default=300)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument('--reasoning-effort', choices=['low', 'high', 'max'], default='low')
    args = parser.parse_args()
    if args.cpu_affinity is not None:
        import psutil

        psutil.Process().cpu_affinity(args.cpu_affinity)
    args.output.mkdir(parents=True, exist_ok=False)
    start = active_monotonic()
    manifest = runtime_manifest(args.prepared, "deepseek-v4.1-flash", args.budget_seconds, 0)
    manifest["seed"] = args.seed
    manifest['api_request_timeout_seconds'] = 300
    manifest['reasoning_effort'] = args.reasoning_effort
    manifest['token_accounting'] = {
        'equivalent_tokens_per_minute': args.equivalent_tokens_per_minute,
        'weights': {'uncached_input': 1.0, 'cached_input': 0.1, 'output': 3.0},
        'api_wait_excluded': True,
    }
    for path in (Path(__file__), Path(__file__).with_name("alphamemo_alignment.py"),
                 Path(__file__).with_name("alphamemo_downstream.py"), Path(__file__).with_name("run_alphamemo_strict.py"),
                 Path(__file__).with_name('evaluator_feedback.py')):
        manifest["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "runtime_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    market = training_market(args.prepared, args.provider)
    config = RunConfig(strategy="alphamemo", evaluator="qlib", market="csi300", label_days=1,
                       seed=args.seed, generator="openai-compatible", model="deepseek-v4.1-flash",
                       base_url="https://yuzapi.fun/v1", api_key_env="GRAPHEVOLVE_LLM_API_KEY",
                       warmup=200, memory_weight=0.05, success_icir=0.02,
                       corr_threshold=0.70, motif_sample_size=4, random_motif_prob=0.35)
    generator = FeedbackGenerator(model=config.model, base_url=config.base_url,
                                  api_key_env=config.api_key_env, timeout=300)
    generator.feedback = []
    generator.reasoning_effort = args.reasoning_effort
    generator.trace_path = args.output / 'llm_calls.jsonl'
    generator.token_budget = TokenBudget(args.equivalent_tokens_per_minute)
    evaluator = FormulaEvaluator(market)
    strategy = make_strategy("alphamemo", generator, np.random.default_rng(args.seed), config)
    strategy.initialize(evaluator, default_seed_formulas())
    events, discovered = [], []
    pending_candidates = []
    remaining = lambda: args.budget_seconds - (active_monotonic() - start - getattr(generator, "api_wait_seconds", 0)) - generator.token_budget.seconds
    def check_resource_budget():
        if remaining() <= 0:
            raise TimeoutError('Local time plus token-equivalent budget exhausted')
    generator.check_resource_budget = check_resource_budget
    while remaining() > args.reserve_seconds and (args.max_candidates is None or len(events) < args.max_candidates):
        step = len(events)
        try:
            if not pending_candidates:
                # Preserve the released batch-wise parent rotation. Calling
                # propose(1) repeatedly always selects its first parent.
                pending_candidates = strategy.propose(10, step)
            candidate = pending_candidates.pop(0)
        except RuntimeError as exc:
            if "no fallback formula was used" not in str(exc):
                raise
            print(json.dumps({"event": "generation_unavailable", "step": step, "reason": str(exc)}), flush=True)
            continue
        except TimeoutError:
            break
        step += 1
        result = evaluator.evaluate(candidate.formula)
        success = _is_success(result, config)
        strategy.update(candidate, result, success, step)
        if success:
            evaluator.add_to_library(candidate.formula)
            discovered.append({"step": step, "formula": candidate.formula, "ic": result.ic,
                               "icir": result.icir, "ric": result.ric, "ricir": result.ricir,
                               "category": candidate.category, "motif": candidate.motif,
                               "parent_id": candidate.parent_id})
        events.append(SearchEvent(step, strategy.name, candidate, result, success, len(discovered)))
        payload = _build_payload(config, strategy, discovered, events)
        payload["config"]["budget"] = None
        payload["summary"]["budget"] = len(events)
        payload["budget_accounting"] = {"local_seconds": args.budget_seconds - remaining() - generator.token_budget.seconds,
                                        "token_budget": generator.token_budget.snapshot(),
                                        "api_wait_seconds": getattr(generator, "api_wait_seconds", 0),
                                        "budget_seconds": args.budget_seconds, "mode": "local_plus_token_equivalent"}
        temporary = args.output / "search.json.tmp"
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(args.output / "search.json")
        print(json.dumps({"step": step, "success": success, "remaining": round(remaining(), 1)}), flush=True)
        if success and remaining() > args.reserve_seconds:
            run_dir = args.output / "checkpoints" / f"step-{step:04d}"
            try:
                result = subprocess.run([sys.executable, str(Path(__file__).with_name("alphamemo_downstream.py")),
                                     str(args.prepared), str(args.provider), str(args.output / "search.json"),
                                     str(run_dir), "--seed", str(args.seed), "--threads", "4"],
                                    timeout=max(1, remaining() - args.reserve_seconds), check=False)
            except subprocess.TimeoutExpired:
                print(json.dumps({'event': 'budget_exhausted', 'stage': 'downstream', 'step': step}), flush=True)
                break
            if result.returncode:
                raise RuntimeError(f"checkpoint downstream evaluation exited {result.returncode}")
            metrics = json.loads((run_dir / ".graphevolve.private.metrics.json").read_text(encoding="utf-8"))
            generator.feedback.append({"step": step, "formula": candidate.formula,
                                       "rank_ic": metrics["rank_ic"], **evaluator_feedback(metrics)})
            (args.output / "feedback.json").write_text(json.dumps(generator.feedback, indent=2), encoding="utf-8")
    if not events:
        raise RuntimeError("No model-generated factors were evaluated before the budget ended")
    if not discovered:
        print("No discovered factors met the native acceptance rules; no score was fabricated.", flush=True)
        return
    if generator.feedback:
        best = max(generator.feedback, key=lambda row: row["rank_ic"])
        shutil.copytree(args.output / "checkpoints" / f"step-{best['step']:04d}", args.output / "downstream")
        (args.output / "budget.json").write_text(json.dumps({"local_seconds": args.budget_seconds - remaining() - generator.token_budget.seconds,
            'token_budget': generator.token_budget.snapshot(),
            "api_wait_seconds": getattr(generator, "api_wait_seconds", 0), "best_step": best["step"],
            "best_rank_ic": best["rank_ic"]}, indent=2), encoding="utf-8")
        return
    remaining_before = remaining()
    if remaining_before <= 0:
        raise TimeoutError("No local budget remains for downstream training and evaluation")
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("alphamemo_downstream.py")),
                             str(args.prepared), str(args.provider), str(args.output / "search.json"),
                             str(args.output / "downstream"), "--seed", str(args.seed), "--threads", "4"],
                            timeout=remaining_before, check=False)
    (args.output / "budget.json").write_text(json.dumps({"local_seconds": args.budget_seconds - remaining(),
        "api_wait_seconds": getattr(generator, "api_wait_seconds", 0), "downstream_return_code": result.returncode},
        indent=2), encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"downstream training/evaluation exited {result.returncode}")


if __name__ == "__main__":
    main()
