"""Build the paper's measured pilot figures and tables from one data snapshot.

Run in the project's Conda environment from the repository root:
    python fig/generate.py --refresh-data
Subsequent rendering needs only the checked-in JSON, without runtime state:
    python fig/generate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "fig"
DATA = FIG / "data" / "pilot.json"
GRAPH = "finance-factors-v0.46-20261112-g39-3x"
SESSION = "ff82268a65f9477fb31274f6cbbdfd32"


def refresh() -> None:
    project = ROOT / "cache/finance_probe/graph_state/.graphevolve/projects" / GRAPH
    events = [json.loads(line) for line in (
        project / "sessions" / SESSION / "trajectory.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    rounds = [event["payload"] for event in events
              if event["kind"] == "iteration_finished"
              and event["payload"].get("completed_research", True)
              and event["payload"].get("metric") is not None]
    reference = json.loads((ROOT / "benchmarks/finance_probe/historical_reference.json")
                           .read_text(encoding="utf-8"))
    data = {
        "metric": "rank_ic",
        "task": "fixed_learner_factor_discovery",
        "note": "Development pilot; archived s5 is a selected historical reference.",
        "framework_version": "0.46",
        "project_id": GRAPH,
        "session_id": SESSION,
        "rounds": [{k: row[k] for k in ("iteration", "metric", "variant_id", "decision")}
                   for row in rounds],
        "graph_budget": json.loads((project / "budget.json").read_text(encoding="utf-8")),
        "reference": reference,
    }
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true")
    args = parser.parse_args()
    if args.refresh_data:
        refresh()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    rounds = data["rounds"]
    iterations = [row["iteration"] for row in rounds]
    metrics = [row["metric"] for row in rounds]
    best = []
    for metric in metrics:
        best.append(max(metric, best[-1]) if best else metric)
    reference = data["reference"]
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    figure, axis = plt.subplots(figsize=(6.8, 2.7), constrained_layout=True)
    axis.plot(iterations, metrics, "o-", color="#9babc2", markersize=4,
              linewidth=1.2, label="Evaluated method")
    axis.step(iterations, best, where="post", color="#245a89", linewidth=2,
              label="Best retained method")
    axis.axhline(reference["best_metric"], linestyle="--", color="#a76c26",
                 linewidth=1.4, label="Archived simple-agent best (s5)")
    axis.set(xlabel="Completed experiment", ylabel="Mean daily RankIC",
             xticks=iterations, xlim=(0.7, 11.3), ylim=(0.029, 0.073))
    axis.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    axis.legend(loc="upper left", bbox_to_anchor=(-0.015, 1.32), ncol=2,
                frameon=False, fontsize=9)
    figure.savefig(FIG / "pilot_progress.pdf", bbox_inches="tight")
    figure.savefig(FIG / "pilot_progress.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    graph = data["graph_budget"]
    ref_budget = reference["budget"]
    delta = (best[-1] / reference["best_metric"] - 1) * 100
    summary = (
        f"Archived simple Agent (s5) & {reference['best_metric']:.6f} & "
        f"{ref_budget['completed_rounds']} & {ref_budget['local_seconds']/60:.2f} & "
        f"{(ref_budget['local_seconds']+ref_budget['tokens']['equivalent_seconds'])/60:.2f} \\\\\n"
        f"GraphEvolve v0.46 & \\textbf{{{best[-1]:.6f}}} & {len(rounds)} & "
        f"{graph['local_seconds']/60:.2f} & "
        f"{(graph['local_seconds']+graph['tokens']['equivalent_seconds'])/60:.2f} \\\\\n"
    )
    (DATA.parent / "comparison.tex").write_text(
        "\\newcommand{\\PilotComparisonRows}{%\n" + summary + "}\n", encoding="utf-8")
    costs = []
    for name, budget in [("Archived simple Agent (s5)", ref_budget),
                         ("GraphEvolve v0.46", graph)]:
        tokens = budget["tokens"]
        inp, cached, output = (tokens[k] for k in
                               ("input_tokens", "cached_tokens", "output_tokens"))
        costs.append(f"{name} & {inp:,} & {cached:,} & {inp-cached:,} & "
                     f"{output:,} & {inp+output:,} & {tokens['equivalent_tokens']:,.1f} \\\\\n")
    (DATA.parent / "token_costs.tex").write_text(
        "\\newcommand{\\PilotTokenRows}{%\n" + "".join(costs) + "}\n", encoding="utf-8")
    times = []
    for name, budget in [("Archived simple Agent (s5)", ref_budget),
                         ("GraphEvolve v0.46", graph)]:
        local, api, token = budget["local_seconds"], budget["api_wait_seconds"], budget["tokens"]["equivalent_seconds"]
        times.append(f"{name} & {local:.3f} & {api:.3f} & {token:.3f} & "
                     f"{local+token:.3f} & {local+api:.3f} \\\\\n")
    (DATA.parent / "time_costs.tex").write_text(
        "\\newcommand{\\PilotTimeRows}{%\n" + "".join(times) + "}\n", encoding="utf-8")
    print(f"Rendered {len(rounds)} measured experiments; best={best[-1]:.12f}; "
          f"relative change against archived s5={delta:.6f}%")


if __name__ == "__main__":
    main()
