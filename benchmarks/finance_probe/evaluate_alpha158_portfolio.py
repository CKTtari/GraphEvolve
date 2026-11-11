"""Private evaluator combining daily IC with the fixed Qlib round-trip portfolio."""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path


def main() -> None:
    config = json.loads(Path("portfolio_config.json").read_text(encoding="utf-8"))
    runpy.run_path("rank_eval.py", run_name="__main__")
    metric_path = Path(os.environ.get("GRAPHEVOLVE_METRIC_FILE", "metrics.json"))
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(config["python_paths"])
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(
        [sys.executable, "portfolio_eval.py", config["qlib_data"], "signal_rows.parquet",
         "predictions.csv", "portfolio_output", "--strategy", "roundtrip"],
        check=True, env=environment, capture_output=True, text=True,
    )
    portfolio = json.loads(Path("portfolio_output/portfolio_metrics.json").read_text(encoding="utf-8"))
    for key in ("net_total_return", "net_annualized_return", "max_drawdown",
                "excess_information_ratio", "mean_daily_turnover", "total_cost_fraction"):
        metrics[key] = portfolio[key]
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != '_evidence'}), flush=True)


if __name__ == "__main__":
    main()
