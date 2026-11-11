"""Train a downstream model from an AlphaMemo factor archive and score the common task."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from alphamemo_alignment import load_csi300_panel
from lightgbm import LGBMRegressor
from run_alpha158 import make_contract

from graphevolve.execution import Executor


def factor_matrix(panel, rows: pd.DataFrame, formulas: list[str]) -> np.ndarray:
    from sspm.core.operators import evaluate_formula

    dates = panel.dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.date)))
    symbols = pd.Index(panel.instruments).get_indexer(rows.symbol.astype(str))
    if (dates < 0).any() or (symbols < 0).any():
        raise ValueError("data rows do not match the panel")
    if not panel.active[dates, symbols].all():
        raise ValueError("row outside signal-date universe")
    if not formulas:
        raise ValueError("no factors provided")
    result = np.empty((len(rows), len(formulas)), dtype=np.float32)
    for i, formula in enumerate(formulas):
        values = evaluate_formula(formula, panel.features)
        result[:, i] = values[dates, symbols]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("provider", type=Path)
    parser.add_argument("factor_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-seeds", action="store_true")
    parser.add_argument("--max-factors", type=int, default=50)
    args = parser.parse_args()
    archive = json.loads(args.factor_archive.read_text(encoding="utf-8"))
    if not archive.get("discovered"):
        raise ValueError("factor archive contains no discovered factors; refusing an implicit fallback")
    from sspm.seeds import default_seed_formulas

    ranked = sorted(archive["discovered"],
                    key=lambda row: (abs(float(row["icir"])), abs(float(row["ic"]))), reverse=True)
    formulas = list(dict.fromkeys((default_seed_formulas() if args.include_seeds else []) +
                                  [row["formula"] for row in ranked]))[:args.max_factors]
    train = pd.read_parquet(args.prepared / "task/train.parquet", columns=["date", "symbol", "target"])
    test = pd.read_parquet(args.prepared / "task/test.parquet", columns=["id", "date", "symbol"])
    start = pd.Timestamp(min(train.date.min(), test.date.min())) - pd.Timedelta(days=180)
    panel = load_csi300_panel(args.provider, str(start), str(max(train.date.max(), test.date.max())))
    xtrain, xtest = factor_matrix(panel, train, formulas), factor_matrix(panel, test, formulas)
    args.output.mkdir(parents=True, exist_ok=False)
    contract = make_contract(args.prepared)
    if contract.required_outputs == ['factor_features.npz']:
        np.savez(args.output/'factor_features.npz', train_values=xtrain, test_values=xtest,
                 train_row_ids=np.arange(len(train)), test_ids=test.id.to_numpy(dtype=str))
    else:
        groups = train.groupby("date").target
        target = (train.target - groups.transform("mean")) / groups.transform("std")
        valid = np.isfinite(target)
        model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              max_depth=8, subsample=0.9, colsample_bytree=0.9,
                              random_state=args.seed, n_jobs=args.threads, verbosity=-1)
        model.fit(xtrain[valid], target[valid])
        prediction = model.predict(xtest)
        if len(prediction) != len(test) or not np.isfinite(prediction).all():
            raise ValueError("model produced invalid predictions")
        pd.DataFrame({"id": test.id, "score": prediction}).to_csv(args.output / "predictions.csv", index=False)
    (args.output / "factors.json").write_text(json.dumps(formulas, ensure_ascii=False, indent=2), encoding="utf-8")
    code, timed_out, _, error, metric_file = Executor()._run_private_evaluation(
        args.output.resolve(), contract, os.environ.copy())
    if code != 0 or timed_out:
        raise RuntimeError(f"independent evaluation failed: {error[-1500:]}")
    metrics = json.loads(metric_file.read_text(encoding="utf-8"))
    print(json.dumps({"factor_count": len(formulas), "test_rows": len(test), "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
