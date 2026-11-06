# Financial data feasibility check

This is a local data audit, not a benchmark or an approved evaluation dataset.
Data stays in the git-ignored `cache/finance_probe/` directory.

On 2026-11-03 we downloaded the community Qlib-format release `2026-11-02`
from `chenditc/investment_data`, along with its manifest. The 570,316,890-byte
archive matched its published SHA-256. The source calendar runs from 2000-01-04
through 2026-11-02. In the CSI 300 membership file, 949 distinct securities
appear historically. The file contains 298 entries on 2009-12-29 through
2009-12-31; all other days in the 2008-2025 calendar audit have 300 entries.

An independently downloaded CSI Index official constituents spreadsheet for
2026-11-02 contains 300 securities. Compared with the community membership for
that date, the community file contains `601059` instead of the official
`002294`. Do not silently repair historical intervals or use this as an exact
official constituent universe until its history is independently checked.
Keep the original files and exclude discrepant data or explicitly label any
reconstructed universe, according to a fixed evaluation protocol.

The `close` file is missing for one historical membership symbol (`SHT00018`).
Among membership-day observations in 2008-2025, 2.2726% lack finite close
values; this includes possible suspension or source-data gaps, and must not be
treated as definitively missing prices without investigating their cause.

A separate 2020-2022 local arithmetic smoke test computed a simple trailing
five-session price change against next-session returns: 728 daily cross-sectional
correlations, mean -0.027790, mean 299.4 usable securities. This is an
illustrative input/output test, not an investable strategy, a baseline, or a
benchmark score. Price-adjustment conventions and publication-time alignment
must be defined before using this for research.

Qlib 0.9.7 was installed into a local cache target without changing the conda
environment, along with local-only dependencies. `qlib.init` and `D.features`
successfully read five SH600000 close/volume rows for 2022-01-04 to 2022-01-10.
This verifies data access, not the full Qlib backtest or RD-Agent environment.

Audit the archived dataset and official snapshot (the spreadsheet requires
`xlrd`):

```powershell
$env:PYTHONPATH = (Resolve-Path cache/finance_probe/qlib_deps).Path
E:\.conda\nlphw\python.exe benchmarks/finance_probe/audit_data.py `
  cache/finance_probe/qlib_bin `
  --official-xls cache/finance_probe/csi300_csindex_latest.xls --smoke
```

Sources: <https://github.com/chenditc/investment_data> and
<https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/000300cons.xls>.
The latter is a current snapshot, so preserve the downloaded file before it is
replaced by a later publication.

## Retrospective prediction pilot

`prepare_pilot.py` creates 2021–2023 training and 2024 validation rows in an
ignored local directory. `baseline_pilot.py` compares simple static prediction
baselines. `evaluate_rank_ic.py` independently checks ordered predictions and
computes mean daily rank IC. This is an engineering pilot, not an RSI baseline,
trading backtest, new financial discovery or independent holdout. The community
universe and adjusted prices have the source limitations above.

```powershell
conda run -n nlphw python benchmarks/finance_probe/prepare_pilot.py cache/finance_probe/qlib_bin cache/finance_probe/pilot_v01
conda run -n nlphw python benchmarks/finance_probe/baseline_pilot.py cache/finance_probe/pilot_v01
conda run -n nlphw python benchmarks/finance_probe/make_pilot_task.py cache/finance_probe/pilot_v01 cache/finance_probe/pilot_task_v01
conda run -n nlphw python benchmarks/finance_probe/run_pilot.py cache/finance_probe/pilot_task_v01 --state-dir cache/finance_probe/state_example --project-id finance-example --budget-seconds 600 --max-iterations 1
```

The search evaluator's labels stay out of the copied public workspace and the
search agent receives its score. This is process isolation, not a security
sandbox; the 2024 search score is not a final untouched test. No trading or
execution costs are represented. Never use this setup as evidence of returns.
