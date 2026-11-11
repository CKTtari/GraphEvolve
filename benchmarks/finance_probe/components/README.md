# Optional finance research components

`finance_components.py` is a collection of small, independent primitives. It
does not choose a predictor, a task, a seed, an evaluator or a trading policy.
Agents may import, combine, edit or replace components when a task contract
allows it. NumPy/pandas and model-specific packages must be available.

For the Alpha158 adapter, run `python benchmarks/finance_probe/prepare_optional_components.py
PREPARED NEW_PREPARED`. The adapter detects the file, makes it editable and
discloses it equally to both agents. The new output is a separate task copy;
the private evaluator remains independent. Do not add it to an existing
comparison halfway through a run.

`chronological_split` requires an explicit gap in observed sessions. The task
author remains responsible for setting the gap according to label availability;
the function does not infer a market calendar or financial reporting lag.
The module offers individual regression constructors rather than a complete
strategy and intentionally makes no default selection.

The prepared task also contains `component_catalog.json`, an on-demand reference
of signatures, behavior, native model parameter defaults and `fit` arguments.
It is readable and protected; the implementation module remains editable.
Constructors forward all keyword arguments unchanged. Agents can use native
`fit`, `predict`, `get_params` and `set_params`, including callbacks and ranking
query groups, or implement another model directly in `solution.py`.

- `align_trading_sessions` inserts missing market sessions without filling them.
  `session_lag` and `session_rolling` operate on that returned grid, preserve its
  index and require explicit windows, periods and missing-observation policy.
- `cross_sectional_normalize` supports per-date ranks or zscores, optional
  same-date quantile clipping and explicit degrees of freedom. It does not
  impute values or normalize using future dates.
- `ranking_relevance` produces integer, tied relevance grades for training a
  native `lightgbm_ranker`. The caller chooses grades and gains and passes the
  same filtered, date-sorted rows to features, labels and query groups.

No feature list, window search grid, model combination or tuned parameter set
is selected by this library. Those choices remain research decisions. To
refresh an existing paired-evidence task into a new independent task, use
`prepare_evidence_task.py SOURCE NEW_TARGET --refresh-components`.
