# Paper figures and measured data

- `architecture.tex` contains the vector TikZ method diagram used by `main.tex`.
- `data/pilot.json` contains the measured v0.46 trajectory and the archived s5 reference, including exact budgets and source IDs. It is a development pilot, not the planned multi-task main table.
- `generate.py` reads that JSON and produces `pilot_progress.pdf`, the PNG preview, and the comparison/token/time LaTeX table rows in `data/`. All plotted points and table values come from this snapshot.

From the repository root, use the project Conda environment:

```powershell
conda run -n nlphw python fig/generate.py
```

`--refresh-data` explicitly re-exports the snapshot from the locally preserved run and `benchmarks/finance_probe/historical_reference.json`. Rendering without that flag requires no runtime directory and does not start experiments or call an API.

`main.tex` is the manuscript entry. The figure and tables are rebuilt before compiling if their source JSON changes. Research plans and the paper handoff note live under `docs/`.
