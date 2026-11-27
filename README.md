# GraphEvolve

GraphEvolve is an autonomous experimentation system for research tasks with executable feedback. An LLM proposes and compares research actions, implements selected ideas, evaluates results, and uses accumulated evidence to guide subsequent experiments. The system supports continual financial prediction and general machine-learning tasks.

## How it works

- A task contract defines data interfaces, editable files, execution commands, and an independent evaluation metric.
- A research agent chooses between investigating context, running a diagnostic, implementing an experiment, revisiting a previous version, and handing off a selected solution.
- Coding and review agents implement changes in isolated Git worktrees and use execution feedback to repair technical failures.
- A method graph tracks candidates, code lineage and related approaches; an experience graph links experimental evidence, conclusions and their sources.
- A self-contained dashboard displays research actions, graph relationships, score histories and running status.

The financial research runner replays market data chronologically. It makes matured feedback available at research checkpoints and supports retaining or refitting a model, evaluating existing versions, and developing new factors or prediction methods. The researcher can use the provided components or implement its own training and prediction functions.

## Installation

Python 3.11 or later and Git are required.

```bash
git clone https://github.com/CKTtari/GraphEvolve.git
cd GraphEvolve
python -m pip install -e ".[dev,benchmark]"
```

For the financial research scripts, install the additional dependencies:

```bash
python -m pip install lightgbm pyarrow
```

Configure an OpenAI-compatible provider with a project-local `.env` file:

```dotenv
GRAPHEVOLVE_LLM_API_KEY=your-api-key
GRAPHEVOLVE_LLM_MODEL=your-model
GRAPHEVOLVE_LLM_BASE_URL=https://your-provider.example/v1
```

The `.env` file remains local. Alternatively, set `GRAPHEVOLVE_LLM_API_KEY` as an environment variable.

## Run an experiment

Create a task contract describing the workspace, permitted edits, execution command, evaluator, outputs and metric. Then run:

```bash
python -m graphevolve run --contract task_contract.json --project-root graphevolve_state --project-id my-research --model your-model --base-url https://your-provider.example/v1 --remaining-seconds 3600
```

Use a distinct project ID for each independent study. A session's dashboard and research artifacts are saved under its project directory. Export a dashboard with:

```bash
python -m graphevolve dashboard --project-root graphevolve_state --project-id my-research --session-id SESSION_ID --output dashboard.html
```

## Continual financial research

Prepare a chronological data stream from a Qlib provider and a prepared task configuration, then start an independent project:

```bash
python benchmarks/finance_probe/run_continual_finance.py prepare PROVIDER_DIR PREPARED_TASK STREAM_DIR --market csi500 --start 2024-07-01 --end 2024-12-31
python benchmarks/finance_probe/run_continual_finance.py run STREAM_DIR OUTPUT_DIR --method graphevolve --state-dir graphevolve_state --project-id finance-research --model your-model --base-url https://your-provider.example/v1 --budget-seconds 3600 --evaluation-budget-seconds 3600
```

The stream contains market observations and label-maturity dates. Research time, evaluation time, API waiting and token usage are recorded separately. See `python benchmarks/finance_probe/run_continual_finance.py --help` and the preparation scripts in `benchmarks/finance_probe/` for available inputs and options.

## Development

```bash
python -m pytest
```

Generated code runs as a local process; use an appropriately restricted execution environment for untrusted tasks. Experiment data, credentials and generated workspaces belong in local storage.
