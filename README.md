# GraphEvolve

**v0.46 · Graph-guided autonomous experimentation**

GraphEvolve lets an LLM propose a research question, choose an experiment,
write or patch its code, run an independent evaluator, and decide what to try
next. It preserves measured results and the best valid code version.

A task supplies data interfaces, permitted edits and evaluation rules. It does
not supply a predictor or a fixed list of algorithms. The same research loop
can work on text classification, tabular regression and other tasks with a
runnable evaluator.

## Research loop

    Task + graphs → Research action → Observed evidence → Next action

The research decision maker chooses one action at a time:

- **query** reads allowed files, referenced artifacts or directed graph paths.
- **probe** runs a scoped diagnostic, with optional coding and repair; a primary score is optional.
- **experiment** implements one selected candidate and calls the independent task evaluator.
- **adjust** revises project research guidance, advisory ranking weights or context retrieval, or pauses/reopens pending candidates.
- **stop** ends research and retains the best valid full evaluation.

Coding, implementation review and technical repair remain execution services.
The decision maker owns questions, candidate selection and interpretation of evidence;
it is not required to call separate planning and assessment roles in a fixed order.
Legacy custom providers retain the earlier round interface.

Probes preserve reusable code and scoped observations in both graphs. Only full
valid evaluations update the incumbent and score curve. A candidate may branch
from a probe or any earlier measured version in this project. Research and context
policies have immutable versions, and each action records its policy and actual
context. Task permissions, evaluator and budget accounting stay fixed.

The default stop conditions are the composite research budget and an explicit
Agent stop. An action limit is optional. API waiting is reported separately and
excluded; local execution and weighted token usage consume the budget.

## Two directed graphs

The **method graph** contains pending candidates and measured outcomes. Edges
record code lineage, candidate execution, explicit evidence sources and sparse
related-method links. Stable method signatures help avoid duplicate trials.

The **experience graph** connects experiment cards through parent versions,
explicit evidence references and relevant earlier conclusions. Retrieval follows
directed ancestors and nearby branches and reports the traversed edges to the
agents. Context is bounded instead of sending the entire experiment database.

A candidate can choose an earlier measured version as its code parent and
branch from it. Failed paths remain available as evidence. Graph priorities
combine LLM estimates with measured gain, cost and risk; the LLM makes the
final choice from a compact set of alternatives.

## Code and evaluation

Existing code is changed through exact text or symbol edits. Syntax, imports,
task interfaces and implementation review are checked before full execution.
Review feedback can request a code repair or a revision of an infeasible
candidate declaration. Technical failures are kept separately from measured
research conclusions.

Candidates use isolated Git worktrees. Private evaluation inputs stay outside
the generated-code workspace; outputs are copied to a temporary evaluation
directory. The local process runner is not a security sandbox: use a restricted
container or VM when running untrusted generated code.

Running programs are checked periodically rather than killed after an implicit
five-minute timeout. An execution monitor can request termination; the shared
research deadline and an explicitly configured hard timeout remain enforceable.

## Install

Python 3.11+ and Git are required.

```powershell
git clone https://github.com/CKTtari/GraphEvolve.git
cd GraphEvolve
python -m pip install -e ".[dev,benchmark]"
python -m graphevolve --version
```

An existing Conda environment can be used:

```powershell
conda run -n nlphw python -m pip install -e ".[dev,benchmark]"
conda run -n nlphw pytest
```

## Run a task

Place `GRAPHEVOLVE_LLM_API_KEY=your-key` in the repository-root `.env` file,
which Git ignores. GraphEvolve reads that project-local value before any
environment variable of the same name. Alternatively, set the dedicated
`GRAPHEVOLVE_LLM_API_KEY` process environment variable. An explicitly selected
`--api-key-env` uses that named environment variable instead. Model and endpoint
are launch-time settings; credentials are not saved in experiment artifacts.

```powershell
python -m graphevolve run --contract .\task_contract.json --project-root .\graphevolve_state --project-id example --model your-model --base-url https://your-endpoint/v1 --remaining-seconds 18000
```

The task contract declares `workspace_template`, allowed data and editable paths,
execution commands, required outputs, metric name and direction. For an
independent evaluator, also declare `private_evaluator_dir` and
`private_evaluation_command`. See the [benchmark adapters](benchmarks/README.md)
for complete contracts and preparation instructions.

Start each independent trial with a new `--project-id`. Its code, method pool
and experiment memory begin from the task interface without another project's
cards. Resume the same research with its existing `--project-id` and
`--session-id`; reusing a project with history without a session ID is rejected.

```powershell
python -m graphevolve dashboard --project-root .\graphevolve_state --project-id example --session-id SESSION_ID --output .\dashboard.html
python -m graphevolve pause --project-root .\graphevolve_state --project-id example --session-id SESSION_ID
python -m graphevolve rollback --project-root .\graphevolve_state --project-id example --variant-id VARIANT_ID
```

## Dashboard

The self-contained HTML dashboard shows both directed graphs, node and edge
details, candidate comparisons and the score for each research round. Nodes
can be dragged; the canvas supports pan and zoom. Colors are derived from
method-metadata similarity and are recomputed for the visible graph.

Each session exports its dashboard immediately and updates it during research.
The three MLE-bench runners start a localhost HTTP server and print its URL.
Pass `--no-dashboard-server` to disable it or `--stop-dashboard-server` to stop
it when research ends.

## Layout and versions

```text
src/graphevolve/       installable Python package
tests/                core regression tests
benchmarks/           task contracts, preparation, runners and independent evaluators
  RESULTS.md          current lightweight local evaluation
docs/                 design, paper plans, evolution log and experiment reports
main.tex              English ICML working manuscript
references.bib        manuscript bibliography
fig/                  paper diagrams, measured figure data and generation script
paper/                manuscript build script and provisional conference style
.graphevolve/         generated state beneath each chosen project root (not committed)
no-use/               local archive of superseded files (not committed)
```

`src/` separates the installable package from development files. One package
under it is intentional; modules group the agents, graphs, execution and storage.

The release number is defined once in `src/graphevolve/_version.py`. Package
metadata uses `0.46`; the CLI, dashboard and documentation display `v0.46`.

Older local `.methodtrail` stores are reopened in place when their project ID
is requested. New projects use `.graphevolve`. Saved experiment IDs and paths
are retained so previous results remain inspectable. Use `graphevolve` for
Python imports and CLI commands; the earlier package name has been retired.

## Results and design

The [current results](benchmarks/RESULTS.md) cover three selected MLE-bench Lite
tasks with the same LLM backbone. They are a lightweight local comparison,
with documented differences in run length and prior evidence, rather than
an official leaderboard result.

See [DESIGN.md](docs/DESIGN.md) for the implemented architecture and
[REFERENCES.md](docs/REFERENCES.md) for source references.

## Paper draft

The manuscript entry is [main.tex](main.tex). The [documentation index](docs/README.md)
links the current paper plan, measured development results and evolution history.
The working draft separates completed pilot measurements from planned evaluations.

On this workstation, rebuild figures, bibliography and the PDF from the repository root:

```powershell
./paper/build.ps1
```

The script uses the `nlphw` Conda interpreter and TeX Live. Its `-Python` and
`-TexBin` parameters support other installations. Intermediates stay under
`cache/paper_build/`; the preview is exported to `main.pdf`. Rebuilding does not
start experiments or call an API. See [the draft handoff](docs/论文初稿说明_2026-11-12.md)
for the argument, evidence sources and remaining experiments.
