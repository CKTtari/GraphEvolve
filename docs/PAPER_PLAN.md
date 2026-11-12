# GraphEvolve paper plan · draft v0.1

Current planning entry (2026-11-12): [ICML 2027 research and writing plan v0.2](ICML2027研究与写作计划_v0.2.md). The material below preserves the earlier plan and its historical implementation status; it does not override the updated financial scope, resource protocol or no-new-simple-agent policy.

Status: working research plan, 2026-11-02. Target: ICML research track; the
official submission dates must be verified. This document distinguishes the
implemented system from proposed experiments and unverified hypotheses.

## Problem and claim to test

Given a task contract and a finite wall-clock budget, an autonomous research
agent must select, implement and evaluate experiments over many dependent
iterations, starting with no imported experimental history. How should it
organize and retrieve experiment alternatives and their evidence so that it
can deepen promising directions, revisit past versions and avoid repeating
unproductive experiments?

Hypothesis, not yet an empirical finding: representing method lineage and
evidence provenance separately enables better experiment decisions than a
linear history under matched inputs, model, runtime and context budget.
The paper concerns artifact-level improvement, not self-modification of the
orchestration kernel or a guarantee of scientific discovery.

## Method: current implementation

The method graph stores proposed candidates, measured outcomes, code-parent
lineage, execution and sparse relations among methods. The experience graph
stores experiment cards and directed lineage/evidence links, along with
questions, changes, metrics and conclusions. The controller retrieves the
active lineage and related alternatives, traces experience graph ancestors
and branches, and supplements retrieval with lexical matching. An LLM sees a
bounded context and chooses one experiment; program scores are decision aids.
The coding agent edits the chosen parent, the reviewer checks implementation
against the declared change, execution and assessment update the graphs, and
the best valid checkpoint is retained. Technical repair is separate from
research rounds. Each independent project starts from an empty history.

Auxiliary mechanisms (repair, review, monitoring and dashboard) support
reliability; they are not claimed as the principal novelty. NetworkX is an
implementation library, not the research contribution. The current graph
signals and prompt policies require controlled ablations before attribution.

## Narrative and related work

Long experimental histories contain alternatives, failures and conclusions
that do not fit a single recent trajectory. Separate executable method paths
from the provenance of measured findings; test whether using both improves
choice and budget efficiency. Contrast explicitly with MLEvolve's search
graph and memory, AIDE's search, MLE-STAR's targeted refinement, and
DS-Agent's case retrieval. A graph-shaped visualization or LLM-declared
evidence is not proof of novelty, causality or correct decision use.

## Experiments: planned, not run

- Internal pilot: one seed, one verified 4.1 Flash backbone, two-hour budget.
  Spooky, NOMAD CSV-only, UCI credit default, and a prepared financial
  time-series task; data readiness and compute must be verified first.
- Main comparisons: GraphEvolve, MLEvolve and AIDE, matched task input,
  feedback, backbone, resource limits and wall-clock time, all cold-start.
- Core ablations: complete, method graph only, experience graph only,
  chronological history. Keep candidate and evidence contents, context token
  limits, coding/review loop and measurement protocol as comparable as possible;
  where graph access cannot be removed without changing information, report it.
  Optionally randomize provenance edges while preserving nodes.
- Pilot count: 4 tasks x (3 systems + 3 additional ablations) = 24 runs,
  plus an initial protocol smoke run = 25. Failure/retries are recorded.
  One seed is for internal debugging, not a statistical claim.
- Paper stage: add a second verified backbone, independent seeds and broader
  tasks, including an official MLE-bench Lite setup if resources allow. Determine
  final number after the pilot; do not present 1-seed results as robust.

## Measurement and safeguards

Training and search-validation data are separate from a final untouched test;
agents select checkpoints only using search validation. Both baselines receive
equivalent feedback, including validation opportunity and evaluation cost.
For financial time series use chronological splits, feature availability at
prediction time, fixed test window and explicit transaction costs if backtesting.
Report each task's metric separately, valid output rate, score versus elapsed
time, LLM calls/tokens, costs, execution/review/repair time, effective rounds,
duplicate proposals, recoveries, and graph-edge use. Report total attempts and
failures. Preserve raw logs, model/provider identity, seed and exact code version.

Performance target: average wall time below 30 minutes for a complete
task/configuration run, measured separately from the two-hour safety cap. In the
defined pilot, including LLM, execution and repair. This is a goal to measure,
not a per-experiment timeout or guarantee; healthy long-running programs may
continue within the shared budget. Parallelize independent, resource-bounded
validation when it does not compromise measurements; do not run multiple
research candidates per round. Cache only when source,
data, seed and protocol identity guarantee equivalent behavior, never cache
stochastic LLM decisions or results across independent projects.

## Known limitations and release history

Historical v0.18 scores used earlier projects' cards and unmatched baseline
budgets; the 4.52% summary is not a cold-start fair result. The current local
five-hour comparison wrapper still gives the systems different search feedback
and is not a paper-ready benchmark. The seed passed to generated code is not
currently guaranteed. The model endpoint and exact model ID need verification.
Do not represent the pilot as official MLE-bench leaderboard performance.

v0.1 (2026-11-02): establish the problem, hypotheses, current mechanisms,
controlled comparisons, financial scope and outstanding measurement gaps.

Internal pilot backbone: `deepseek-v4.1-flash`, as listed by the configured
OpenAI-compatible endpoint. Availability and name do not independently verify
the model provider or model weights. Use the same endpoint and identifier for
every arm; independently document model identity before publication.

Pilot started 2026-11-02 and stopped at user request before the first
completed research round: Spooky project `icml-spooky-coldstart-20261102`,
session `a84f0495e08249b19ce53ccd0aa12e86`, 5-hour budget, 20-round limit.
The former private holdout is used as search validation; a stratified 10% of
the former public training data was reserved separately for final evaluation,
leaving 15,858 training and 1,763 final-test rows. It is a new local split,
not the official leaderboard protocol. This is an engineering pilot, not a
fair baseline comparison. The runtime uses a new, empty project and has no
prior cards. Round timing and final-test generalization are not yet measured.

On 2026-11-02 the user set a 2-hour total budget per configuration/task.
The 30-minute target means total wall time for a full configuration/task,
not merely one research round; it is an optimization goal, not a termination
rule. Current 2-hour profile has no token cap, only token usage logging when
the provider supplies usage; match limits for external baselines when supported.

## Historical timing investigation

The local Spooky `llm_calls_v18.jsonl` contains 220 calls across research and
technical operations: code planning 46 calls / 2,995 s; assessment 40 / 1,705 s;
implementation review 41 / 1,511 s; hypothesis 20 / 1,498 s; candidate proposal
24 / 1,422 s; candidate selection 24 / 960 s. These are summed provider call
durations in a shared log, not verified single-session wall times; they identify
where to instrument, not causal speedups. Another earlier shared log contains
30,256 s of code-plan call duration, so sleep/resume and timeout anomalies must
be distinguished from normal latency. For the next run collect session-scoped
phase timings, user-visible round wall time, and exact model attribution.

Implementation change on 2026-11-02: repository scanning now prunes ignored
directories before traversal. This prevents walking large run/archive trees;
its impact on a full research round has not yet been measured. No claim that
the 30-minute target has been achieved is supported yet.
