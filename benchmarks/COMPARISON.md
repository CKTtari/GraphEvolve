# Planned two-hour local comparison

The next comparison uses [comparison_5h.json](comparison_5h.json) for both
MLEvolve and GraphEvolve. Preparing this profile does **not** start experiments.
The earlier scores in [RESULTS.md](RESULTS.md) remain historical references;
they are not results from this protocol.

| Setting | Both systems |
| --- | --- |
| Main budget | 7,200 seconds (2 hours) per task per system |
| Backbone / endpoint | `deepseek-v4.1-flash`, same OpenAI-compatible endpoint |
| Public inputs | Identical prepared CSV files, SHA-256 checked before execution |
| Resources | CPU-only, logical CPUs 0 and 1, two library threads |
| Search execution | One experiment at a time; run systems sequentially |
| Seed | 42, passed to the controller and requested for generated code |
| Initial evidence | Fresh state; no old projects, prior cards or fixed predictors |
| Online memory | Each system's own memory enabled, initially empty |
| Count ceiling | 500 steps / research rounds as a safety ceiling |

Elapsed wall time starts when the trial subprocess is launched. Imports,
memory initialization, planning, code generation, review, repair and experiment
execution all consume that time. At the deadline the wrapper stops the trial
process tree and preserves existing checkpoints and logs. Incomplete work
after the deadline is not an additional scored experiment. Shutdown can add
a few seconds to the reported wall time, but does not start new work.

Steps and research rounds have different meanings: MLEvolve can count a debug
step, whereas GraphEvolve keeps repair inside the same research round. The
count ceiling is therefore not claimed to match the number of evaluations.
An explicit agent stop or the safety ceiling can finish a run earlier; report
the reason, elapsed time and completed valid evaluations rather than describing
that run as five hours of search.

The local MLEvolve `time_limit` influences selection but does not enforce a
global deadline. The wrapper applies the same deadline to both systems. Its
native cross-branch fusion window is scaled with the total time budget, keeping
the original proportions: 6–10 hours of a 12-hour run becomes 1–1.667 hours
of a 2-hour run. Other native search decisions remain in the baseline.

MLEvolve's memory embedding model must already be cached locally. Trials use
offline Hugging Face loading and fail if online memory cannot initialize;
they do not silently fall back to memory-disabled runs. Prepare dependencies
and model files before starting the trial. The API key remains in
`LLM_API_KEY`; neither plans nor override files contain its value.

## Prepare without running

From the repository root:

```powershell
conda run -n nlphw python benchmarks/comparison.py prepare --output benchmarks/runs/aligned_5h_20261013
```

This writes six plans: three tasks × two systems. It does not create research
projects, call the LLM, load embedding models, start servers or run predictors.
Existing batches are never overwritten. To inspect one plan:

```powershell
conda run -n nlphw python benchmarks/comparison.py run benchmarks/runs/aligned_5h_20261013/spooky-mlevolve.json
```

Inspection is also offline. Actual execution requires explicitly adding
`--execute` to the inspection command; omit that flag while preparing.

## Reporting

Use each task's existing independent evaluator to score retained predictions.
Record the profile, actual wall time, termination reason, valid evaluations
and failures. Report loss and AUC separately; any normalized average must state
its formula. The six plans are configuration, not new measurements.

This aligns time, resources, inputs and initial evidence. It preserves the
systems' native feedback mechanisms: GraphEvolve receives independent scores
during search, whereas MLEvolve primarily searches using generated validation
scores. A claim isolating the graph design would need a separate experiment
that also aligns those feedback and checkpoint-selection protocols.
