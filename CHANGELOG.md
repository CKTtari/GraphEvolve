# Changelog

## Unreleased

- Remove cross-project card imports and the `--prior-project-id` option.
- Require a fresh project for an independent trial and an existing session ID
  when explicitly resuming its research; reject implicit reuse of old history.
- Correct the historical evaluation report: the three v0.18 runs imported
  prior cards and do not satisfy the from-zero evaluation requirement.

## v0.18

- Use GraphEvolve consistently for the Python package, API, CLI and public docs.
- Define the release once for package metadata, CLI output and dashboard headings.
- Use `.graphevolve` for new projects and reopen older local stores in place.
- Keep task contracts, independent evaluators and the current three-task result
  report in the public tree; archive superseded reports and fixed predictors locally.
- Document local-evaluation scope, interrupted baseline and prior-evidence use.

Earlier `vN` labels identified local experiment series. They are retained only
in historical evidence and are not published release numbers.
