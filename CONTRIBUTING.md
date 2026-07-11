# Contributing

This repository is the submission record for a dissertation project. Changes
to reported workflows must preserve the numerical definitions, data splits,
interpolation choices, extraction rules, and figure inputs documented in
`docs/PIPELINES.md`.

## Development setup

Create the locked environment with:

```bash
uv sync --extra dev --frozen
```

Run the repository-level checks before proposing a change:

```bash
uv run ruff check src/qnm_ringdown tests
uv run ruff format --check src/qnm_ringdown tests
uv run pytest
```

The full scientific workflows require GPUs and, for the neural operators,
large generated datasets and checkpoints. They are intentionally not run in
continuous integration. Use the corresponding notebook and retain its run
manifest, environment record, metrics, and figures when validating a
scientific change.

## Scientific-change checklist

- State whether the change is orchestration, presentation, or numerical.
- Name every affected report table or figure using `docs/FIGURE_MAP.md`.
- Do not replace a historical estimator or interpolation convention silently.
- Record any newly generated dataset or checkpoint in `artifacts/manifest.yaml`.
- Store strict JSON (`null`, never `NaN` or `Infinity`) for machine-readable results.
- Keep generated large files outside Git unless the generated-data map
  explicitly marks them as tracked.

Refactors of the numerical kernels should be submitted separately from
reproducibility or documentation changes so that scientific equivalence can be
reviewed independently.
