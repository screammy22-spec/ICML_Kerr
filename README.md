# Hybrid Fourier Neural Operators for Black-Hole Ringdown

Code and numerical results for the dissertation *Hybrid Fourier Neural
Operators for Time-Domain Black-Hole Perturbations and Quasinormal Mode
Extraction* ([report](report/report.pdf),
[executive summary](report/executive_summary.pdf)).

The repository contains four workflows reported in the dissertation:

1. controlled PINN reproductions of the Schwarzschild `ell=2` Zerilli and
   Regge–Wheeler calculations;
2. an enhanced Zerilli PINN using residual-greedy sampling and extended
   L-BFGS optimisation;
3. a Schwarzschild hybrid Fourier neural operator (hFNO) trained across
   `(M, x0, sigma)`;
4. a Kerr hFNO for the complex hyperboloidal radial Teukolsky field, trained
   across `(a/M, r0, w)` for `(ell, m) = (4, 2)`.

The `qnm_ringdown` package provides a reproducible command-line interface to
the numerical implementations used in the report. It keeps the configurations,
interpolation conventions, estimator choices and output locations explicit
without changing the underlying scientific solvers.

## Submission entry points

Each notebook runs one complete, versioned workflow and can save its fields,
checkpoint, logs, metrics, figures and run metadata to Google Drive.

| Workflow | Colab notebook | Command |
|---|---|---|
| PINN reproduction: both potentials | [01_pinn_reproduction.ipynb](notebooks/01_pinn_reproduction.ipynb) | `qnm-ringdown reproduction` |
| Enhanced Zerilli PINN | [02_enhanced_pinn.ipynb](notebooks/02_enhanced_pinn.ipynb) | `qnm-ringdown enhanced-pinn` |
| Schwarzschild hFNO | [03_schwarzschild_hfno.ipynb](notebooks/03_schwarzschild_hfno.ipynb) | `qnm-ringdown schwarzschild-hfno` |
| Kerr hFNO | [04_kerr_hfno.ipynb](notebooks/04_kerr_hfno.ipynb) | `qnm-ringdown kerr-hfno` |

Every workflow supports three modes:

- `train`: rebuild data where applicable, train, evaluate, extract QNMs and
  regenerate the report figures;
- `reported`: load a previously saved run and repeat downstream evaluation and
  plotting;
- `smoke`: run a reduced end-to-end interface check whose outputs are not used
  as reportable results.

Inspect a workflow before executing it:

```bash
qnm-ringdown schwarzschild-hfno --mode train --stage all --dry-run
qnm-ringdown kerr-hfno --mode train --stage all --dry-run
```

The complete command graphs, configuration identities and outputs are
documented in [PIPELINES.md](docs/PIPELINES.md). Report figures and tables are
mapped to their generators and inputs in [FIGURE_MAP.md](docs/FIGURE_MAP.md).

## Installation and verification

The submission environment uses Python 3.11. Direct dependencies are declared
in `pyproject.toml`; the complete resolution is frozen in `uv.lock`.

```bash
git clone https://github.com/ScreaM835/QNM_Project_Fresh.git
cd QNM_Project_Fresh
uv sync --extra dev --frozen
uv run qnm-ringdown verify-results
uv run pytest
```

The `verify-results` command compares 24 report values with the versioned
reference ledger in `results/reference/v1.0.0/expected_metrics.json`. This is a
lightweight consistency check for the supplied results. A pip compatibility
entry point is also available through `pip install -r requirements.txt`.

Full training requires a CUDA runtime; corpus construction also requires
substantial CPU time, RAM and storage. Configuration-derived workloads and
available timing records are summarised in
[COMPUTE_REQUIREMENTS.md](docs/COMPUTE_REQUIREMENTS.md).

## Reported numerical results

Field errors below are relative `L2` errors against the named fine
finite-difference reference. QNM errors are relative errors against the Leaver
frequency or damping time.

| Calculation | Numerical-prior field error | Model field error | Fundamental-frequency error |
|---|---:|---:|---:|
| Reproduction PINN, Zerilli | — | `2.61%` | `1.04%` in the report (`1.045441%` stored; M2, retrospective) |
| Reproduction PINN, Regge–Wheeler | — | `2.67%` | `0.56%` (M1, retrospective) |
| Enhanced Zerilli PINN | — | `0.58%` | `0.029%` (M4, retrospective) |
| Schwarzschild hFNO, 100 cases | `13.39%` mean | `1.85%` mean | `0.152%` median (M4) |
| Kerr hFNO, 128 cases | `59.5%` median | `0.78%` median | `0.332%` median (retrospective selector) |

These rows do not all use the same QNM summary:

- The controlled Schwarzschild fits do not use Leaver during fitting. The
  headline table then selects the M1/M2 estimate closest to Leaver separately
  for frequency and damping time.
- The enhanced PINN analogously selects from M1–M5; M4 supplies the reported
  frequency and M2 the damping time.
- Schwarzschild hFNO training and its canonical calculation use quintic
  interpolation. The reported 100-case field and QNM results use the cubic
  population-evaluation path and are identified separately.
- The supplemental gate-decile table comes from an earlier t=50 diagnostic,
  while its adjacent figure and correlation use the t=100 run. Both sources
  are retained and mapped explicitly as distinct evaluation protocols.
- Kerr uses the Leaver pole to identify the labelled `(4,2,0)` mode. Its
  pre-specified target-mode consensus has median errors of `1.222%` in
  frequency and `6.446%` in damping time. The dissertation table reports the
  retrospective full-table lower envelope, `0.332%` and `1.520%`. Both
  summaries are retained and labelled.

The Schwarzschild deployment prior uses `251 x 250` spatial-point/time-step
updates, while the fine reference uses `1001 x 1000`, a ratio of `15.95`.
This is a finite-difference work proxy, not a measured wall-clock speedup: a
new hFNO evaluation also includes interpolation and one neural-operator forward
pass.

## Data and trained models

The repository includes the source code, configurations, notebooks, report
figures and compact numerical results needed to inspect the study. Full field
arrays, training corpora and model checkpoints are generated products and are
kept outside Git because of their size.

The four Colab notebooks are the supported end-to-end interface. In `train`
mode they construct the required data, train the corresponding model, evaluate
the held-out configurations and save the complete run to persistent storage.
Google Drive can be mounted for long runs so that fields and checkpoints
survive the Colab session. If a saved run is already available, `reported` mode
loads it and repeats the evaluation and plotting stages without retraining.

Expected output names, storage layouts and stage dependencies are documented in
[PIPELINES.md](docs/PIPELINES.md). None of the externally stored files is a
prerequisite for running a notebook in `train` mode.

## Repository layout

```text
configs/                    reported Schwarzschild configurations
kerr/                       Kerr solver, report configuration and pipeline
notebooks/                  four Colab submission entry points
report/                     submission PDFs and report/src/ TeX sources
results/reference/v1.0.0/   versioned metric and provenance ledgers
scripts/                    numerical and figure entry points
src/                        numerical implementations
src/qnm_ringdown/           installable workflow and verification package
tests/                      lightweight structural and provenance checks
```

The Schwarzschild numerical programs write below `outputs/`, while their run
metadata are written below `runs/`. The Kerr workflow is isolated below its
selected `RUN_DIR`, with corpora in `data/` and the checkpoint, metrics and
figures in `output/`.

## Build the report

```bash
cd report/src
make
```

The `Makefile` publishes `report/report.pdf` using `pdflatex`/`bibtex` and
`report/executive_summary.pdf` using `pdflatex`. A full TeX Live installation
including `algorithm`, `algorithmic`, TikZ and `placeins` is required. All
external inputs are listed
in [FIGURE_MAP.md](docs/FIGURE_MAP.md).

## Declaration on the use of generative AI

GitHub Copilot and OpenAI's ChatGPT/Codex tools were used as assistive tools for
code completion, debugging, code organisation, plotting suggestions,
literature discovery, the drafting and revision of comments, docstrings and
repository documentation, and editorial feedback on report prose.

All incorporated suggestions were reviewed by the author and revised where
necessary. Code changes were inspected and tested where applicable, citations
and scientific statements were checked against primary sources, and numerical
statements were checked against the documented project outputs. These tools
were not treated as sources of numerical results or scientific evidence. The
author made all final methodological, analytical and editorial decisions and
takes full responsibility for the code, results and report.

## Citation and licence

Citation metadata are provided in [CITATION.cff](CITATION.cff). The code is
released under the [MIT Licence](LICENSE).
