# Hybrid Fourier Neural Operators for Black-Hole Ringdown Modelling and Quasinormal-Mode Extraction

This repository contains the code, configurations, numerical results and report
for the dissertation *Hybrid Fourier Neural Operators for Black-Hole Ringdown
Modelling and Quasinormal-Mode Extraction*.

[report](report/report.pdf) | [executive summary](report/executive_summary.pdf) | [numerical pipelines](docs/PIPELINES.md) | [figure map](docs/FIGURE_MAP.md)

## What this repository does

The project studies time-domain black-hole perturbations with physics-informed
neural networks and hybrid Fourier neural operators. It contains four reported
calculations.

1. A controlled reproduction of the Schwarzschild `ell=2` Zerilli and
   Regge-Wheeler PINNs.
2. An enhanced Zerilli PINN using residual-greedy sampling and a longer L-BFGS
   optimisation phase.
3. A Schwarzschild hFNO trained across the parameter family `(M, x0, sigma)`.
4. A Kerr hFNO for the complex hyperboloidal radial Teukolsky field across
   `(a/M, r0, w)` for `(ell, m) = (4, 2)`.

The numerical solvers live in `src/`, `scripts/` and `kerr/`. The installable
`qnm_ringdown` package provides a common command-line and notebook interface to
those solvers. It records the selected configuration, command graph, software
environment, hardware, outputs and stage timings for each run.

## How to use this repository

The supported route for running a complete model is one of the four notebooks
in `notebooks/`. They are designed for a **high-memory CUDA environment**, with
the preferred accelerator depending on the workflow: use **A100 High-RAM for
the two PINN notebooks** and **G4 for the two hFNO notebooks**. The notebooks
install the required software, call the versioned workflow package and collect
the generated fields, checkpoints, metrics, figures and run manifest.

Use the local command-line interface for inspecting workflows, verifying the
supplied results and running structural tests. Full model training is not
intended for an ordinary CPU-only laptop.

### Choose the notebook

| Calculation | Start here | Workflow command | Main products |
|---|---|---|---|
| PINN reproduction for both potentials | [01_pinn_reproduction.ipynb](notebooks/01_pinn_reproduction.ipynb) | `qnm-ringdown reproduction` | FD and PINN fields, checkpoints, field metrics, M1/M2 QNM records and figures |
| Enhanced Zerilli PINN | [02_enhanced_pinn.ipynb](notebooks/02_enhanced_pinn.ipynb) | `qnm-ringdown enhanced-pinn` | FD and PINN fields, checkpoint, M1-M5 QNM records and plateau diagnostics |
| Schwarzschild hFNO | [03_schwarzschild_hfno.ipynb](notebooks/03_schwarzschild_hfno.ipynb) | `qnm-ringdown schwarzschild-hfno` | Two aligned corpora, `model_best.pt`, population and canonical metrics, QNM records and figures |
| Kerr hFNO | [04_kerr_hfno.ipynb](notebooks/04_kerr_hfno.ipynb) | `qnm-ringdown kerr-hfno` | Train, validation and test corpora, `model.pt`, per-sample metrics, QNM records and figures |

The notebook is the orchestration interface. The numerical methods are not
reimplemented in notebook cells. Each notebook imports one workflow from
`qnm_ringdown.workflows` and executes the corresponding scripts and
configurations from this repository.

## Run a workflow in Google Colab

### 1. Open the notebook

Open the required notebook from the table above and download the raw `.ipynb`
file. In Google Colab, select **File > Upload notebook**, then upload the
downloaded file. The four notebooks are numbered in the recommended reading
order, but they are independent workflows and do not need to be run
sequentially.

### 2. Select the workflow-specific GPU runtime

The preferred full-training runtime is different for the PINN and hFNO
workflows. Select the accelerator for the notebook being run:

| Notebook | Workflow | Preferred full-training runtime |
|---|---|---|
| `01_pinn_reproduction.ipynb` | PINN reproduction | **A100 GPU with High-RAM enabled** |
| `02_enhanced_pinn.ipynb` | Enhanced Zerilli PINN | **A100 GPU with High-RAM enabled** |
| `03_schwarzschild_hfno.ipynb` | Schwarzschild hFNO | **G4 GPU** |
| `04_kerr_hfno.ipynb` | Kerr hFNO | **G4 GPU** |

For the PINN reproduction and enhanced Zerilli notebooks, select:

```text
Runtime > Change runtime type > Hardware accelerator > GPU > A100
```

Then enable **High-RAM** and click **Save**. For either hFNO notebook, use the
same dialog but select **G4 GPU** instead.

<p align="center">
  <img src="docs/images/colab/select-runtime.png"
       alt="Google Colab runtime settings with A100 GPU and High-RAM selected"
       width="900">
</p>
<p align="center">
  <em>Preferred PINN configuration: select A100 GPU, enable High-RAM, retain
  the latest runtime version and click Save. For either hFNO, select G4 GPU
  instead.</em>
</p>

> **Important:** Do not use one accelerator choice for all four workflows. The
> PINN workloads are best suited to A100 High-RAM, whereas the two hFNO
> workloads are best suited to G4. In the observed runs, selecting the wrong
> runtime made training at least three to four times slower; an hFNO run on
> A100 can take more than eight hours.

All full workflows require CUDA. The PINNs use float64 automatic
differentiation and long L-BFGS phases, which favour A100 High-RAM. The hFNOs
operate on full space-time tensors and are configured for the G4 high-memory
runtime. The Kerr workflow is the most memory-intensive and its batch-8
configuration may exceed 40 GiB on smaller GPU tiers. The notebook prints the
detected GPU and memory before training and warns when the full configuration
may not fit. Smoke mode uses reduced workloads and can run on a smaller
compatible CUDA GPU, but it does not validate full-training runtime or memory
capacity. The hFNO models each take 6 hours to run on G4, and the PINNs each take around 1 hour on the A100. 

Do not continue with a full `train` run if the notebook reports that CUDA is
unavailable.

### 3. Configure the run

Near the top of each notebook, edit only the run-control values unless you are
deliberately defining a new experiment.

```python
RUN_MODE = "train"
RUN_STAGE = "all"
CPU_WORKERS = 8  # adjust to available CPU cores and RAM

MOUNT_GOOGLE_DRIVE = True
SAVE_TO_DRIVE = True
DRIVE_EXPORT_ROOT = Path("/content/drive/MyDrive/QNM_submission_runs")
```

| Setting | Meaning | Recommended first run |
|---|---|---|
| `RUN_MODE` | Selects `train` or `smoke` behavior | `"train"` |
| `RUN_STAGE` | Runs the whole workflow or one known stage | `"all"` |
| `CPU_WORKERS` | Controls parallel CPU corpus construction or QNM extraction | Start with `8`; adjust to available CPU cores and RAM |
| `MOUNT_GOOGLE_DRIVE` | Mounts persistent Google Drive storage | `True` for long runs |
| `SAVE_TO_DRIVE` | Copies completed run outputs to the current Google account's Drive | `True` for long runs |
| `DRIVE_EXPORT_ROOT` | Parent directory for optional exported run outputs | Keep the supplied path or choose another Drive folder |

### 4. Give the notebook access to the private repository

The repository is private. In Colab, open **Secrets** using the key icon in the
left sidebar, select **Add new secret**, and set the name exactly to
`GITLAB_TOKEN`. Paste a rotated GitLab token as the value, enable **Notebook
access**, and ensure the token's GitLab user has `read_repository` access to
the project.

<p align="center">
  <img src="docs/images/colab/configure-gitlab-secret.png"
       alt="Google Colab Secrets panel with GITLAB_TOKEN and notebook access enabled"
       width="900">
</p>
<p align="center">
  <em>Add the token under the exact name GITLAB_TOKEN and enable Notebook
  access. Keep the token value hidden.</em>
</p>

The notebook uses the secret only for Git operations and never writes it to the
clone URL or repository. The submission notebooks intentionally check out
`main`, and each workflow manifest records the exact resolved commit SHA.

### 5. Run the notebook from top to bottom

Use **Runtime > Run all**. The notebook will:

1. mount Google Drive when enabled;
2. clone and check out the versioned repository;
3. install `requirements/colab.txt` and the local `qnm_ringdown` package;
4. report Python, PyTorch, CUDA, CPU, RAM and GPU information;
5. build and display the resolved workflow plan;
6. execute the selected stages;
7. compare finite outputs with the versioned reference ledger;
8. display the generated results and figures;
9. optionally copy the completed outputs to the current Google account's Drive.

The repository clone and generated files under `/content` are temporary. Set
`MOUNT_GOOGLE_DRIVE=True` and `SAVE_TO_DRIVE=True` if the completed run should
be copied to the current Google account's Drive before the runtime is closed.

### 6. Confirm successful completion

A complete run should print:

```text
Workflow status: completed
```

It should also produce a workflow manifest with no missing declared outputs.
The manifest records the exact Git revision, configuration, commands,
environment, hardware and per-stage elapsed time. Workflow-specific output
paths and success checks are listed in [PIPELINES.md](docs/PIPELINES.md).

### 7. Locate the exported outputs

When `SAVE_TO_DRIVE=True`, the final notebook cell creates a new
UTC-timestamped directory below `DRIVE_EXPORT_ROOT`. Existing exports are never
overwritten. A full reproduction export uses the following layout:

```text
QNM_submission_runs/
└── pinn/
    └── <UTC timestamp>/
        ├── outputs/
        │   ├── pinn/
        │   │   ├── zerilli_l2_paper/
        │   │   └── regge_wheeler_l2_paper/
        │   ├── qnm/
        │   ├── fd/
        │   └── background/
        └── run_metadata/
```

The two `outputs/pinn/` directories contain the field snapshots, error maps,
ringdown plots, loss histories, metrics and saved numerical fields generated by
the reproduction workflow. Other notebooks export their own workflow products
under their configured export group and a separate timestamped directory.

<details>
<summary><strong>Example Zerilli output folder</strong></summary>

Path below the timestamped export:
`outputs/pinn/zerilli_l2_paper/`

<p align="center">
  <img src="docs/images/colab/reproduction-zerilli-outputs.png"
       alt="Google Drive folder containing exported Zerilli reproduction results"
       width="1000">
</p>
</details>

<details>
<summary><strong>Example Regge-Wheeler output folder</strong></summary>

Path below the timestamped export:
`outputs/pinn/regge_wheeler_l2_paper/`

<p align="center">
  <img src="docs/images/colab/reproduction-regge-wheeler-outputs.png"
       alt="Google Drive folder containing exported Regge-Wheeler reproduction results"
       width="1000">
</p>
</details>

## Execution modes

The submission notebooks use two modes.

### `train`

This is the default end-to-end route. It generates the required fields or
corpora, trains the model, evaluates the result, extracts QNMs and creates the
report figures. No pretrained checkpoint is required for a clean `train` run.

### `smoke`

This mode runs a reduced end-to-end interface check with smaller workloads. It
is intended for debugging the execution path. Smoke outputs are not scientific
reproductions and must not be reported as dissertation results.

## Running one stage

`RUN_STAGE="all"` is the safest choice for a first run. Individual stages are
available for deliberate recovery or inspection.

| Workflow | Stages |
|---|---|
| PINN reproduction | `all`, `train`, `extract`, `replot` |
| Enhanced PINN | `all`, `train`, `extract`, `replot` |
| Schwarzschild hFNO | `all`, `build`, `train`, `evaluate`, `canonical`, `replot` |
| Kerr hFNO | `all`, `build`, `train`, `evaluate`, `replot` |

Do not skip directly to a downstream stage unless its declared inputs already
exist. The workflow validates required inputs and expected outputs at each
boundary.

## Inspect and verify the repository locally

Python 3.11 is the reference development environment. Direct dependencies are
declared in `pyproject.toml`, and the complete environment is frozen in
`uv.lock`.

Clone the private Cambridge GitLab project with an account that has repository
access. The SSH form is intended for configured development machines:

```bash
git clone git@gitlab.developers.cam.ac.uk:phy/data-intensive-science-mphil/assessments/projects/ycc44.git
cd ycc44
```

Then install and verify the repository:

```bash
uv sync --extra dev --frozen
uv run qnm-ringdown --help
uv run qnm-ringdown verify-results
uv run pytest
```

`verify-results` compares 24 supplied numerical values with the ledger in
`results/reference/v1.0.0/expected_metrics.json`. It verifies the compact
results included with the repository. It does not retrain a model or regenerate
missing large arrays.

To inspect a complete command graph without executing it:

```bash
uv run qnm-ringdown reproduction --mode train --stage all --dry-run
uv run qnm-ringdown schwarzschild-hfno --mode train --stage all --dry-run
uv run qnm-ringdown kerr-hfno --mode train --stage all --dry-run
```

For environments without `uv`, a pip compatibility entry point is available:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
qnm-ringdown --help
```

The wheel contains the maintained orchestration package. Full workflows also
require the checked-out `scripts/`, `configs/`, `src/` and `kerr/` trees, so
install and run it from a repository clone rather than as a standalone wheel.

## Generated outputs

Git contains the source code, configurations, four notebooks, report PDFs,
report figures and compact numerical records needed to inspect the study. Large
field arrays, training corpora and model checkpoints are generated products and
are excluded from Git.

| Workflow | Large generated products |
|---|---|
| PINN reproduction | Zerilli and Regge-Wheeler FD/PINN arrays and checkpoints |
| Enhanced PINN | Zerilli FD/PINN arrays and checkpoint |
| Schwarzschild hFNO | Aligned `k=2` and `k=4` corpora and `model_best.pt` |
| Kerr hFNO | Train, validation and test corpora and `model.pt` |

The notebooks generate these products automatically in `train` mode. They are
not part of the submitted repository and are not required before starting a
clean run.

Schwarzschild programs write scientific outputs below `outputs/` and workflow
metadata below `runs/`. The Kerr workflow keeps its selected corpus and model
products below its `RUN_DIR`. Exact paths are part of each serialized workflow
plan.

## Reported numerical results

Field errors are relative `L2` errors against the named fine numerical
reference. QNM errors are relative errors against the Leaver frequency or
damping time.

| Calculation | Numerical-prior field error | Model field error | Fundamental-frequency error |
|---|---:|---:|---:|
| Reproduction PINN, Zerilli | n/a | `2.61%` | `1.04%` in the report, `1.045441%` stored, M2 retrospective |
| Reproduction PINN, Regge-Wheeler | n/a | `2.67%` | `0.56%`, M1 retrospective |
| Enhanced Zerilli PINN | n/a | `0.58%` | `0.029%`, M4 retrospective |
| Schwarzschild hFNO, 100 configurations | `13.39%` mean | `1.85%` mean | `0.152%` median, M4 |
| Kerr hFNO, 128 configurations | `59.5%` median | `0.78%` median | `0.332%` median, retrospective selector |

The extraction and reporting conventions differ by calculation. The full
method-specific provenance is recorded in
`results/reference/v1.0.0/provenance.json` and explained in
[PIPELINES.md](docs/PIPELINES.md). In particular, the retrospective values are
selected after reference-independent extraction and must not be confused with
the pre-specified Kerr consensus estimator.

For the Schwarzschild hFNO, the `k=4` numerical prior performs `251 x 250`
spatial-point/time-step updates while the fine reference performs `1001 x
1000`, giving 15.95 times fewer finite-difference point updates. This is a work
proxy. A complete hFNO evaluation also includes interpolation and one
neural-operator forward pass.

## Repository structure

```text
.github/workflows/          structural CI checks
configs/                    reported Schwarzschild configurations
docs/                       pipeline, figure-lineage and compute documentation
kerr/                       Kerr solver, configuration, scripts and compact results
notebooks/                  four high-memory GPU workflow entry points
outputs/                    compact tracked metrics and report figures
report/                     final PDFs and report/src/ LaTeX sources
requirements/               Colab dependency overlay
results/reference/v1.0.0/   frozen metrics and scientific provenance
scripts/                    Schwarzschild numerical and plotting entry points
src/                        Schwarzschild numerical implementation
src/qnm_ringdown/           installable CLI and workflow orchestration package
tests/                      structural, report, workflow and provenance tests
uv.lock                     frozen Python dependency resolution
```

The workflow package is intentionally separate from the numerical kernels. It
coordinates the reported calculations without rewriting the underlying
scientific solvers.

## Documentation map

- [Numerical pipelines](docs/PIPELINES.md) gives every configuration, command
  graph, output path and reporting convention.
- [Compute requirements](docs/COMPUTE_REQUIREMENTS.md) gives workload sizes,
  hardware guidance and retained timing records.
- [Figure map](docs/FIGURE_MAP.md) maps every report figure and table to its
  numerical source or generator.

## Build the report

The checked-in PDFs can be read without a TeX installation. To rebuild them:

```bash
cd report/src
make
```

The report build publishes `report/report.pdf` and
`report/executive_summary.pdf`. It requires a full TeX Live installation with
`algorithm`, `algorithmic`, TikZ and `placeins`. All figure and table inputs are
listed in [FIGURE_MAP.md](docs/FIGURE_MAP.md).

## Reproducibility boundaries

- The compact tracked results can be checked on a CPU using `verify-results`.
- Full training and field-level regeneration require the generated arrays,
  corpora and checkpoints or a new `train` run.
- A stochastic retraining run is not expected to reproduce model weights bit
  for bit across hardware and software environments.
- The submitted enhanced PINN was executed on Cambridge CSD3. Its Colab
  notebook provides the same configured workflow for a portable rerun, not a
  claim of bitwise recovery of the original weights.
- The Colab notebooks record new hardware, software and stage timing metadata
  in their workflow manifests.

## Declaration on the use of generative AI

GitHub Copilot and OpenAI's ChatGPT/Codex tools were used as assistive tools
during the preparation of this project. Representative uses included:

- suggesting boilerplate for command-line argument parsing and file-path
  handling;
- proposing minor refactors to reduce duplication between the Schwarzschild
  and Kerr workflow modules;
- helping interpret an unfamiliar stack trace during debugging of a failed
  subprocess call;
- drafting initial docstrings and code comments, later edited for accuracy;
- suggesting phrasing for repository documentation, which was revised to
  match the implemented behaviour;
- proposing plotting-style choices, such as colour maps and legend layout,
  for figure consistency;
- locating standard notation used in prior quasinormal-mode literature for
  cross-checking symbol consistency;
- providing editorial feedback on report prose.

All incorporated suggestions were reviewed by me and revised where
necessary. Code changes were inspected and tested where applicable, citations
and scientific statements were checked against primary sources, and numerical
statements were checked against the documented project outputs. These tools
were not treated as sources of numerical results or scientific evidence. I
made all final methodological, analytical and editorial decisions and take
full responsibility for the code, results and report.

## Citation and licence

Citation metadata are provided in [CITATION.cff](CITATION.cff). The code is
released under the [MIT Licence](LICENSE).
