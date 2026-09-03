# Kerr hFNO publication benchmark on CSD3

This module measures the cost and accuracy claims needed for the paper without
retraining the model or regenerating the training corpus. It uses the existing
128-sample test archive for accuracy and generates live fields only for a fixed
16-configuration timing subset.

The production run performs, in order:

1. strict archive, checkpoint, model-architecture, and GPU validation;
2. all-128 checkpoint evaluation, including corrected-field and corrected-waveform
   relative complex L2 errors;
3. three paired timing repetitions for 16 spin-stratified configurations, with two
   automatic extra repetitions when robust timing dispersion exceeds 5%;
4. target-construction timings for the live `N=201` and `N=401` Richardson pair;
5. isolated, interval-sampled host/GPU memory probes for the hybrid and `N=801`
   reference pipelines;
6. publication-ready summaries and an accuracy-cost table.

It never imports the training entry point, never loads a training archive, never
updates model parameters, and does not perform QNM estimation.

## Measurement definition

The headline hybrid time includes the live second-order `N=101` Teukolsky solve,
application of the precomputed quintic interpolation matrix, input construction,
host-to-device transfer, synchronised batch-one hFNO evaluation, device-to-host
transfer, field reconstruction, and waveform extraction. The reference time
includes the live fourth-order `N=801` solve and waveform extraction. Both are
measured sequentially in the same Slurm allocation, and disk I/O is excluded from
both.

The Richardson target is constructed from the fourth-order `N=201` and `N=401`
fields as

```text
(16 * upsample(N=401) - upsample(N=201)) / 15.
```

The code reports both the cost of this target alone and the cost of a complete
training example containing the `N=101` numerical prior. It also constructs the
corresponding direct `N=801` target during the same run for a like-for-like timing
comparison.

The timing subset is fixed before any runtime is measured. Within each of the four
spin bins used in the paper, samples are sorted by spin and the four order
statistics nearest the equally spaced mid-quantiles are selected. The resolved
indices and full parameter values are written to `selection.json`. Measured
repetitions are executed in separate passes, with a fixed seeded order that
interleaves spin bins, so spin is not confounded with several hours of node drift.

One-time imports, artifact loading, SHA-256 calculation, QNM-sequence
initialisation, interpolation-matrix construction, and CUDA/cuFFT warm-up are
recorded separately and excluded from per-configuration latency.

Memory is measured in separate processes. The primary host value is sampled only
during the live pipeline after setup; Linux's cumulative whole-process peak is
also retained and labelled as including initialisation.

## Required artifacts

Use these exact downloaded files:

| Artifact | Expected SHA-256 |
|---|---|
| `dataset_test_n128.npz` | `474c0f98f85716c348352ecc469c02972ad3fd6c95a1074783c76337efaa697a` |
| `model (1).pt` | `e01b3433c18deabc911ec694d41452506c3faf6342f9522388f0d905d011c920` |

The runner checks both digests and fails before timing if either differs. It also
requires the checkpoint to reproduce the published median field error of
`0.007770239841192961` within an absolute tolerance of `5e-6`. This narrow
tolerance permits floating-point differences between CPU and CUDA backends
while remaining well below the precision reported in the paper.

## 1. Prepare CSD3 storage

Connect through the Ice Lake login endpoint:

```bash
ssh ycc44@login-icelake.hpc.cam.ac.uk
mkdir -p /rds/user/$USER/hpc-work/kerr-publication/{repo,inputs,venvs,runs}
mybalance
```

Use a GPU project reported by `mybalance`, normally ending in `-GPU`. Do not
guess the account and do not add a QoS: CSD3 derives the QoS from the project.

Active data belongs under `/rds/user/$USER/hpc-work`, not in the 50 GB home
directory. Production work must run through Slurm rather than on the login node.

Transfer the two artifacts from local PowerShell, renaming the checkpoint to
avoid spaces on the cluster if desired:

```powershell
scp "C:\Users\jonat\Downloads\dataset_test_n128.npz" `
  ycc44@login-icelake.hpc.cam.ac.uk:/rds/user/ycc44/hpc-work/kerr-publication/inputs/dataset_test_n128.npz
scp "C:\Users\jonat\Downloads\model (1).pt" `
  ycc44@login-icelake.hpc.cam.ac.uk:/rds/user/ycc44/hpc-work/kerr-publication/inputs/model.pt
```

Place the repository at
`/rds/user/$USER/hpc-work/kerr-publication/repo`. Until these local changes are
committed to the remote repository, transfer at least `benchmarks/`, `kerr/`,
`src/`, `pyproject.toml`, `README.md`, and `LICENSE` from this workspace. The
benchmark records the Git commit and dirty status when Git metadata is present.

## 2. Select a supported Python module

The repository requires Python 3.10, 3.11, or 3.12. CSD3's official PyTorch page
contains an older Python example, so inspect the currently installed modules
rather than copying that version literally:

```bash
module purge
module load rhel8/default-amp
module avail python
```

Choose an available Python 3.10-3.12 module and retain its complete module name
as `PYTHON_MODULE` below.

## 3. Build the dedicated environment once

From the repository on CSD3:

```bash
cd /rds/user/$USER/hpc-work/kerr-publication/repo/benchmarks/kerr_publication/slurm
chmod u+x submit_bootstrap.sh submit_benchmark.sh

export GPU_ACCOUNT='<project-from-mybalance>-GPU'
export PYTHON_MODULE='<complete-module-name-from-module-avail>'
export REPO_DIR="/rds/user/$USER/hpc-work/kerr-publication/repo"
export VENV_DIR="/rds/user/$USER/hpc-work/kerr-publication/venvs/hfno-benchmark"
export TORCH_SPEC='torch==2.13.0'

./submit_bootstrap.sh
```

The environment is built inside an Ampere allocation, following CSD3's PyTorch
guidance, and the job fails if the resulting PyTorch installation cannot see its
GPU. The scientific packages are pinned and the complete resolved environment is
saved as `$VENV_DIR/requirements-frozen.txt`. If CSD3's current driver guidance
requires a different PyTorch build, change `TORCH_SPEC` deliberately and retain
the frozen environment with the benchmark. Inspect the job with:

```bash
squeue -u "$USER"
tail -f logs/kerr-env-<job-id>.out
```

## 4. Submit the preflight and production run

After the environment job succeeds:

```bash
export GPU_ACCOUNT='<project-from-mybalance>-GPU'
export PYTHON_MODULE='<complete-module-name-from-module-avail>'
export REPO_DIR="/rds/user/$USER/hpc-work/kerr-publication/repo"
export VENV_DIR="/rds/user/$USER/hpc-work/kerr-publication/venvs/hfno-benchmark"
export TEST_DATA="/rds/user/$USER/hpc-work/kerr-publication/inputs/dataset_test_n128.npz"
export CHECKPOINT="/rds/user/$USER/hpc-work/kerr-publication/inputs/model.pt"
export RESULTS_DIR="/rds/user/$USER/hpc-work/kerr-publication/runs/publication-$(date -u +%Y%m%dT%H%M%SZ)"

./submit_benchmark.sh
```

The wrapper submits a short preflight and a dependent six-hour production job.
The production job starts only if preflight succeeds. Its default allocation is
one A100 GPU, three requested CPU cores, and 64 GB of host memory on the CSD3
`ampere` partition. Threaded numerical libraries are fixed to one thread for the
sequential latency experiment. The complete run is expected to take a few hours;
adaptive repetitions can increase its duration when the node timings are noisy.

Monitor or cancel with the job IDs printed by the wrapper:

```bash
squeue -u "$USER"
scontrol show job <job-id>
scancel <job-id>
```

If a production job is interrupted, preserve its partial raw records for
diagnosis but restart the publication benchmark in a new `RESULTS_DIR`. Raw
timings are fingerprinted with the Slurm job ID, host, software environment,
configuration, and critical source-file hashes; the runner refuses to combine
measurements from different allocations.

After completion, preserve Slurm's accounting record alongside the results:

```bash
sacct -j <publication-job-id> \
  --format=JobID,JobName,Partition,Account,Elapsed,State,AllocCPUS,ReqMem,MaxRSS \
  > "${RESULTS_DIR}/slurm_sacct.txt"
```

## 5. Results to inspect

The main files are:

```text
manifest.json                 immutable inputs and protocol settings
hardware.json                 node, CPU, GPU, and Slurm allocation
software.json                 Python/package/CUDA/Git provenance
selection.json                parameter-only subset rule and resolved cases
timings.jsonl                 every raw paired repetition
accuracy_per_sample.csv       all 128 corrected-field/waveform errors
waveforms.npz                 all corrected and reference scri traces
timing_per_sample.csv         medians after collapsing repetitions
memory.json                   isolated hybrid/reference memory probes
summary.json                  complete publication summary
summary.csv                   compact headline metrics
accuracy_cost.csv             two-row accuracy-cost table
benchmark_stdout.log          complete production log
benchmark_stderr.log          complete production error log
```

Do not describe the existing 1.6% grid-point-update ratio as a measured speedup.
Use the paired wall-clock speedup in `summary.json`, report the exact CSD3 CPU and
GPU in `hardware.json`, and state the timing inclusions and exclusions recorded in
`timing.json`.

## CSD3 references

- [Ampere GPU nodes](https://docs.hpc.cam.ac.uk/user-guide/a100.html)
- [Running Slurm jobs](https://docs.hpc.cam.ac.uk/hpc/user-guide/batch.html)
- [PyTorch on CSD3](https://docs.hpc.cam.ac.uk/hpc/software-packages/pytorch.html)
- [Storage and I/O](https://docs.hpc.cam.ac.uk/hpc/user-guide/io_management.html)
- [Login-node restrictions](https://docs.hpc.cam.ac.uk/hpc/user-guide/interactive.html)
- [CSD3 acknowledgement policy](https://docs.hpc.cam.ac.uk/hpc/user-guide/policies.html#acknowledging-csd3)

If the benchmark results appear in a publication, include the acknowledgement
requested by the current CSD3 policy.
