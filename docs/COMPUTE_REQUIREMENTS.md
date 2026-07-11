# Computational workload and execution guidance

This document summarises workload scales derived from the supplied
configurations and timing information retained from completed runs. Runtime and
memory use remain hardware- and software-dependent, so exact requirements
should be taken from the run metadata produced on the selected platform.

## Workload summary

| Pipeline | Precision | Principal grid/tensor | Training workload | Main resource pressure |
|---|---:|---|---|---|
| PINN reproduction, each potential | float64 | FD 1001 x 501; 32,000 residual points | 10,000 Adam + 15,000 L-BFGS | double-precision autodiff and quasi-Newton closures |
| Enhanced PINN | float64 | same FD/collocation geometry | 10,000 Adam + 30,000 L-BFGS; 100,000-point greedy candidate scans | longer quasi-Newton phase and residual-candidate evaluation |
| Schwarzschild hFNO | float32 tensors | fine 1001 x 1001; batch 8; five input channels | 100 AdamW epochs over 1000/100/100 samples | full space-time FNO activations and two stored corpora |
| Kerr hFNO | float32 tensors, complex field as two channels | 881 x 801; batch 8; four input/two output channels | 200 epochs over 1024/128/128 samples | CPU corpus generation, full-field FNO activations and parallel QNM extraction |

The Kerr time-axis length is `220/0.25 + 1 = 881`, and its spatial ladder is
fine/k2/k4/k8 = 801/401/201/101. The Schwarzschild fine grid is
1001 x 1001; the `k=4` deployment solve has 251 spatial points and 250 time
steps.

Raw batch payload does not determine training-memory demand because FFT
workspaces, feature channels, saved activations, gradients and optimiser state
also contribute. For scale, the Schwarzschild float32 input tensor for batch 8
is approximately 0.149 GiB before activations, and the corresponding Kerr
tensor is approximately 0.084 GiB. These values are tensor sizes rather than
GPU-memory requirements.

## Available timing information

### PINNs

The per-run loss histories contain loss components and optimiser phases. A
separate project run record lists `7968.464552` seconds for the
Regge--Wheeler calculation on an RTX 5070 Ti Laptop GPU. This is a run-specific
timing rather than a cross-platform benchmark because the hardware record is
not embedded in the loss-history file. The Colab notebooks capture stage
timings and hardware information for newly executed runs.

### Schwarzschild hFNO

`outputs/hybrid/fno_sw_gate_s1em3_t100/history.json` records 100 epoch
durations with a total of `8132.354154348373` seconds
(`2.2589872650967706` hours) and a mean of `81.32354154348373` seconds per
epoch. The record covers training, not corpus construction or the subsequent
QNM and figure stages, and does not identify the GPU. The value therefore
describes that training run but is not an end-to-end or device-independent
runtime.

The reported configuration requests CUDA and batch size 8. A high-memory CUDA
GPU is recommended for the full space-time tensors. If available memory
requires a different batch size, retain that override in the run metadata
because it changes the optimisation trajectory.

### Kerr hFNO

`kerr/outputs/_run2_download/history.json` records 200 epochs, best epoch 196
and 7,697,042 trainable parameters. Project planning notes recommend a 96-GB
GPU and indicate that the configured batch exceeds 40 GB on the tested setup;
these are conservative planning values rather than measured minimum
requirements.

Corpus generation is CPU-bound and supports process-level parallelism. The
full corpus contains 1,280 parameter configurations and evolves four grids per
configuration. The build script reports elapsed time and byte size, and the
Kerr notebook records those values for every split. Worker count may be chosen
to match available CPU and RAM; it is not a model hyperparameter.

Kerr QNM extraction evaluates several estimators and scan windows for four
fields per test configuration. The implementation parallelises this CPU work
after GPU inference. The entry point restricts each worker to one BLAS/OpenMP
thread to avoid process-by-thread oversubscription.

## Inference-cost calculation reported in the dissertation

For the Schwarzschild calculation, the fine finite-difference reference
performs `1001*1000 = 1,001,000` spatial-point/time-step updates per Runge--Kutta
stage, while the `k=4` prior performs `251*250 = 62,750`. The common number of
Runge--Kutta stages cancels, giving a ratio of `15.952191235059761`, reported as
15.95 times fewer finite-difference point updates.

This is a theoretical work proxy rather than a measured wall-clock speedup. A
new hFNO evaluation also includes interpolation and one neural-operator
forward pass. A wall-clock comparison should use warm-up, device
synchronisation, repeated measurements, specified hardware and software, and
a consistent I/O policy. The useful timing components are:

- numerical-prior evolution;
- interpolation and input assembly;
- neural-operator evaluation;
- total hybrid inference;
- fine reference evolution.

The report makes no equivalent operation-count or wall-clock claim for Kerr.
Its grid sizes alone do not define such a ratio because the stencil orders,
stable time steps, complex channels and model-evaluation costs differ.

## Execution guidance

### Repository verification

A conventional CPU environment is sufficient to compile the report, validate
JSON and YAML files, verify the supplied metrics and inspect the included
figures.

### Full PINN calculations

Use a CUDA GPU with effective float64 support and enough uninterrupted runtime
for the L-BFGS phase. Persistent storage protects checkpoints and logs across
Colab session limits, and the supplied resume path supports continuation of a
long run.

### Full Schwarzschild hFNO calculation

Use a high-memory CUDA GPU and sufficient host RAM and storage for the aligned
`k=2` and `k=4` corpora. Generate both corpora from the same configuration and
parameter ordering before training and the canonical and population
evaluations.

### Full Kerr hFNO calculation

Use a multi-core CPU with sufficient host RAM for corpus construction and a
high-memory CUDA GPU for batch-8 training. Corpus construction and training
may run in separate sessions when the validated split files are retained in
persistent storage. Preserve the test corpus and checkpoint for the
field-level figures; aggregate JSON alone contains only summary results.

## Run metadata

The workflow manifests record the source commit and working-tree state,
Python and package versions, CPU/RAM and GPU identity and capacity,
deterministic settings, commands, declared outputs and per-stage elapsed time.
For a complete external run record, also retain:

```text
input paths, byte sizes and SHA-256 values
peak CPU RSS and peak allocated/reserved GPU memory
checkpoint selected for evaluation
output paths, byte sizes and SHA-256 values
```

Platform-specific timing and memory information should be reported from the
completed run rather than inferred from a nominal Colab tier.
