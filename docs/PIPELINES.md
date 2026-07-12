# Numerical pipelines used in the report

This document identifies the code paths, configurations and outputs
for the four models discussed in the report. Exploratory calculations are
outside its scope.

The intended submission interface is four notebooks:

| Notebook | Reported calculation |
|---|---|
| `notebooks/01_pinn_reproduction.ipynb` | Zerilli and Regge--Wheeler reproduction PINNs |
| `notebooks/02_enhanced_pinn.ipynb` | Enhanced Zerilli PINN |
| `notebooks/03_schwarzschild_hfno.ipynb` | Schwarzschild Zerilli hFNO |
| `notebooks/04_kerr_hfno.ipynb` | Kerr radial Teukolsky hFNO |

These four notebooks are the supported execution interface. Each one records
its resolved command graph and outputs, then compares the resulting finite
metrics with the versioned reference ledger.

During cross-account testing, each notebook checks out `main` from the private
Cambridge GitLab project. After final acceptance, replace `main` with the
immutable submission tag and publish the tag with its commit.

## Reproducible run record

The workflow manifests record the source state, resolved command graph,
environment, declared outputs and per-stage wall time. For a complete run, the
notebooks:

1. record the source commit and refuse to continue with uncommitted source
   changes unless the user opts into a non-reference run;
2. install the locked environment and save the resolved package versions;
3. record seeds, hardware, precision, peak memory and per-stage wall time;
4. build or restore inputs and verify their checksums before training;
5. train or restore the checkpoint without silently mixing run directories;
6. evaluate from saved fields/checkpoints, write strict JSON, and retain
   per-sample results;
7. generate the exact report figures from the saved evaluation outputs;
8. compare the generated finite values, using workflow-specific paths,
   with
   `results/reference/v1.0.0/expected_metrics.json` and print any protocol or
   tolerance failure prominently;
9. save the resolved configuration, checkpoint, fields, logs, metrics, figures
   and run manifest to persistent storage.

The report values are not all deployable estimates.  The reporting selector and
the pre-specified evaluation protocol must be saved as separate named fields.

## 1. PINN reproduction: Zerilli and Regge--Wheeler

### Identity

| Item | Zerilli | Regge--Wheeler |
|---|---|---|
| Configuration | `configs/zerilli_l2_paper.yaml` | `configs/regge_wheeler_l2_paper.yaml` |
| Equation | even-parity Zerilli, ell=2 | odd-parity Regge--Wheeler, ell=2 |
| PINN architecture | 80-40-20-10, tanh, bounded output | same |
| Precision and seed | float64, 1234 | float64, 1234 |
| Collocation points | 32,000 residual; 800 initial; 400 per boundary | same |
| Optimisation | 10,000 Adam + 15,000 L-BFGS | same |
| Sampling | uniform resampling every 100 iterations | same |
| FD reference | RK4 method of lines, dx=0.2, dt=0.1 | same |
| Observer/window | xq=10, t=[10,50] | same |

### Stage graph

`configuration -> FD reference -> PINN training -> full-grid evaluation -> field
metrics/plots -> M1 and M2 extraction -> Patel-style ringdown plot -> reference
ledger comparison`

The training/evaluation entry point is:

```bash
python scripts/run_pinn.py --config configs/zerilli_l2_paper.yaml
python scripts/run_pinn.py --config configs/regge_wheeler_l2_paper.yaml
```

It computes the FD reference, trains the PINN, evaluates the full field and
writes the field NPZ files, field metrics, loss history and standard plots under
`outputs/pinn/<experiment>/`.

The reproduction reported only M1 and M2, matching the comparison with Patel et
al.  The extraction stage is conceptually:

```bash
python scripts/extract_qnm.py --config configs/zerilli_l2_paper.yaml --source pinn
python scripts/extract_qnm.py --config configs/zerilli_l2_paper.yaml --source fd
python scripts/extract_qnm.py --config configs/regge_wheeler_l2_paper.yaml --source pinn
python scripts/extract_qnm.py --config configs/regge_wheeler_l2_paper.yaml --source fd
python scripts/plot_curve_fitting.py --config configs/zerilli_l2_paper.yaml --patel-style
python scripts/plot_curve_fitting.py --config configs/regge_wheeler_l2_paper.yaml --patel-style
```

The workflow performs an explicit byte-for-byte compatibility copy because
`run_pinn.py` writes the FD array to
`outputs/pinn/<run>/<run>_fd.npz`, whereas `extract_qnm.py --source fd` reads
`outputs/fd/<run>_fd.npz`.

No M1 or M2 fit uses Leaver during fitting.  After extraction, the report chooses
the M1/M2 estimate closest to Leaver separately for frequency and damping time.
This is a retrospective lower envelope and must be labelled as such.

### Generated outputs

The repository supplies the compact Regge--Wheeler field metrics, report
figures and reproduction QNM records. A full run generates the FD/PINN field
arrays, both checkpoints and the Zerilli `metrics.json`, and can save them to
persistent storage. The report displays the Zerilli RMSD `3.68e-3` and
relative-L2 error `2.61%`.

## 2. Enhanced forward PINN

### Identity

The enhanced PINN reported in the dissertation is
`configs/zerilli_l2_greedy_f03_lbfgs30k.yaml`.  It retains the reproduction
architecture, loss weights, float64 precision and seed, but uses residual-greedy
sampling every 1,000 iterations from 100,000 candidates with greedy fraction
0.3, and extends L-BFGS to 30,000 iterations.

### Stage graph and commands

`configuration -> FD reference -> enhanced PINN training -> full-grid field
metrics/plots -> M1-M5 extraction and plateau diagnostics -> reference ledger
comparison`

```bash
python scripts/run_pinn.py \
  --config configs/zerilli_l2_greedy_f03_lbfgs30k.yaml

python scripts/extract_qnm.py \
  --config configs/zerilli_l2_greedy_f03_lbfgs30k.yaml \
  --source pinn --esprit --esprit-K 6 --two-mode --two-mode-2d

python scripts/extract_qnm.py \
  --config configs/zerilli_l2_greedy_f03_lbfgs30k.yaml \
  --source fd --esprit --esprit-K 6 --two-mode --two-mode-2d
```

The enhanced workflow performs the same explicit FD-NPZ handoff described above.
The report compares the enhanced PINN with the same fine FD reference
whose exact QNM files are under `outputs/qnm/zerilli_l2_paper/`.

M1--M5 are fitted without Leaver.  The report retrospectively selects M4 for the
frequency headline and M2 for the damping-time headline.  M4/M5 plateau scatter
is fit-window sensitivity only; it is not a full error bar.  M3 is retained as a
documented failed/ill-conditioned estimator, not silently dropped.

Compact field metrics, QNM records and report figures are supplied. The full
training route generates and saves the corresponding field arrays and
checkpoint before recreating the plots.

## 3. Schwarzschild hFNO

### Identity

| Item | Reported value |
|---|---|
| Dataset configuration | `configs/hybrid_sw_dataset_t100.yaml` |
| Training configuration | `configs/hybrid_sw_gate_s1em3_t100.yaml` |
| Equation | Zerilli, ell=2, t in [0,100] |
| Parameter family | M in [0.8,1.2], x0 in [2,6], sigma in [3,7] |
| Splits | 1000/100/100, Sobol seed 0 |
| Deployment prior | one k=4 second-order FD evolution |
| Training target | Richardson pair from k=2 and k=4; no fine field in the loss target |
| FNO | four layers, width 32, modes (16,32), 1,127,521 parameters |
| Gate | deterministic prior-gradient gate, scale 1e-3 |
| Training | AdamW, 100 epochs, batch 8, seed 1234 |

The corpora include fine fields so that held-out accuracy can be scored, but the
Richardson training label itself is formed from the two coarse rungs.  At
inference, k=2, Richardson construction and the fine reference are absent:
inference consists of one k=4 evolution, interpolation and one neural-operator
forward pass.

### Stage A: build aligned corpora

```bash
python scripts/build_hybrid_dataset.py \
  --config configs/hybrid_sw_dataset_t100.yaml --k 4 \
  --out outputs/hybrid/dataset_sw_k4_t100.npz

python scripts/build_hybrid_dataset.py \
  --config configs/hybrid_sw_dataset_t100.yaml --k 2 \
  --out outputs/hybrid/dataset_sw_k2_t100.npz
```

Both files must contain the same Sobol triples in the same order.  The notebook
must validate split sizes, parameter equality, grids, finite values and
checksums before training.

### Stage B: train the correction operator

```bash
python scripts/train_hybrid_fno.py \
  --config configs/hybrid_sw_gate_s1em3_t100.yaml
```

This path calls `assemble_richardson`, which quintic-upsamples both coarse
fields.  The best validation checkpoint, rather than the final epoch, is the
evaluation checkpoint.

### Stage C: canonical quintic evaluation

```bash
python scripts/hybrid_canonical_sweep.py \
  --config configs/hybrid_sw_gate_s1em3_t100.yaml \
  --dataset-config configs/hybrid_sw_dataset_t100.yaml \
  --xq 10 --t_start 10 --t_end 80

python scripts/make_hybrid_paper_figs.py \
  --config configs/hybrid_sw_gate_s1em3_t100.yaml \
  --dataset-cfg configs/hybrid_sw_dataset_t100.yaml --recompute
```

The canonical solver calls `upsample_to_fine` with its default quintic method.
The headline canonical QNM values come from `canonical_sweep.json`: M5
frequency and M4 damping time.

### Stage D: reported 100-configuration cubic evaluation

```bash
python scripts/eval_hybrid_sw.py \
  --config configs/hybrid_sw_gate_s1em3_t100.yaml --n 100 \
  --xq 2 10 --t_start 10 --t_end 100

python scripts/eval_hybrid_protocol1.py \
  --config configs/hybrid_sw_gate_s1em3_t100.yaml \
  --dataset-config configs/hybrid_sw_dataset_t100.yaml \
  --n 100 --t_start 10 --t_end_m4 100 --procs 8
```

Both population evaluators call `assemble_split`, which uses
cubic `RegularGridInterpolator`.  The report's 100-case field and QNM values are
therefore cubic-protocol results and must not be described as quintic results.
The report uses the population median M4 frequency and damping-time errors.

The report-source population file is named `protocol1_xq10_te100.json` and uses
the top-level `medians` schema. Current source writes
`protocol1_xq10_m4end100.json` with `population_medians` and canonical blocks.
The workflow preserves the report-source file and records the current
`m4end100` output separately; each result is labelled by source and schema.

### Generated outputs

Training history, aggregate and per-sample results, and report figures are
supplied. In `train` mode,
`notebooks/03_schwarzschild_hfno.ipynb` constructs the aligned `k=2`/`k=4`
corpora, trains `model_best.pt`, evaluates the held-out configurations and
saves the complete run externally.

The reported `15.95x` computational advantage is the finite-difference
point-update ratio `(1001*1000)/(251*250)`.  It is not a measured end-to-end
wall-clock speedup and excludes interpolation and the FNO pass.

## 4. Kerr hFNO

### Identity

The reported run is `kerr/configs/hybrid_kerr_l4_decoupled.yaml`:

- spin-weight -2, angular mode (ell,m)=(4,2), spin a/M in [0,0.95];
- train/validation/test sizes 1024/128/128 from Sobol seed 0;
- deployment prior k8, N=101, second-order;
- fourth-order Richardson target from k2 N=401 and k4 N=201;
- fine N=801 fourth-order field used only for evaluation;
- quintic radial interpolation;
- four-channel complex input and two-channel complex correction;
- four FNO layers, width 48, modes (64,24), 7,697,042 parameters;
- 200 Adam/cosine epochs, batch size 8, training seed 1234.

### Stage A: build and verify the corpus

Before any build, the workflow probes the `(4,2,0)` Kerr reference at
`a/M=0.9`; if the `qnm` package cache is absent, it runs `qnm.download_data()`
and repeats the probe. Failure aborts before the first expensive evolution and
is recorded in the workflow manifest.

Run one build per split, changing only `--split` and `--out`:

```bash
python kerr/scripts/build_kerr_dataset_lscan.py \
  --ell 4 --m 2 --split train --seed 0 --ks 2 4 8 \
  --coarse-n "2:401,4:201,8:101" \
  --grid-order "1:4,2:4,4:4,8:2" \
  --out kerr/outputs/phase_c_l4_decoupled/dataset_train.npz \
  --workers 8

python kerr/scripts/build_kerr_dataset_lscan.py \
  --ell 4 --m 2 --split val --seed 0 --ks 2 4 8 \
  --coarse-n "2:401,4:201,8:101" \
  --grid-order "1:4,2:4,4:4,8:2" \
  --out kerr/outputs/phase_c_l4_decoupled/dataset_val.npz \
  --workers 8

python kerr/scripts/build_kerr_dataset_lscan.py \
  --ell 4 --m 2 --split test --seed 0 --ks 2 4 8 \
  --coarse-n "2:401,4:201,8:101" \
  --grid-order "1:4,2:4,4:4,8:2" \
  --out kerr/outputs/phase_c_l4_decoupled/dataset_test.npz \
  --workers 8

python kerr/scripts/build_kerr_dataset_lscan.py \
  --ell 4 --m 2 --ks 2 4 8 \
  --coarse-n "2:401,4:201,8:101" \
  --grid-order "1:4,2:4,4:4,8:2" --verify-corpus \
  --out kerr/outputs/phase_c_l4_decoupled/dataset_train.npz
```

`--workers 8` is an example concurrency choice, not a numerical parameter.  The
notebook should set it from available CPU/RAM and record the choice.  Corpus
verification checks split sizes, shapes, finiteness and disjointness and writes
`corpus_manifest.json`. It also checks the stored angular mode, seed, grid
orders and sizes, split identity and deterministic Sobol parameter membership;
this prevents an incompatible same-named corpus from being accepted silently.

### Stage B: train, evaluate and plot

```bash
python kerr/scripts/train_eval_hybrid_kerr.py \
  --config kerr/configs/hybrid_kerr_l4_decoupled.yaml
```

This single entry point assembles the decoupled prior/target, trains, evaluates
the held-out test split, performs the multi-estimator QNM extraction and writes
`history.json`, `model.pt`, `report.json`, `per_sample.json` and figures under
the configured output directory.

The paper-style figures can be regenerated from saved outputs with:

```bash
python kerr/scripts/replot_kerr_paper_figs.py \
  --dataset kerr/outputs/phase_c_l4_decoupled/dataset_test.npz \
  --model kerr/outputs/phase_c_l4_decoupled/fno_hybrid_kerr/model.pt \
  --per-sample kerr/outputs/phase_c_l4_decoupled/fno_hybrid_kerr/per_sample.json \
  --fig-dir outputs/kerr/figs
```

### Two QNM summaries that must remain separate

The Leaver pole is used during Kerr extraction to identify the labelled (4,2,0)
candidate and reject candidates more than 12% away in frequency.  The resulting
robust consensus is the pre-specified target-mode estimate used by the
acceptance gate. On the supplied test set its median errors are 1.222% in
frequency and 6.446% in damping time; the field criterion is met, whereas the
QNM criterion is not.

The main report tables instead use the full-table, retrospective
Leaver-closest candidate separately for frequency and damping time. The
reported retrospective values are 0.332% and 1.520%. They describe the best
candidate returned by the extractor suite, not the expected accuracy of a
preselected estimator. The notebook prints and saves both summaries under
distinct names and keeps the retrospective values separate from the consensus
acceptance criterion.

### Generated outputs

The repository supplies `history.json`, `report.json`, the per-sample results
and the report figures. In `train` mode,
`notebooks/04_kerr_hfno.ipynb` constructs and validates the corpus, trains
`model.pt`, evaluates the test split and saves the full run record externally.

## Running from a clean checkout

Select `train` in each notebook to regenerate its fields or corpora, model,
metrics and figures from the supplied configurations. Large products are saved
to the notebook's persistent run directory rather than committed to Git. When
a completed run directory is available, `reported` mode can repeat the
evaluation and plotting stages without retraining.
