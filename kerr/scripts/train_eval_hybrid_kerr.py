"""Train, evaluate and visualise the Kerr hybrid Fourier neural operator.

This script assembles normalised complex residual tensors, trains the additive
FNO correction with validation-based checkpointing, evaluates held-out field
and QNM errors, and writes the model, metrics and figures. The fine ``N=801``
field is used only as the evaluation reference when the configured training
target is Richardson extrapolation.

Examples
--------
Run the reported configuration:

    python kerr/scripts/train_eval_hybrid_kerr.py --config kerr/configs/hybrid_kerr.yaml

Run the reduced pipeline check:

    python kerr/scripts/train_eval_hybrid_kerr.py --config ... --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import yaml

from kerr.src.hybrid_data_pipe import (
    HYBRID_IN_CHANNELS, HYBRID_OUT_CHANNELS,
    load_split, build_upsample_matrix, assemble,
)
from kerr.src.hybrid_fno import build_hybrid_fno, count_parameters
from kerr.src.qnm_kerr_reference import kerr_qnm
from kerr.src.qnm_ensemble_kerr import extract_qnm_kerr_ensemble


# ---------------------------------------------------------------------------
# Config / setup
# ---------------------------------------------------------------------------
def load_config(path: str) -> dict:
    """Load a YAML experiment configuration."""
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch random-number generators."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def rel_l2_complex(pred_re, pred_im, tgt_re, tgt_im, axis=(1, 2)) -> np.ndarray:
    """Return the relative Euclidean error of batched complex fields."""
    num = np.sqrt(np.sum((pred_re - tgt_re) ** 2 + (pred_im - tgt_im) ** 2, axis=axis))
    den = np.sqrt(np.sum(tgt_re ** 2 + tgt_im ** 2, axis=axis))
    return num / np.maximum(den, 1e-30)


def extract_qnm_scri(y_re, y_im, a, tau, qnm_ref) -> Dict[str, float]:
    """Extract a target Kerr mode from a complex waveform at null infinity.

    ``qnm_ref`` contains ``(M*omega_R,M*omega_I,tau/M)`` for the labelled mode.
    The reference damping time determines the spin-scaled fitting region and the
    complex frequency identifies the desired pole among multimode candidates.
    The result includes the consensus estimate, between-estimator spread,
    selection distance, retained-estimator count and complete method table.
    Non-convergent extractions are represented by ``NaN`` values.
    """
    try:
        y = y_re.astype(np.float64) + 1j * y_im.astype(np.float64)
        tau_ref = float(qnm_ref[2])
        omega_target = complex(float(qnm_ref[0]), float(qnm_ref[1]))
        out = extract_qnm_kerr_ensemble(
            tau, y, a_over_M=float(a), tau_ref=tau_ref,
            tau_final=float(tau[-1]), omega_target=omega_target,
            return_detail=True,
        )
        om = float(out.get("omega", np.nan))
        spr = float(out.get("omega_std", np.nan))
        # Preserve the complete estimator table and compute the retrospective
        # Leaver-closest summaries reported for frequency and damping time.
        lMw, ltau = float(qnm_ref[0]), float(qnm_ref[2])
        methods = out.get("methods", [])
        per_method = [[str(mm[0]),
                       float(mm[1]) if np.isfinite(mm[1]) else None,
                       float(mm[2]) if np.isfinite(mm[2]) else None] for mm in methods]

        def _best(col, ref):
            """Return the estimator closest to one scalar reference value."""

            c = [(mm[0], mm[col]) for mm in methods if np.isfinite(mm[col])]
            if not c or not ref:
                return (None, float("nan"), float("nan"))
            lab, val = min(c, key=lambda x: abs(x[1] - ref))
            return (str(lab), float(val), abs(val - ref) / abs(ref) * 100.0)

        bo_lab, bo_val, bo_err = _best(1, lMw)
        bt_lab, bt_val, bt_err = _best(2, ltau)
        return {
            "Mw": om, "tau": float(out.get("tau", np.nan)),
            "spread_pct": (spr / abs(om) * 100.0) if (np.isfinite(om) and om) else float("nan"),
            "sel_dist": float(out.get("sel_dist", np.nan)),
            "n_methods": int(out.get("n_omega", 0)),
            "per_method": per_method,
            "best_Mw": bo_val, "best_Mw_method": bo_lab, "best_Mw_err_pct": bo_err,
            "best_tau": bt_val, "best_tau_method": bt_lab, "best_tau_err_pct": bt_err,
        }
    except Exception:
        return {"Mw": float("nan"), "tau": float("nan"),
                "spread_pct": float("nan"), "sel_dist": float("nan"), "n_methods": 0,
                "per_method": [], "best_Mw": float("nan"), "best_Mw_method": None,
                "best_Mw_err_pct": float("nan"), "best_tau": float("nan"),
                "best_tau_method": None, "best_tau_err_pct": float("nan")}


def pct_err(val, ref) -> float:
    """Return an absolute percentage error, or ``NaN`` for invalid inputs."""
    if not np.isfinite(val) or abs(ref) < 1e-30:
        return float("nan")
    return abs(val - ref) / abs(ref) * 100.0


# ---------------------------------------------------------------------------
# Parallel QNM extraction workers
#
# The mode-selective ensemble scans fitting windows and model orders for each
# field. Extraction is independent across samples and uses NumPy/SciPy only, so
# it is distributed across worker processes after neural-operator inference.
# ---------------------------------------------------------------------------
_EVALG: Dict[str, object] = {}


def _eval_qnm_init(g: Dict[str, object]) -> None:
    """Initialise shared evaluation arrays and limit nested thread pools."""

    # One BLAS thread per process prevents nested parallelism during the small
    # least-squares and singular-value decompositions used by the extractors.
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1)
    except Exception:
        pass
    _EVALG.update(g)


def _eval_qnm_work(i: int) -> dict:
    """Evaluate field and QNM metrics for one indexed test sample."""
    g = _EVALG
    tau = g["tau"]; sc = g["scri"]; P = g["P"]; qnm = g["qnm"]
    a = float(P[i, 0]); qref = qnm[i]
    wL = float(qref[0]); tL = float(qref[2])
    row = {
        "i": i, "a_over_M": a, "r0": float(P[i, 1]), "w": float(P[i, 2]),
        "leaver_Mw": wL, "leaver_tau": tL,
        "field_rl2_prior": float(g["fl_prior"][i]),
        "field_rl2_hybrid": float(g["fl_hyb"][i]),
        "field_rl2_richardson": float(g["fl_rich"][i]),
        "qnm": {},
    }
    for name, RE, IM in (("prior", "up4_re", "up4_im"),
                         ("hybrid", "hyb_re", "hyb_im"),
                         ("richardson", "rich_re", "rich_im"),
                         ("fine", "fine_re", "fine_im")):
        q = extract_qnm_scri(g[RE][i, :, sc], g[IM][i, :, sc], a, tau, qref)
        row["qnm"][name] = {
            "Mw": q["Mw"], "tau": q["tau"],
            "Mw_err_pct": pct_err(q["Mw"], wL),
            "tau_err_pct": pct_err(q["tau"], tL),
            "spread_pct": q["spread_pct"], "sel_dist": q["sel_dist"],
            "n_methods": q["n_methods"],
            "per_method": q.get("per_method", []),
            "best_Mw_err_pct": q.get("best_Mw_err_pct", float("nan")),
            "best_Mw_method": q.get("best_Mw_method"),
            "best_tau_err_pct": q.get("best_tau_err_pct", float("nan")),
            "best_tau_method": q.get("best_tau_method"),
        }
    return row


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def run_epoch(model, loader, device, optimizer=None) -> float:
    """Run one training or validation epoch and return sample-weighted MSE."""
    train = optimizer is not None
    model.train(train)
    total, count = 0.0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        bs = xb.shape[0]
        total += float(loss.item()) * bs
        count += bs
    return total / max(count, 1)


def train_model(model, Xtr, Ytr, Xva, Yva, cfg, device, out_dir) -> dict:
    """Optimise the residual operator and save the best validation checkpoint.

    Training uses Adam, cosine learning-rate annealing and patience-based early
    stopping. The returned history records the training and validation losses,
    learning rate, selected epoch and parameter count.
    """
    tcfg = cfg["train"]
    epochs = int(tcfg.get("epochs", 150))
    lr = float(tcfg.get("lr", 1.0e-3))
    wd = float(tcfg.get("weight_decay", 1.0e-6))
    batch = int(tcfg.get("batch_size", 8))
    patience = int(tcfg.get("patience", 30))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
        batch_size=batch, shuffle=True, num_workers=0, pin_memory=(device == "cuda"),
        drop_last=False,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Yva)),
        batch_size=batch, shuffle=False, num_workers=0, pin_memory=(device == "cuda"),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    hist = {"train_mse": [], "val_mse": [], "lr": []}
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    since = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tr = run_epoch(model, tr_loader, device, optimizer)
        va = run_epoch(model, va_loader, device, None)
        scheduler.step()
        hist["train_mse"].append(tr)
        hist["val_mse"].append(va)
        hist["lr"].append(float(optimizer.param_groups[0]["lr"]))
        improved = va < best_val - 1e-12
        if improved:
            best_val = va
            best_state = {
                k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                for k, v in model.state_dict().items()
            }
            best_epoch = ep
            since = 0
        else:
            since += 1
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep:3d}/{epochs}  train {tr:.4e}  val {va:.4e}  "
                  f"best {best_val:.4e}@{best_epoch}  lr {hist['lr'][-1]:.2e}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if since >= patience:
            print(f"  early stop at epoch {ep} (no val improvement for {patience})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_mse"] = best_val
    hist["best_epoch"] = best_epoch
    hist["model_params"] = count_parameters(model)
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump(hist, fh, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    return hist


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, device, batch=8) -> np.ndarray:
    """Evaluate ``model`` on a NumPy tensor in non-overlapping batches."""
    model.eval()
    outs = []
    for lo in range(0, X.shape[0], batch):
        xb = torch.from_numpy(X[lo:lo + batch]).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, test, asm_test, split_test, cfg, device, out_dir) -> dict:
    """Evaluate held-out fields and QNM estimates and write JSON summaries.

    The numerical prior, hFNO field and Richardson field are compared with the
    fine reference over the full space-time domain. QNMs are extracted at
    future null infinity for each field and aggregated overall and by spin.
    """
    tau = split_test["tau"]
    scri = int(split_test["scri_idx_fine"])
    P = np.asarray(split_test["P"])           # (N,3) a/M, r0, w
    qnm = np.asarray(split_test["qnm"])       # (N,3) Mw_R, Mw_I, tau/M
    N = P.shape[0]

    scale = asm_test["scale"]                 # (N,) scalar-norm or (N,Ntau) envelope-norm
    Yn = asm_test["Y"]                         # (N,2,Ntau,Nf) normalised Richardson target
    up4_re = asm_test["up4_re"]; up4_im = asm_test["up4_im"]
    fine_re = asm_test["fine_re"]; fine_im = asm_test["fine_im"]

    pred = predict(model, asm_test["X"], device, batch=int(cfg["train"].get("batch_size", 8)))
    # Scalar normalisation yields one value per sample; envelope normalisation
    # yields one value per sample and time coordinate.
    sB = scale[:, :, None] if scale.ndim == 2 else scale[:, None, None]
    # reconstruct physical fields
    hyb_re = up4_re + sB * pred[:, 0]
    hyb_im = up4_im + sB * pred[:, 1]
    rich_re = up4_re + sB * Yn[:, 0]
    rich_im = up4_im + sB * Yn[:, 1]

    # --- field rel-L2 (full 2-D) ---
    fl_prior = rel_l2_complex(up4_re, up4_im, fine_re, fine_im)
    fl_hyb = rel_l2_complex(hyb_re, hyb_im, fine_re, fine_im)
    fl_rich = rel_l2_complex(rich_re, rich_im, fine_re, fine_im)

    # QNM extraction at future null infinity. The per-sample labelled mode is
    # read from the corpus and the independent samples are processed in parallel.
    gvars = dict(
        tau=tau, scri=scri, P=P, qnm=qnm,
        up4_re=up4_re, up4_im=up4_im, hyb_re=hyb_re, hyb_im=hyb_im,
        rich_re=rich_re, rich_im=rich_im, fine_re=fine_re, fine_im=fine_im,
        fl_prior=fl_prior, fl_hyb=fl_hyb, fl_rich=fl_rich,
    )
    n_workers = int(cfg.get("eval", {}).get("qnm_workers", min(16, os.cpu_count() or 1)))
    t_qnm = time.time()
    if n_workers > 1:
        with Pool(processes=n_workers, initializer=_eval_qnm_init,
                  initargs=(gvars,)) as pool:
            rows = list(pool.imap_unordered(_eval_qnm_work, range(N)))
        rows.sort(key=lambda r: r["i"])
    else:
        _eval_qnm_init(gvars)
        rows = [_eval_qnm_work(i) for i in range(N)]
    print(f"  QNM consensus extracted {N}/{N} (ensemble, {n_workers} workers) "
          f"in {time.time()-t_qnm:.0f}s", flush=True)

    with open(os.path.join(out_dir, "per_sample.json"), "w") as fh:
        json.dump(rows, fh, indent=2)

    # --- aggregate ---
    def agg(key_path):
        """Aggregate finite values selected by a nested key path."""

        vals = []
        for r in rows:
            v = r
            for k in key_path:
                v = v[k]
            if isinstance(v, float) and np.isfinite(v):
                vals.append(v)
        vals = np.array(vals) if vals else np.array([np.nan])
        return {"mean": float(np.nanmean(vals)), "median": float(np.nanmedian(vals)),
                "max": float(np.nanmax(vals)), "p90": float(np.nanpercentile(vals, 90))}

    def _bin_median(idx, src, key):
        """Return a finite per-spin-bin median for one QNM summary."""

        v = [rows[i]["qnm"][src][key] for i in idx]
        v = [x for x in v if np.isfinite(x)]
        return float(np.median(v)) if v else float("nan")

    aM = P[:, 0]
    spin_bins = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.95)]
    by_spin = []
    for lo, hi in spin_bins:
        m = (aM >= lo) & (aM < hi)
        if not m.any():
            continue
        idx = np.where(m)[0]
        by_spin.append({
            "bin": [lo, hi], "n": int(m.sum()),
            # Per-bin medians, consistent with the population summary.
            "field_rl2_prior": float(np.median(fl_prior[m])),
            "field_rl2_hybrid": float(np.median(fl_hyb[m])),
            "field_rl2_richardson": float(np.median(fl_rich[m])),
            "qnm_Mw_err_prior": _bin_median(idx, "prior", "Mw_err_pct"),
            "qnm_Mw_err_hybrid": _bin_median(idx, "hybrid", "Mw_err_pct"),
            "qnm_Mw_err_fine": _bin_median(idx, "fine", "Mw_err_pct"),
            "qnm_tau_err_prior": _bin_median(idx, "prior", "tau_err_pct"),
            "qnm_tau_err_hybrid": _bin_median(idx, "hybrid", "tau_err_pct"),
            "qnm_tau_err_fine": _bin_median(idx, "fine", "tau_err_pct"),
            # Retrospective Leaver-closest estimator for each quantity.
            "qnm_Mw_err_prior_best": _bin_median(idx, "prior", "best_Mw_err_pct"),
            "qnm_Mw_err_hybrid_best": _bin_median(idx, "hybrid", "best_Mw_err_pct"),
            "qnm_Mw_err_fine_best": _bin_median(idx, "fine", "best_Mw_err_pct"),
            "qnm_tau_err_prior_best": _bin_median(idx, "prior", "best_tau_err_pct"),
            "qnm_tau_err_hybrid_best": _bin_median(idx, "hybrid", "best_tau_err_pct"),
            "qnm_tau_err_fine_best": _bin_median(idx, "fine", "best_tau_err_pct"),
        })

    gate = cfg.get("acceptance", {"field_rl2": 0.05, "qnm_Mw": 0.01, "qnm_tau": 0.05})
    field_pass = float(np.median(fl_hyb)) <= gate["field_rl2"]
    qnm_pass = (agg(["qnm", "hybrid", "Mw_err_pct"])["median"] <= gate["qnm_Mw"] * 100
                and agg(["qnm", "hybrid", "tau_err_pct"])["median"] <= gate["qnm_tau"] * 100)

    report = {
        "n_test": N,
        "field_rl2": {
            "prior": {"mean": float(np.mean(fl_prior)), "median": float(np.median(fl_prior))},
            "hybrid": {"mean": float(np.mean(fl_hyb)), "median": float(np.median(fl_hyb))},
            "richardson": {"mean": float(np.mean(fl_rich)), "median": float(np.median(fl_rich))},
            "hybrid_over_prior_factor": float(np.mean(fl_prior) / max(np.mean(fl_hyb), 1e-30)),
        },
        "qnm_Mw_err_pct": {
            "prior": agg(["qnm", "prior", "Mw_err_pct"]),
            "hybrid": agg(["qnm", "hybrid", "Mw_err_pct"]),
            "richardson": agg(["qnm", "richardson", "Mw_err_pct"]),
            "fine": agg(["qnm", "fine", "Mw_err_pct"]),
        },
        "qnm_tau_err_pct": {
            "prior": agg(["qnm", "prior", "tau_err_pct"]),
            "hybrid": agg(["qnm", "hybrid", "tau_err_pct"]),
            "fine": agg(["qnm", "fine", "tau_err_pct"]),
        },
        "qnm_Mw_err_pct_best": {
            "prior": agg(["qnm", "prior", "best_Mw_err_pct"]),
            "hybrid": agg(["qnm", "hybrid", "best_Mw_err_pct"]),
            "richardson": agg(["qnm", "richardson", "best_Mw_err_pct"]),
            "fine": agg(["qnm", "fine", "best_Mw_err_pct"]),
        },
        "qnm_tau_err_pct_best": {
            "prior": agg(["qnm", "prior", "best_tau_err_pct"]),
            "hybrid": agg(["qnm", "hybrid", "best_tau_err_pct"]),
            "fine": agg(["qnm", "fine", "best_tau_err_pct"]),
        },
        "qnm_spread_pct": {
            "prior": agg(["qnm", "prior", "spread_pct"]),
            "hybrid": agg(["qnm", "hybrid", "spread_pct"]),
            "richardson": agg(["qnm", "richardson", "spread_pct"]),
            "fine": agg(["qnm", "fine", "spread_pct"]),
        },
        "qnm_sel_dist": {
            "prior": agg(["qnm", "prior", "sel_dist"]),
            "hybrid": agg(["qnm", "hybrid", "sel_dist"]),
            "richardson": agg(["qnm", "richardson", "sel_dist"]),
            "fine": agg(["qnm", "fine", "sel_dist"]),
        },
        "by_spin": by_spin,
        "acceptance_gate": {
            "field_rl2_threshold": gate["field_rl2"],
            "field_rl2_hybrid_median": float(np.median(fl_hyb)),
            "field_pass": bool(field_pass),
            "qnm_pass": bool(qnm_pass),
            "overall_pass": bool(field_pass and qnm_pass),
        },
    }
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    # Retain the arrays required by the plotting stage.
    fields = dict(
        tau=tau, scri=scri, P=P, qnm=qnm, scale=scale,
        up4_re=up4_re, up4_im=up4_im, hyb_re=hyb_re, hyb_im=hyb_im,
        fine_re=fine_re, fine_im=fine_im,
        fl_prior=fl_prior, fl_hyb=fl_hyb, fl_rich=fl_rich, rows=rows,
        sigma=split_test["sigma_fine"],
    )
    return report, fields


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(hist, fields, out_dir):
    """Generate training, field-error, waveform and QNM summary figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = os.path.join(out_dir, "figs")
    os.makedirs(figs, exist_ok=True)

    tau = fields["tau"]; sigma = fields["sigma"]; scri = fields["scri"]
    P = fields["P"]; aM = P[:, 0]
    ic = int(np.argmin(np.abs(aM - 0.7)))      # canonical mid-spin sample

    # Loss history, omitted when evaluation-only mode has no training record.
    if hist.get("train_mse"):
        plt.figure(figsize=(6, 4))
        plt.semilogy(hist["train_mse"], label="train")
        plt.semilogy(hist["val_mse"], label="val")
        plt.axvline(hist.get("best_epoch", 1) - 1, color="k", ls="--", lw=0.8, label=f"best@{hist.get('best_epoch', '?')}")
        plt.xlabel("epoch"); plt.ylabel("normalised MSE"); plt.legend()
        plt.title("Kerr hybrid training"); plt.tight_layout()
        plt.savefig(os.path.join(figs, "hybrid_loss.png"), dpi=130); plt.close()

    # Pointwise magnitude-error heatmaps for the canonical sample.
    def cmag_err(are, aim, bre, bim):
        """Return the pointwise difference between complex magnitudes."""

        return np.abs(np.sqrt(are ** 2 + aim ** 2) - np.sqrt(bre ** 2 + bim ** 2))
    ep = cmag_err(fields["up4_re"][ic], fields["up4_im"][ic], fields["fine_re"][ic], fields["fine_im"][ic])
    eh = cmag_err(fields["hyb_re"][ic], fields["hyb_im"][ic], fields["fine_re"][ic], fields["fine_im"][ic])
    vmax = max(ep.max(), eh.max(), 1e-30)
    from matplotlib.colors import LogNorm
    panels = (
        ("baseline", "numerical prior", ep),
        ("hybrid", "hFNO-corrected field", eh),
    )
    for name, field_label, E in panels:
        plt.figure(figsize=(6, 4))
        plt.pcolormesh(sigma, tau, np.maximum(E, vmax * 1e-6), shading="auto",
                       cmap="magma_r", norm=LogNorm(vmin=vmax * 1e-5, vmax=vmax))
        plt.colorbar(label="absolute magnitude error")
        plt.xlabel(r"$\sigma$"); plt.ylabel(r"$\tau/M$")
        plt.title(rf"Pointwise magnitude error: {field_label} ($a/M={aM[ic]:.2f}$)")
        plt.tight_layout()
        plt.savefig(os.path.join(figs, f"hybrid_pointwise_error_{name}.png"), dpi=200); plt.close()

    # Ringdown at future null infinity for the canonical sample, using the
    # colour convention shared by the Schwarzschild figures.
    plt.figure(figsize=(7, 4))
    plt.plot(tau, fields["fine_re"][ic, :, scri], color="C0", ls="-", lw=1.4,
             label=r"$N=801$ reference field")
    plt.plot(tau, fields["up4_re"][ic, :, scri], color="0.5", ls=":", lw=1.2,
             label="Numerical prior")
    plt.plot(tau, fields["hyb_re"][ic, :, scri], color="C1", ls="--", lw=1.3,
             label="hFNO-corrected field")
    plt.xlabel(r"$\tau/M$"); plt.ylabel(r"$\mathrm{Re}\,\psi$ at $\mathcal{I}^{+}$"); plt.legend(frameon=False)
    plt.title(rf"Kerr ringdown at $\mathcal{{I}}^{{+}}$ ($a/M={aM[ic]:.2f}$)"); plt.tight_layout()
    plt.savefig(os.path.join(figs, "hybrid_ringdown_scri.png"), dpi=200); plt.close()

    # Population field error as a function of spin.
    plt.figure(figsize=(6, 4))
    plt.scatter(aM, 100 * fields["fl_prior"], s=16, c="0.5", label="Numerical prior")
    plt.scatter(aM, 100 * fields["fl_hyb"], s=16, c="C1", label="hFNO-corrected field")
    plt.scatter(aM, 100 * fields["fl_rich"], s=12, c="C2", marker="x", label="Richardson field")
    plt.axhline(5.0, color="k", ls="--", lw=0.8, label="5% threshold")
    plt.xlabel(r"$a/M$"); plt.ylabel("relative field error (%)"); plt.yscale("log"); plt.legend(frameon=False, fontsize=8)
    plt.title(r"Field error vs spin"); plt.tight_layout()
    plt.savefig(os.path.join(figs, "hybrid_field_vs_spin.png"), dpi=200); plt.close()

    # Retrospective frequency error used by the report table.
    rows = fields["rows"]
    plt.figure(figsize=(6, 4))
    for key, c, lab in (("prior", "0.5", "Numerical prior"),
                        ("hybrid", "C1", "hFNO-corrected field"),
                        ("fine", "C0", r"$N=801$ reference field")):
        ys = [r["qnm"][key]["best_Mw_err_pct"] for r in rows]
        plt.scatter(aM, ys, s=16, c=c, label=lab)
    plt.axhline(1.0, color="k", ls="--", lw=0.8, label="1% threshold")
    plt.xlabel(r"$a/M$"); plt.ylabel(r"$|\Delta\omega|/\omega$ (\%)"); plt.yscale("log"); plt.legend(frameon=False, fontsize=8)
    plt.title(r"Frequency error vs spin (at $\mathcal{I}^{+}$)"); plt.tight_layout()
    plt.savefig(os.path.join(figs, "hybrid_qnm_vs_spin.png"), dpi=200); plt.close()

    # Retrospective damping-time error used by the report table.
    plt.figure(figsize=(6, 4))
    for key, c, lab in (("prior", "0.5", "Numerical prior"),
                        ("hybrid", "C1", "hFNO-corrected field"),
                        ("fine", "C0", r"$N=801$ reference field")):
        ys = [r["qnm"][key]["best_tau_err_pct"] for r in rows]
        plt.scatter(aM, ys, s=16, c=c, label=lab)
    plt.axhline(5.0, color="k", ls="--", lw=0.8, label="5% threshold")
    plt.xlabel(r"$a/M$"); plt.ylabel(r"$|\Delta T_{\mathrm{d}}|/T_{\mathrm{d}}$ (\%)"); plt.yscale("log"); plt.legend(frameon=False, fontsize=8)
    plt.title(r"Damping-time error vs spin (at $\mathcal{I}^{+}$)"); plt.tight_layout()
    plt.savefig(os.path.join(figs, "hybrid_tau_vs_spin.png"), dpi=200); plt.close()

    print(f"  wrote figures to {figs}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Run training or evaluation from a command-line configuration."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny dry run on CPU")
    ap.add_argument("--eval-only", action="store_true",
                    help="load out_dir/model.pt and re-run eval/plots only (no training)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 0)))

    data_dir = cfg["data"]["dir"]
    target_mode = cfg["data"].get("target_mode", "richardson")
    prior_grid = cfg["data"].get("prior_grid")          # e.g. "k8" (decoupled) or None
    richardson_p = int(cfg["data"].get("richardson_p", 2))
    norm_mode = cfg["data"].get("norm_mode", "scalar")  # scalar or time-dependent scale
    envelope_floor = float(cfg["data"].get("envelope_floor", 1.0e-5))
    residual_gate = bool(cfg["data"].get("residual_gate", False))  # optional amplitude gate
    gate_floor = float(cfg["data"].get("gate_floor", 0.02))
    out_dir = cfg["logging"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    print(f"[KERR-HYBRID] device={device} target_mode={target_mode} "
          f"prior_grid={prior_grid or 'k4(coupled)'} richardson_p={richardson_p} "
          f"norm_mode={norm_mode} gate={residual_gate}{'' if not residual_gate else f'@{gate_floor}'} "
          f"out_dir={out_dir}", flush=True)

    # ---- load splits ----
    t0 = time.time()
    tr = load_split(os.path.join(data_dir, "dataset_train.npz"), "train")
    va = load_split(os.path.join(data_dir, "dataset_val.npz"), "val")
    te = load_split(os.path.join(data_dir, "dataset_test.npz"), "test")
    print(f"[KERR-HYBRID] loaded splits in {time.time()-t0:.0f}s "
          f"(train {tr['P'].shape[0]}, val {va['P'].shape[0]}, test {te['P'].shape[0]})", flush=True)

    if args.smoke:
        # Reduce sample counts and temporal resolution for a CPU pipeline check.
        for d, n in ((tr, 8), (va, 4), (te, 4)):
            for k in list(d):
                if k.startswith("psi_") or k in ("P", "qnm"):
                    d[k] = d[k][:n]
            d["tau"] = d["tau"][::2]
            for k in list(d):
                if k.startswith("psi_"):
                    d[k] = d[k][:, ::2, :]
        cfg["fno"]["modes_tau"] = 16
        cfg["fno"]["modes_sigma"] = 12
        cfg["fno"]["hidden_channels"] = 16

    # ---- upsample matrices (once) ----
    W_k4 = build_upsample_matrix(tr["sigma_k4"], tr["sigma_fine"])
    W_k2 = build_upsample_matrix(tr["sigma_k2"], tr["sigma_fine"])
    # The reported N=101 prior is interpolated independently from the N=401 and
    # N=201 fields used to form the Richardson target.
    W_prior = (build_upsample_matrix(tr[f"sigma_{prior_grid}"], tr["sigma_fine"])
               if prior_grid else None)

    # ---- assemble ----
    t0 = time.time()
    _asm_kw = dict(W_prior=W_prior, prior_key=(prior_grid or "k8"),
                   richardson_p=richardson_p, norm_mode=norm_mode,
                   envelope_floor=envelope_floor,
                   residual_gate=residual_gate, gate_floor=gate_floor)
    asm_tr = assemble(tr, W_k4, W_k2, target_mode=target_mode, return_eval=False, **_asm_kw)
    asm_va = assemble(va, W_k4, W_k2, target_mode=target_mode, return_eval=False, **_asm_kw)
    asm_te = assemble(te, W_k4, W_k2, target_mode=target_mode, return_eval=True, **_asm_kw)
    print(f"[KERR-HYBRID] assembled tensors in {time.time()-t0:.0f}s  "
          f"X_train {asm_tr['X'].shape}", flush=True)
    # Release raw training and validation fields after tensor assembly.
    del tr, va

    # ---- model ----
    model = build_hybrid_fno(cfg).to(device)
    print(f"[KERR-HYBRID] model params = {count_parameters(model):,}  "
          f"modes=({cfg['fno'].get('modes_tau',64)},{cfg['fno'].get('modes_sigma',24)})  "
          f"hidden={cfg['fno'].get('hidden_channels',48)}", flush=True)

    if args.smoke:
        cfg["train"]["epochs"] = 2
        cfg["train"]["patience"] = 5

    # ---- train (or load a saved model, if --eval-only) ----
    if args.eval_only:
        ckpt = os.path.join(out_dir, "model.pt")
        if not os.path.exists(ckpt):
            raise SystemExit(f"[KERR-HYBRID] --eval-only needs {ckpt}; restore it from Drive first")
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()
        print(f"[KERR-HYBRID] eval-only: loaded {ckpt}, skipping training", flush=True)
        try:
            with open(os.path.join(out_dir, "history.json")) as _fh:
                hist = json.load(_fh)
        except Exception:
            hist = {"train_mse": [], "val_mse": [], "best_epoch": 0}
    else:
        hist = train_model(model, asm_tr["X"], asm_tr["Y"], asm_va["X"], asm_va["Y"],
                           cfg, device, out_dir)
    del asm_tr, asm_va

    # ---- evaluate ----
    print("[KERR-HYBRID] evaluating test split ...", flush=True)
    report, fields = evaluate(model, te, asm_te, te, cfg, device, out_dir)

    # ---- plots ----
    make_plots(hist, fields, out_dir)

    # ---- summary ----
    fr = report["field_rl2"]; gq = report["acceptance_gate"]
    print("\n==================== KERR HYBRID SUMMARY ====================", flush=True)
    print(f" field rel-L2 (median): prior {fr['prior']['median']*100:.2f}%  "
          f"-> hybrid {fr['hybrid']['median']*100:.2f}%  "
          f"(Richardson target {fr['richardson']['median']*100:.2f}%)", flush=True)
    print(f" field factor (mean): {fr['hybrid_over_prior_factor']:.1f}x", flush=True)
    qh = report["qnm_Mw_err_pct"]
    print(f" QNM M*omega err (median %): prior {qh['prior']['median']:.3f}  "
          f"hybrid {qh['hybrid']['median']:.3f}  fine {qh['fine']['median']:.3f}", flush=True)
    print(f" acceptance gate: field_pass={gq['field_pass']} qnm_pass={gq['qnm_pass']} "
          f"OVERALL={gq['overall_pass']}", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
