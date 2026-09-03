"""Regenerate the reported Kerr figures from saved evaluation outputs.

The script reconstructs a canonical test field from the test corpus and trained
checkpoint, then produces the ringdown, pointwise-error and spin-dependent
summary figures. Plot styling is shared with the Schwarzschild results: the
N=801 reference result is blue, the hFNO-corrected result is orange and the
numerical prior is grey. QNM panels use the stored per-sample estimator
summaries.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from kerr.src.hybrid_data_pipe import load_split, build_upsample_matrix, assemble
from kerr.src.hybrid_fno import build_hybrid_fno

DEFAULT_PER_SAMPLE = os.path.join(
    _ROOT, "kerr", "outputs", "_run2_download", "per_sample.json"
)
DEFAULT_FIGS = os.path.join(_ROOT, "outputs", "kerr", "figs")

# Colour and line conventions shared by the report figures.
C_FINE = "C0"      # N=801 reference field: blue, solid.
C_HYB = "C1"       # hFNO-corrected field: orange, dashed.
C_PRIOR = "0.5"    # Numerical prior: grey, dotted.
C_RICH = "C2"      # Richardson-extrapolated field: green.

CFG = {"fno": {"modes_tau": 64, "modes_sigma": 24, "hidden_channels": 48,
               "n_layers": 4, "domain_padding": [0.08, 0.08],
               "positional_embedding": "grid"}}


def reconstruct_canonical(dataset_path, model_path):
    """Reconstruct the test sample nearest ``a/M=0.7`` from saved inputs."""
    import torch

    te = load_split(dataset_path, "test")
    W_k4 = build_upsample_matrix(te["sigma_k4"], te["sigma_fine"], k=5)
    W_k2 = build_upsample_matrix(te["sigma_k2"], te["sigma_fine"], k=5)
    W_k8 = build_upsample_matrix(te["sigma_k8"], te["sigma_fine"], k=5)
    asm = assemble(te, W_k4, W_k2, target_mode="richardson", return_eval=True,
                   W_prior=W_k8, prior_key="k8", richardson_p=4, norm_mode="scalar")
    tau = np.asarray(te["tau"]); sigma = np.asarray(te["sigma_fine"])
    scri = int(te["scri_idx_fine"]); aM = np.asarray(te["P"])[:, 0]
    ic = int(np.argmin(np.abs(aM - 0.7)))

    model = build_hybrid_fno(CFG)
    sd = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(asm["X"][ic:ic + 1])
        pred = model(xb).numpy()[0]  # (2, Ntau, Nf)
    s = float(asm["scale"][ic])
    up4_re, up4_im = asm["up4_re"][ic], asm["up4_im"][ic]
    fine_re, fine_im = asm["fine_re"][ic], asm["fine_im"][ic]
    hyb_re = up4_re + s * pred[0]
    hyb_im = up4_im + s * pred[1]
    return dict(tau=tau, sigma=sigma, scri=scri, aM=float(aM[ic]),
                up4_re=up4_re, up4_im=up4_im, fine_re=fine_re, fine_im=fine_im,
                hyb_re=hyb_re, hyb_im=hyb_im)


def plot_ringdown(f, fig_dir):
    """Plot the real waveform and complex magnitude at future null infinity."""
    tau, scri = f["tau"], f["scri"]
    fine = f["fine_re"][:, scri]
    prior = f["up4_re"][:, scri]
    hyb = f["hyb_re"][:, scri]
    # Complex magnitude used in the logarithmic lower panel.
    mag_fine = np.sqrt(f["fine_re"][:, scri] ** 2 + f["fine_im"][:, scri] ** 2)
    mag_prior = np.sqrt(f["up4_re"][:, scri] ** 2 + f["up4_im"][:, scri] ** 2)
    mag_hyb = np.sqrt(f["hyb_re"][:, scri] ** 2 + f["hyb_im"][:, scri] ** 2)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax1.plot(tau, fine, color=C_FINE, ls="-", lw=1.4, label=r"$N=801$ reference waveform")
    ax1.plot(tau, prior, color=C_PRIOR, ls=":", lw=1.2, label="Waveform from numerical prior")
    ax1.plot(tau, hyb, color=C_HYB, ls="--", lw=1.3, label="hFNO-corrected waveform")
    ax1.set_ylabel(r"$\mathrm{Re}\,\Psi$ at $\mathcal{I}^{+}$")
    ax1.legend(frameon=False)
    ax1.set_title(rf"Kerr ringdown at $\mathcal{{I}}^{{+}}$ ($a/M={f['aM']:.2f}$)")
    ax1.grid(True, alpha=0.3)
    ax2.semilogy(tau, mag_fine + 1e-30, color=C_FINE, ls="-", lw=1.4, label=r"$N=801$ reference waveform")
    ax2.semilogy(tau, mag_prior + 1e-30, color=C_PRIOR, ls=":", lw=1.2, label="Waveform from numerical prior")
    ax2.semilogy(tau, mag_hyb + 1e-30, color=C_HYB, ls="--", lw=1.3, label="hFNO-corrected waveform")
    ax2.set_xlabel(r"$\tau/M$")
    ax2.set_ylabel(r"$|\Psi|$ at $\mathcal{I}^{+}$")
    ax2.set_ylim(1e-5, None)
    ax2.legend(frameon=False)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "hybrid_ringdown_scri.png"), dpi=200)
    plt.close(fig)


def plot_pointwise(f, fig_dir):
    """Plot space-time magnitude errors for the prior and hFNO fields."""

    def cmag(are, aim, bre, bim):
        """Return the absolute difference between two complex magnitudes."""

        return np.abs(np.sqrt(are ** 2 + aim ** 2) - np.sqrt(bre ** 2 + bim ** 2))
    ep = cmag(f["up4_re"], f["up4_im"], f["fine_re"], f["fine_im"])
    eh = cmag(f["hyb_re"], f["hyb_im"], f["fine_re"], f["fine_im"])
    vmax = max(ep.max(), eh.max(), 1e-30)
    panels = (
        ("baseline", "numerical prior", ep),
        ("hybrid", "hFNO-corrected field", eh),
    )
    for name, field_label, E in panels:
        plt.figure(figsize=(6, 4))
        plt.pcolormesh(f["sigma"], f["tau"], np.maximum(E, vmax * 1e-6),
                       shading="auto", cmap="magma_r",
                       norm=LogNorm(vmin=vmax * 1e-5, vmax=vmax))
        plt.colorbar(label="absolute magnitude error")
        plt.xlabel(r"$\sigma$")
        plt.ylabel(r"$\tau/M$")
        plt.title(rf"Pointwise magnitude error: {field_label} ($a/M={f['aM']:.2f}$)")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"hybrid_pointwise_error_{name}.png"), dpi=200)
        plt.close()


def load_rows(per_sample_path):
    """Load the stored per-sample evaluation records."""
    with open(per_sample_path) as fh:
        return json.load(fh)


def plot_vs_spin(rows, fig_dir):
    """Plot field, frequency and damping-time errors against spin."""
    aM = np.array([r["a_over_M"] for r in rows])

    # Direct field errors relative to the fine reference.
    plt.figure(figsize=(6, 4))
    plt.scatter(aM, [100 * r["field_rl2_prior"] for r in rows], s=16, color=C_PRIOR, label="Numerical prior")
    plt.scatter(aM, [100 * r["field_rl2_hybrid"] for r in rows], s=16, color=C_HYB, label="hFNO-corrected field")
    plt.scatter(aM, [100 * r["field_rl2_richardson"] for r in rows], s=12, color=C_RICH, marker="x", label="Richardson-extrapolated field")
    plt.xlabel(r"$a/M$")
    plt.ylabel(r"relative field error (%)")
    plt.yscale("log")
    plt.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=8)
    plt.title(r"Field error vs spin")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "hybrid_field_vs_spin.png"), dpi=200)
    plt.close()

    # Retrospective frequency summary used in the report.
    plt.figure(figsize=(6, 4))
    for key, c, lab in (("hybrid", C_HYB, "hFNO-corrected field"),
                        ("fine", C_FINE, r"$N=801$ reference field")):
        plt.scatter(aM, [r["qnm"][key]["best_Mw_err_pct"] for r in rows], s=16, color=c, label=lab)
    plt.axhline(1.0, color="k", ls="--", lw=0.8, label="1% threshold")
    plt.xlabel(r"$a/M$")
    plt.ylabel(r"$|\Delta\omega|/\omega$ (\%)")
    plt.yscale("log")
    plt.legend(frameon=False, fontsize=8)
    plt.title(r"Frequency error vs spin (at $\mathcal{I}^{+}$)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "hybrid_qnm_vs_spin.png"), dpi=200)
    plt.close()

    # Retrospective damping-time summary used in the report.
    plt.figure(figsize=(6, 4))
    for key, c, lab in (("hybrid", C_HYB, "hFNO-corrected field"),
                        ("fine", C_FINE, r"$N=801$ reference field")):
        plt.scatter(aM, [r["qnm"][key]["best_tau_err_pct"] for r in rows], s=16, color=c, label=lab)
    plt.axhline(5.0, color="k", ls="--", lw=0.8, label="5% threshold")
    plt.xlabel(r"$a/M$")
    plt.ylabel(r"$|\Delta T_{\mathrm{d}}|/T_{\mathrm{d}}$ (\%)")
    plt.yscale("log")
    plt.legend(frameon=False, fontsize=8)
    plt.title(r"Damping-time error vs spin (at $\mathcal{I}^{+}$)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "hybrid_tau_vs_spin.png"), dpi=200)
    plt.close()


def print_table(rows):
    """Print spin-binned median field and QNM errors."""
    aM = np.array([r["a_over_M"] for r in rows])
    bins = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.95)]

    def med(vals):
        """Return the median of the finite values in ``vals``."""

        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.median(vals)) if vals else float("nan")

    print("\n=== BY-SPIN (field medians; retrospective QNM lower envelope) ===")
    hdr = ("bin", "n", "fld_pri", "fld_hyb", "fld_rich",
           "Mw_hyb", "Mw_fine", "tau_hyb", "tau_fine")
    print("{:>10} {:>3} {:>7} {:>7} {:>8} {:>7} {:>7} {:>8} {:>8}".format(*hdr))
    for lo, hi in bins:
        idx = [i for i in range(len(rows)) if lo <= aM[i] < hi]
        if not idx:
            continue
        f_pri = med([100 * rows[i]["field_rl2_prior"] for i in idx])
        f_hyb = med([100 * rows[i]["field_rl2_hybrid"] for i in idx])
        f_ric = med([100 * rows[i]["field_rl2_richardson"] for i in idx])
        mw_hyb = med([rows[i]["qnm"]["hybrid"]["best_Mw_err_pct"] for i in idx])
        mw_fin = med([rows[i]["qnm"]["fine"]["best_Mw_err_pct"] for i in idx])
        tau_hyb = med([rows[i]["qnm"]["hybrid"]["best_tau_err_pct"] for i in idx])
        tau_fin = med([rows[i]["qnm"]["fine"]["best_tau_err_pct"] for i in idx])
        print("{:>10} {:>3d} {:7.2f} {:7.3f} {:8.4f} {:7.3f} {:7.3f} {:8.3f} {:8.3f}".format(
            f"[{lo},{hi}]", len(idx), f_pri, f_hyb, f_ric,
            mw_hyb, mw_fin, tau_hyb, tau_fin))

    allidx = list(range(len(rows)))
    print("\n=== POPULATION MEDIANS (retrospective QNM lower envelope) ===")
    print("field: prior {:.2f}  hybrid {:.3f}  richardson {:.4f}".format(
        med([100 * rows[i]["field_rl2_prior"] for i in allidx]),
        med([100 * rows[i]["field_rl2_hybrid"] for i in allidx]),
        med([100 * rows[i]["field_rl2_richardson"] for i in allidx])))
    for q in ("Mw", "tau"):
        print(f"{q}: hybrid {med([rows[i]['qnm']['hybrid'][f'best_{q}_err_pct'] for i in allidx]):.3f}  "
              f"fine {med([rows[i]['qnm']['fine'][f'best_{q}_err_pct'] for i in allidx]):.3f}")


def parse_args():
    """Return command-line arguments for figure regeneration."""
    parser = argparse.ArgumentParser(
        description="Regenerate Kerr paper figures from saved test and model artifacts."
    )
    parser.add_argument("--dataset", required=True, help="Path to dataset_test.npz")
    parser.add_argument("--model", required=True, help="Path to model.pt")
    parser.add_argument("--per-sample", default=DEFAULT_PER_SAMPLE,
                        help="Path to per_sample.json")
    parser.add_argument("--fig-dir", default=DEFAULT_FIGS,
                        help="Output directory for regenerated figures")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    rows = load_rows(args.per_sample)
    print_table(rows)
    plot_vs_spin(rows, args.fig_dir)
    print("[replot] vs-spin figures written")
    f = reconstruct_canonical(args.dataset, args.model)
    plot_ringdown(f, args.fig_dir)
    plot_pointwise(f, args.fig_dir)
    print("[replot] ringdown + pointwise figures written ->", args.fig_dir)
