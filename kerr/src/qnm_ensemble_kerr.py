"""Multi-estimator extraction of Kerr quasinormal modes.

The ensemble combines damped-cosine nonlinear least squares, ESPRIT, two-mode
fits and two-dimensional fitting-window scans. For a single complex Kerr mode
at future null infinity,

``psi(tau)=A exp(-i*omega*tau)``, with ``omega=omega_R-i*omega_I``,

the real part is

    Re psi(tau) = |A| exp(-omega_I tau) cos(omega_R tau + arg A),

so real-field estimators may be applied independently to both components. For
non-zero spin, complex phase and complex ESPRIT estimators provide additional
measurements. When the labelled mode is supplied, multimode methods select the
nearest candidate pole before a relative-frequency identity filter is applied.

:func:`extract_qnm_kerr_ensemble` returns robust consensus frequencies and
damping times, between-estimator spreads, retained-estimator counts and,
optionally, the complete method table. At zero spin, complex-only estimators are
omitted and the calculation reduces to the real-field ensemble.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from kerr.src.extractor_m4 import (
    qnm_method_1,
    qnm_method_2_2d_scan,
    qnm_method_3_esprit,
    qnm_method_4_two_mode,
    qnm_method_5_2d_scan,
    qnm_complex_2d_scan,
    qnm_complex_esprit,
    envelope_tail_cap,
)

# Spin-scaled fitting-window parameters shared with ``kv3_qnm``.
N_STARTS, N_ENDS = 8, 6
T0_LO_FAC, T0_HI_FAC = 4.0, 9.0
TE_LO_FAC, TE_HI_FAC = 10.0, 14.0
MIN_WINDOW_FAC = 3.0
TAIL_CAP_SLOPE_FRAC = 0.7
TAIL_CAP_SMOOTH_FAC = 0.6
TAIL_CAP_PERSIST_FRAC = 1.5
TAIL_MIN_WINDOW_FAC = 2.0
TAIL_TE_LO_FAC = 3.0

# ESPRIT model orders accommodate the conjugate signal and additional modes.
ESPRIT_K_REAL = 4
ESPRIT_K_CPLX = 3

# Mode-selective extraction for a labelled mode. At high angular number and
# spin, slowly decaying late-time components can dominate the single-mode
# fitting interval. Multimode estimators therefore identify the pole nearest the
# supplied Leaver target over an earlier ringdown band.
TARGET_T0_LO_FAC, TARGET_T0_HI_FAC = 2.0, 5.0
TARGET_T1_LO_FAC, TARGET_T1_HI_FAC = 7.0, 12.0
TARGET_N_T0, TARGET_N_T1 = 3, 3
TARGET_MIN_WINDOW_FAC = 3.0
TARGET_ESPRIT_K_REAL = 6
TARGET_ESPRIT_K_CPLX = (3, 4, 5, 6)
# Retain candidates within a relative-frequency band around the labelled pole.
# The fitted values themselves are not replaced by the reference value.
TARGET_REL_GATE = 0.12


def _scan_windows(tau_ref: float, tau_final: float):
    """Return the spin-scaled start/end ranges for the standard window scan."""
    t0_lo, t0_hi = T0_LO_FAC * tau_ref, T0_HI_FAC * tau_ref
    te_lo = TE_LO_FAC * tau_ref
    te_hi = min(TE_HI_FAC * tau_ref, tau_final - 0.5 * tau_ref)
    return t0_lo, t0_hi, te_lo, te_hi, MIN_WINDOW_FAC * tau_ref


def _apply_tail_cap(tau, psi, tau_ref, t0_lo, t0_hi, te_lo, te_hi, min_w):
    """Restrict the fitting interval when the envelope enters a late-time tail."""
    te_cap = envelope_tail_cap(
        tau, psi, tau_ref, t_search_start=t0_lo,
        slope_frac=TAIL_CAP_SLOPE_FRAC, smooth_frac=TAIL_CAP_SMOOTH_FAC,
        persist_frac=TAIL_CAP_PERSIST_FRAC,
    )
    if te_cap < te_hi:
        te_hi = te_cap
        min_w = min(min_w, TAIL_MIN_WINDOW_FAC * tau_ref)
        t0_lo = min(t0_lo, te_cap - min_w - tau_ref)
        t0_hi = min(t0_hi, te_cap - min_w)
        te_lo = max(te_cap - TAIL_TE_LO_FAC * tau_ref, t0_lo + min_w)
    return t0_lo, t0_hi, te_lo, te_hi, min_w, float(te_cap)


def _esprit_real_median(tau, yr, t0_lo, te_lo, te_hi, tau_ref) -> float:
    """Return the median dominant frequency over real-ESPRIT sub-windows."""
    oms = []
    starts = np.linspace(t0_lo, t0_lo + 2.0 * tau_ref, 3)
    for t0 in starts:
        r = qnm_method_3_esprit(tau, yr, float(t0), float(te_hi),
                                K=ESPRIT_K_REAL)
        om = r.get("omega", np.nan)
        if np.isfinite(om):
            oms.append(abs(float(om)))
    return float(np.median(oms)) if oms else float("nan")


def _consensus(vals: List[float], rel_reject: float = 0.12
               ) -> Tuple[float, float, int]:
    """Estimate a robust centre and spread after MAD-based rejection.

    Values farther than ``max(rel_reject*abs(median),3*MAD)`` from the median
    are excluded before the final median and standard deviation are evaluated.
    """
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    tol = max(rel_reject * abs(med), 3.0 * mad)
    keep = np.abs(v - med) <= tol
    vk = v[keep] if keep.any() else v
    return float(np.median(vk)), float(np.std(vk)), int(vk.size)


# Helpers for selecting the labelled pole from multimode candidate lists. Each
# estimator retains its measured frequency after mode identification.

def _target_window_pairs(tau_ref: float, tau_final: float
                         ) -> List[Tuple[float, float]]:
    """Return valid mid-ringdown window pairs for target-mode extraction."""
    t0s = np.linspace(TARGET_T0_LO_FAC * tau_ref, TARGET_T0_HI_FAC * tau_ref,
                      TARGET_N_T0)
    hi = min(TARGET_T1_HI_FAC * tau_ref, tau_final - 0.5 * tau_ref)
    t1s = np.linspace(TARGET_T1_LO_FAC * tau_ref, hi, TARGET_N_T1)
    return [(float(t0), float(t1)) for t0 in t0s for t1 in t1s
            if t1 - t0 >= TARGET_MIN_WINDOW_FAC * tau_ref]


def _select_nearest_real(omegas, taus, target_R: float
                         ) -> Tuple[float, float, float]:
    """Select the positive-frequency real pole nearest ``target_R``."""
    best_o, best_t, best_d = float("nan"), float("nan"), float("inf")
    for o, t in zip(omegas, taus):
        o = float(o)
        if not np.isfinite(o) or o <= 0:
            continue
        d = abs(o - target_R)
        if d < best_d:
            best_o = o
            best_t = float(t) if np.isfinite(t) else float("nan")
            best_d = d
    return best_o, best_t, best_d


def _select_nearest_complex(modes, target: complex
                            ) -> Tuple[float, float, float]:
    """Pole nearest ``target`` (= omega_R - i*omega_I) in the complex plane."""
    best_o, best_t, best_d = float("nan"), float("nan"), float("inf")
    for m in modes:
        oR = m.get("omega_R", float("nan"))
        if not np.isfinite(oR) or oR <= 0:
            continue
        tk = m.get("tau", float("nan"))
        oI = (1.0 / tk) if (np.isfinite(tk) and tk > 0) else 0.0
        d = abs((oR - target.real) + 1j * (-oI - target.imag))
        if d < best_d:
            best_o = float(oR)
            best_t = float(tk) if np.isfinite(tk) else float("nan")
            best_d = float(d)
    return best_o, best_t, best_d


def _m3_target(tau, yr, pairs, target_R, K=TARGET_ESPRIT_K_REAL
               ) -> Tuple[float, float, float]:
    """Select real-ESPRIT target poles and aggregate over fitting windows."""
    os_, ts_, ds_ = [], [], []
    for (t0, t1) in pairs:
        r = qnm_method_3_esprit(tau, yr, t0, t1, K=K, use_analytic=True)
        o, t, d = _select_nearest_real(r.get("all_omegas", []),
                                       r.get("all_taus", []), target_R)
        if np.isfinite(o):
            os_.append(o); ts_.append(t); ds_.append(d)
    if not os_:
        return float("nan"), float("nan"), float("nan")
    return (float(np.median(os_)), float(np.nanmedian(ts_)),
            float(np.median(ds_)))


def _m4_target(tau, yr, pairs, target_R) -> Tuple[float, float, float]:
    """Select two-mode NLS target poles and aggregate over fitting windows."""
    os_, ts_ = [], []
    for (t0, t1) in pairs:
        r = qnm_method_4_two_mode(tau, yr, t0, t1)
        cand_o = [r.get("omega", float("nan")), r.get("omega1", float("nan"))]
        cand_t = [r.get("tau", float("nan")), r.get("tau1", float("nan"))]
        o, t, _ = _select_nearest_real(cand_o, cand_t, target_R)
        if np.isfinite(o):
            os_.append(o); ts_.append(t)
    if not os_:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(os_)), float(np.nanmedian(ts_)), float("nan")


def _cesprit_target(tau, psi, pairs, target,
                    K_list=TARGET_ESPRIT_K_CPLX) -> Tuple[float, float, float]:
    """Select complex-ESPRIT target poles across windows and model orders."""
    os_, ts_, ds_ = [], [], []
    for K in K_list:
        for (t0, t1) in pairs:
            r = qnm_complex_esprit(tau, psi, t0, t1, K=K)
            modes = r.get("all_modes") or r.get("modes") or []
            o, t, d = _select_nearest_complex(modes, target)
            if np.isfinite(o):
                os_.append(o); ts_.append(t); ds_.append(d)
    if not os_:
        return float("nan"), float("nan"), float("nan")
    return (float(np.median(os_)), float(np.nanmedian(ts_)),
            float(np.median(ds_)))


def extract_qnm_kerr_ensemble(
    tau: np.ndarray,
    psi: np.ndarray,
    a_over_M: float,
    tau_ref: float,
    tau_final: float,
    return_detail: bool = False,
    omega_target: complex | None = None,
) -> Dict[str, object]:
    """Estimate ``(omega_R,tau)`` with the multi-method Kerr ensemble.

    Parameters
    ----------
    tau
        Uniform time coordinate.
    psi
        Complex waveform at future null infinity.
    a_over_M
        Dimensionless spin; zero selects the real-field reduction.
    tau_ref
        Reference damping time used to scale the fitting windows.
    tau_final
        Final available time.
    return_detail
        Include the complete per-estimator table when true.
    omega_target
        Optional complex Leaver frequency for identifying a labelled mode among
        multimode candidates.

    Returns
    -------
    dict
        Consensus values, estimator spreads, retained counts and the applied
        late-time cap. Targeted extraction also reports selection distances and
        the number of single-mode candidates rejected by the identity filter.

    """
    tau = np.asarray(tau, dtype=float)
    psi = np.asarray(psi, dtype=complex)
    is_real = abs(a_over_M) < 1e-6

    t0_lo, t0_hi, te_lo, te_hi, min_w = _scan_windows(tau_ref, tau_final)
    te_cap = float(tau_final)
    if not is_real:
        t0_lo, t0_hi, te_lo, te_hi, min_w, te_cap = _apply_tail_cap(
            tau, psi, tau_ref, t0_lo, t0_hi, te_lo, te_hi, min_w)

    if (omega_target is not None) and (not is_real):
        return _ensemble_targeted(
            tau, psi, tau_ref, tau_final, te_cap, omega_target,
            t0_lo, t0_hi, te_lo, te_hi, min_w, return_detail)

    methods: List[Tuple[str, float, float]] = []

    def add(label, om, ta):
        """Append one estimator result with non-finite values mapped to NaN."""
        methods.append((label, float(om) if np.isfinite(om) else np.nan,
                        float(ta) if np.isfinite(ta) else np.nan))

    # Evaluate the real component and, for non-zero spin, the imaginary one.
    parts = [("re", psi.real)]
    if not is_real:
        parts.append(("im", psi.imag))

    for pname, yr in parts:
        yr = np.asarray(yr, dtype=float)
        # Damped-cosine nonlinear least squares over a two-dimensional scan.
        s2 = qnm_method_2_2d_scan(tau, yr, t0_lo, t0_hi, te_lo, te_hi,
                                  n_starts=N_STARTS, n_ends=N_ENDS,
                                  min_window=min_w)
        add(f"m2_{pname}", abs(s2.get("omega", np.nan)), s2.get("tau", np.nan))
        # Real ESPRIT aggregated over independent sub-windows.
        add(f"m3_{pname}",
            _esprit_real_median(tau, yr, t0_lo, te_lo, te_hi, tau_ref),
            np.nan)
        # Two-mode nonlinear least squares over the same window scan.
        s5 = qnm_method_5_2d_scan(tau, yr, t0_lo, t0_hi, te_lo, te_hi,
                                  n_starts=N_STARTS, n_ends=N_ENDS,
                                  ell=2, min_window=min_w)
        add(f"m5_{pname}", abs(s5.get("omega", np.nan)), s5.get("tau", np.nan))

    # Add complex phase and complex ESPRIT estimates for non-zero spin.
    if not is_real:
        cp = qnm_complex_2d_scan(tau, psi, t0_lo, t0_hi, te_lo, te_hi,
                                 n_starts=N_STARTS, n_ends=N_ENDS,
                                 min_window=min_w)
        add("cphase", abs(cp.get("omega", np.nan)), cp.get("tau", np.nan))
        ce = qnm_complex_esprit(tau, psi, t0_lo, te_hi, K=ESPRIT_K_CPLX)
        modes = ce.get("modes", [])
        if modes:
            add("cesprit", abs(modes[0]["omega_R"]), modes[0]["tau"])
        else:
            add("cesprit", np.nan, np.nan)

    om_vals = [m[1] for m in methods]
    ta_vals = [m[2] for m in methods]
    omega, omega_std, n_om = _consensus(om_vals)
    tau_c, tau_std, n_ta = _consensus(ta_vals)

    out: Dict[str, object] = {
        "omega": omega, "tau": tau_c,
        "omega_std": omega_std, "tau_std": tau_std,
        "n_omega": n_om, "n_tau": n_ta,
        "te_cap": te_cap,
    }
    if return_detail:
        out["methods"] = methods
    return out


def _ensemble_targeted(
    tau, psi, tau_ref, tau_final, te_cap, omega_target,
    t0_lo, t0_hi, te_lo, te_hi, min_w, return_detail,
) -> Dict[str, object]:
    """Form a mode-selective consensus around ``omega_target``.

    Real and complex multimode estimators select their nearest poles over a
    mid-ringdown window scan. Single-mode estimates are admitted only when their
    frequencies satisfy the relative target-mode criterion. ``sel_dist`` records
    the median complex distance between selected poles and the reference.
    """
    target_R = float(np.real(omega_target))
    # QNM convention omega_R - i*omega_I (omega_I > 0 for a decaying mode):
    wt = complex(target_R, -abs(float(np.imag(omega_target))))
    pairs = _target_window_pairs(tau_ref, tau_final)

    methods: List[Tuple[str, float, float]] = []
    sel_dists: List[float] = []

    # Independent target-selected multimode estimators.
    for pname, yr in (("re", np.asarray(psi.real, float)),
                      ("im", np.asarray(psi.imag, float))):
        o3, t3, d3 = _m3_target(tau, yr, pairs, target_R)
        methods.append((f"m3sel_{pname}", o3, t3))
        if np.isfinite(d3):
            sel_dists.append(d3)
        o4, t4, _ = _m4_target(tau, yr, pairs, target_R)
        methods.append((f"m4sel_{pname}", o4, t4))
    oc, tc, dc = _cesprit_target(tau, psi, pairs, wt)
    methods.append(("cesprit_sel", oc, tc))
    if np.isfinite(dc):
        sel_dists.append(dc)

    n_multi = len(methods)

    # Single-mode cross-checks from the late-ringdown band.
    s2re = qnm_method_2_2d_scan(tau, np.asarray(psi.real, float),
                                t0_lo, t0_hi, te_lo, te_hi,
                                n_starts=N_STARTS, n_ends=N_ENDS, min_window=min_w)
    s2im = qnm_method_2_2d_scan(tau, np.asarray(psi.imag, float),
                                t0_lo, t0_hi, te_lo, te_hi,
                                n_starts=N_STARTS, n_ends=N_ENDS, min_window=min_w)
    cp = qnm_complex_2d_scan(tau, psi, t0_lo, t0_hi, te_lo, te_hi,
                             n_starts=N_STARTS, n_ends=N_ENDS, min_window=min_w)
    single = [
        ("m2_re", abs(s2re.get("omega", np.nan)), s2re.get("tau", np.nan)),
        ("m2_im", abs(s2im.get("omega", np.nan)), s2im.get("tau", np.nan)),
        ("cphase", abs(cp.get("omega", np.nan)), cp.get("tau", np.nan)),
    ]
    methods.extend(single)

    # Apply the mode-identity criterion before forming the consensus.
    gate = TARGET_REL_GATE * abs(target_R)
    kept = [(l, o, t) for (l, o, t) in methods
            if np.isfinite(o) and abs(o - target_R) <= gate]
    single_labels = {"m2_re", "m2_im", "cphase"}
    n_drop = sum(1 for (l, o, t) in methods
                 if l in single_labels and np.isfinite(o)
                 and abs(o - target_R) > gate)

    if len(kept) >= 2:
        omega, omega_std, n_om = _consensus([o for (_, o, _) in kept])
        tau_c, tau_std, n_ta = _consensus(
            [t for (_, _, t) in kept if np.isfinite(t)])
    else:
        # If fewer than two candidates satisfy the identity criterion, retain
        # the multimode measurements while marking the damping estimate absent.
        mm = [o for (l, o, t) in methods[:n_multi] if np.isfinite(o)]
        omega, omega_std, n_om = (_consensus(mm) if mm
                                  else (float("nan"), float("nan"), 0))
        tau_c, tau_std, n_ta = float("nan"), float("nan"), 0

    out: Dict[str, object] = {
        "omega": omega, "tau": tau_c,
        "omega_std": omega_std, "tau_std": tau_std,
        "n_omega": n_om, "n_tau": n_ta,
        "te_cap": te_cap,
        "targeted": True,
        "sel_dist": float(np.median(sel_dists)) if sel_dists else float("nan"),
        "n_single_dropped": int(n_drop),
    }
    if return_detail:
        out["methods"] = methods
    return out
