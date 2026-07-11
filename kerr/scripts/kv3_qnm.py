"""Validate Kerr Teukolsky evolutions through QNM extraction.

The script evolves the spin-weight ``s=-2``, ``(ell,m)=(2,2)`` radial field,
records waveforms at future null infinity and finite-radius observers, and
compares extracted modes with :mod:`qnm` reference values. The validation covers
the zero-spin Bardeen--Press limit, the fundamental mode at several spins, and
the first overtone at ``a/M=0.9``.

Fitting windows scale with the reference damping time. Real damped-cosine scans
are used at zero spin; non-zero-spin fields use complex phase and ESPRIT
estimators. Resolution comparisons and between-window variation provide
numerical consistency checks.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_THIS, "..", "..")))

from kerr.src.teukolsky_minimal_gauge import (
    build_teukolsky_op,
    rhs_teuk,
    state_from_psi,
    cfl_dt,
    observer_index,
    scri_index,
)
from kerr.src.fd_stencils import d1_central
from kerr.src.mol_rk4 import integrate_state
from kerr.src.dissipation import ko_dissipation
from kerr.src.extractor_m4 import (
    qnm_method_5_2d_scan,
    qnm_method_2_2d_scan,
    qnm_complex_2d_scan,
    qnm_complex_phase,
    qnm_complex_esprit,
    qnm_method_2,
    envelope_tail_cap,
)
from kerr.src.qnm_kerr_reference import kerr_qnm


M = 1.0
ELL = 2
MM = 2
SAFETY = 0.4
SIGMA_KO = 0.2              # production value (KV.1/KV.2)
ID_R0 = 10.0
ID_WIDTH = 1.0
ID_AMP = 1.0
OBSERVERS_RM = {"scri": None, "r50M": 50.0, "r20M": 20.0, "r10M": 10.0}

# Fundamental-mode fitting begins after the faster first overtone, with
# ``tau_ot`` approximately ``tau_fund/3``, has decayed. The evolution length
# and two-dimensional plateau-scan interval are expressed in multiples of the
# reference damping time so that the analysis scales with spin:
#     t0 in [4, 9] tau_ref,  te in [10, 14] tau_ref  (te capped below tau_final)
# For tau_ot approximately tau_fund/3, its relative damping by t=4*tau_fund is
# exp(-12), reducing overtone contamination of the single-mode fit.
N_STARTS, N_ENDS = 8, 6
T0_LO_FAC, T0_HI_FAC = 4.0, 9.0
TE_LO_FAC, TE_HI_FAC = 10.0, 14.0
MIN_WINDOW_FAC = 3.0        # Minimum window length in units of tau_ref.
TAU_FINAL_FAC = 14.0        # Target evolution length in units of tau_ref.
TAU_FINAL_MIN, TAU_FINAL_MAX = 180.0, 220.0   # Validated duration bounds.

# Near-extremal late-time cap. ``envelope_tail_cap`` detects a persistent
# departure from the reference QNM decay rate and restricts the fitting window
# to the preceding ringdown. Persistence prevents isolated envelope minima from
# being identified as the onset of a tail.
TAIL_CAP_SLOPE_FRAC = 0.7   # cap where envelope decay slows below 0.7x QNM rate
TAIL_CAP_SMOOTH_FAC = 0.6   # half-width (in tau_ref) of the sliding slope fit
TAIL_CAP_PERSIST_FRAC = 1.5  # shallow run must last >=1.5 tau_ref to cap (a
                            # permanent tail, not a weakly-complex near-node dip)
TAIL_MIN_WINDOW_FAC = 2.0   # min (te - t0) in tau_ref when the cap is active
TAIL_TE_LO_FAC = 3.0        # te scan low edge = te_cap - 3 tau_ref when capped

# Consistency thresholds. Observers with relative plateau scatter below
# ``STD_TRUST_REL`` contribute to the median estimate; if fewer than two satisfy
# the threshold, all finite observers are retained.
STD_TRUST_REL = 1.0e-3
GATE_TOL = 1.0e-3           # 0.1% on M*omega_220
SPINS = (0.0, 0.5, 0.9)
GATE_SPINS = (0.0, 0.5, 0.9)

# First-overtone extraction at ``a/M=0.9``. Complex ESPRIT is evaluated over an
# early-ringdown window scan scaled by the fundamental damping time. Candidate
# overtones must decay faster than the fundamental.
OT_SPIN = 0.9
OT_K = 4                    # ESPRIT model order (2 QNM modes + transient/tail)
OT_T0_LO_FAC, OT_T0_HI_FAC = 2.5, 3.2   # window start in units of tau_fund
OT_WIN_FAC = 3.3                         # window length in units of tau_fund
OT_N_STARTS = 6
OT_OMEGA_TOL = 2.0e-2      # |Mw_ot - ref|/ref gate (overtone is weaker, ~near-degenerate)
OT_TAU_RATIO_MAX = 0.55    # tau_ot / tau_fund must be < this (a distinct faster mode)

OUTDIR = os.path.abspath(os.path.join(_THIS, "..", "outputs", "phase_b"))


def tau_final_for(tau_ref):
    """Return the bounded evolution duration for a reference damping time."""
    return float(min(TAU_FINAL_MAX, max(TAU_FINAL_MIN, TAU_FINAL_FAC * tau_ref)))


def scan_windows(tau_ref, tau_final):
    """Return spin-scaled bounds for the two-dimensional plateau scan."""
    t0_lo, t0_hi = T0_LO_FAC * tau_ref, T0_HI_FAC * tau_ref
    te_lo = TE_LO_FAC * tau_ref
    te_hi = min(TE_HI_FAC * tau_ref, tau_final - 0.5 * tau_ref)
    return t0_lo, t0_hi, te_lo, te_hi, MIN_WINDOW_FAC * tau_ref


def make_initial_pulse(amp, r0, width):
    """Return a Gaussian radial initial profile."""

    def psi0(r):
        """Evaluate the Gaussian profile at radial coordinates ``r``."""

        return amp * np.exp(-((r - r0) ** 2) / (2.0 * width ** 2))
    return psi0


def evolve(a_over_M, N, tau_final):
    """Evolve the Teukolsky field and record all configured observers.

    The returned ``series`` maps observer labels to complex waveforms; ``scri``
    denotes the sample nearest future null infinity.
    """
    ref = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    omega_ref = complex(ref.M_omega_R, ref.M_omega_I)
    op = build_teukolsky_op(
        N=N, a_over_M=a_over_M, M=M, ell=ELL, m=MM,
        omega_ref=omega_ref, include_potential=True,
    )
    dt = cfl_dt(op, safety=SAFETY)
    n_steps = int(np.ceil(tau_final / dt))
    dt = tau_final / n_steps
    record_every = max(1, int(round(0.05 / dt)))

    state0 = state_from_psi(make_initial_pulse(ID_AMP, ID_R0, ID_WIDTH), op, d1_central)
    observers = {}
    for label, rM in OBSERVERS_RM.items():
        observers[label] = scri_index(op) if rM is None else observer_index(op, rM)

    def rhs_fn(s):
        """Evaluate transport, source and dissipation terms for one state."""

        dPsi, dU, dW = rhs_teuk(s, op, d1_central)
        dU = dU + ko_dissipation(s[1], SIGMA_KO)
        dW = dW + ko_dissipation(s[2], SIGMA_KO)
        return dPsi, dU, dW

    t0 = time.time()
    state, taus, series = integrate_state(
        state0, dt, n_steps, rhs_fn,
        observer_field=0, record_every=record_every, observers=observers,
    )
    elapsed = time.time() - t0
    info = dict(
        N=N, dt=dt, n_steps=n_steps, record_every=record_every, elapsed=elapsed,
        finite_final=bool(all(np.all(np.isfinite(x)) for x in state)),
        sigma_obs={k: float(op.sigma[i]) for k, i in observers.items()},
        r_obs={k: float(op.r[i]) for k, i in observers.items()},
        max_abs_imag={k: float(np.max(np.abs(series[k].imag))) for k in observers},
        max_abs_real={k: float(np.max(np.abs(series[k].real))) for k in observers},
    )
    return op, taus, series, info


def err(om, ref_val):
    """Return the relative absolute error of a finite estimate."""
    return abs(om - ref_val) / abs(ref_val) if np.isfinite(om) else np.nan


def extract_fundamental(taus, y, is_real, tau_ref, tau_final):
    """Extract the fundamental mode with a two-dimensional window scan.

    Real fields use damped-cosine fits; complex fields use envelope and phase
    slopes with an optional late-time cap. The returned dictionary contains the
    frequency, damping time, plateau spreads and window bounds.
    """
    t0_lo, t0_hi, te_lo, te_hi, min_w = scan_windows(tau_ref, tau_final)
    if is_real:
        return qnm_method_2_2d_scan(
            taus, np.real(y), t0_lo, t0_hi, te_lo, te_hi,
            n_starts=N_STARTS, n_ends=N_ENDS, min_window=min_w,
        )
    te_cap = envelope_tail_cap(
        taus, y, tau_ref, t_search_start=t0_lo,
        slope_frac=TAIL_CAP_SLOPE_FRAC, smooth_frac=TAIL_CAP_SMOOTH_FAC,
        persist_frac=TAIL_CAP_PERSIST_FRAC,
    )
    if te_cap < te_hi:   # Restrict the scan to the interval before the tail.
        te_hi = te_cap
        min_w = min(min_w, TAIL_MIN_WINDOW_FAC * tau_ref)
        t0_lo = min(t0_lo, te_cap - min_w - tau_ref)
        t0_hi = min(t0_hi, te_cap - min_w)
        te_lo = max(te_cap - TAIL_TE_LO_FAC * tau_ref, t0_lo + min_w)
    out = qnm_complex_2d_scan(
        taus, y, t0_lo, t0_hi, te_lo, te_hi,
        n_starts=N_STARTS, n_ends=N_ENDS, min_window=min_w,
    )
    out["te_cap"] = float(te_cap)
    return out


def gate_estimate(per_obs):
    """Aggregate per-observer estimates after a plateau-scatter filter.

    Trust observers whose plateau relative scatter is < STD_TRUST_REL; the
    estimate is the median over trusted observers (>=2 required, else median
    over all finite). Returns (omega, tau, used_labels).
    """
    finite = [(l, o, t, s) for (l, o, t, s) in per_obs if np.isfinite(o) and np.isfinite(t)]
    trusted = [(l, o, t, s) for (l, o, t, s) in finite
               if np.isfinite(s) and abs(o) > 0 and (s / abs(o)) < STD_TRUST_REL]
    use = trusted if len(trusted) >= 2 else finite
    if not use:
        return np.nan, np.nan, []
    om = float(np.median([o for (_, o, _, _) in use]))
    ta = float(np.median([t for (_, _, t, _) in use]))
    return om, ta, [l for (l, _, _, _) in use]


def run_fundamental(a_over_M, resolutions, ref=None):
    """Extract the fundamental mode at one spin across spatial resolutions.

    a=0 uses the real single-mode 2D plateau scan; a>0 uses the complex one.
    Returns (by_N, ok) where by_N[N] = (omega, tau, used_labels) is the gate
    estimate and ``ok`` records whether the configured consistency thresholds
    are satisfied.
    """
    if ref is None:
        ref = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    is_real = (a_over_M == 0.0)
    tau_ref = ref.tau_over_M
    tau_final = tau_final_for(tau_ref)
    t0_lo, t0_hi, te_lo, te_hi, min_w = scan_windows(tau_ref, tau_final)
    kind = "REAL single-mode" if is_real else "COMPLEX single-mode"
    print(f"=== KV.3 fundamental (2,2,0)  a/M={a_over_M:.3f} ===", flush=True)
    print(f"  qnm ref: M*omega_R={ref.M_omega_R:.6f}  M*omega_I={ref.M_omega_I:.6f}  "
          f"tau/M={tau_ref:.4f}", flush=True)
    print(f"  {kind} 2D scan t0=[{t0_lo:.1f},{t0_hi:.1f}] te=[{te_lo:.1f},{te_hi:.1f}] "
          f"tau_final={tau_final:.1f} KO={SIGMA_KO}\n", flush=True)

    by_N = {}
    for N in resolutions:
        op, taus, series, info = evolve(a_over_M, N, tau_final)
        print(f"--- N={N}  dt={info['dt']:.3e} n_steps={info['n_steps']} "
              f"elapsed={info['elapsed']:.1f}s finite={info['finite_final']} ---", flush=True)
        per_obs = []
        for label, y in series.items():
            imag_frac = info["max_abs_imag"][label] / max(info["max_abs_real"][label], 1e-300)
            sm = extract_fundamental(taus, y, is_real=is_real,
                                     tau_ref=tau_ref, tau_final=tau_final)
            om, ta = sm.get("omega", np.nan), sm.get("tau", np.nan)
            om_std = sm.get("omega_std", np.nan)
            per_obs.append((label, om, ta, om_std))
            rel = (om_std / abs(om)) if (np.isfinite(om_std) and np.isfinite(om) and om != 0) else np.nan
            trust = "T" if (np.isfinite(rel) and rel < STD_TRUST_REL) else "."
            cap_str = ""
            if not is_real:
                tc = sm.get("te_cap", float("nan"))
                if np.isfinite(tc) and tc < te_hi:
                    cap_str = f" cap={tc:.0f}"
            print(f"  [{label:5s}] {trust} M*omega={om:.6f} (err {err(om, ref.M_omega_R):.2e}) "
                  f"tau/M={ta:.4f} (err {err(ta, ref.tau_over_M):.2e}) "
                  f"std={om_std:.1e} "
                  f"win=t0[{sm.get('t0_plateau_min', float('nan')):.0f},"
                  f"{sm.get('t0_plateau_max', float('nan')):.0f}]"
                  f"te[{sm.get('te_plateau_min', float('nan')):.0f},"
                  f"{sm.get('te_plateau_max', float('nan')):.0f}]"
                  f"{cap_str}"
                  f"  imag/real={imag_frac:.1e}",
                  flush=True)
        om_g, ta_g, used = gate_estimate(per_obs)
        by_N[N] = (om_g, ta_g, used)
        print(f"  --> N={N} gate estimate (median over {used}): "
              f"M*omega={om_g:.6f} (err {err(om_g, ref.M_omega_R):.2e})  "
              f"tau/M={ta_g:.4f} (err {err(ta_g, ref.tau_over_M):.2e})\n", flush=True)

    fine_om = by_N[resolutions[-1]][0]
    drift = (abs(by_N[resolutions[-1]][0] - by_N[resolutions[0]][0]) / ref.M_omega_R
             if all(np.isfinite(by_N[N][0]) for N in resolutions) else np.nan)
    ok = (np.isfinite(fine_om) and err(fine_om, ref.M_omega_R) <= GATE_TOL
          and np.isfinite(drift) and drift <= GATE_TOL)
    print(f"  a/M={a_over_M:.3f}: finest-grid omega err = {err(fine_om, ref.M_omega_R):.2e} "
          f"(gate <= {GATE_TOL:.0e}); across-N drift = {drift:.2e}  -> "
          f"{'PASS' if ok else 'CHECK'}\n", flush=True)
    return by_N, ok


def check_a0(resolutions=(401, 801, 1601)):
    """Evaluate the zero-spin Bardeen--Press consistency check."""
    return run_fundamental(0.0, resolutions)


def identify_overtone(modes, omega_fund):
    """Identify fundamental and first-overtone candidates from ESPRIT modes.

    ESPRIT can return spurious long-lived low-frequency modes (numerical
    tail/DC); the search is therefore restricted to a physical band around the
    fundamental frequency, Re(omega) in [0.5, 1.5] omega_fund (overtones of the
    same (l,m) cluster there); the fundamental is the longest-tau in-band mode,
    and the overtone the other in-band mode nearest in frequency, required to
    decay faster (tau_ot < OT_TAU_RATIO_MAX * tau_fund). If no faster in-band
    mode survives, no overtone is returned.
    """
    band = [m for m in modes
            if 0.5 * omega_fund < m["omega_R"] < 1.5 * omega_fund and m["tau"] > 0]
    if not band:
        return None, None
    band.sort(key=lambda m: -m["tau"])  # longest tau first
    fund = band[0]
    cand = [m for m in band[1:] if m["tau"] < OT_TAU_RATIO_MAX * fund["tau"]]
    if not cand:
        return fund, None
    cand.sort(key=lambda m: abs(m["omega_R"] - omega_fund))
    return fund, cand[0]


def run_overtone(a_over_M=OT_SPIN, resolutions=(401, 801, 1601)):
    """Extract the first overtone with complex ESPRIT over early windows.

    The reported value is the median over windows. Acceptance requires
    agreement with the reference frequency, faster damping than the fundamental
    and consistency across the supplied resolutions.
    """
    q0 = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    q1 = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=1)
    tau_f = q0.tau_over_M
    tau_final = tau_final_for(tau_f)
    t0s = np.linspace(OT_T0_LO_FAC * tau_f, OT_T0_HI_FAC * tau_f, OT_N_STARTS)
    win = OT_WIN_FAC * tau_f
    print(f"=== KV.3 first overtone (2,2,1)  a/M={a_over_M:.3f} ===", flush=True)
    print(f"  qnm ref: (2,2,0) Mw={q0.M_omega_R:.6f} tau/M={tau_f:.4f}   "
          f"(2,2,1) Mw={q1.M_omega_R:.6f} tau/M={q1.tau_over_M:.4f}", flush=True)
    print(f"  ESPRIT K={OT_K}  t0=[{t0s[0]:.1f},{t0s[-1]:.1f}] win={win:.1f} "
          f"(on r20M)  tau_final={tau_final:.1f}\n", flush=True)

    by_N = {}
    for N in resolutions:
        op, taus, series, info = evolve(a_over_M, N, tau_final)
        y = series["r20M"]
        ot_oms, ot_taus, f_oms, f_taus = [], [], [], []
        print(f"--- N={N}  dt={info['dt']:.3e} elapsed={info['elapsed']:.1f}s ---", flush=True)
        for t0 in t0s:
            es = qnm_complex_esprit(taus, y, float(t0), float(t0 + win), K=OT_K)
            fund, ot = identify_overtone(es.get("modes", []), q0.M_omega_R)
            if fund is not None:
                f_oms.append(fund["omega_R"]); f_taus.append(fund["tau"])
            if ot is not None:
                ot_oms.append(ot["omega_R"]); ot_taus.append(ot["tau"])
                tag = ""
            else:
                tag = "  (no overtone)"
            fo = fund["omega_R"] if fund else np.nan
            ft = fund["tau"] if fund else np.nan
            oo = ot["omega_R"] if ot else np.nan
            ot_t = ot["tau"] if ot else np.nan
            print(f"  [{t0:4.0f},{t0+win:4.0f}] fund(Mw={fo:.4f},tau={ft:.3f}) "
                  f"ot(Mw={oo:.4f},tau={ot_t:.3f}){tag}", flush=True)
        ot_om = float(np.median(ot_oms)) if ot_oms else np.nan
        ot_ta = float(np.median(ot_taus)) if ot_taus else np.nan
        n_res = len(ot_oms)
        by_N[N] = (ot_om, ot_ta, n_res)
        print(f"  --> N={N} overtone median (n={n_res}/{len(t0s)} windows): "
              f"Mw={ot_om:.6f} (err {err(ot_om, q1.M_omega_R):.2e})  "
              f"tau/M={ot_ta:.4f} (err {err(ot_ta, q1.tau_over_M):.2e})\n", flush=True)

    fine_om, fine_ta, n_res = by_N[resolutions[-1]]
    drift = (abs(by_N[resolutions[-1]][0] - by_N[resolutions[0]][0]) / q1.M_omega_R
             if all(np.isfinite(by_N[N][0]) for N in resolutions) else np.nan)
    resolved = (np.isfinite(fine_om) and err(fine_om, q1.M_omega_R) <= OT_OMEGA_TOL
                and np.isfinite(fine_ta) and fine_ta < OT_TAU_RATIO_MAX * tau_f
                and n_res >= max(2, OT_N_STARTS // 2)
                and np.isfinite(drift) and drift <= OT_OMEGA_TOL)
    print(f"  a/M={a_over_M:.3f}: overtone Mw err = {err(fine_om, q1.M_omega_R):.2e} "
          f"(gate <= {OT_OMEGA_TOL:.0e}); tau/M={fine_ta:.3f} (<{OT_TAU_RATIO_MAX*tau_f:.1f}); "
          f"across-N drift = {drift:.2e}  -> "
          f"{'RESOLVED' if resolved else 'NOT RESOLVED'}\n", flush=True)
    return by_N, resolved


def diag_a0(N=801):
    """Inspect zero-spin single-mode fits over several late-time windows.

    The diagnostic prints frequency, damping-time and signal-level estimates to
    distinguish stable ringdown plateaus from low-amplitude fitting intervals.
    """
    ref = kerr_qnm(a_over_M=0.0, ell=ELL, m=MM, n=0)
    print(f"=== KV.3 a=0 SINGLE-MODE diagnostic (N={N}) ===", flush=True)
    print(f"  ref: M*omega_R={ref.M_omega_R:.6f}  tau/M={ref.tau_over_M:.4f}\n", flush=True)
    op, taus, series, info = evolve(0.0, N, tau_final_for(ref.tau_over_M))
    print(f"  dt={info['dt']:.3e} n_steps={info['n_steps']} "
          f"elapsed={info['elapsed']:.1f}s finite={info['finite_final']}\n", flush=True)
    windows = [(40, 90), (40, 100), (50, 110), (50, 120), (60, 130), (70, 150), (90, 160)]
    for label, y in series.items():
        yr = np.real(y)
        peak = float(np.max(np.abs(yr)))
        print(f"  [{label:5s}] r={info['r_obs'][label]:8.3f}  peak|psi|={peak:.3e}", flush=True)
        for (ta, tb) in windows:
            try:
                m2 = qnm_method_2(taus, yr, float(ta), float(tb))
                om, tau = m2["omega"], m2["tau"]
                # Signal level within the fitting window relative to the peak.
                m = (taus >= ta) & (taus <= tb)
                lvl = float(np.max(np.abs(yr[m]))) / max(peak, 1e-300)
                print(f"      [{ta:3.0f},{tb:3.0f}] M*omega={abs(om):.6f} "
                      f"(err {err(abs(om), ref.M_omega_R):.2e}) tau/M={tau:.4f} "
                      f"(err {err(tau, ref.tau_over_M):.2e})  lvl={lvl:.1e}", flush=True)
            except Exception as exc:
                print(f"      [{ta:3.0f},{tb:3.0f}] fit failed: {exc}", flush=True)
        print("", flush=True)


def diag_overtone(N=801, a_over_M=0.9):
    """Inspect complex-ESPRIT overtone estimates across windows and orders.

    Scans early windows x model orders K and prints the two longest-lived
    physical modes so the fundamental (2,2,0) and overtone (2,2,1) can be
    identified. The overtone (tau ~ tau_fund/3) is only present early, so it
    must be read from a short window soon after the prompt transient.
    """
    q0 = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    q1 = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=1)
    tau_final = tau_final_for(q0.tau_over_M)
    print(f"=== KV.3 OVERTONE diagnostic  a/M={a_over_M:.3f}  N={N} ===", flush=True)
    print(f"  (2,2,0) Mw={q0.M_omega_R:.6f} tau/M={q0.tau_over_M:.4f}   "
          f"(2,2,1) Mw={q1.M_omega_R:.6f} tau/M={q1.tau_over_M:.4f}\n", flush=True)
    op, taus, series, info = evolve(a_over_M, N, tau_final)
    print(f"  dt={info['dt']:.3e} n_steps={info['n_steps']} elapsed={info['elapsed']:.1f}s\n",
          flush=True)
    y = series["r20M"]
    windows = [(20, 50), (20, 60), (25, 65), (30, 70), (30, 80), (35, 75), (40, 90)]
    for K in (2, 3, 4):
        print(f"  --- K={K} (model order) ---", flush=True)
        for (ta, tb) in windows:
            es = qnm_complex_esprit(taus, y, float(ta), float(tb), K=K)
            modes = es.get("modes", [])
            txt = []
            for mmode in modes[:3]:
                txt.append(f"(Mw={mmode['omega_R']:.4f},tau={mmode['tau']:.3f},"
                           f"|A|={mmode['amp']:.2e})")
            print(f"    [{ta:3.0f},{tb:3.0f}] " + "  ".join(txt), flush=True)
        print("", flush=True)


def _save_summary_npz(results_by_N, ot_by_N, resolutions, path):
    """Write resolution-dependent fundamental and overtone summaries to NPZ."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {"resolutions": np.asarray(resolutions, dtype=float)}
    for a, by_N in results_by_N.items():
        ref = kerr_qnm(a_over_M=a, ell=ELL, m=MM, n=0)
        data[f"fund_a{a:.3f}_omega"] = np.array(
            [by_N[N][0] for N in resolutions], dtype=float)
        data[f"fund_a{a:.3f}_tau"] = np.array(
            [by_N[N][1] for N in resolutions], dtype=float)
        data[f"fund_a{a:.3f}_omega_ref"] = float(ref.M_omega_R)
        data[f"fund_a{a:.3f}_tau_ref"] = float(ref.tau_over_M)
    ref1 = kerr_qnm(a_over_M=OT_SPIN, ell=ELL, m=MM, n=1)
    data[f"ot_a{OT_SPIN:.3f}_omega"] = np.array(
        [ot_by_N[N][0] for N in resolutions], dtype=float)
    data[f"ot_a{OT_SPIN:.3f}_tau"] = np.array(
        [ot_by_N[N][1] for N in resolutions], dtype=float)
    data[f"ot_a{OT_SPIN:.3f}_omega_ref"] = float(ref1.M_omega_R)
    data[f"ot_a{OT_SPIN:.3f}_tau_ref"] = float(ref1.tau_over_M)
    np.savez(path, **data)
    print(f"  saved summary -> {path}", flush=True)


if __name__ == "__main__":
    res = (401, 801) if "--quick" in sys.argv else (401, 801, 1601)
    if "--diag" in sys.argv:
        diag_a0(N=801)
    elif "--otdiag" in sys.argv:
        diag_overtone(N=801)
    elif "--overtone" in sys.argv:
        run_overtone(OT_SPIN, res)
    elif "--spin" in sys.argv:
        a = float(sys.argv[sys.argv.index("--spin") + 1])
        run_fundamental(a, res)
    else:
        results = {}
        fund_by_N = {}
        for a in SPINS:
            by_N, ok = run_fundamental(a, res)
            results[a] = ok
            fund_by_N[a] = by_N
        ot_by_N, ot_ok = run_overtone(OT_SPIN, res)
        print("=== KV.3 summary ===", flush=True)
        for a in SPINS:
            print(f"  a/M={a:.3f} fundamental (2,2,0): {'PASS' if results[a] else 'CHECK'}",
                  flush=True)
        print(f"  a/M={OT_SPIN:.3f} overtone (2,2,1): "
              f"{'RESOLVED' if ot_ok else 'NOT RESOLVED'}", flush=True)
        all_ok = all(results.values()) and ot_ok
        _save_summary_npz(fund_by_N, ot_by_N, res,
                          os.path.join(OUTDIR, "kv3_qnm_summary.npz"))
        print(f"\n  KV.3 GATE: {'PASS' if all_ok else 'CHECK'}", flush=True)
