"""Time-domain quasinormal-mode estimators for Schwarzschild waveforms.

The module implements the five extraction methods used by the reported
analysis: FFT/envelope estimation, nonlinear damped-cosine fitting, ESPRIT,
a two-mode start-time scan, and a two-dimensional fitting-window scan. Reference
values are used only when calculating errors or initializing selected fits.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq
from scipy.optimize import curve_fit
from scipy.signal import hilbert


def _damped_cos(t: np.ndarray, A: float, tau: float, omega: float, phi: float) -> np.ndarray:
    """Evaluate a damped cosine with the supplied modal parameters."""
    return A * np.exp(-t / tau) * np.cos(omega * t + phi)


def _fft_estimate_omega(tt: np.ndarray, yy: np.ndarray, pad_factor: int = 64) -> float:
    """Estimate angular frequency from a windowed, zero-padded FFT.

    The signal mean is removed before applying a Hann window. Zero padding
    increases frequency sampling density, and a quadratic interpolation around
    the largest spectral bin gives the final estimate.
    """
    tt = np.asarray(tt, dtype=float)
    yy = np.asarray(yy, dtype=float)
    dt = float(tt[1] - tt[0])

    N = tt.size
    w = np.hanning(N)
    y0 = (yy - np.mean(yy)) * w

    # Use the next power of two above the requested padded length.
    Nfft = 1
    while Nfft < pad_factor * N:
        Nfft *= 2

    Y = np.abs(rfft(y0, n=Nfft))
    freqs = rfftfreq(Nfft, d=dt)  # cycles per unit time

    # Exclude the zero-frequency bin from peak selection.
    k = int(np.argmax(Y[1:])) + 1

    # Refine the peak with its two neighbouring bins.
    if 1 <= k < (Y.size - 1):
        alpha, beta, gamma = Y[k - 1], Y[k], Y[k + 1]
        denom = alpha - 2.0 * beta + gamma
        if denom != 0:
            p = 0.5 * (alpha - gamma) / denom
        else:
            p = 0.0
    else:
        p = 0.0

    k_interp = k + p
    freq_interp = k_interp * freqs[1]  # linear in k for uniform FFT bins
    omega = 2.0 * np.pi * freq_interp
    return float(omega)


def qnm_method_1(t: np.ndarray, y: np.ndarray, t_start: float, t_end: float) -> Dict[str, float]:
    """Estimate frequency by FFT and damping time from envelope maxima.

    The estimator is evaluated on ``[t_start, t_end]``. A log-linear fit to
    absolute-amplitude peaks supplies the exponential damping time.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]

    omega = _fft_estimate_omega(tt, yy)

    peaks, _ = find_peaks(np.abs(yy))
    if peaks.size < 2:
        return {"omega": float(omega), "tau": float("nan")}

    tp = tt[peaks]
    ap = np.abs(yy[peaks])

    # Fit ``log(amplitude) = constant - t/tau``.
    coeff = np.polyfit(tp, np.log(ap + 1e-30), deg=1)
    slope = float(coeff[0])
    tau = -1.0 / slope if slope < 0 else float("nan")

    return {"omega": float(omega), "tau": float(tau)}


def qnm_method_2(t: np.ndarray, y: np.ndarray, t_start: float, t_end: float) -> Dict[str, float]:
    """Fit a single damped cosine by nonlinear least squares.

    Method 1 supplies initial frequency and damping-time estimates. The returned
    mapping contains ``omega``, ``tau``, ``A``, and ``phi``.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]

    m1 = qnm_method_1(t, y, t_start, t_end)
    omega0 = m1["omega"]
    tau0 = m1["tau"] if np.isfinite(m1["tau"]) else 10.0

    A0 = float(np.max(np.abs(yy)))
    phi0 = 0.0

    popt, _ = curve_fit(
        _damped_cos,
        tt,
        yy,
        p0=[A0, tau0, omega0, phi0],
        maxfev=50000,
    )
    A, tau, omega, phi = popt
    return {"omega": float(omega), "tau": float(tau), "A": float(A), "phi": float(phi)}


# Fundamental ``ell=2`` Schwarzschild references from Leaver's continued-
# fraction calculation, tabulated to the precision used in the report.
THEORY = {
    "zerilli": {2: {"omega": 0.3737, "tau": 11.241}},
    "regge_wheeler": {2: {"omega": 0.3737, "tau": 11.241}},
}


def theory_ref(potential: str = "zerilli", ell: int = 2) -> Optional[Dict[str, float]]:
    """Return dimensionless fundamental-QNM reference values.

    The mapping contains ``M*omega_real`` under ``omega`` and ``tau/M`` under
    ``tau``. Unsupported potential/multipole pairs return ``None``.
    """
    key = str(potential).replace("-", "_")
    return THEORY.get(key, {}).get(ell)


def percentage_errors(
    result: Dict[str, float],
    potential: str = "zerilli",
    ell: int = 2,
    M: float = 1.0,
) -> Dict[str, float]:
    """Compute dimensionless frequency and damping-time errors.

    Extracted values in code units are converted to ``M*omega`` and ``tau/M``
    before applying ``100 * |estimate - reference| / reference``.

    Parameters
    ----------
    result
        Mapping containing ``omega`` and, optionally, ``tau`` in code units.
    potential
        ``"zerilli"`` or ``"regge_wheeler"``.
    ell
        Angular multipole number.
    M
        Black-hole mass used for the waveform.

    Returns
    -------
    dict[str, float]
        Percentage errors, reference values, dimensionless estimates, and the
        mass used for rescaling.

    """
    ref = theory_ref(potential, ell)
    if ref is None:
        return {"omega_pct_err": float("nan"), "tau_pct_err": float("nan")}

    M = float(M)
    omega_raw = float(result["omega"])
    tau_raw = float(result.get("tau", float("nan")))
    omega_dim = omega_raw * M
    tau_dim = tau_raw / M if np.isfinite(tau_raw) and M > 0 else float("nan")

    omega_err = abs(omega_dim - ref["omega"]) / ref["omega"] * 100.0
    tau_err = (
        abs(tau_dim - ref["tau"]) / ref["tau"] * 100.0
        if np.isfinite(tau_dim) else float("nan")
    )

    return {
        "omega_pct_err": float(omega_err),
        "tau_pct_err": float(tau_err),
        "omega_theory": ref["omega"],
        "tau_theory": ref["tau"],
        "omega_dim": float(omega_dim),
        "tau_dim": float(tau_dim),
        "M_used": M,
    }


# ESPRIT models the signal as a sum of ``K`` complex exponentials,
#     y_n = sum_k c_k * z_k^n,    z_k = exp((-1/tau_k + i*omega_k) * dt)
# and recovers the poles from a truncated Hankel signal subspace.

def _esprit_core(y: np.ndarray, dt: float, K: int, L: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Fit ``K`` complex exponentials to a uniformly sampled signal.

    Returns arrays of discrete poles, angular frequencies, damping times, and
    complex amplitudes.
    """
    y = np.asarray(y).astype(complex)
    N = y.size
    if L is None:
        L = N // 2
    M = N - L  # Initial column count; balanced dimensions are imposed below.
    # Construct the Hankel data matrix.
    L = N // 2
    M = N - L
    H = np.empty((L, M), dtype=complex)
    for i in range(L):
        H[i, :] = y[i : i + M]

    # Extract the rank-K signal subspace.
    U, _S, _Vh = np.linalg.svd(H, full_matrices=False)
    Us = U[:, :K]

    # Solve the shift-invariance relation within the signal subspace.
    U_up = Us[:-1, :]
    U_dn = Us[1:, :]
    Psi, *_ = np.linalg.lstsq(U_up, U_dn, rcond=None)

    # The eigenvalues of the shift operator are the discrete poles.
    z = np.linalg.eigvals(Psi)

    # Convert discrete poles to angular frequencies and damping times.
    log_z = np.log(z)
    omega = np.imag(log_z) / dt
    tau = np.where(np.real(log_z) < 0, -dt / np.real(log_z), np.inf)

    # Recover complex amplitudes from the resulting Vandermonde system.
    n_idx = np.arange(N)
    V = z[np.newaxis, :] ** n_idx[:, np.newaxis]
    c, *_ = np.linalg.lstsq(V, y, rcond=None)

    return {
        "z": z,
        "omega": omega,
        "tau": tau,
        "amp": c,
    }


def qnm_method_3_esprit(
    t: np.ndarray,
    y: np.ndarray,
    t_start: float,
    t_end: float,
    K: int = 4,
    use_analytic: bool = True,
) -> Dict[str, float]:
    """Extract the dominant damped mode with ESPRIT.

    Parameters
    ----------
    t, y
        Time and signal arrays.
    t_start, t_end
        Extraction window.
    K
        Number of complex exponentials in the signal subspace.
    use_analytic
        Apply a Hilbert transform so a real damped cosine is represented by one
        complex pole rather than a conjugate pair.

    Returns
    -------
    dict[str, object]
        Dominant frequency and damping time together with all recovered modal
        frequencies, damping times, and amplitude magnitudes.

    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]
    if tt.size < max(8, 2 * K):
        return {"omega": float("nan"), "tau": float("nan"), "K": K,
                "all_omegas": [], "all_taus": [], "all_amps": []}

    # Interpolate onto a uniform grid when required by ESPRIT.
    dts = np.diff(tt)
    dt = float(dts.mean())
    if not np.allclose(dts, dt, rtol=1e-6, atol=1e-9):
        tt_uni = np.linspace(tt[0], tt[-1], tt.size)
        yy = np.interp(tt_uni, tt, yy)
        tt = tt_uni
        dt = float(tt[1] - tt[0])

    sig = hilbert(yy) if use_analytic else yy.astype(complex)

    res = _esprit_core(sig, dt=dt, K=K)
    omegas = np.asarray(res["omega"])
    taus = np.asarray(res["tau"])
    amps = np.abs(np.asarray(res["amp"]))

    # Select the largest-amplitude decaying mode; the analytic signal also
    # supplies a positive-frequency convention.
    valid = np.isfinite(taus) & (taus > 0)
    if use_analytic:
        valid &= (omegas > 0)
    if not np.any(valid):
        # If no pole satisfies the physical filter, retain amplitude ordering.
        idx_sorted = np.argsort(-amps)
    else:
        # Sort admissible modes by decreasing amplitude.
        idx_valid = np.where(valid)[0]
        idx_sorted = idx_valid[np.argsort(-amps[idx_valid])]

    dom = int(idx_sorted[0])
    omega_dom = float(abs(omegas[dom])) if not use_analytic else float(omegas[dom])
    tau_dom = float(taus[dom])

    return {
        "omega": omega_dom,
        "tau": tau_dom,
        "K": K,
        "all_omegas": [float(x) for x in omegas],
        "all_taus": [float(x) for x in taus],
        "all_amps": [float(x) for x in amps],
    }


# M4 fits two damped sinusoids over a sequence of start times and summarizes the
# most stable contiguous block.

def _two_mode(
    t: np.ndarray,
    A0: float, tau0: float, omega0: float, phi0: float,
    A1: float, tau1: float, omega1: float, phi1: float,
) -> np.ndarray:
    """Evaluate the sum of two damped cosines."""
    return (A0 * np.exp(-t / tau0) * np.cos(omega0 * t + phi0)
            + A1 * np.exp(-t / tau1) * np.cos(omega1 * t + phi1))


# Schwarzschild ``ell=2, n=1`` values used only to initialize the second mode.
_THEORY_OVERTONE = {
    "zerilli":       {2: {"omega": 0.3467, "tau": 3.651}},
    "regge_wheeler": {2: {"omega": 0.3467, "tau": 3.651}},
}


def qnm_method_4_two_mode(
    t: np.ndarray,
    y: np.ndarray,
    t_start: float,
    t_end: float,
    potential: str = "zerilli",
    ell: int = 2,
) -> Dict[str, float]:
    """Fit two damped cosines within one time window.

    The less-damped fitted component is labelled as the fundamental. The result
    contains its parameters under ``omega``, ``tau``, ``A``, and ``phi`` and the
    second component under the corresponding ``*1`` keys.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]
    if tt.size < 16:
        return {"omega": float("nan"), "tau": float("nan")}

    # Initialize the less-damped component from M2, with the reference value as
    # a fallback when the single-mode fit fails.
    try:
        m2 = qnm_method_2(t, y, t_start, t_end)
        omega0_g = m2["omega"]
        tau0_g = m2["tau"] if np.isfinite(m2["tau"]) else 11.0
        A0_g = m2["A"]
        phi0_g = m2["phi"]
    except Exception:
        ref = THEORY.get(potential, {}).get(ell)
        omega0_g = ref["omega"] if ref is not None else 0.37
        tau0_g = ref["tau"] if ref is not None else 11.0
        A0_g = float(np.max(np.abs(yy))) or 1.0
        phi0_g = 0.0

    # Initialize the second component from the tabulated ``n=1`` mode.
    ovt = _THEORY_OVERTONE.get(potential, {}).get(ell)
    if ovt is None:
        omega1_g = 2.0 * omega0_g
        tau1_g = tau0_g / 3.0
    else:
        omega1_g = ovt["omega"]
        tau1_g = ovt["tau"]
    A1_g = 0.1 * abs(A0_g)
    phi1_g = 0.0

    p0 = [A0_g, tau0_g, omega0_g, phi0_g, A1_g, tau1_g, omega1_g, phi1_g]

    # Restrict both components to positive damping times and frequencies.
    lo = [-5*abs(A0_g)-1, 0.5, 0.05, -2*np.pi, -5*abs(A0_g)-1, 0.2, 0.05, -2*np.pi]
    hi = [ 5*abs(A0_g)+1, 100.0, 5.0,  2*np.pi,  5*abs(A0_g)+1, 50.0, 5.0,  2*np.pi]

    try:
        popt, _ = curve_fit(
            _two_mode, tt, yy, p0=p0, bounds=(lo, hi), maxfev=200000,
        )
    except Exception:
        return {"omega": float("nan"), "tau": float("nan")}

    A0f, tau0f, omega0f, phi0f, A1f, tau1f, omega1f, phi1f = popt

    # Label the less-damped fitted component as the fundamental.
    if tau1f > tau0f:
        A0f, tau0f, omega0f, phi0f, A1f, tau1f, omega1f, phi1f = (
            A1f, tau1f, omega1f, phi1f, A0f, tau0f, omega0f, phi0f,
        )

    return {
        "omega": float(omega0f), "tau": float(tau0f),
        "A": float(A0f), "phi": float(phi0f),
        "omega1": float(omega1f), "tau1": float(tau1f),
        "A1": float(A1f), "phi1": float(phi1f),
    }


def qnm_method_4_window_scan(
    t: np.ndarray,
    y: np.ndarray,
    t_start_min: float,
    t_start_max: float,
    t_end: float,
    n_starts: int = 16,
    potential: str = "zerilli",
    ell: int = 2,
    plateau_frac: float = 0.5,
) -> Dict[str, object]:
    """Apply the two-mode fit over a sequence of start times.

    The plateau is the contiguous block, of length set by ``plateau_frac``, with
    the smallest combined relative spread in frequency and damping time.

    The returned mapping contains plateau means and standard deviations,
    per-window fits, selected indices, and plateau bounds. The standard
    deviations diagnose fitting-window sensitivity; they do not include field
    error or model misspecification.
    """
    t_starts = np.linspace(t_start_min, t_start_max, n_starts)
    omegas, taus = [], []
    omegas1, taus1 = [], []
    for t0 in t_starts:
        r = qnm_method_4_two_mode(t, y, float(t0), t_end,
                                  potential=potential, ell=ell)
        omegas.append(r.get("omega", float("nan")))
        taus.append(r.get("tau", float("nan")))
        omegas1.append(r.get("omega1", float("nan")))
        taus1.append(r.get("tau1", float("nan")))

    omegas_a = np.asarray(omegas, dtype=float)
    taus_a = np.asarray(taus, dtype=float)

    # Set the number of consecutive fits entering the plateau search.
    win = max(3, int(round(plateau_frac * n_starts)))
    valid = np.isfinite(omegas_a) & np.isfinite(taus_a)
    if valid.sum() < win:
        return {
            "omega": float("nan"), "tau": float("nan"),
            "omega_std": float("nan"), "tau_std": float("nan"),
            "omega1": float("nan"), "tau1": float("nan"),
            "omega1_std": float("nan"), "tau1_std": float("nan"),
            "t_starts": t_starts.tolist(),
            "omegas": omegas, "taus": taus,
            "omegas1": omegas1, "taus1": taus1,
            "plateau_idx": [],
            "t0_plateau_min": float("nan"), "t0_plateau_max": float("nan"),
        }

    # Minimize the sum of relative frequency and damping-time spreads.
    best_score = np.inf
    best_start = 0
    for i in range(0, n_starts - win + 1):
        o_blk = omegas_a[i:i+win]
        ta_blk = taus_a[i:i+win]
        if not (np.all(np.isfinite(o_blk)) and np.all(np.isfinite(ta_blk))):
            continue
        score = (np.std(o_blk) / abs(np.mean(o_blk))
                 + np.std(ta_blk) / abs(np.mean(ta_blk)))
        if score < best_score:
            best_score = score
            best_start = i

    idx = list(range(best_start, best_start + win))
    o_pl = omegas_a[idx]
    t_pl = taus_a[idx]

    # Summarize the second fitted component over the same plateau. These
    # descriptive statistics do not independently establish a physical overtone.
    omegas1_a = np.asarray(omegas1, dtype=float)
    taus1_a = np.asarray(taus1, dtype=float)
    o1_pl = omegas1_a[idx]
    t1_pl = taus1_a[idx]
    o1_valid = np.isfinite(o1_pl)
    t1_valid = np.isfinite(t1_pl)
    omega1_mean = float(np.mean(o1_pl[o1_valid])) if o1_valid.any() else float("nan")
    tau1_mean = float(np.mean(t1_pl[t1_valid])) if t1_valid.any() else float("nan")
    omega1_std = float(np.std(o1_pl[o1_valid])) if o1_valid.any() else float("nan")
    tau1_std = float(np.std(t1_pl[t1_valid])) if t1_valid.any() else float("nan")

    return {
        "omega": float(np.mean(o_pl)),
        "tau": float(np.mean(t_pl)),
        "omega_std": float(np.std(o_pl)),
        "tau_std": float(np.std(t_pl)),
        "omega1": omega1_mean,
        "tau1": tau1_mean,
        "omega1_std": omega1_std,
        "tau1_std": tau1_std,
        "t_starts": t_starts.tolist(),
        "omegas": omegas, "taus": taus,
        "omegas1": omegas1, "taus1": taus1,
        "plateau_idx": idx,
        "t0_plateau_min": float(t_starts[idx[0]]),
        "t0_plateau_max": float(t_starts[idx[-1]]),
    }


def qnm_method_5_2d_scan(
    t: np.ndarray,
    y: np.ndarray,
    t_start_min: float,
    t_start_max: float,
    t_end_min: float,
    t_end_max: float,
    n_starts: int = 10,
    n_ends: int = 6,
    potential: str = "zerilli",
    ell: int = 2,
    plateau_frac_t0: float = 0.5,
    plateau_frac_te: float = 0.5,
    min_window: float = 8.0,
) -> Dict[str, object]:
    """Apply the two-mode fit over a two-dimensional window grid.

    Each admissible ``(t_0, t_end)`` pair produces a two-mode estimate. The
    plateau is the contiguous rectangle with the smallest combined relative
    spread in frequency and damping time. Windows shorter than ``min_window``
    are excluded.

    The returned mapping contains plateau means and window-sensitivity spreads,
    full estimate grids, selected indices, and the plateau bounds.
    """
    t_starts = np.linspace(t_start_min, t_start_max, n_starts)
    t_ends = np.linspace(t_end_min, t_end_max, n_ends)

    omegas_grid = np.full((n_ends, n_starts), np.nan, dtype=float)
    taus_grid = np.full((n_ends, n_starts), np.nan, dtype=float)

    for j, te in enumerate(t_ends):
        for i, t0 in enumerate(t_starts):
            if (te - t0) < min_window:
                continue
            r = qnm_method_4_two_mode(
                t, y, float(t0), float(te), potential=potential, ell=ell
            )
            omegas_grid[j, i] = r.get("omega", float("nan"))
            taus_grid[j, i] = r.get("tau", float("nan"))

    # Search fixed-size rectangles for the lowest relative spread.
    w_t0 = max(2, int(round(plateau_frac_t0 * n_starts)))
    w_te = max(2, int(round(plateau_frac_te * n_ends)))

    best_score = np.inf
    best_ij = None
    for j in range(0, n_ends - w_te + 1):
        for i in range(0, n_starts - w_t0 + 1):
            o_blk = omegas_grid[j:j+w_te, i:i+w_t0]
            ta_blk = taus_grid[j:j+w_te, i:i+w_t0]
            if not (np.all(np.isfinite(o_blk)) and np.all(np.isfinite(ta_blk))):
                continue
            score = (np.std(o_blk) / abs(np.mean(o_blk))
                     + np.std(ta_blk) / abs(np.mean(ta_blk)))
            if score < best_score:
                best_score = score
                best_ij = (j, i)

    if best_ij is None:
        return {
            "omega": float("nan"), "tau": float("nan"),
            "omega_std": float("nan"), "tau_std": float("nan"),
            "t_starts": t_starts.tolist(), "t_ends": t_ends.tolist(),
            "omegas_grid": omegas_grid.tolist(),
            "taus_grid": taus_grid.tolist(),
            "plateau_t0_idx": [], "plateau_te_idx": [],
            "t0_plateau_min": float("nan"), "t0_plateau_max": float("nan"),
            "te_plateau_min": float("nan"), "te_plateau_max": float("nan"),
        }

    j0, i0 = best_ij
    t0_idx = list(range(i0, i0 + w_t0))
    te_idx = list(range(j0, j0 + w_te))
    o_pl = omegas_grid[j0:j0+w_te, i0:i0+w_t0]
    t_pl = taus_grid[j0:j0+w_te, i0:i0+w_t0]

    return {
        "omega": float(np.mean(o_pl)),
        "tau": float(np.mean(t_pl)),
        "omega_std": float(np.std(o_pl)),
        "tau_std": float(np.std(t_pl)),
        "t_starts": t_starts.tolist(),
        "t_ends": t_ends.tolist(),
        "omegas_grid": omegas_grid.tolist(),
        "taus_grid": taus_grid.tolist(),
        "plateau_t0_idx": t0_idx,
        "plateau_te_idx": te_idx,
        "t0_plateau_min": float(t_starts[t0_idx[0]]),
        "t0_plateau_max": float(t_starts[t0_idx[-1]]),
        "te_plateau_min": float(t_ends[te_idx[0]]),
        "te_plateau_max": float(t_ends[te_idx[-1]]),
    }
