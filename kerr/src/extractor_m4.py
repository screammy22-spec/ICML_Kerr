"""Time-domain estimators for damped quasinormal-mode signals.

The module implements Fourier/envelope estimation, damped-cosine nonlinear
least squares, real and complex ESPRIT, two-mode fitting, and one- and
two-dimensional fitting-window scans. Real-field methods support the
Schwarzschild analysis, while complex phase and ESPRIT methods operate directly
on Kerr Teukolsky waveforms. Returned dictionaries retain per-window estimates
and plateau spreads where applicable.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq
from scipy.optimize import curve_fit
from scipy.signal import hilbert


def _damped_cos(t: np.ndarray, A: float, tau: float, omega: float, phi: float) -> np.ndarray:
    """Evaluate a single exponentially damped cosine."""
    return A * np.exp(-t / tau) * np.cos(omega * t + phi)


def _fft_estimate_omega(tt: np.ndarray, yy: np.ndarray, pad_factor: int = 64) -> float:
    """Estimate angular frequency from a windowed, zero-padded FFT.

    The mean is removed before applying a Hann window. Zero padding increases
    the sampled frequency density, and parabolic interpolation around the
    spectral maximum provides a sub-bin estimate.
    """
    tt = np.asarray(tt, dtype=float)
    yy = np.asarray(yy, dtype=float)
    dt = float(tt[1] - tt[0])

    N = tt.size
    w = np.hanning(N)
    y0 = (yy - np.mean(yy)) * w

    # Choose the smallest power-of-two transform length above ``pad_factor*N``.
    Nfft = 1
    while Nfft < pad_factor * N:
        Nfft *= 2

    Y = np.abs(rfft(y0, n=Nfft))
    freqs = rfftfreq(Nfft, d=dt)  # cycles per unit time

    # Exclude the zero-frequency bin.
    k = int(np.argmax(Y[1:])) + 1

    # Parabolic interpolation through the peak and its two neighbours.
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

    The logarithm of the absolute-value peaks is fitted as a linear function of
    time. The returned dictionary contains ``omega`` and ``tau``.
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

    # log(ap) = c - tp/tau
    coeff = np.polyfit(tp, np.log(ap + 1e-30), deg=1)
    slope = float(coeff[0])
    tau = -1.0 / slope if slope < 0 else float("nan")

    return {"omega": float(omega), "tau": float(tau)}


def qnm_method_2(t: np.ndarray, y: np.ndarray, t_start: float, t_end: float) -> Dict[str, float]:
    """Fit a single damped cosine by nonlinear least squares.

        y(t) ≈ A exp(-t/τ) cos(ω t + φ).

    Initial frequency and damping-time estimates are supplied by
    :func:`qnm_method_1`. The returned dictionary contains ``omega``, ``tau``,
    ``A`` and ``phi``.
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


# ---------------------------------------------------------------------------
# Complex single-mode estimator (envelope + phase).
#
# For a complex Kerr waveform and one ringing mode,
#       psi(tau) = A exp(-i omega tau),   omega = omega_R - i omega_I,
# the modulus and (unwrapped) phase separate into two straight lines
#       log|psi| = log|A| - omega_I tau           (envelope fit)
#       arg psi  = arg A   - omega_R tau           (phase fit)
# separate linear fits recover the real frequency and damping rate without a
# Hilbert transform.
# ---------------------------------------------------------------------------

def qnm_complex_phase(
    t: np.ndarray,
    psi: np.ndarray,
    t_start: float,
    t_end: float,
) -> Dict[str, float]:
    """Fit one complex mode using its logarithmic envelope and phase.

    Parameters
    ----------
    t
        Real-valued time samples; uniform spacing is not required.
    psi
        Complex waveform. A real array is accepted and treated as having a
        zero imaginary component.
    t_start, t_end
        Bounds of the fitting window in the same units as ``t``.

    Returns
    -------
    dict[str, float | complex]
        Fundamental angular frequency, decay rate, damping time, complex QNM
        frequency, and fitted amplitude and phase.

    """
    t = np.asarray(t, dtype=float)
    psi = np.asarray(psi)
    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    pp = psi[mask]
    if tt.size < 2:
        return {"omega": float("nan"), "omega_imag": float("nan"),
                "tau": float("nan"), "omega_complex": complex("nan", "nan"),
                "A": float("nan"), "phi": float("nan")}

    amp = np.abs(pp)
    if np.any(amp <= 0.0):
        return {"omega": float("nan"), "omega_imag": float("nan"),
                "tau": float("nan"), "omega_complex": complex("nan", "nan"),
                "A": float("nan"), "phi": float("nan")}

    # Envelope: log|psi| = log|A| - omega_I * tau
    s_amp = np.polyfit(tt, np.log(amp), 1)
    omega_I = -float(s_amp[0])
    A = float(np.exp(s_amp[1]))

    # Phase: unwrap removes 2*pi jumps, then arg psi = arg A - omega_R * tau
    phase = np.unwrap(np.angle(pp))
    s_ph = np.polyfit(tt, phase, 1)
    omega_R = -float(s_ph[0])
    phi = float(s_ph[1])

    tau = 1.0 / omega_I if omega_I > 0 else float("inf")
    return {
        "omega": omega_R,
        "omega_imag": omega_I,
        "tau": tau,
        "omega_complex": complex(omega_R, -omega_I),
        "A": A,
        "phi": phi,
    }


# ---------------------------------------------------------------------------
# Schwarzschild ``ell=2`` reference values from Leaver's continued-fraction
# calculation, using the precision reported in the associated tables.
# ---------------------------------------------------------------------------
THEORY = {
    "zerilli": {2: {"omega": 0.3737, "tau": 11.241}},
    "regge_wheeler": {2: {"omega": 0.3737, "tau": 11.241}},
}


def theory_ref(potential: str = "zerilli", ell: int = 2) -> Optional[Dict[str, float]]:
    """Return {"omega": M*omega_real, "tau": tau/M} for the fundamental QNM.

    Leaver 1985 / Berti et al. 2009 tabulated values; see ``THEORY``.
    """
    return THEORY.get(potential, {}).get(ell)


def percentage_errors(
    result: Dict[str, float],
    potential: str = "zerilli",
    ell: int = 2,
    M: float = 1.0,
) -> Dict[str, float]:
    """Compute percentage errors relative to the reference QNM values.

    The calculation follows the convention used in Patel et al., Table 3:

        % error = |extracted - theory| / theory × 100

    The fit returns ω and τ in physical code units (same time units as ``t``).
    Theoretical values in ``THEORY`` are dimensionless (M·ω and τ/M). When the
    underlying spacetime has mass M ≠ 1 (e.g. dataset sweeps over M), the raw
    fit must be rescaled before comparison:

        ω_dim = ω · M       τ_dim = τ / M

    Parameters
    ----------
    result
        Extracted ``omega`` and ``tau`` in physical code units.
    potential
        Perturbation potential, either ``"zerilli"`` or
        ``"regge_wheeler"``.
    ell
        Angular mode number.
    M
        Black-hole mass used in the simulation. Supply the sample-specific
        mass for operator-learning evaluations that vary ``M``.

    Returns
    -------
    dict[str, float]
        Frequency and damping-time errors, reference values, rescaled
        estimates, and the mass used in the comparison.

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


# ---------------------------------------------------------------------------
# Method 3: ESPRIT (Estimation of Signal Parameters via Rotational Invariance
# Techniques). Models the signal as a sum of K complex exponentials
#     y_n = sum_k c_k * z_k^n,    z_k = exp((-1/tau_k + i*omega_k) * dt)
# and recovers {z_k} via SVD of a Hankel matrix and an eigendecomposition of a
# small KxK rotation matrix. Linear, non-iterative, multi-mode.
# ---------------------------------------------------------------------------

def _esprit_core(y: np.ndarray, dt: float, K: int, L: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Fit ``K`` complex exponentials to a uniformly sampled signal.

    The signal subspace is obtained from a Hankel-matrix singular-value
    decomposition. The result contains poles, angular frequencies, damping
    times and complex amplitudes.
    """
    y = np.asarray(y).astype(complex)
    N = y.size
    if L is None:
        L = N // 2
    M = N - L  # Initial column count; balanced dimensions are imposed below.
    # Build Hankel: H[i, j] = y[i + j], shape (L, M), with L + M - 1 = N - 1
    L = N // 2
    M = N - L
    H = np.empty((L, M), dtype=complex)
    for i in range(L):
        H[i, :] = y[i : i + M]

    # Truncate the singular vectors to the requested signal-subspace rank.
    U, _S, _Vh = np.linalg.svd(H, full_matrices=False)
    Us = U[:, :K]

    # Rotational invariance: U_up * Psi = U_down
    U_up = Us[:-1, :]
    U_dn = Us[1:, :]
    Psi, *_ = np.linalg.lstsq(U_up, U_dn, rcond=None)

    # Eigenvalues of Psi are the poles z_k
    z = np.linalg.eigvals(Psi)

    # Convert poles to physical (omega, tau) via z = exp((-1/tau + i*omega) * dt)
    log_z = np.log(z)
    omega = np.imag(log_z) / dt
    tau = np.where(np.real(log_z) < 0, -dt / np.real(log_z), np.inf)

    # Amplitudes: solve linear LS  V c = y, where V[n, k] = z_k^n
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
    """Extract the dominant real-signal mode with ESPRIT.

    Parameters
    ----------
    t, y
        Uniformly sampled time and real-valued signal arrays.
    t_start, t_end
        Bounds of the extraction window.
    K
        Number of complex exponentials. A single real damped cosine requires
        ``K=2`` for its conjugate pair; ``K=4`` can also represent an overtone
        or tail contribution.
    use_analytic
        If true, apply a Hilbert transform so that each physical mode appears
        once instead of as a conjugate pair.

    Returns
    -------
    dict[str, object]
        Dominant-mode frequency and damping time, model order, and all
        extracted frequencies, damping times, and amplitude magnitudes.

    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]
    if tt.size < max(8, 2 * K):
        return {"omega": float("nan"), "tau": float("nan"), "K": K,
                "all_omegas": [], "all_taus": [], "all_amps": []}

    # Verify uniform spacing
    dts = np.diff(tt)
    dt = float(dts.mean())
    if not np.allclose(dts, dt, rtol=1e-6, atol=1e-9):
        # interpolate onto uniform grid
        tt_uni = np.linspace(tt[0], tt[-1], tt.size)
        yy = np.interp(tt_uni, tt, yy)
        tt = tt_uni
        dt = float(tt[1] - tt[0])

    sig = hilbert(yy) if use_analytic else yy.astype(complex)

    res = _esprit_core(sig, dt=dt, K=K)
    omegas = np.asarray(res["omega"])
    taus = np.asarray(res["tau"])
    amps = np.abs(np.asarray(res["amp"]))

    # Pick dominant physical mode: finite positive tau, positive omega
    # (when use_analytic=True the conjugate is suppressed so omega has a sign;
    # otherwise pick |omega|).
    valid = np.isfinite(taus) & (taus > 0)
    if use_analytic:
        valid &= (omegas > 0)
    if not np.any(valid):
        # If no pole satisfies the physical filter, retain amplitude ordering.
        idx_sorted = np.argsort(-amps)
    else:
        # Sort the valid modes by amplitude (descending)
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


def qnm_complex_esprit(
    t: np.ndarray,
    psi: np.ndarray,
    t_start: float,
    t_end: float,
    K: int = 2,
) -> Dict[str, object]:
    """Apply ESPRIT directly to a complex waveform.

    The Kerr ringdown psi(tau) = sum_n A_n exp(-i omega_n tau) is already a sum
    of complex exponentials, so ESPRIT applies directly without a Hilbert
    transform (unlike ``qnm_method_3_esprit`` which is for real signals). Each
    physical mode therefore appears exactly once. This is the natural multi-mode
    estimator for the fundamental + first overtone at a>0, where the two modes
    have nearly equal Re(omega) but differ ~3x in damping time.

    ``_esprit_core`` uses the model exp((-1/tau + i*omega) tau), whereas the QNM
    convention is psi ~ exp(-i omega_R tau) exp(-tau/tau_damp); matching gives
    omega_R = -omega_esprit, tau_damp = tau_esprit.

    Returns dict with:
        "modes" : list of {omega_R, omega_I, tau, amp} for the K poles,
                  physical ones (finite tau>0) sorted by DESCENDING tau so
                  modes[0] is the longest-lived (fundamental candidate) and
                  modes[1] the next (first-overtone candidate);
        "dt", "n" : sampling and window length.
    """
    t = np.asarray(t, dtype=float)
    psi = np.asarray(psi, dtype=complex)
    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    pp = psi[mask]
    if tt.size < max(8, 4 * K):
        return {"modes": [], "dt": float("nan"), "n": int(tt.size)}

    dts = np.diff(tt)
    dt = float(dts.mean())
    if not np.allclose(dts, dt, rtol=1e-6, atol=1e-9):
        tt_uni = np.linspace(tt[0], tt[-1], tt.size)
        pp = (np.interp(tt_uni, tt, pp.real)
              + 1j * np.interp(tt_uni, tt, pp.imag))
        tt = tt_uni
        dt = float(tt[1] - tt[0])

    res = _esprit_core(pp, dt=dt, K=K)
    omega_es = np.asarray(res["omega"])
    tau = np.asarray(res["tau"])
    amp = np.abs(np.asarray(res["amp"]))

    modes = []
    for k in range(omega_es.size):
        om_R = float(-omega_es[k])           # QNM convention
        tk = float(tau[k])
        om_I = (1.0 / tk) if (np.isfinite(tk) and tk > 0) else float("inf")
        modes.append({"omega_R": om_R, "omega_I": om_I, "tau": tk,
                      "amp": float(amp[k])})

    phys = [m for m in modes if np.isfinite(m["tau"]) and m["tau"] > 0
            and m["omega_R"] > 0]
    phys.sort(key=lambda m: -m["tau"])
    return {"modes": phys, "all_modes": modes, "dt": dt, "n": int(tt.size)}


# ---------------------------------------------------------------------------
# Method 4: two-mode NLS (fundamental + first overtone) with start-time
# stability scan. This is the Giesler, Isi, Scheel & Teukolsky (2019) recipe:
# fit  sum_{n=0}^{1} A_n exp(-t/tau_n) cos(omega_n t + phi_n)  over a sliding
# start-time window and report the plateau mean as the extracted value.
# ---------------------------------------------------------------------------

def _two_mode(
    t: np.ndarray,
    A0: float, tau0: float, omega0: float, phi0: float,
    A1: float, tau1: float, omega1: float, phi1: float,
) -> np.ndarray:
    """Evaluate the sum of two exponentially damped cosines."""
    return (A0 * np.exp(-t / tau0) * np.cos(omega0 * t + phi0)
            + A1 * np.exp(-t / tau1) * np.cos(omega1 * t + phi1))


# Theoretical first-overtone (n=1) values for Schwarzschild l=2.
# Leaver 1985 / Berti et al. 2009 Table II. Used as initial guess only;
# the fit is free to move away.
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
    """Fit a fundamental mode and first overtone in one time window.

    Returns the fundamental-mode parameters under the keys
        "omega", "tau", "A", "phi"
    plus the overtone parameters under
        "omega1", "tau1", "A1", "phi1".
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (t >= t_start) & (t <= t_end)
    tt = t[mask]
    yy = y[mask]
    if tt.size < 16:
        return {"omega": float("nan"), "tau": float("nan")}

    # Initial guess for fundamental: use Method 2's single-mode fit.
    # If it fails (e.g. maxfev hit on a noisy / overtone-heavy window), fall
    # back to theory values so the two-mode fit can still be attempted.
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

    # Initial guess for overtone: tabulated Leaver values, modest amplitude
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

    # Bounds: keep tau positive and frequencies positive; cap to physically
    # plausible ranges for Schwarzschild l=2 (avoid pathological optima).
    lo = [-5*abs(A0_g)-1, 0.5, 0.05, -2*np.pi, -5*abs(A0_g)-1, 0.2, 0.05, -2*np.pi]
    hi = [ 5*abs(A0_g)+1, 100.0, 5.0,  2*np.pi,  5*abs(A0_g)+1, 50.0, 5.0,  2*np.pi]

    try:
        popt, _ = curve_fit(
            _two_mode, tt, yy, p0=p0, bounds=(lo, hi), maxfev=200000,
        )
    except Exception:
        return {"omega": float("nan"), "tau": float("nan")}

    A0f, tau0f, omega0f, phi0f, A1f, tau1f, omega1f, phi1f = popt

    # Identify which of the two fitted modes is the fundamental.
    # Convention: fundamental has the longer tau (less damped).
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
    """Scan fit start times and return the most stable two-mode plateau.

    Method 4 evaluates the two-mode nonlinear least-squares estimator across
    ``t_start_min <= t0 <= t_start_max``. The plateau is the contiguous block
    with the lowest combined relative scatter in frequency and damping time.

    Parameters
    ----------
    t, y
        Time samples and waveform values.
    t_start_min, t_start_max
        Bounds of the scanned start times.
    t_end
        Common end time for every fit.
    n_starts
        Number of start times in the scan.
    potential, ell
        Perturbation potential and angular index supplied to the two-mode fit.
    plateau_frac
        Fraction of consecutive fits included in each candidate plateau.

    Returns
    -------
    dict[str, object]
        Plateau means, plateau standard deviations as window-sensitivity
        diagnostics, per-window fundamental and overtone estimates, and the
        selected plateau indices and bounds.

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

    # Rolling stddev to find the most stable contiguous block.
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

    # Combined stability score (relative stddev of omega + tau)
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

    # Evaluate overtone statistics on the plateau selected for the fundamental.
    # Their scatter therefore measures sensitivity across the same fit windows;
    # physical mode identification remains a separate interpretation step.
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
    min_finite_frac: float = 0.6,
) -> Dict[str, object]:
    """Scan start and end times for a stable two-mode fit.

    A nonlinear two-mode fit is evaluated on a rectangular grid of fitting
    windows. The selected plateau is the contiguous rectangle with the lowest
    combined relative scatter in fundamental frequency and damping time,
    subject to the minimum-window and finite-cell requirements.

    Parameters
    ----------
    t, y
        Time samples and waveform values.
    t_start_min, t_start_max
        Bounds of the scanned start times.
    t_end_min, t_end_max
        Bounds of the scanned end times.
    n_starts, n_ends
        Number of samples on the start- and end-time axes.
    potential, ell
        Perturbation potential and angular index used for mode selection.
    plateau_frac_t0, plateau_frac_te
        Fractions of the scan axes included in each candidate rectangle.
    min_window
        Minimum admissible interval between fit start and end times.
    min_finite_frac
        Minimum fraction of successful fits required within a rectangle.

    Returns
    -------
    dict[str, object]
        Plateau means and standard deviations, the full frequency and damping
        grids, the scan axes, and the selected rectangle indices and bounds.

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

    # Find best stability rectangle of size (w_te x w_t0).
    w_t0 = max(2, int(round(plateau_frac_t0 * n_starts)))
    w_te = max(2, int(round(plateau_frac_te * n_ends)))

    # Find the most stable rectangle of size ``w_te`` by ``w_t0``. Isolated
    # nonlinear-fit failures leave NaN cells; a rectangle remains admissible
    # when at least ``min_finite_frac`` of its cells contain finite estimates.
    # The score uses finite cells only, with an absolute minimum of four cells
    # to exclude spuriously small subsets.
    rect_cells = w_te * w_t0
    min_finite = max(4, int(np.ceil(min_finite_frac * rect_cells)))
    best_score = np.inf
    best_ij = None
    for j in range(0, n_ends - w_te + 1):
        for i in range(0, n_starts - w_t0 + 1):
            o_blk = omegas_grid[j:j+w_te, i:i+w_t0]
            ta_blk = taus_grid[j:j+w_te, i:i+w_t0]
            finite = np.isfinite(o_blk) & np.isfinite(ta_blk)
            if int(finite.sum()) < min_finite:
                continue
            o_f = o_blk[finite]
            ta_f = ta_blk[finite]
            score = (np.std(o_f) / abs(np.mean(o_f))
                     + np.std(ta_f) / abs(np.mean(ta_f)))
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
        "omega": float(np.nanmean(o_pl)),
        "tau": float(np.nanmean(t_pl)),
        "omega_std": float(np.nanstd(o_pl)),
        "tau_std": float(np.nanstd(t_pl)),
        "n_finite_plateau": int(np.sum(np.isfinite(o_pl) & np.isfinite(t_pl))),
        "plateau_cells": int(o_pl.size),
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


# ---------------------------------------------------------------------------
# Single-mode two-dimensional plateau scan.
#
# Two-mode fits are appropriate while an overtone remains appreciable. Once the
# faster mode has decayed, the second component becomes weakly identifiable; a
# single-mode fit is therefore scanned over the same start/end-time grid.
#
# `_scan_2d_plateau` factors out Method 5's plateau-selection machinery so the
# real and complex single-mode fitters use the same selection procedure.
# ---------------------------------------------------------------------------
def _scan_2d_plateau(
    t: np.ndarray,
    y: np.ndarray,
    t_start_min: float,
    t_start_max: float,
    t_end_min: float,
    t_end_max: float,
    fit_fn,
    n_starts: int = 10,
    n_ends: int = 6,
    plateau_frac_t0: float = 0.5,
    plateau_frac_te: float = 0.5,
    min_window: float = 8.0,
    min_finite_frac: float = 0.6,
) -> Dict[str, object]:
    """Scan a generic estimator over a two-dimensional window grid.

    ``fit_fn(t, y, t0, te) -> (omega, tau)`` is evaluated on every grid cell
    with ``te - t0 >= min_window``; exceptions and non-finite returns are
    recorded as NaN. The plateau is the contiguous (w_te x w_t0) rectangle with
    the smallest combined relative scatter in (omega, tau), computed nan-aware
    over its finite cells (a single failed fit does not veto an otherwise tight
    plateau). Returns the same keys as ``qnm_method_5_2d_scan``.
    """
    t_starts = np.linspace(t_start_min, t_start_max, n_starts)
    t_ends = np.linspace(t_end_min, t_end_max, n_ends)

    omegas_grid = np.full((n_ends, n_starts), np.nan, dtype=float)
    taus_grid = np.full((n_ends, n_starts), np.nan, dtype=float)

    for j, te in enumerate(t_ends):
        for i, t0 in enumerate(t_starts):
            if (te - t0) < min_window:
                continue
            try:
                om, ta = fit_fn(t, y, float(t0), float(te))
                om = float(om)
                ta = float(ta)
            except Exception:
                om, ta = np.nan, np.nan
            if np.isfinite(om) and np.isfinite(ta):
                omegas_grid[j, i] = om
                taus_grid[j, i] = ta

    w_t0 = max(2, int(round(plateau_frac_t0 * n_starts)))
    w_te = max(2, int(round(plateau_frac_te * n_ends)))
    rect_cells = w_te * w_t0
    min_finite = max(4, int(np.ceil(min_finite_frac * rect_cells)))

    best_score = np.inf
    best_ij = None
    for j in range(0, n_ends - w_te + 1):
        for i in range(0, n_starts - w_t0 + 1):
            o_blk = omegas_grid[j:j+w_te, i:i+w_t0]
            ta_blk = taus_grid[j:j+w_te, i:i+w_t0]
            finite = np.isfinite(o_blk) & np.isfinite(ta_blk)
            if int(finite.sum()) < min_finite:
                continue
            o_f = o_blk[finite]
            ta_f = ta_blk[finite]
            score = (np.std(o_f) / abs(np.mean(o_f))
                     + np.std(ta_f) / abs(np.mean(ta_f)))
            if score < best_score:
                best_score = score
                best_ij = (j, i)

    base = {
        "t_starts": t_starts.tolist(), "t_ends": t_ends.tolist(),
        "omegas_grid": omegas_grid.tolist(), "taus_grid": taus_grid.tolist(),
    }
    if best_ij is None:
        base.update({
            "omega": float("nan"), "tau": float("nan"),
            "omega_std": float("nan"), "tau_std": float("nan"),
            "n_finite_plateau": 0, "plateau_cells": 0,
            "plateau_t0_idx": [], "plateau_te_idx": [],
            "t0_plateau_min": float("nan"), "t0_plateau_max": float("nan"),
            "te_plateau_min": float("nan"), "te_plateau_max": float("nan"),
        })
        return base

    j0, i0 = best_ij
    t0_idx = list(range(i0, i0 + w_t0))
    te_idx = list(range(j0, j0 + w_te))
    o_pl = omegas_grid[j0:j0+w_te, i0:i0+w_t0]
    t_pl = taus_grid[j0:j0+w_te, i0:i0+w_t0]
    base.update({
        "omega": float(np.nanmean(o_pl)),
        "tau": float(np.nanmean(t_pl)),
        "omega_std": float(np.nanstd(o_pl)),
        "tau_std": float(np.nanstd(t_pl)),
        "n_finite_plateau": int(np.sum(np.isfinite(o_pl) & np.isfinite(t_pl))),
        "plateau_cells": int(o_pl.size),
        "plateau_t0_idx": t0_idx, "plateau_te_idx": te_idx,
        "t0_plateau_min": float(t_starts[t0_idx[0]]),
        "t0_plateau_max": float(t_starts[t0_idx[-1]]),
        "te_plateau_min": float(t_ends[te_idx[0]]),
        "te_plateau_max": float(t_ends[te_idx[-1]]),
    })
    return base


def qnm_method_2_2d_scan(
    t: np.ndarray,
    y: np.ndarray,
    t_start_min: float,
    t_start_max: float,
    t_end_min: float,
    t_end_max: float,
    n_starts: int = 10,
    n_ends: int = 6,
    plateau_frac_t0: float = 0.5,
    plateau_frac_te: float = 0.5,
    min_window: float = 8.0,
    min_finite_frac: float = 0.6,
) -> Dict[str, object]:
    """Scan damped-cosine fits over start and end times for a real field.

    Runs ``qnm_method_2`` (A e^{-t/tau} cos(omega t + phi)) on every (t0, te)
    cell and plateau-selects. Use for the a=0 reduction where the field is real.
    """
    y = np.real(np.asarray(y))

    def fit_fn(tt, yy, t0, te):
        """Adapt the real single-mode fitter to the generic scan interface."""
        r = qnm_method_2(tt, yy, t0, te)
        return abs(r["omega"]), r["tau"]

    return _scan_2d_plateau(
        t, y, t_start_min, t_start_max, t_end_min, t_end_max, fit_fn,
        n_starts=n_starts, n_ends=n_ends,
        plateau_frac_t0=plateau_frac_t0, plateau_frac_te=plateau_frac_te,
        min_window=min_window, min_finite_frac=min_finite_frac,
    )


def qnm_complex_2d_scan(
    t: np.ndarray,
    psi: np.ndarray,
    t_start_min: float,
    t_start_max: float,
    t_end_min: float,
    t_end_max: float,
    n_starts: int = 10,
    n_ends: int = 6,
    plateau_frac_t0: float = 0.5,
    plateau_frac_te: float = 0.5,
    min_window: float = 8.0,
    min_finite_frac: float = 0.6,
) -> Dict[str, object]:
    """Scan envelope-phase fits over start and end times for a complex field.

    Runs ``qnm_complex_phase`` (envelope slope -> omega_imag, unwrapped phase
    slope -> omega_R) on every (t0, te) cell and plateau-selects on (omega_R,
    tau). The plateau-rectangle damping rate is also returned as
    ``omega_imag``.
    """
    psi = np.asarray(psi, dtype=complex)

    def fit_fn(tt, pp, t0, te):
        """Adapt the complex phase fitter to the generic scan interface."""
        r = qnm_complex_phase(tt, pp, t0, te)
        return r["omega"], r["tau"]

    out = _scan_2d_plateau(
        t, psi, t_start_min, t_start_max, t_end_min, t_end_max, fit_fn,
        n_starts=n_starts, n_ends=n_ends,
        plateau_frac_t0=plateau_frac_t0, plateau_frac_te=plateau_frac_te,
        min_window=min_window, min_finite_frac=min_finite_frac,
    )
    # tau already encodes omega_imag = 1/tau; expose it explicitly for clarity.
    tau = out.get("tau", float("nan"))
    out["omega_imag"] = (1.0 / tau) if (np.isfinite(tau) and tau != 0.0) else float("nan")
    return out


def envelope_tail_cap(
    t,
    psi,
    tau_ref: float,
    t_search_start: float,
    slope_frac: float = 0.7,
    smooth_frac: float = 0.6,
    persist_frac: float = 1.5,
) -> float:
    """Locate the onset of a persistent departure from exponential QNM decay.

    For a single *genuinely complex* quasinormal mode
    ``psi ~ A exp((-1/tau - i omega) t)`` the magnitude ``|psi| = |A| exp(-t/tau)``
    is a clean monotonic exponential (the oscillation lives purely in the phase),
    so its local logarithmic slope equals the QNM rate ``-1/tau``. Once the
    ringdown gives way to the late-time power-law tail or numerical floor (or, near
    extremality, to a nearly-degenerate-overtone beat), the envelope's decay
    persistently slows and the slope flattens or reverses. This returns the start
    of the first sustained slow-down, searched forward from
    ``t_search_start`` (set past the initial burst, e.g. the scan's ``t0`` lower
    bound). If the envelope decays cleanly throughout — the Schwarzschild /
    low-spin case — it returns the final time, i.e. no cap.

    Persistence distinguishes a tail from an isolated envelope minimum.
    When the field is only *weakly* complex (low spin, ``|Im psi| << |Re psi|``)
    the magnitude still has near-nodes where the dominant real part crosses zero;
    the local slope swings shallow/positive there but recovers to ``-1/tau`` within
    half an oscillation. A late-time tail instead produces a sustained regime change.
    The cap therefore only triggers when the smoothed local slope stays above
    ``slope_frac`` of ``-1/tau_ref`` *continuously* for at least
    ``persist_frac*tau_ref``; it returns the start of that interval. A subsequent
    sample at the QNM decay rate resets the candidate interval.

    The slope is measured by a sliding linear fit of ``log|psi|`` over a
    half-width ``smooth_frac * tau_ref``. ``tau_ref`` is the qnm reference damping
    time, used to set the decay scale and smoothing interval. The returned cap
    depends on the waveform envelope and defines the late edge of the fitting
    region.
    """
    t = np.asarray(t, dtype=float)
    E = np.abs(np.asarray(psi))
    lE = np.log(np.maximum(E, 1e-300))
    s_thr = slope_frac * (-1.0 / tau_ref)
    hw = smooth_frac * tau_ref
    t_persist = persist_frac * tau_ref
    shallow_start = None  # Start of the current uninterrupted shallow-slope interval.
    for tt in t[t >= t_search_start]:
        m = (t >= tt - hw) & (t <= tt + hw)
        if int(np.count_nonzero(m)) < 5:
            continue
        A = np.vstack([t[m], np.ones(int(np.count_nonzero(m)))]).T
        slope = float(np.linalg.lstsq(A, lE[m], rcond=None)[0][0])
        if slope > s_thr:  # A less-negative slope indicates slower decay.
            if shallow_start is None:
                shallow_start = tt
            elif tt - shallow_start >= t_persist:  # Persistent transition: cap the fit.
                return float(shallow_start)
        else:
            shallow_start = None  # QNM-rate decay resumed; treat the dip as transient.
    return float(t[-1])
