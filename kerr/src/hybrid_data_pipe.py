"""Assemble complex Kerr fields for hybrid neural-operator training.

The coarse and fine evolutions share a canonical time axis, so interpolation
is required only along the compactified radial coordinate ``sigma``. A fixed
B-spline interpolation matrix is precomputed for each grid and applied to the
real and imaginary field components independently.

For the reported configuration, the neural operator receives an interpolated
``N=101`` numerical prior. Its training target is the residual between that
prior and the fourth-order Richardson extrapolant formed from the ``N=401`` and
``N=201`` fields,

``psi_R = (16*upsample(psi_401)-upsample(psi_201))/15``.

The ``N=801`` field is reserved for held-out evaluation. Each sample is scaled
by the root-mean-square magnitude of its prior, which is available at
inference. The four input channels contain the normalised real and imaginary
parts of the prior, the dimensionless spin, and the normalised real initial
profile. The two output channels contain the normalised complex residual.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import make_interp_spline

HYBRID_IN_CHANNELS = 4
HYBRID_OUT_CHANNELS = 2


def _ascending(sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return an ascending coordinate array and the corresponding permutation."""
    order = np.argsort(sigma)
    return sigma[order], order


def upsample_sigma(
    field: np.ndarray,
    sigma_c: np.ndarray,
    sigma_f: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Interpolate one time-dependent field onto a target spatial grid.

    ``tau`` is shared between coarse and fine grids, so only the ``sigma`` axis
    is interpolated. A degree-``k`` B-spline is evaluated for all time samples
    simultaneously. The returned array has shape ``(N_tau,N_f)``.
    """
    sc, order = _ascending(np.asarray(sigma_c, dtype=np.float64))
    fld = field[:, order]
    spl = make_interp_spline(sc, fld, k=k, axis=1)
    return spl(np.asarray(sigma_f, dtype=np.float64))


def build_upsample_matrix(
    sigma_c: np.ndarray, sigma_f: np.ndarray, k: int = 5
) -> np.ndarray:
    """Construct the matrix representation of the spatial B-spline map.

    Both coordinate arrays must be strictly increasing. The matrix has shape
    ``(N_f,N_c)`` and reproduces the linear action of
    :func:`scipy.interpolate.make_interp_spline` at the target nodes.
    """
    sc = np.asarray(sigma_c, dtype=np.float64)
    sf = np.asarray(sigma_f, dtype=np.float64)
    if np.any(np.diff(sc) <= 0) or np.any(np.diff(sf) <= 0):
        raise ValueError("sigma grids must be strictly ascending")
    Nc = sc.size
    W = np.empty((sf.size, Nc), dtype=np.float64)
    e = np.zeros(Nc, dtype=np.float64)
    for j in range(Nc):
        e[j] = 1.0
        W[:, j] = make_interp_spline(sc, e, k=k)(sf)
        e[j] = 0.0
    return W


def _apply_W(W: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Apply a spatial interpolation matrix to a batch of fields."""
    return np.einsum("fc,ntc->ntf", W, coarse.astype(np.float64),
                     optimize=True).astype(np.float32)


def _upsample_complex(
    re: np.ndarray, im: np.ndarray,
    sigma_c: np.ndarray, sigma_f: np.ndarray, k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate the real and imaginary parts of a complex field."""
    return (
        upsample_sigma(re, sigma_c, sigma_f, k).astype(np.float32),
        upsample_sigma(im, sigma_c, sigma_f, k).astype(np.float32),
    )


def assemble(
    split: Dict[str, np.ndarray],
    W_k4: np.ndarray,
    W_k2: np.ndarray,
    target_mode: str = "richardson",
    return_eval: bool = False,
    chunk: int = 64,
    W_prior: "np.ndarray | None" = None,
    prior_key: str = "k8",
    richardson_p: int = 2,
    norm_mode: str = "scalar",
    envelope_floor: float = 1.0e-5,
    residual_gate: bool = False,
    gate_floor: float = 0.02,
) -> Dict[str, np.ndarray]:
    """Assemble normalised neural-operator tensors for one dataset split.

    The result contains ``X`` with shape ``(N,4,N_tau,N_f)``, ``Y`` with shape
    ``(N,2,N_tau,N_f)`` and either a per-sample or per-time ``scale``. When
    ``return_eval`` is true, the physical prior and fine reference fields are
    also returned for evaluation.

    If ``W_prior`` is omitted, the ``k4`` field serves as both prior and coarse
    Richardson rung. Supplying ``W_prior`` and ``prior_key`` decouples the input
    grid from the ``k2``/``k4`` Richardson pair, as in the reported ``k8``
    prior. ``richardson_p`` selects the second- or fourth-order extrapolation.
    ``norm_mode='envelope'`` uses a time-dependent root-mean-square envelope;
    otherwise one scalar is used per sample. ``chunk`` limits temporary memory.
    ``target_mode='supervised'`` is retained for controlled comparisons and
    uses the fine-field residual directly.
    """
    if target_mode not in ("richardson", "supervised"):
        raise ValueError(
            f"target_mode must be 'richardson' or 'supervised', got {target_mode!r}")
    if richardson_p not in (2, 4):
        raise ValueError(f"richardson_p must be 2 or 4, got {richardson_p}")
    if norm_mode not in ("scalar", "envelope"):
        raise ValueError(f"norm_mode must be 'scalar' or 'envelope', got {norm_mode!r}")

    k4_re = split["psi_k4_re"]; k4_im = split["psi_k4_im"]
    k2_re = split["psi_k2_re"]; k2_im = split["psi_k2_im"]
    fn_re = split["psi_fine_re"]; fn_im = split["psi_fine_im"]
    aM = np.asarray(split["P"][:, 0], dtype=np.float32)

    if W_prior is not None:
        pr_re = split[f"psi_{prior_key}_re"]; pr_im = split[f"psi_{prior_key}_im"]
    else:
        pr_re = pr_im = None

    N, Ntau, _ = k4_re.shape
    Nf = W_k4.shape[0]
    coef = (2.0 ** richardson_p) / (2.0 ** richardson_p - 1.0)

    X = np.empty((N, HYBRID_IN_CHANNELS, Ntau, Nf), dtype=np.float32)
    Y = np.empty((N, HYBRID_OUT_CHANNELS, Ntau, Nf), dtype=np.float32)
    # Scalar normalisation uses one scale per sample; envelope normalisation
    # uses one scale per sample and time.
    scale = np.empty((N, Ntau) if norm_mode == "envelope" else N, dtype=np.float32)
    eval_out: Dict[str, np.ndarray] = {}
    if return_eval:
        for key in ("up4_re", "up4_im", "fine_re", "fine_im"):
            eval_out[key] = np.empty((N, Ntau, Nf), dtype=np.float32)

    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        up4_re = _apply_W(W_k4, k4_re[lo:hi]); up4_im = _apply_W(W_k4, k4_im[lo:hi])
        up2_re = _apply_W(W_k2, k2_re[lo:hi]); up2_im = _apply_W(W_k2, k2_im[lo:hi])

        if W_prior is not None:
            prior_re = _apply_W(W_prior, pr_re[lo:hi])
            prior_im = _apply_W(W_prior, pr_im[lo:hi])
        else:
            prior_re = up4_re; prior_im = up4_im

        if norm_mode == "envelope":
            # The time-dependent scale is the spatial RMS of the prior, with a
            # lower bound relative to the peak to avoid amplifying the numerical
            # noise floor in the late-time tail.
            w_raw = np.sqrt(np.mean(prior_re ** 2 + prior_im ** 2, axis=2)).astype(np.float32)
            peak = np.maximum(w_raw.max(axis=1), 1e-30)               # (n,)
            w = np.maximum(w_raw, envelope_floor * peak[:, None])     # (n, Ntau)
            sB = np.maximum(w, 1e-30)[:, :, None]                     # field scale (n, Ntau, 1)
            s0 = sB[:, 0:1, :]                                        # psi0 scale = w(tau=0)
            scale[lo:hi] = sB[:, :, 0]
        else:
            s = np.sqrt(np.mean(prior_re ** 2 + prior_im ** 2, axis=(1, 2))).astype(np.float32)
            s = np.maximum(s, 1e-30)
            sB = s[:, None, None]                                     # (n, 1, 1)
            s0 = sB
            scale[lo:hi] = s

        if target_mode == "richardson":
            # p-th order Richardson extrapolant minus prior. k2 is the finer
            # rung: (2^p u2 - u4)/(2^p-1) = coef*u2 - (coef-1)*u4. With the
            # coupled prior (== up4) this reduces to coef*(u2 - u4) exactly.
            rich_re = coef * up2_re - (coef - 1.0) * up4_re
            rich_im = coef * up2_im - (coef - 1.0) * up4_im
            y_re = rich_re - prior_re
            y_im = rich_im - prior_im
        else:
            y_re = fn_re[lo:hi] - prior_re
            y_im = fn_im[lo:hi] - prior_im

        if residual_gate:
            # Optional amplitude gate derived solely from the prior envelope.
            # It tapers the correction to zero as the signal approaches the
            # late-time numerical floor.
            w_g = np.sqrt(np.mean(prior_re ** 2 + prior_im ** 2, axis=2))     # (n, Ntau)
            pk_g = np.maximum(w_g.max(axis=1, keepdims=True), 1e-30)          # (n, 1)
            g = np.clip((w_g / pk_g) / max(gate_floor, 1e-12), 0.0, 1.0)[:, :, None]
            y_re = y_re * g
            y_im = y_im * g

        X[lo:hi, 0] = prior_re / sB
        X[lo:hi, 1] = prior_im / sB
        X[lo:hi, 2] = aM[lo:hi, None, None]
        X[lo:hi, 3] = prior_re[:, 0:1, :] / s0          # psi0.real broadcast over tau
        Y[lo:hi, 0] = y_re / sB
        Y[lo:hi, 1] = y_im / sB

        if return_eval:
            eval_out["up4_re"][lo:hi] = prior_re
            eval_out["up4_im"][lo:hi] = prior_im
            eval_out["fine_re"][lo:hi] = fn_re[lo:hi]
            eval_out["fine_im"][lo:hi] = fn_im[lo:hi]

    out = {"X": X, "Y": Y, "scale": scale}
    out.update(eval_out)
    return out


def load_split(path: str, split: str) -> Dict[str, np.ndarray]:
    """Load one Kerr corpus split into a flat dictionary of arrays.

    Split prefixes are removed from the returned keys. Every spatial grid in
    the archive is loaded, together with the shared time coordinate, parameter
    matrix, QNM references and future-null-infinity indices.
    """
    d = np.load(path, allow_pickle=True)
    out: Dict[str, np.ndarray] = {
        "tau": d["tau"],
        "P": d[f"{split}_P"], "qnm": d[f"{split}_qnm"],
    }
    grids = [k[len("sigma_"):] for k in d.files if k.startswith("sigma_")]
    for grid in grids:
        out[f"sigma_{grid}"] = d[f"sigma_{grid}"]
        out[f"scri_idx_{grid}"] = d[f"scri_idx_{grid}"]
        for part in ("re", "im"):
            key = f"{split}_psi_{grid}_{part}"
            if key in d.files:
                out[f"psi_{grid}_{part}"] = d[key]
    return out
