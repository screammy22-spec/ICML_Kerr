"""Generate nested-grid Kerr Teukolsky field datasets.

Each sample is defined by the dimensionless spin and Gaussian initial-data
parameters ``(a/M,r0,w)``. Samples are drawn from a reproducible scrambled Sobol
sequence and evolved on a configurable ladder of nested spatial grids. The full
complex field ``psi(tau,sigma)`` is recorded on a common time axis, allowing the
hybrid data pipeline to interpolate only in the compactified radial coordinate.

The reported corpus uses ``N=801`` for evaluation, ``N=401`` and ``N=201`` for
the fourth-order Richardson target, and ``N=101`` for the numerical prior. The
initial amplitude is fixed because the perturbation equation is linear. The
parameter ranges, grid construction and storage cadence are documented in
``docs/PIPELINES.md`` and ``report/src/sections/methods.tex``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

# Import the common evolution operator, initial data and numerical constants.
from kerr.scripts.kv3_qnm import (
    M,
    ELL,
    MM,
    SAFETY,
    SIGMA_KO,
    ID_AMP,
    build_teukolsky_op,
    make_initial_pulse,
    state_from_psi,
    rhs_teuk,
    ko_dissipation,
    cfl_dt,
    scri_index,
    d1_central,
)
from kerr.src.mol_rk4 import rk4_step_state
from kerr.src.qnm_kerr_reference import kerr_qnm
from kerr.src.fd_stencils import d1_4
from kerr.src.dissipation import ko_dissipation_6

# Parameter domain.
SPIN_RANGE: Tuple[float, float] = (0.0, 0.95)
R0_RANGE: Tuple[float, float] = (8.0, 11.0)
W_RANGE: Tuple[float, float] = (1.0, 1.5)

# Default nested spatial grids.
FINE_N: int = 801
COARSE_N: Dict[int, int] = {2: 401, 4: 201}

# Spatial discretisation order by grid.
# Maps grid key ``k`` (1 = fine, else the coarse refinement factor) to the FD
# order used by ``evolve_full_field`` (2 = central + KO-4, 4 = central-4 + KO-6).
# An empty mapping selects second order on every grid. The corpus builder sets
# this mapping before creating worker processes; ``GRID_ORDER.get(k,2)`` is
# evaluated independently for each grid.
GRID_ORDER: Dict[int, int] = {}

# Stored space-time window. The final time covers the full QNM extraction band
# for every sampled spin; ``DT_STORE`` is the common recording cadence.
T_STORE: float = 220.0
DT_STORE: float = 0.25


@dataclass
class Grids:
    """Canonical axes shared by every sample in a corpus."""

    tau: np.ndarray                     # Time grid shared by every resolution.
    sigma: Dict[int, np.ndarray]        # Spatial grid indexed by k; k=1 is fine.
    scri_idx: Dict[int, int]            # Future-null-infinity index for each grid.


# Reproducible train, validation, and test split.
SPLIT_SIZES: Dict[str, int] = {"train": 1024, "val": 128, "test": 128}
SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "test")


def sobol_params(n: int, seed: int = 0) -> np.ndarray:
    """Draw ``n`` Sobol samples over ``(a/M,r0,w)``.

    The physical ranges are applied componentwise after sampling the unit cube.
    Powers of two provide the strongest balance properties, although other
    sample counts are accepted by SciPy.
    """
    sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
    pts = sampler.random(n=n)
    lo = np.array([SPIN_RANGE[0], R0_RANGE[0], W_RANGE[0]])
    hi = np.array([SPIN_RANGE[1], R0_RANGE[1], W_RANGE[1]])
    return lo + pts * (hi - lo)


def params_for_split(split: str, seed: int = 0, n: int | None = None,
                     sizes: Dict[str, int] | None = None) -> np.ndarray:
    """Return a deterministic, disjoint Sobol subset for one data split.

    Training, validation and test parameters are contiguous slices of one
    power-of-two Sobol draw. ``n`` optionally limits the number returned from
    the selected split.
    """
    sizes = sizes or SPLIT_SIZES
    total = sum(sizes[s] for s in SPLIT_ORDER)
    pow2 = int(2 ** np.ceil(np.log2(total)))     # exact-balance Sobol draw
    allp = sobol_params(pow2, seed)
    offset = sum(sizes[s] for s in SPLIT_ORDER[:SPLIT_ORDER.index(split)])
    count = sizes[split] if n is None else int(n)
    return allp[offset:offset + count]


def canonical_tau(t_store: float = T_STORE, dt_store: float = DT_STORE) -> np.ndarray:
    """Return the shared time axis from zero through ``t_store``."""
    n_rec = int(round(t_store / dt_store))
    return np.arange(n_rec + 1, dtype=np.float64) * dt_store


def _rhs_closure(op, d1=d1_central, ko=ko_dissipation):
    """Construct the Teukolsky right-hand side with numerical dissipation.

    ``d1``/``ko`` select the spatial discretisation order: the defaults are the
    second-order centred stencil and fourth-difference KO operator. Passing
    ``d1_4`` and ``ko_dissipation_6`` selects the fourth-order variant.
    """

    def rhs_fn(s):
        """Evaluate the Teukolsky right-hand side and KO dissipation."""
        dPsi, dU, dW = rhs_teuk(s, op, d1)
        dU = dU + ko(s[1], SIGMA_KO)
        dW = dW + ko(s[2], SIGMA_KO)
        return dPsi, dU, dW

    return rhs_fn


def evolve_full_field(
    a_over_M: float,
    N: int,
    r0: float,
    w: float,
    t_store: float = T_STORE,
    dt_store: float = DT_STORE,
    amp: float = ID_AMP,
    order: int = 2,
):
    """Evolve one sample and record the full complex field.

    The integration step is chosen as
    ``dt_store/ceil(dt_store/dt_cfl)``, so every stored sample lies on the
    canonical time grid without temporal interpolation while satisfying the
    characteristic CFL bound.

    ``order`` selects second-order centred differences with fourth-difference
    dissipation or fourth-order centred differences with sixth-difference
    dissipation.

    Returns the time axis, a complex array of shape ``(N_tau,N)``, the operator
    coefficients and integration metadata.
    """
    ref = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    omega_ref = complex(ref.M_omega_R, ref.M_omega_I)
    op = build_teukolsky_op(
        N=N, a_over_M=a_over_M, M=M, ell=ELL, m=MM,
        omega_ref=omega_ref, include_potential=True,
    )

    if order == 2:
        d1, ko = d1_central, ko_dissipation
    elif order == 4:
        d1, ko = d1_4, ko_dissipation_6
    else:
        raise ValueError(f"order must be 2 or 4, got {order}")

    dt_cfl = cfl_dt(op, safety=SAFETY)
    record_every = int(np.ceil(dt_store / dt_cfl))
    dt = dt_store / record_every                 # <= dt_cfl
    n_rec = int(round(t_store / dt_store))
    n_steps = n_rec * record_every

    state = state_from_psi(make_initial_pulse(amp, r0, w), op, d1)
    rhs_fn = _rhs_closure(op, d1=d1, ko=ko)

    rec = np.empty((n_rec + 1, N), dtype=np.complex128)
    rec[0] = state[0]
    j = 1
    for n in range(1, n_steps + 1):
        state = rk4_step_state(state, dt, rhs_fn)
        if n % record_every == 0:
            rec[j] = state[0]
            j += 1

    tau = np.arange(n_rec + 1, dtype=np.float64) * dt_store
    info = dict(
        N=N, dt=float(dt), n_steps=int(n_steps), record_every=int(record_every),
        finite=bool(np.all(np.isfinite(rec))),
        scri_idx=int(scri_index(op)),
    )
    return tau, rec, op, info


def reference_qnm(a_over_M: float) -> Tuple[float, float, float]:
    """Return ``(M*omega_R,M*omega_I,tau/M)`` for the configured mode."""
    ref = kerr_qnm(a_over_M=a_over_M, ell=ELL, m=MM, n=0)
    return float(ref.M_omega_R), float(ref.M_omega_I), float(ref.tau_over_M)


def _evolve_one(task):
    """Evolve one parameter sample on every requested spatial grid.

    The function is module-level for use by :mod:`multiprocessing`. Real and
    imaginary components are converted to ``float32`` before transfer to limit
    inter-process memory use.
    """
    i, a, r0, w, ks, t_store, dt_store = task
    grid_N = {1: FINE_N, **{k: COARSE_N[k] for k in ks}}
    re: Dict[int, np.ndarray] = {}
    im: Dict[int, np.ndarray] = {}
    sig: Dict[int, np.ndarray] = {}
    scri: Dict[int, int] = {}
    finite = True
    for k, Nk in grid_N.items():
        _t, rec, op, info = evolve_full_field(
            a, Nk, r0, w, t_store, dt_store, order=GRID_ORDER.get(k, 2))
        re[k] = rec.real.astype(np.float32)
        im[k] = rec.imag.astype(np.float32)
        sig[k] = op.sigma.astype(np.float64)
        scri[k] = int(info["scri_idx"])
        finite = finite and bool(info["finite"])
    qrow = np.asarray(reference_qnm(a), dtype=np.float64)
    return i, qrow, re, im, sig, scri, finite


def generate_split(
    params: Sequence[Sequence[float]],
    ks: Sequence[int] = (2, 4),
    t_store: float = T_STORE,
    dt_store: float = DT_STORE,
    progress_prefix: str = "",
    workers: int = 1,
) -> Tuple[Dict[str, np.ndarray], Grids]:
    """Evolve every parameter sample on the fine and requested coarse grids.

    Returns ``(arrays, grids)`` where ``arrays`` holds float32 Re/Im fields keyed
    by grid (``psi_fine_re``, ``psi_k2_re``, ...), the parameter matrix ``P`` and
    the per-sample ``qnm`` reference matrix.

    Samples are independent and may be distributed over a process pool. Results
    are inserted by sample index, preserving deterministic array order. Field
    components are written directly into ``float32`` output arrays to avoid an
    additional corpus-sized complex buffer.
    """
    params = [tuple(float(x) for x in row) for row in params]
    n = len(params)
    tau = canonical_tau(t_store, dt_store)
    ntau = tau.size
    ks = tuple(int(k) for k in ks)
    grid_N = {1: FINE_N, **{k: COARSE_N[k] for k in ks}}

    psi_re: Dict[int, np.ndarray] = {}       # Shape (n, N_tau, N_k) for each k.
    psi_im: Dict[int, np.ndarray] = {}
    for k, Nk in grid_N.items():
        psi_re[k] = np.empty((n, ntau, Nk), dtype=np.float32)
        psi_im[k] = np.empty((n, ntau, Nk), dtype=np.float32)
    sigma: Dict[int, np.ndarray] = {}
    scri: Dict[int, int] = {}
    P = np.array(params, dtype=np.float32)
    qref = np.empty((n, 3), dtype=np.float64)

    def _store(result) -> None:
        """Insert one completed evolution into its deterministic sample index."""
        i, qrow, re, im, sig, scri_i, finite = result
        if not finite:
            a, r0, w = params[i]
            raise FloatingPointError(
                f"non-finite field: sample {i} (a={a:.4f}, r0={r0:.3f}, "
                f"w={w:.3f})")
        qref[i] = qrow
        for k in grid_N:
            psi_re[k][i] = re[k]
            psi_im[k][i] = im[k]
            if k not in sigma:
                sigma[k] = sig[k]
                scri[k] = scri_i[k]

    tasks = [(i, a, r0, w, ks, t_store, dt_store)
             for i, (a, r0, w) in enumerate(params)]

    done = 0
    if workers and workers > 1:
        import multiprocessing as mp
        with mp.Pool(processes=int(workers)) as pool:
            for result in pool.imap_unordered(_evolve_one, tasks):
                _store(result)
                done += 1
                if progress_prefix:
                    i = result[0]
                    a, r0, w = params[i]
                    print(f"  {progress_prefix} [{done}/{n}] sample {i}: "
                          f"a/M={a:.4f} r0={r0:.3f} w={w:.3f}  "
                          f"Mw={qref[i, 0]:.5f}", flush=True)
    else:
        for task in tasks:
            result = _evolve_one(task)
            _store(result)
            done += 1
            if progress_prefix:
                i = result[0]
                a, r0, w = params[i]
                print(f"  {progress_prefix} {done}/{n}: "
                      f"a/M={a:.4f} r0={r0:.3f} w={w:.3f}  "
                      f"Mw={qref[i, 0]:.5f}", flush=True)

    arrays: Dict[str, np.ndarray] = {"P": P, "qnm": qref}
    for k in grid_N:
        tag = "fine" if k == 1 else f"k{k}"
        arrays[f"psi_{tag}_re"] = psi_re[k]
        arrays[f"psi_{tag}_im"] = psi_im[k]
    grids = Grids(tau=tau, sigma=sigma, scri_idx=scri)
    return arrays, grids


def save_dataset(path: str, split: str, arrays: Dict[str, np.ndarray],
                 grids: Grids, meta: Dict) -> None:
    """Write one dataset split and its coordinate arrays to an NPZ archive."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload: Dict[str, np.ndarray] = {"tau": grids.tau}
    for k, sig in grids.sigma.items():
        tag = "fine" if k == 1 else f"k{k}"
        payload[f"sigma_{tag}"] = sig
        payload[f"scri_idx_{tag}"] = np.array(grids.scri_idx[k], dtype=np.int64)
    for name, arr in arrays.items():
        payload[f"{split}_{name}"] = arr
    payload["meta_json"] = np.array(json.dumps(meta), dtype=object)
    np.savez_compressed(path, **payload)


def load_dataset(path: str) -> Tuple[str, Dict[str, np.ndarray], Grids, Dict]:
    """Load an NPZ dataset written by :func:`save_dataset`."""
    npz = np.load(path, allow_pickle=True)
    sigma: Dict[int, np.ndarray] = {}
    scri: Dict[int, int] = {}
    for key in npz.files:
        if key.startswith("sigma_"):
            tag = key[len("sigma_"):]
            k = 1 if tag == "fine" else int(tag[1:])
            sigma[k] = npz[key]
            scri[k] = int(npz[f"scri_idx_{tag}"])
    grids = Grids(tau=npz["tau"], sigma=sigma, scri_idx=scri)
    split = ""
    arrays: Dict[str, np.ndarray] = {}
    for key in npz.files:
        for cand in ("_P", "_qnm", "_psi_"):
            if cand in key:
                split = key.split("_", 1)[0]
                arrays[key[len(split) + 1:]] = npz[key]
                break
    meta = json.loads(str(npz["meta_json"])) if "meta_json" in npz.files else {}
    return split, arrays, grids, meta


def scri_waveform(arrays: Dict[str, np.ndarray], grids: Grids, i: int,
                  k: int = 1) -> np.ndarray:
    """Return the complex waveform at future null infinity for one sample."""
    tag = "fine" if k == 1 else f"k{k}"
    re = arrays[f"psi_{tag}_re"][i, :, grids.scri_idx[k]]
    im = arrays[f"psi_{tag}_im"][i, :, grids.scri_idx[k]]
    return re + 1j * im
