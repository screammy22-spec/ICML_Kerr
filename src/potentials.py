"""Schwarzschild tortoise-coordinate maps and perturbation potentials.

NumPy/SciPy functions support finite-difference evolution and dataset
construction. Equivalent PyTorch functions remain within the automatic-
differentiation graph used by the PINN residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
from scipy.special import lambertw
import torch


PotentialName = Literal["zerilli", "regge-wheeler"]


def f_schw(r: np.ndarray, M: float) -> np.ndarray:
    """Return the Schwarzschild metric function ``1 - 2M/r``."""
    return 1.0 - 2.0 * M / r


def r_of_x(x: np.ndarray, M: float) -> np.ndarray:
    """Invert the Schwarzschild tortoise coordinate using Lambert W.

    The principal real branch gives
    ``r = 2M [1 + W(exp(x/(2M) - 1))]`` for ``r > 2M``.

    Returns
    -------
    numpy.ndarray
        Areal radius at each tortoise coordinate.

    """
    x = np.asarray(x, dtype=float)
    z = np.exp(x / (2.0 * M) - 1.0)
    y = lambertw(z)  # principal branch
    y = np.real(y)
    return 2.0 * M * (1.0 + y)


def V_regge_wheeler(r: np.ndarray, M: float, l: int, s: int = 2) -> np.ndarray:
    """Evaluate the Regge--Wheeler family potential.

    ``s=2`` selects gravitational perturbations and ``l`` is the angular
    multipole number.
    """
    r = np.asarray(r, dtype=float)
    n = 0.5 * (l - 1) * (l + 2)
    f = f_schw(r, M)
    return f * (2.0 * (n + 1.0) / r**2 + 2.0 * (1.0 - s**2) * M / r**3)


def V_zerilli(r: np.ndarray, M: float, l: int) -> np.ndarray:
    """Evaluate the even-parity Zerilli potential for multipole ``l``."""
    r = np.asarray(r, dtype=float)
    n = 0.5 * (l - 1) * (l + 2)
    f = f_schw(r, M)
    num = (
        2.0 * n**2 * (n + 1.0) * r**3
        + 6.0 * n**2 * M * r**2
        + 18.0 * n * (M**2) * r
        + 18.0 * (M**3)
    )
    den = r**3 * (n * r + 3.0 * M) ** 2
    return f * (num / den)


def V_of_x(x: np.ndarray, M: float, l: int, potential: PotentialName) -> np.ndarray:
    """Evaluate the selected perturbation potential in tortoise coordinates."""
    r = r_of_x(x, M)
    if potential == "zerilli":
        return V_zerilli(r, M, l)
    elif potential == "regge-wheeler":
        return V_regge_wheeler(r, M, l, s=2)
    else:
        raise ValueError(f"Unknown potential: {potential}")


def V_and_dVdx_of_x(
    x: np.ndarray, M: float, l: int, potential: PotentialName, h: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``V(x)`` and a centred finite-difference approximation to ``dV/dx``."""
    x = np.asarray(x, dtype=float)
    V0 = V_of_x(x, M, l, potential)
    Vp = V_of_x(x + h, M, l, potential)
    Vm = V_of_x(x - h, M, l, potential)
    dVdx = (Vp - Vm) / (2.0 * h)
    return V0, dVdx


# Differentiable PyTorch implementations. PyTorch does not provide Lambert W,
# so the principal branch is evaluated with Halley's method.


def _lambert_w_torch(z: torch.Tensor, n_iter: int = 10) -> torch.Tensor:
    """Evaluate the principal Lambert-W branch with differentiable Halley steps."""
    # Use the leading asymptotic forms as initial estimates.
    w = torch.where(z > 1.0, torch.log(z + 1e-30), z)
    for _ in range(n_iter):
        ew = torch.exp(w)
        wew = w * ew
        f = wew - z
        fp = ew * (w + 1.0)
        fpp = ew * (w + 2.0)
        # Apply one third-order Halley update.
        w = w - f / (fp - 0.5 * f * fpp / (fp + 1e-30))
    return w


def r_of_x_torch(x: torch.Tensor, M: float) -> torch.Tensor:
    """Invert the tortoise coordinate while retaining PyTorch gradients."""
    z = torch.exp(x / (2.0 * M) - 1.0)
    y = _lambert_w_torch(z)
    return 2.0 * M * (1.0 + y)


def _f_schw_torch(r: torch.Tensor, M: float) -> torch.Tensor:
    """Return the differentiable Schwarzschild metric function."""
    return 1.0 - 2.0 * M / r


def V_zerilli_torch(x: torch.Tensor, M: float, l: int) -> torch.Tensor:
    """Evaluate the differentiable Zerilli potential in tortoise coordinates."""
    r = r_of_x_torch(x, M)
    n = 0.5 * (l - 1) * (l + 2)
    f = _f_schw_torch(r, M)
    num = (
        2.0 * n**2 * (n + 1.0) * r**3
        + 6.0 * n**2 * M * r**2
        + 18.0 * n * (M**2) * r
        + 18.0 * (M**3)
    )
    den = r**3 * (n * r + 3.0 * M) ** 2
    return f * (num / den)


def V_regge_wheeler_torch(x: torch.Tensor, M: float, l: int, s: int = 2) -> torch.Tensor:
    """Evaluate the differentiable Regge--Wheeler potential."""
    r = r_of_x_torch(x, M)
    n = 0.5 * (l - 1) * (l + 2)
    f = _f_schw_torch(r, M)
    return f * (2.0 * (n + 1.0) / r**2 + 2.0 * (1.0 - s**2) * M / r**3)


def V_of_x_torch(x: torch.Tensor, M: float, l: int, potential: PotentialName) -> torch.Tensor:
    """Evaluate the selected potential within the PINN autograd graph."""
    if potential == "zerilli":
        return V_zerilli_torch(x, M, l)
    elif potential == "regge-wheeler":
        return V_regge_wheeler_torch(x, M, l, s=2)
    else:
        raise ValueError(f"Unknown potential: {potential}")
