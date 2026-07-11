"""Initial field and velocity profiles for Schwarzschild perturbations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np


VelocityProfile = Literal["paper", "outgoing"]


def gaussian_phi(x: np.ndarray, A: float, x0: float, sigma: float) -> np.ndarray:
    """Evaluate a Gaussian field profile on the spatial grid.

    ``A`` is the amplitude, ``x0`` the centre, and ``sigma`` the width parameter
    in ``exp(-(x - x0)^2 / sigma^2)``.
    """
    x = np.asarray(x, dtype=float)
    return A * np.exp(-((x - x0) ** 2) / (sigma**2))


def gaussian_phi_t(
    x: np.ndarray, A: float, x0: float, sigma: float, profile: VelocityProfile = "paper"
) -> np.ndarray:
    """Evaluate the initial time derivative of the Gaussian field.

    ``profile="paper"`` implements the velocity profile used by the controlled
    PINN reproduction,

    ``Phi_t = 2 (x - x0)^2 Phi / sigma^2``.

    ``profile="outgoing"`` enforces the right-moving condition
    ``(partial_t + partial_x) Phi = 0`` at ``t=0``, giving
    ``Phi_t = 2 (x - x0) Phi / sigma^2``.
    """
    x = np.asarray(x, dtype=float)
    phi = gaussian_phi(x, A, x0, sigma)

    if profile == "paper":
        return 2.0 * ((x - x0) ** 2) / (sigma**2) * phi
    elif profile == "outgoing":
        return 2.0 * (x - x0) / (sigma**2) * phi
    else:
        raise ValueError(f"Unknown velocity profile: {profile}")
