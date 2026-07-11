"""Finite-difference derivative operators on a uniform one-dimensional grid.

The module provides second- and fourth-order centred first derivatives,
second-order centred second derivatives, and one-sided boundary closures of
matching formal order. Operations are applied along the final array axis.
"""
from __future__ import annotations

import numpy as np


def d1_central(u: np.ndarray, dx: float) -> np.ndarray:
    """Approximate the first derivative with second-order accuracy.

    A centred three-point stencil is used in the interior and one-sided
    three-point closures are used at the two boundaries.
    """
    n = u.shape[-1]
    if n < 3:
        raise ValueError("need at least 3 points for 2nd-order stencil")
    du = np.empty_like(u)
    du[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / (2.0 * dx)
    du[..., 0] = (-3.0 * u[..., 0] + 4.0 * u[..., 1] - u[..., 2]) / (2.0 * dx)
    du[..., -1] = (3.0 * u[..., -1] - 4.0 * u[..., -2] + u[..., -3]) / (2.0 * dx)
    return du


def d2_central(u: np.ndarray, dx: float) -> np.ndarray:
    """Approximate the second derivative with second-order accuracy.

    A centred three-point stencil is used in the interior and one-sided
    four-point closures are used at the two boundaries.
    """
    n = u.shape[-1]
    if n < 4:
        raise ValueError("need at least 4 points for 2nd-order d2 closure")
    d2u = np.empty_like(u)
    d2u[..., 1:-1] = (u[..., 2:] - 2.0 * u[..., 1:-1] + u[..., :-2]) / (dx * dx)
    d2u[..., 0] = (2.0 * u[..., 0] - 5.0 * u[..., 1] + 4.0 * u[..., 2] - u[..., 3]) / (dx * dx)
    d2u[..., -1] = (2.0 * u[..., -1] - 5.0 * u[..., -2] + 4.0 * u[..., -3] - u[..., -4]) / (dx * dx)
    return d2u


def d1_4(u: np.ndarray, dx: float) -> np.ndarray:
    """Approximate the first derivative with fourth-order accuracy.

    The interior uses the five-point centred stencil
    ``(-u[i+2] + 8 u[i+1] - 8 u[i-1] + u[i-2]) / (12 dx)`` (O(dx^4)); the two
    nodes at each end use fourth-order one-sided five-point stencils. At least
    five grid points are required.
    """
    n = u.shape[-1]
    if n < 5:
        raise ValueError("need at least 5 points for 4th-order stencil")
    du = np.empty_like(u)
    # Fourth-order centred interior stencil.
    du[..., 2:-2] = (
        -u[..., 4:] + 8.0 * u[..., 3:-1] - 8.0 * u[..., 1:-3] + u[..., :-4]
    ) / (12.0 * dx)
    # Fourth-order one-sided closures at the two nodes nearest each boundary.
    du[..., 0] = (
        -25.0 * u[..., 0] + 48.0 * u[..., 1] - 36.0 * u[..., 2]
        + 16.0 * u[..., 3] - 3.0 * u[..., 4]
    ) / (12.0 * dx)
    du[..., 1] = (
        -3.0 * u[..., 0] - 10.0 * u[..., 1] + 18.0 * u[..., 2]
        - 6.0 * u[..., 3] + u[..., 4]
    ) / (12.0 * dx)
    du[..., -2] = (
        3.0 * u[..., -1] + 10.0 * u[..., -2] - 18.0 * u[..., -3]
        + 6.0 * u[..., -4] - u[..., -5]
    ) / (12.0 * dx)
    du[..., -1] = (
        25.0 * u[..., -1] - 48.0 * u[..., -2] + 36.0 * u[..., -3]
        - 16.0 * u[..., -4] + 3.0 * u[..., -5]
    ) / (12.0 * dx)
    return du
