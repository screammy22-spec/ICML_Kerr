"""Dissipation and sponge profiles for method-of-lines evolutions.

The fourth- and sixth-difference Kreiss--Oliger operators suppress unresolved
grid-scale components while retaining the formal accuracy of the associated
second- and fourth-order finite-difference schemes. The sponge helpers provide
smooth quartic damping profiles for calculations with truncated boundaries.
"""
from __future__ import annotations

import numpy as np


def ko_dissipation(u: np.ndarray, sigma_ko: float) -> np.ndarray:
    """Return fourth-difference Kreiss--Oliger dissipation.

    The operator is evaluated on the interior five-point stencil and set to
    zero in the two boundary cells at each end. ``sigma_ko`` is the
    dimensionless dissipation coefficient.
    """
    q = np.zeros_like(u)
    q[2:-2] = -(sigma_ko / 16.0) * (
        u[4:] - 4.0 * u[3:-1] + 6.0 * u[2:-2] - 4.0 * u[1:-3] + u[:-4]
    )
    return q


def ko_dissipation_6(u: np.ndarray, sigma_ko: float) -> np.ndarray:
    """Return sixth-difference Kreiss--Oliger dissipation.

    This operator accompanies the fourth-order spatial derivative ``d1_4``:
        Q u_i = +(sigma / 64) (u_{i+3} - 6 u_{i+2} + 15 u_{i+1} - 20 u_i
                               + 15 u_{i-1} - 6 u_{i-2} + u_{i-3})
    The stencil is evaluated away from the three boundary cells at each end;
    those cells are returned as zero. The positive prefactor is the dissipative
    sign for this sixth-difference convention.
    """
    q = np.zeros_like(u)
    q[3:-3] = (sigma_ko / 64.0) * (
        u[6:] - 6.0 * u[5:-1] + 15.0 * u[4:-2] - 20.0 * u[3:-3]
        + 15.0 * u[2:-4] - 6.0 * u[1:-5] + u[:-6]
    )
    return q


def outer_sponge_profile(r_star: np.ndarray, width_frac: float = 0.2, gamma_max: float = 1.0) -> np.ndarray:
    """Construct a quartic damping profile at the outer grid boundary.

    The profile vanishes throughout the interior fraction ``1-width_frac`` and
    rises smoothly to ``gamma_max`` across the remaining outer cells.
    """
    n = r_star.shape[0]
    n_sponge = max(1, int(np.floor(width_frac * n)))
    gamma = np.zeros_like(r_star)
    idx = np.arange(n_sponge)
    s = idx / max(1, n_sponge - 1)  # 0 ... 1
    gamma[-n_sponge:] = gamma_max * s ** 4
    return gamma


def two_sided_sponge_profile(
    r_star: np.ndarray,
    inner_width_frac: float = 0.1,
    outer_width_frac: float = 0.2,
    gamma_max: float = 1.0,
) -> np.ndarray:
    """Construct quartic damping profiles at both grid boundaries.

    The damping is zero in the central region and reaches ``gamma_max`` at each
    truncated boundary. The two widths are specified as fractions of the grid.
    """
    n = r_star.shape[0]
    gamma = np.zeros_like(r_star)

    n_in = max(1, int(np.floor(inner_width_frac * n)))
    s_in = np.arange(n_in) / max(1, n_in - 1)  # 0 at deepest, 1 at bulk edge
    gamma[:n_in] = gamma_max * (1.0 - s_in) ** 4

    n_out = max(1, int(np.floor(outer_width_frac * n)))
    s_out = np.arange(n_out) / max(1, n_out - 1)  # 0 at bulk edge, 1 at outer
    gamma[-n_out:] = np.maximum(gamma[-n_out:], gamma_max * s_out ** 4)
    return gamma
