"""Kerr quasinormal-mode reference values from the :mod:`qnm` package.

The interface exposes the dimensionless complex frequency ``M*omega`` and
damping time ``tau/M`` for spin-weight ``s=-2`` modes. These values provide the
Leaver continued-fraction references used by the extraction and evaluation
pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
import qnm


@dataclass
class KerrQNM:
    """Dimensionless frequency data for one Kerr quasinormal mode.

    ``M_omega_I`` follows the convention used by :mod:`qnm`: it is negative for
    a decaying mode, so the positive damping time is ``-1/M_omega_I``.
    """

    a_over_M: float
    ell: int
    m: int
    n: int
    M_omega_R: float   # M * Re(omega)
    M_omega_I: float   # M * Im(omega)   (negative for decaying modes)

    @property
    def tau_over_M(self) -> float:
        """Positive dimensionless damping time ``tau/M``."""
        return -1.0 / self.M_omega_I


def kerr_qnm(a_over_M: float, ell: int = 2, m: int = 2, n: int = 0) -> KerrQNM:
    """Return the Kerr ``(ell, m, n)`` mode for a dimensionless spin.

    Frequencies are evaluated with the cached continued-fraction sequence from
    :mod:`qnm` and reported in units with ``M=1``.
    """
    seq = qnm.modes_cache(s=-2, l=ell, m=m, n=n)
    omega, _, _ = seq(a=a_over_M)
    return KerrQNM(
        a_over_M=a_over_M,
        ell=ell,
        m=m,
        n=n,
        M_omega_R=float(omega.real),
        M_omega_I=float(omega.imag),
    )


if __name__ == "__main__":
    for a in (0.0, 0.5, 0.9):
        q0 = kerr_qnm(a, 2, 2, 0)
        q1 = kerr_qnm(a, 2, 2, 1)
        print(f"a/M={a:>4}  (2,2,0) Mw={q0.M_omega_R:.6f}  tau/M={q0.tau_over_M:.4f}  "
              f"(2,2,1) Mw={q1.M_omega_R:.6f}  tau/M={q1.tau_over_M:.4f}")
