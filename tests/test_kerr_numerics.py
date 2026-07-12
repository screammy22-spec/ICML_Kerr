import numpy as np
import pytest

from kerr.src.fd_stencils import d1_4, d1_central, d2_central
from kerr.src.mol_rk4 import cfl_dt, integrate


def test_kerr_finite_difference_stencils_on_polynomials():
    """Check Kerr derivative stencils against exact polynomial derivatives.

    These identities exercise interior and one-sided boundary closures without
    introducing truncation ambiguity from a non-polynomial reference function.
    """
    x = np.linspace(-1.0, 1.0, 65)
    dx = float(x[1] - x[0])

    assert np.allclose(d1_central(x**2, dx), 2.0 * x, atol=1.0e-12)
    assert np.allclose(d1_4(x**4, dx), 4.0 * x**3, atol=1.0e-11)
    assert np.allclose(d2_central(x**3, dx), 6.0 * x, atol=1.0e-11)


def test_rk4_converges_on_exponential_decay():
    """Verify fourth-order RK integration and the CFL time-step calculation.

    Halving the step for a known exponential solution should reduce error by
    approximately sixteen, while the CFL helper must return its analytic value.
    """

    def rhs(phi, pi):
        return -phi, -pi

    def error(dt):
        steps = int(round(1.0 / dt))
        phi, _, _, _ = integrate(
            np.array([1.0]), np.array([2.0]), dt, steps, rhs, record_every=steps
        )
        return abs(float(phi[0]) - np.exp(-1.0))

    coarse_error = error(0.2)
    fine_error = error(0.1)
    assert fine_error < coarse_error / 12.0
    assert fine_error < 1.0e-6
    assert cfl_dt(dx=0.2, H_max=0.8, safety=0.5) == pytest.approx(0.02)


def test_kerr_sobol_splits_are_deterministic_disjoint_and_bounded():
    """Validate reproducible, bounded, and disjoint Kerr parameter sampling.

    Repeated Sobol draws with one seed must agree exactly, and the deterministic
    train/validation/test slices must neither overlap nor leave their domains.
    """
    pytest.importorskip("qnm.angular")
    from kerr.src.kerr_dataset import params_for_split, sobol_params

    first = sobol_params(32, seed=7)
    second = sobol_params(32, seed=7)
    assert np.array_equal(first, second)
    assert np.all((first[:, 0] >= 0.0) & (first[:, 0] <= 0.95))
    assert np.all((first[:, 1] >= 8.0) & (first[:, 1] <= 11.0))
    assert np.all((first[:, 2] >= 1.0) & (first[:, 2] <= 1.5))

    sizes = {"train": 8, "val": 4, "test": 4}
    train = params_for_split("train", seed=3, sizes=sizes)
    val = params_for_split("val", seed=3, sizes=sizes)
    test = params_for_split("test", seed=3, sizes=sizes)
    rows = [tuple(row) for row in np.concatenate((train, val, test), axis=0)]
    assert len(rows) == len(set(rows)) == 16
