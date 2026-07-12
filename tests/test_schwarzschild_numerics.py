import numpy as np
import pytest

from src.initial_data import gaussian_phi, gaussian_phi_t
from src.qnm import percentage_errors, qnm_method_1, qnm_method_2


def test_gaussian_initial_data_and_outgoing_condition():
    """Check the Gaussian profile and its outgoing initial-velocity constraint.

    The analytic identity ``phi_t + phi_x = 0`` protects the initial data used
    by both finite-difference references and PINN boundary-value problems.
    """
    x = np.linspace(-3.0, 5.0, 129)
    amplitude, centre, width = 1.7, 1.0, 2.0
    phi = gaussian_phi(x, amplitude, centre, width)
    phi_t = gaussian_phi_t(x, amplitude, centre, width, profile="outgoing")
    phi_x = -2.0 * (x - centre) * phi / width**2

    assert phi[np.argmin(np.abs(x - centre))] == pytest.approx(amplitude)
    assert np.allclose(phi_t + phi_x, 0.0, atol=1.0e-14)
    with pytest.raises(ValueError, match="Unknown velocity profile"):
        gaussian_phi_t(x, amplitude, centre, width, profile="invalid")


def test_schwarzschild_potentials_and_tortoise_inverse():
    """Validate Schwarzschild coordinates and both effective potentials.

    NumPy and Torch tortoise inversions must recover the same radii, while known
    values and positivity checks protect Regge--Wheeler and Zerilli evaluations.
    """
    torch = pytest.importorskip("torch")
    from src.potentials import V_regge_wheeler, V_zerilli, r_of_x, r_of_x_torch

    mass = 1.0
    radius = np.array([2.2, 3.0, 10.0, 30.0])
    tortoise = radius + 2.0 * mass * np.log(radius / (2.0 * mass) - 1.0)

    assert np.allclose(r_of_x(tortoise, mass), radius, rtol=1.0e-12, atol=1.0e-12)
    torch_radius = r_of_x_torch(torch.tensor(tortoise, dtype=torch.float64), mass)
    assert np.allclose(torch_radius.detach().cpu().numpy(), radius, rtol=1.0e-9)
    assert V_regge_wheeler(np.array([3.0]), mass, 2)[0] == pytest.approx(4.0 / 27.0)
    assert V_zerilli(np.array([3.0]), mass, 2)[0] == pytest.approx(990.0 / 6561.0)
    assert np.all(V_regge_wheeler(radius, mass, 2) > 0.0)
    assert np.all(V_zerilli(radius, mass, 2) > 0.0)


def test_second_derivative_and_tiny_fd_evolution_are_finite():
    """Exercise spatial differentiation and a small stable reference evolution.

    The cubic derivative identity checks the stencil, and the short RK4 solve
    checks output shape, finiteness, initial-state preservation, and boundedness.
    """
    pytest.importorskip("torch")
    from src.fd_solver import _second_derivative, solve_fd

    x = np.linspace(-1.0, 1.0, 41)
    dx = float(x[1] - x[0])
    assert np.allclose(_second_derivative(x**3, dx), 6.0 * x, atol=1.0e-11)

    config = {
        "physics": {"M": 1.0, "l": 2, "potential": "zerilli"},
        "domain": {"xmin": -10.0, "xmax": 20.0, "tmin": 0.0, "tmax": 0.2},
        "fd": {"dx": 0.5, "dt": 0.05, "scheme": "rk4_mol"},
        "initial_data": {
            "A": 1.0,
            "x0": 4.0,
            "sigma": 3.0,
            "velocity_profile": "outgoing",
        },
    }
    result = solve_fd(config)
    expected_initial = gaussian_phi(result["x"], 1.0, 4.0, 3.0)

    assert result["phi"].shape == (5, 61)
    assert np.all(np.isfinite(result["phi"]))
    assert np.all(np.isfinite(result["V"]))
    assert np.allclose(result["phi"][0], expected_initial)
    assert np.max(np.abs(result["phi"])) < 2.0


def test_qnm_methods_recover_synthetic_single_mode():
    """Recover known frequency and damping from a synthetic ringdown signal.

    Conservative tolerances test the FFT/envelope estimator and nonlinear fit
    against an exact damped cosine without relying on project result files.
    """
    time = np.arange(0.0, 60.0, 0.02)
    omega, tau = 0.8, 12.0
    signal = 1.7 * np.exp(-time / tau) * np.cos(omega * time + 0.3)

    method_1 = qnm_method_1(time, signal, 0.0, 50.0)
    method_2 = qnm_method_2(time, signal, 0.0, 50.0)

    assert method_1["omega"] == pytest.approx(omega, rel=0.02)
    assert method_1["tau"] == pytest.approx(tau, rel=0.04)
    assert method_2["omega"] == pytest.approx(omega, rel=1.0e-5)
    assert method_2["tau"] == pytest.approx(tau, rel=1.0e-5)


def test_percentage_errors_rescale_by_black_hole_mass():
    """Verify QNM error calculations respect geometric mass scaling.

    Exact Schwarzschild reference values at ``M=2`` should produce zero
    frequency and damping errors after dimensionless rescaling.
    """
    result = {"omega": 0.3737 / 2.0, "tau": 11.241 * 2.0}
    errors = percentage_errors(result, potential="zerilli", ell=2, M=2.0)
    assert errors["omega_pct_err"] == pytest.approx(0.0, abs=1.0e-12)
    assert errors["tau_pct_err"] == pytest.approx(0.0, abs=1.0e-12)
