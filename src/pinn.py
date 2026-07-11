"""Physics-informed neural networks for Schwarzschild perturbation equations.

The DeepXDE model solves ``phi_tt - phi_xx + V(x*) phi = 0`` with Gaussian
initial data and radiative boundary conditions. The module provides the
controlled and enhanced PINN variants used in the report, including
gradient-enhanced residuals, residual-adaptive or residual-greedy collocation,
causal weighting, gradient balancing, checkpoint recovery, and optional
expanding-time-window training.

The potential is evaluated within the PyTorch autograd graph, so spatial
derivatives of gradient-enhanced residuals include the potential derivative.
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import deepxde as dde
import numpy as np
import torch

from .potentials import V_of_x_torch
from .initial_data import gaussian_phi, gaussian_phi_t


# Causal residual weighting following Wang, Perdikaris, and Sifakis (2022).

class CausalWeighter:
    """Apply causal weighting to PDE residuals (Wang et al. 2022).

    Divides the time domain into slices and weights residuals so that
    later times are penalised unless earlier times are already well-resolved.

        w_k = exp(-epsilon * sum_{j<k} L_j)

    where L_j is the mean squared PDE residual in time slice j.

    Light-cone masking (Patel et al. 2024): when computing L_j, only
    points inside the past light cone of the initial data are included.
    This prevents causally-empty regions (where psi=0 trivially) from
    diluting the per-slice loss estimate.  c=1 in tortoise coordinates,
    so the light cone is |x* - x0| <= t + 3*sigma.

    Residuals are multiplied by sqrt(w_k) so that MSE(sqrt(w)*r) = w*r**2,
    giving the causally weighted loss without modifying DeepXDE's loss
    pipeline.  The weights are detached so gradients flow only through the
    residuals, not through the weights themselves.
    """

    def __init__(
        self,
        tmin: float,
        tmax: float,
        epsilon: float = 10.0,
        num_slices: int = 20,
        x0: float = 0.0,
        sigma: float = 5.0,
        epsilon_max: Optional[float] = None,
        ramp_steps: int = 0,
    ):
        """Initialize time slices, causal parameters, and epsilon schedule."""
        self.tmin = tmin
        self.tmax = tmax
        self.num_slices = num_slices
        self.w_min = 1.0  # min causal weight (approaches 1 as training converges)
        self.enabled = True  # can be disabled for L-BFGS phase

        # Increase epsilon geometrically over the requested callback periods.
        self.epsilon_min = epsilon
        self.epsilon_max = epsilon_max if epsilon_max is not None else epsilon
        self.ramp_steps = max(ramp_steps, 0)
        self.epsilon = epsilon  # current value
        self._step = 0

        # The causal mask uses the initial pulse centre and three-sigma extent.
        self.x0 = x0
        self.sigma = sigma

    def step_epsilon(self):
        """Advance the epsilon schedule by one callback period."""
        if self.ramp_steps <= 0 or self.epsilon_min >= self.epsilon_max:
            return
        self._step += 1
        # Interpolate geometrically between the initial and final values.
        frac = min(self._step / self.ramp_steps, 1.0)
        import math
        self.epsilon = self.epsilon_min * math.exp(
            frac * math.log(self.epsilon_max / self.epsilon_min)
        )

    def apply(self, x: torch.Tensor, *residuals: torch.Tensor) -> list:
        """Weight residuals by causal factor.

        Parameters
        ----------
        x : Tensor (N, 2)
            Input coordinates [x*, t].
        *residuals : Tensor (N, 1) each
            PDE residual components [r, r_x, r_t].

        Returns
        -------
        list of Tensor
            Weighted residuals, same shapes as inputs.

        """
        # Bypass weighting during optimisation phases that disable it.
        if not self.enabled:
            return list(residuals)

        xs = x[:, 0:1].detach()  # (N, 1)
        t = x[:, 1:2].detach()   # (N, 1)

        # Assign each collocation point to a time slice.
        dt = (self.tmax - self.tmin) / self.num_slices
        slice_idx = ((t - self.tmin) / dt).long().clamp(
            0, self.num_slices - 1
        ).squeeze(-1)  # (N,)

        # Retain points within the expanding support of the initial pulse.
        in_light_cone = (
            torch.abs(xs - self.x0) <= t + 3.0 * self.sigma
        ).squeeze(-1)  # (N,)

        # Compute the primary residual loss within each active slice.
        r_det = residuals[0].detach()  # (N, 1)
        per_slice_loss = torch.zeros(
            self.num_slices, device=r_det.device, dtype=r_det.dtype
        )
        for k in range(self.num_slices):
            mask = (slice_idx == k) & in_light_cone
            if mask.any():
                vals = r_det[mask] ** 2
                vals = torch.nan_to_num(vals, nan=0.0)
                per_slice_loss[k] = vals.mean()

        # Weight each slice by the cumulative loss at earlier times.
        cumulative = torch.cumsum(per_slice_loss, dim=0)
        shifted = torch.cat(
            [torch.zeros(1, device=r_det.device, dtype=r_det.dtype),
             cumulative[:-1]]
        )
        w = torch.exp(-self.epsilon * shifted)

        # Retain the minimum weight for convergence monitoring.
        self.w_min = w.min().item()

        # Map slice weights back to individual residuals.
        sqrt_w = torch.sqrt(w[slice_idx]).unsqueeze(1)  # (N, 1), detached

        return [res * sqrt_w for res in residuals]


class CausalTrainingMonitor(dde.callbacks.Callback):
    """Log the minimum causal weight for monitoring convergence."""

    def __init__(self, causal_weighter: CausalWeighter, period: int = 100):
        """Initialize the monitored weighter and callback period."""
        super().__init__()
        self.cw = causal_weighter
        self.period = period

    def on_epoch_end(self):
        """Update epsilon and report causal convergence at the selected period."""
        step = self.model.train_state.step
        if step % self.period != 0:
            return
        # Advance epsilon once per monitoring event.
        self.cw.step_epsilon()
        print(f"  [Causal] step {step}: epsilon={self.cw.epsilon:.2f}, "
              f"w_min={self.cw.w_min:.6f}")


# PDE residual construction.

def _make_pde_func(cfg: Dict, tmax_override: Optional[float] = None):
    """Build the PDE residual function, closed over physics parameters.

    If causal training is enabled in the config, residuals are weighted by
    time-slice-dependent causal factors (Wang et al. 2022).
    """
    M = float(cfg["physics"]["M"])
    l = int(cfg["physics"]["l"])
    potential = cfg["physics"]["potential"]

    # Configure optional causal weighting over the active time interval.
    causal_cfg = cfg["pinn"].get("causal", {})
    causal_weighter = None
    if causal_cfg.get("enabled", False):
        tmin = float(cfg["domain"]["tmin"])
        tmax = tmax_override if tmax_override is not None else float(cfg["domain"]["tmax"])

        # Read the centre and width used by the causal support mask.
        x0_ic = float(cfg["initial_data"]["x0"])
        sigma_ic = float(cfg["initial_data"]["sigma"])

        eps_init = float(causal_cfg.get("epsilon", 10.0))
        eps_max = float(causal_cfg.get("epsilon_max", eps_init))
        ramp_steps = int(causal_cfg.get("ramp_steps", 0))

        causal_weighter = CausalWeighter(
            tmin=tmin,
            tmax=tmax,
            epsilon=eps_init,
            num_slices=int(causal_cfg.get("n_slices", 20)),
            x0=x0_ic,
            sigma=sigma_ic,
            epsilon_max=eps_max,
            ramp_steps=ramp_steps,
        )
        schedule_str = (
            f", schedule: {eps_init}→{eps_max} over {ramp_steps} steps"
            if ramp_steps > 0 else ""
        )
        print(f"[PINN] Causal training enabled: epsilon={eps_init}, "
              f"n_slices={causal_weighter.num_slices}, t=[{tmin},{tmax}], "
              f"light-cone: x0={x0_ic}, sigma={sigma_ic}{schedule_str}")

    def pde(x, y):
        """Return primary and gradient-enhanced PDE residuals.

        ``x`` has columns ``[x*, t]`` and ``y`` is the network field. The
        returned list contains ``r``, ``partial_x r``, and ``partial_t r``.

        Parameters
        ----------
        x
            Coordinate tensor with shape ``(N, 2)``.
        y
            Field tensor with shape ``(N, 1)``.

        """
        # Evaluate second field derivatives through DeepXDE.
        phi_xx = dde.grad.hessian(y, x, i=0, j=0)
        phi_tt = dde.grad.hessian(y, x, i=1, j=1)

        # Evaluate the potential inside the autograd graph.
        V = V_of_x_torch(x[:, 0:1], M, l, potential)

        # Primary Schwarzschild master-equation residual.
        r = phi_tt - phi_xx + V * y

        # Differentiate the complete residual, including the spatial potential.
        dr = torch.autograd.grad(
            r, x,
            grad_outputs=torch.ones_like(r),
            create_graph=True,
            retain_graph=True,
        )[0]
        r_x = dr[:, 0:1]
        r_t = dr[:, 1:2]

        # Apply the optional time-slice weights to all residual components.
        if causal_weighter is not None:
            r, r_x, r_t = causal_weighter.apply(x, r, r_x, r_t)

        return [r, r_x, r_t]

    # Expose the weighter to training callbacks.
    pde._causal_weighter = causal_weighter
    return pde


def _make_pde_residual_only(cfg: Dict):
    """Build a PDE function that evaluates only the primary residual.

    Adaptive samplers use this function to score candidate points without
    evaluating the gradient-enhanced terms.
    """
    M = float(cfg["physics"]["M"])
    l = int(cfg["physics"]["l"])
    potential = cfg["physics"]["potential"]

    def pde_residual(x, y):
        """Return ``phi_tt - phi_xx + V phi`` at candidate points."""
        phi_xx = dde.grad.hessian(y, x, i=0, j=0)
        phi_tt = dde.grad.hessian(y, x, i=1, j=1)
        V = V_of_x_torch(x[:, 0:1], M, l, potential)
        return phi_tt - phi_xx + V * y  # single tensor

    return pde_residual


# Residual-based adaptive sampling following Wu et al. (2023).

class ResidualAdaptiveResampler(dde.callbacks.Callback):
    """Adaptive collocation-point resampling based on PDE residual magnitude.

    Implements both RAD and RAR-D from:
      Wu, Zhu, Tan, Kartha & Lu (2023). "A comprehensive study of
      non-adaptive and residual-based adaptive sampling for PINNs."
      Computer Methods in Applied Mechanics and Engineering, 403, 115671.

    Every ``period`` training steps:
      1. Generate ``num_candidates`` random points in the domain.
      2. Evaluate PDE residual r at each candidate (lightweight, no grad
         enhancement).
      3. Compute sampling probability  p ∝ |r|^k / mean(|r|^k) + c.
      4. RAD:   sample ``num_domain`` points → replace all domain points.
         RAR-D: sample ``num_add``    points → append to existing points.

    Parameters
    ----------
    pde_residual : callable
        Lightweight PDE function  (x, y) -> r  (single tensor, not list).
        Should be ``_make_pde_residual_only(cfg)`` — avoids computing r_x, r_t.
    period : int
        Resample every this many training steps.
    num_candidates : int
        Number of random candidate points to evaluate.
    k : float
        Power for residual weighting (0 = uniform, 1 = linear, 2 = quadratic).
        RAD default: k=1.  RAR-D default: k=0.
    c : float
        Additive constant ensuring minimum probability everywhere.
        RAD default: c=1.  RAR-D default: c=2.
    method : str
        'RAD' (replace all) or 'RAR_D' (append new).
    num_add : int
        Points to add per round (RAR-D only).
    eval_batch_size : int
        Batch size for residual evaluation (controls peak memory).

    """

    def __init__(self, pde_residual, period: int = 1000,
                 num_candidates: int = 50000, k: float = 1.0,
                 c: float = 1.0, method: str = 'RAD',
                 num_add: int = 160, eval_batch_size: int = 5000):
        """Initialize the candidate distribution and resampling schedule."""
        super().__init__()
        self.pde_residual = pde_residual
        self.period = period
        self.num_candidates = num_candidates
        self.k = k
        self.c = c
        self.method = method
        self.num_add = num_add
        self.eval_batch_size = eval_batch_size

    def on_epoch_end(self):
        """Resample collocation points at the configured training period."""
        step = self.model.train_state.step
        if step == 0 or step % self.period != 0:
            return

        data = self.model.data
        geom = data.geom  # GeometryXTime

        # Generate candidate points across the space-time domain.
        X_cand = geom.random_points(self.num_candidates)

        # Evaluate candidate residuals in memory-bounded batches.
        all_residuals = []
        for i in range(0, len(X_cand), self.eval_batch_size):
            batch = X_cand[i:i + self.eval_batch_size]
            res = self.model.predict(batch, operator=self.pde_residual)
            all_residuals.append(np.abs(res))
        Y = np.concatenate(all_residuals, axis=0).astype(np.float64)

        # Compute the residual-weighted sampling distribution of Wu et al.
        if self.k == 0:
            Y_pow = np.ones_like(Y)
        else:
            Y_pow = np.power(Y, self.k)
        mean_Y = Y_pow.mean()
        if mean_Y < 1e-30:
            # Use uniform probabilities when residuals are numerically zero.
            prob = np.ones(len(X_cand)) / len(X_cand)
        else:
            prob = (Y_pow / mean_Y + self.c).ravel()
            prob = prob / prob.sum()

        # Draw replacement or additional collocation points.
        if self.method == 'RAD':
            num_domain = data.num_domain
            do_replace = len(X_cand) >= num_domain
            ids = np.random.choice(len(X_cand), size=min(num_domain, len(X_cand)),
                                   replace=not do_replace, p=prob)
            data.replace_with_anchors(X_cand[ids])
            print(f"  [RAD] step {step}: replaced {len(ids)} pts "
                  f"(max|r|={Y.max():.4e}, mean|r|={Y.mean():.4e})")
        elif self.method == 'RAR_D':
            ids = np.random.choice(len(X_cand), size=self.num_add,
                                   replace=False, p=prob)
            data.add_anchors(X_cand[ids])
            n_total = len(data.train_x_all)
            print(f"  [RAR-D] step {step}: added {self.num_add} pts "
                  f"(total domain={n_total}, max|r|={Y.max():.4e})")
        else:
            raise ValueError(f"Unknown adaptive sampling method: {self.method}")

        # Synchronize callback-visible training arrays after resampling.
        self.model.train_state.set_data_train(
            data.train_x, data.train_y,
        )

        # Keep DeepXDE's diagnostic arrays shape-consistent with training data.
        data.test_x = data.train_x
        data.test_y = data.train_y
        self.model.train_state.set_data_test(
            data.test_x, data.test_y,
        )


class GreedyResampler(dde.callbacks.Callback):
    """Combine largest-residual candidates with uniformly sampled points."""

    def __init__(self, pde_residual, period: int = 1000,
                 num_candidates: int = 50000,
                 greedy_fraction: float = 0.5,
                 eval_batch_size: int = 5000):
        """Initialize the residual scorer and greedy sampling fraction."""
        super().__init__()
        self.pde_residual = pde_residual
        self.period = period
        self.num_candidates = num_candidates
        self.greedy_fraction = greedy_fraction
        self.eval_batch_size = eval_batch_size

    def on_epoch_end(self):
        """Replace collocation points at the configured training period."""
        step = self.model.train_state.step
        if step == 0 or step % self.period != 0:
            return

        data = self.model.data
        geom = data.geom
        num_domain = data.num_domain

        X_cand = geom.random_points(self.num_candidates)
        residuals = []
        for i in range(0, len(X_cand), self.eval_batch_size):
            batch = X_cand[i:i + self.eval_batch_size]
            res = self.model.predict(batch, operator=self.pde_residual)
            residuals.append(np.abs(res))
        Y = np.concatenate(residuals, axis=0).ravel().astype(np.float64)

        n_greedy = int(num_domain * self.greedy_fraction)
        n_uniform = num_domain - n_greedy
        top_ids = np.argsort(Y)[-n_greedy:] if n_greedy > 0 else np.array([], dtype=int)
        X_greedy = X_cand[top_ids] if n_greedy > 0 else np.empty((0, X_cand.shape[1]))

        if n_uniform > 0:
            mask = np.ones(len(X_cand), dtype=bool)
            if n_greedy > 0:
                mask[top_ids] = False
            remaining_ids = np.where(mask)[0]
            uniform_ids = np.random.choice(
                remaining_ids,
                size=min(n_uniform, len(remaining_ids)),
                replace=False,
            )
            X_uniform = X_cand[uniform_ids]
        else:
            X_uniform = np.empty((0, X_cand.shape[1]))

        X_new = np.concatenate([X_greedy, X_uniform], axis=0)
        data.replace_with_anchors(X_new)

        greedy_min = Y[top_ids].min() if n_greedy > 0 else 0.0
        print(f"  [Greedy] step {step}: {n_greedy} greedy + {n_uniform} uniform pts "
              f"(max|r|={Y.max():.4e}, mean|r|={Y.mean():.4e}, "
              f"greedy min|r|={greedy_min:.4e})")

        self.model.train_state.set_data_train(data.train_x, data.train_y)
        data.test_x = data.train_x
        data.test_y = data.train_y
        self.model.train_state.set_data_test(data.test_x, data.test_y)


# Initial and boundary conditions.

def _make_ic_bcs(cfg: Dict, geomtime):
    """Create Gaussian initial data and radiative boundary conditions."""
    A0 = float(cfg["initial_data"]["A"])
    x0_ic = float(cfg["initial_data"]["x0"])
    sigma = float(cfg["initial_data"]["sigma"])
    profile = cfg["initial_data"]["velocity_profile"]
    xmin = float(cfg["domain"]["xmin"])
    xmax = float(cfg["domain"]["xmax"])
    tmin = float(cfg["domain"]["tmin"])

    # Initial displacement: Gaussian profile.
    def phi0_func(x):
        """Evaluate the Gaussian initial field at coordinate rows ``x``."""
        return gaussian_phi(x[:, 0:1], A=A0, x0=x0_ic, sigma=sigma)

    ic_disp = dde.icbc.IC(
        geomtime, phi0_func, lambda _, on_initial: on_initial
    )

    # Account for the optional exponential decay-factor transformation.
    df_cfg = cfg.get("pinn", {}).get("decay_factor", {})
    use_decay_factor = df_cfg.get("enabled", False)
    df_tau = float(df_cfg.get("tau", 0.0)) if use_decay_factor else 0.0

    # Initial velocity, transformed when decay factoring is enabled.
    def vel_func(inputs, outputs, X):
        """Return the residual of the initial-velocity condition."""
        phi_t = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        # Use the current tensor inputs so resampled collocation arrays remain
        # shape-consistent with the network output.
        x_np = inputs[:, 0:1].detach().cpu().numpy()
        v0 = gaussian_phi_t(
            x_np, A=A0, x0=x0_ic, sigma=sigma, profile=profile
        )
        if use_decay_factor:
            # For ``Psi = exp(-t/tau) g``, g_t(0) = Psi_t(0) + Psi(0)/tau.
            phi0 = gaussian_phi(x_np, A=A0, x0=x0_ic, sigma=sigma)
            v0 = v0 + phi0 / df_tau
        v0_t = torch.as_tensor(v0, dtype=outputs.dtype, device=outputs.device)
        return phi_t - v0_t

    # Select the initial-time rows supplied by DeepXDE.
    ic_vel = dde.icbc.OperatorBC(
        geomtime, vel_func,
        lambda x, on_boundary: np.isclose(x[1], tmin),
    )

    # Left Sommerfeld condition; include the decay-factor term when applicable.
    def bc_left_func(inputs, outputs, X):
        """Return the left radiative-boundary residual."""
        phi_x = dde.grad.jacobian(outputs, inputs, i=0, j=0)
        phi_t = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        bc = phi_t - phi_x
        if use_decay_factor:
            bc = bc - outputs / df_tau
        return bc

    bc_left = dde.icbc.OperatorBC(
        geomtime, bc_left_func,
        lambda x, on_boundary: on_boundary and np.isclose(x[0], xmin),
    )

    # Right Sommerfeld condition; include the decay-factor term when applicable.
    def bc_right_func(inputs, outputs, X):
        """Return the right radiative-boundary residual."""
        phi_x = dde.grad.jacobian(outputs, inputs, i=0, j=0)
        phi_t = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        bc = phi_t + phi_x
        if use_decay_factor:
            bc = bc - outputs / df_tau
        return bc

    bc_right = dde.icbc.OperatorBC(
        geomtime, bc_right_func,
        lambda x, on_boundary: on_boundary and np.isclose(x[0], xmax),
    )

    return [ic_disp, ic_vel, bc_left, bc_right]


def _make_numerical_ic_bcs(
    cfg: Dict,
    geomtime,
    phi_ic_func,
    phi_t_ic_func,
    tmin: float,
):
    """Create callable initial data and radiative boundary conditions."""
    xmin = float(cfg["domain"]["xmin"])
    xmax = float(cfg["domain"]["xmax"])

    def phi0_func(x):
        """Evaluate and reshape the supplied initial-field function."""
        return np.asarray(phi_ic_func(x)).reshape(-1, 1)

    ic_disp = dde.icbc.IC(
        geomtime, phi0_func, lambda _, on_initial: on_initial
    )

    ic_vel = dde.icbc.OperatorBC(
        geomtime,
        phi_t_ic_func,
        lambda x, on_boundary: np.isclose(x[1], tmin),
    )

    def bc_left_func(inputs, outputs, X):
        """Return the left radiative-boundary residual."""
        phi_x = dde.grad.jacobian(outputs, inputs, i=0, j=0)
        phi_t = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        return phi_t - phi_x

    bc_left = dde.icbc.OperatorBC(
        geomtime, bc_left_func,
        lambda x, on_boundary: on_boundary and np.isclose(x[0], xmin),
    )

    def bc_right_func(inputs, outputs, X):
        """Return the right radiative-boundary residual."""
        phi_x = dde.grad.jacobian(outputs, inputs, i=0, j=0)
        phi_t = dde.grad.jacobian(outputs, inputs, i=0, j=1)
        return phi_t + phi_x

    bc_right = dde.icbc.OperatorBC(
        geomtime, bc_right_func,
        lambda x, on_boundary: on_boundary and np.isclose(x[0], xmax),
    )

    return [ic_disp, ic_vel, bc_left, bc_right]


def build_model_numerical_ic(
    cfg: Dict,
    tmin_override: Optional[float] = None,
    tmax_override: Optional[float] = None,
    phi_ic_func=None,
    phi_t_ic_func=None,
    extra_bcs: Optional[List] = None,
) -> Tuple[dde.Model, dde.data.TimePDE]:
    """Construct a PINN with initial displacement and velocity callables.

    Optional time bounds replace the configuration domain for this model.
    ``extra_bcs`` appends additional DeepXDE boundary constraints.
    """
    if phi_ic_func is None or phi_t_ic_func is None:
        raise ValueError("phi_ic_func and phi_t_ic_func are required")

    cfg_model = copy.deepcopy(cfg)
    if tmin_override is not None:
        cfg_model["domain"]["tmin"] = float(tmin_override)
    if tmax_override is not None:
        cfg_model["domain"]["tmax"] = float(tmax_override)

    xmin = float(cfg_model["domain"]["xmin"])
    xmax = float(cfg_model["domain"]["xmax"])
    tmin = float(cfg_model["domain"]["tmin"])
    tmax = float(cfg_model["domain"]["tmax"])

    geom = dde.geometry.Interval(xmin, xmax)
    timedomain = dde.geometry.TimeDomain(tmin, tmax)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    pde_func = _make_pde_func(cfg_model, tmax_override=tmax)
    ic_bcs = _make_numerical_ic_bcs(
        cfg_model, geomtime, phi_ic_func, phi_t_ic_func, tmin
    )
    if extra_bcs:
        ic_bcs.extend(extra_bcs)

    data = dde.data.TimePDE(
        geomtime,
        pde_func,
        ic_bcs,
        num_domain=int(cfg_model["pinn"]["Nr"]),
        num_boundary=int(cfg_model["pinn"]["Nb"]),
        num_initial=int(cfg_model["pinn"]["Ni"]),
        train_distribution="uniform",
    )

    base_model, _ = build_model(cfg_model)
    model = dde.Model(data, base_model.net)
    model._causal_weighter = getattr(pde_func, '_causal_weighter', None)
    return model, data


# Gradient balancing following Wang, Teng, and Perdikaris (2021).

class GradientBalancing(dde.callbacks.Callback):
    """Dynamically balance PINN loss terms from their parameter gradients.

    At every *period* Adam steps the callback:
      1. computes each unweighted loss L_i,
      2. backpropagates each independently,
      3. sets  λ̂_i = max_θ|∇L_r| / mean_θ|∇L_i|  (Alg. 1),
         where L_r (index 0) is the primary PDE residual,
      4. applies an exponential moving average with decay *alpha*.

    The PDE residual (index 0) always keeps weight 1.0 — it is the
    reference anchor.  All other terms (gradient-enhanced PDE residuals,
    IC, BC) are reweighted relative to it.

    The weights are frozen during L-BFGS (callback only fires in SGD loops).
    """

    def __init__(self, period: int = 100, alpha: float = 0.9):
        """Initialize the update period and exponential-averaging coefficient."""
        super().__init__()
        self.period = period
        self.alpha = alpha
        self._ema_weights: Optional[List[float]] = None

    def on_epoch_end(self):
        """Recompute balanced weights at the configured training period."""
        step = self.model.train_state.step
        if step == 0 or step % self.period != 0:
            return

        net = self.model.net
        n = len(self.model.loss_weights)

        # Evaluate all loss terms with unit weights.
        self.model.loss_weights = [1.0] * n

        _, losses = self.model.outputs_losses_train(
            self.model.train_state.X_train,
            self.model.train_state.y_train,
            self.model.train_state.train_aux_vars,
        )

        # Collect maximum and mean absolute gradients for each loss term.
        max_grads: List[float] = []
        mean_grads: List[float] = []
        for i, loss_i in enumerate(losses):
            net.zero_grad()
            loss_i.backward(retain_graph=(i < n - 1))
            mg = 0.0
            total_abs = 0.0
            count = 0
            for p in net.parameters():
                if p.grad is not None:
                    mg = max(mg, p.grad.abs().max().item())
                    total_abs += p.grad.abs().sum().item()
                    count += p.grad.numel()
            max_grads.append(mg + 1e-16)
            mean_grads.append(total_abs / max(count, 1) + 1e-16)

        net.zero_grad()

        # Scale each auxiliary term against the primary-residual gradient.
        max_grad_r = max_grads[0]
        raw = [1.0]  # L_r weight
        for i in range(1, n):
            raw.append(max_grad_r / mean_grads[i])

        if self._ema_weights is None:
            self._ema_weights = raw
        else:
            # Smooth successive weight estimates with an exponential average.
            self._ema_weights = [
                self.alpha * ew + (1.0 - self.alpha) * rw
                for ew, rw in zip(self._ema_weights, raw)
            ]

        self.model.loss_weights = list(self._ema_weights)
        wstr = ", ".join(f"{w:.2f}" for w in self._ema_weights)
        print(f"  [GradBal] step {step}: weights=[{wstr}]")


# Model construction.

def _apply_hard_ic_output_transform(net: torch.nn.Module, cfg: Dict, tmin: float, tmax: float) -> None:
    """Apply an output ansatz satisfying initial displacement and velocity."""
    A0 = float(cfg["initial_data"]["A"])
    x0_ic = float(cfg["initial_data"]["x0"])
    sigma = float(cfg["initial_data"]["sigma"])
    profile = cfg["initial_data"].get("velocity_profile", "paper")
    T = float(cfg["pinn"].get("hard_ic", {}).get("correction_time_scale", max(tmax - tmin, 1.0)))
    if T <= 0.0:
        raise ValueError("pinn.hard_ic.correction_time_scale must be positive")

    def transform(x, y):
        """Combine the analytic initial terms with a quadratic correction."""
        x_col = x[:, 0:1]
        dt = x[:, 1:2] - tmin
        phi0 = A0 * torch.exp(-((x_col - x0_ic) ** 2) / (sigma**2))
        if profile == "paper":
            v0 = 2.0 * ((x_col - x0_ic) ** 2) / (sigma**2) * phi0
        elif profile == "outgoing":
            v0 = 2.0 * (x_col - x0_ic) / (sigma**2) * phi0
        else:
            raise ValueError(f"Unknown velocity profile: {profile}")
        return phi0 + dt * v0 + (dt**2 / T) * A0 * torch.tanh(y)

    net.apply_output_transform(transform)

def build_model(cfg: Dict, tmax_override: Optional[float] = None, net_override: Optional[torch.nn.Module] = None) -> Tuple[dde.Model, dde.data.TimePDE]:
    """Construct the configured DeepXDE network and PDE data object.

    ``tmax_override`` supports expanding-time-window training. ``net_override``
    reuses an existing network while updating its input normalization for the
    new time interval.
    """
    xmin = float(cfg["domain"]["xmin"])
    xmax = float(cfg["domain"]["xmax"])
    tmin = float(cfg["domain"]["tmin"])
    tmax = tmax_override if tmax_override is not None else float(cfg["domain"]["tmax"])

    geom = dde.geometry.Interval(xmin, xmax)
    timedomain = dde.geometry.TimeDomain(tmin, tmax)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    tmax_actual = tmax_override if tmax_override is not None else float(cfg["domain"]["tmax"])
    pde_func = _make_pde_func(cfg, tmax_override=tmax_actual)
    ic_bcs = _make_ic_bcs(cfg, geomtime)

    # Scale collocation counts with the active fraction of the time domain.
    t_fraction = (tmax - tmin) / (float(cfg["domain"]["tmax"]) - tmin)
    Nr = int(int(cfg["pinn"]["Nr"]) * t_fraction)
    Ni = int(cfg["pinn"]["Ni"])
    Nb = int(int(cfg["pinn"]["Nb"]) * t_fraction)

    data = dde.data.TimePDE(
        geomtime,
        pde_func,
        ic_bcs,
        num_domain=Nr,
        num_boundary=Nb,
        num_initial=Ni,
        train_distribution="uniform",
    )

    if net_override is not None:
        net = net_override
        # Update input normalization for the active curriculum window.
        x_lo, x_hi = xmin, xmax
        t_lo, t_hi = tmin, tmax

        def _input_normalize_update(x, _xlo=x_lo, _xhi=x_hi, _tlo=t_lo, _thi=t_hi):
            """Map active-window coordinates to ``[-1, 1]^2``."""
            x_n = 2.0 * (x[:, 0:1] - _xlo) / (_xhi - _xlo) - 1.0
            t_n = 2.0 * (x[:, 1:2] - _tlo) / (_thi - _tlo) - 1.0
            return torch.cat([x_n, t_n], dim=1)

        net.apply_feature_transform(_input_normalize_update)
    else:
        # Construct the configured fully connected network.
        hidden = [int(w) for w in cfg["pinn"]["hidden_layers"]]
        activation = cfg["pinn"].get("activation", "tanh")
        arch = cfg["pinn"].get("architecture", "fnn")
        if arch != "fnn":
            raise ValueError(f"Unsupported architecture: {arch}")

        layer_size = [2] + hidden + [1]
        net = dde.nn.FNN(layer_size, activation, "Glorot uniform")
        print(f"[PINN] FNN: layers={layer_size}, activation={activation}, "
              "initializer=Glorot uniform")

        # Convert the network to double precision when configured.
        target_dtype = cfg["pinn"].get("dtype", "float64")
        if target_dtype == "float64":
            net = net.double()

        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"[PINN] Trainable parameters: {n_params}")

        # Map physical coordinates to ``[-1, 1]^2``.
        x_lo, x_hi = xmin, xmax
        t_lo, t_hi = tmin, tmax   # uses tmax_override for curriculum windows

        def _input_normalize(x, _xlo=x_lo, _xhi=x_hi, _tlo=t_lo, _thi=t_hi):
            """Normalize spatial and temporal coordinates."""
            x_n = 2.0 * (x[:, 0:1] - _xlo) / (_xhi - _xlo) - 1.0
            t_n = 2.0 * (x[:, 1:2] - _tlo) / (_thi - _tlo) - 1.0
            return torch.cat([x_n, t_n], dim=1)

        net.apply_feature_transform(_input_normalize)
        print(f"[PINN] Input normalization: x*∈[{x_lo},{x_hi}]→[-1,1], "
              f"t∈[{t_lo},{t_hi}]→[-1,1]")

        # Bound the unconstrained network output to the configured field scale,
        # unless the hard initial-condition ansatz is selected.
        A_bound = float(cfg["initial_data"]["A"])
        if cfg["pinn"].get("hard_ic", {}).get("enabled", False):
            _apply_hard_ic_output_transform(net, cfg, tmin=tmin, tmax=tmax)
            print("[PINN] Hard IC output transform enabled")
        else:
            net.apply_output_transform(lambda x, y: A_bound * torch.tanh(y))

    model = dde.Model(data, net)

    # Expose the causal weighter to training callbacks.
    model._causal_weighter = getattr(pde_func, '_causal_weighter', None)

    return model, data


# Training.

def _train_pinn_curriculum(
    cfg: Dict,
    checkpoint_dir: Optional[str] = None,
    checkpoint_every: int = 500,
    resume: bool = False,
) -> Tuple[dde.Model, Dict[str, List[float]]]:
    """Train over an expanding sequence of time windows.

    Network weights are carried from each window to the next. A completed final
    checkpoint skips its window; an Adam-complete checkpoint proceeds to
    L-BFGS; otherwise the latest compatible Adam checkpoint is restored.
    """
    seed = int(cfg["pinn"]["seed"])
    dde.config.set_random_seed(seed)
    dde.config.set_default_float(cfg["pinn"]["dtype"])

    loss_weights = [float(w) for w in cfg["pinn"]["lambda"]]

    curriculum_cfg = cfg["pinn"]["curriculum"]
    windows = curriculum_cfg["windows"]  # e.g., [10.0, 20.0, 30.0, 40.0, 50.0]

    adam_cfg = cfg["pinn"]["adam"]
    adam_iters = int(adam_cfg["iters"])
    lr = float(adam_cfg["lr"])
    resample_period = int(adam_cfg["resample_period"])

    net = None
    history_all = None

    for i, tmax in enumerate(windows):
        print(f"\n{'='*60}")
        print(f"[PINN] Curriculum Window {i+1}/{len(windows)}: t in [0, {tmax}]")
        print(f"{'='*60}\n")

        # Build this window while reusing the preceding network weights.
        model, data = build_model(cfg, tmax_override=tmax, net_override=net)
        net = model.net  # Keep the network reference for the next window

        # Isolate checkpoints by curriculum window.
        window_ckpt_dir = None
        model_save_path = None
        if checkpoint_dir:
            window_ckpt_dir = os.path.join(checkpoint_dir, f"window_{i+1}")
            os.makedirs(window_ckpt_dir, exist_ok=True)
            model_save_path = os.path.join(window_ckpt_dir, "model")

        # Skip a window that already has a final checkpoint.
        if resume and window_ckpt_dir:
            final_ckpt = _find_final_checkpoint(window_ckpt_dir)
            if final_ckpt is not None:
                print(f"[CKPT] Window {i+1} already completed. "
                      f"Restoring weights and skipping.")
                _restore_weights_only(net, final_ckpt, verbose=1)
                continue

        # Detect whether this window can proceed directly to L-BFGS.
        skip_adam = False
        lbfgs_resume_ckpt = None

        if resume and window_ckpt_dir:
            adam_done_ckpt = _find_adam_done_checkpoint(window_ckpt_dir)
            if adam_done_ckpt is not None:
                skip_adam = True

        # Adam phase.
        losshistory_adam = None

        if not skip_adam:
            callbacks_adam: List = []
            callbacks_adam.append(
                dde.callbacks.PDEPointResampler(period=resample_period)
            )

            # Optional gradient balancing during Adam.
            grad_bal_cfg = cfg["pinn"].get("gradient_balancing", {})
            if grad_bal_cfg.get("enabled", False):
                gb_period = int(grad_bal_cfg.get("period", 100))
                gb_alpha = float(grad_bal_cfg.get("alpha", 0.9))
                callbacks_adam.append(
                    GradientBalancing(period=gb_period, alpha=gb_alpha)
                )

            # Monitor causal weights during Adam.
            if getattr(model, '_causal_weighter', None) is not None:
                callbacks_adam.append(
                    CausalTrainingMonitor(model._causal_weighter, period=100)
                )

            model_restore_path = None
            if resume and window_ckpt_dir:
                ckpt = _find_latest_checkpoint(window_ckpt_dir)
                if ckpt is not None:
                    model_restore_path = ckpt
                    print(f"[CKPT] Restoring from {ckpt}")

            if model_save_path:
                callbacks_adam.append(
                    dde.callbacks.ModelCheckpoint(
                        model_save_path,
                        save_better_only=False,
                        period=checkpoint_every,
                    )
                )

            model.compile("adam", lr=lr, loss_weights=loss_weights)

            print(f"[PINN] Adam: {adam_iters} iters, lr={lr}, "
                  f"resample every {resample_period}")
            losshistory_adam, _ = model.train(
                iterations=adam_iters,
                callbacks=callbacks_adam,
                display_every=100,
                model_save_path=model_save_path,
                model_restore_path=model_restore_path,
            )

            if model_save_path:
                model.save(model_save_path + "-adam_done")
                weights_file = os.path.join(
                    window_ckpt_dir, "loss_weights_adam.json"
                )
                with open(weights_file, "w") as f:
                    json.dump(list(model.loss_weights), f)

        else:
            # Restore the completed Adam state before L-BFGS.
            print(f"[CKPT] Window {i+1} Adam already done — "
                  f"skipping to L-BFGS.")
            model.compile("adam", lr=lr, loss_weights=loss_weights)
            model.train(iterations=0, display_every=1)  # init train state
            model.restore(adam_done_ckpt, verbose=1)

            # Restore the loss weights retained at the end of Adam.
            weights_file = os.path.join(
                window_ckpt_dir, "loss_weights_adam.json"
            )
            if os.path.isfile(weights_file):
                with open(weights_file) as f:
                    saved_weights = json.load(f)
                model.loss_weights = saved_weights
                wstr = ", ".join(f"{w:.2f}" for w in saved_weights)
                print(f"[CKPT] Restored gradient-balanced weights: [{wstr}]")

            # Prefer a later L-BFGS checkpoint when available.
            lbfgs_resume_ckpt = _find_latest_checkpoint(
                window_ckpt_dir, exclude_prefix="model-adam_done"
            )
            if lbfgs_resume_ckpt is not None:
                step = _get_checkpoint_step(lbfgs_resume_ckpt)
                if step is not None and step <= adam_iters:
                    lbfgs_resume_ckpt = None  # Adam-phase ckpt, not L-BFGS

        # L-BFGS phase.
        lbfgs_cfg = cfg["pinn"]["lbfgs"]
        lbfgs_iters = int(lbfgs_cfg["iters"])

        lbfgs_loss_weights = list(model.loss_weights)

        # Determine the remaining L-BFGS iterations after resume.
        lbfgs_remaining = lbfgs_iters
        if lbfgs_resume_ckpt is not None:
            step = _get_checkpoint_step(lbfgs_resume_ckpt)
            if step is not None:
                lbfgs_done = max(0, step - adam_iters)
                if lbfgs_done > 0:
                    lbfgs_remaining = lbfgs_iters - lbfgs_done
                    print(f"[CKPT] L-BFGS: {lbfgs_done}/{lbfgs_iters} done, "
                          f"{lbfgs_remaining} remaining")
                else:
                    lbfgs_resume_ckpt = None

        losshistory_lbfgs = None

        if lbfgs_remaining > 0:
            dde.optimizers.set_LBFGS_options(
                maxcor=100,
                maxiter=lbfgs_remaining,
                ftol=0,
                gtol=1e-8,
                maxls=50,
            )

            lbfgs_resample_period = int(lbfgs_cfg.get("resample_period", 0))
            if lbfgs_resample_period > 0:
                step_size = min(
                    checkpoint_every, lbfgs_resample_period, lbfgs_remaining
                )
            else:
                step_size = min(checkpoint_every, lbfgs_remaining)

            from deepxde.optimizers.config import LBFGS_options as _lbfgs_opts
            _lbfgs_opts["iter_per_step"] = step_size
            _lbfgs_opts["fun_per_step"] = int(step_size * 1.25)

            model.compile("L-BFGS", loss_weights=lbfgs_loss_weights)

            # Restore model weights; a new L-BFGS optimizer rebuilds its
            # curvature history for this invocation.
            if lbfgs_resume_ckpt is not None:
                print(f"[CKPT] Restoring model weights from "
                      f"{lbfgs_resume_ckpt}")
                _restore_weights_only(net, lbfgs_resume_ckpt, verbose=1)

            callbacks_lbfgs = []
            if model_save_path:
                callbacks_lbfgs.append(
                    dde.callbacks.ModelCheckpoint(
                        model_save_path,
                        save_better_only=False,
                        period=checkpoint_every,
                    )
                )

            if lbfgs_resample_period > 0:
                callbacks_lbfgs.append(
                    dde.callbacks.PDEPointResampler(
                        period=lbfgs_resample_period
                    )
                )

            # Retain the reported training protocol by disabling causal
            # weighting during L-BFGS.
            if getattr(model, '_causal_weighter', None) is not None:
                model._causal_weighter.enabled = False
                print("[Causal] Disabled causal weighting for L-BFGS phase")

            losshistory_lbfgs, _ = model.train(
                iterations=lbfgs_remaining,
                callbacks=callbacks_lbfgs,
                display_every=100,
            )

            if model_save_path:
                model.save(model_save_path + "-final")

        else:
            print(f"[PINN] L-BFGS already completed for window {i+1}.")
            # Ensure the network holds the most recent L-BFGS weights.
            if lbfgs_resume_ckpt:
                _restore_weights_only(net, lbfgs_resume_ckpt, verbose=1)

        # Combine available Adam and L-BFGS histories for this window.
        if losshistory_adam is not None and losshistory_lbfgs is not None:
            history = _combine_loss_histories(
                losshistory_adam, losshistory_lbfgs,
                loss_weights_adam=loss_weights,
                loss_weights_lbfgs=lbfgs_loss_weights,
            )
        elif losshistory_lbfgs is not None:
            history = _convert_loss_history(
                losshistory_lbfgs,
                loss_weights=lbfgs_loss_weights,
                phase="lbfgs",
            )
        elif losshistory_adam is not None:
            history = _convert_loss_history(
                losshistory_adam,
                loss_weights=loss_weights,
                phase="adam",
            )
        else:
            history = None  # No new optimisation was executed for this window.

        if history is not None:
            if history_all is None:
                history_all = history
            else:
                for key in history_all:
                    history_all[key].extend(history[key])

    # Return a schema-complete empty history when every window was restored.
    if history_all is None:
        history_all = {
            "L_total": [], "Lr": [], "Lrx": [], "Lrt": [],
            "Lic": [], "Liv": [], "Lbl": [], "Lbr": [], "w_min": [],
        }

    return model, history_all


def train_pinn(
    cfg: Dict,
    checkpoint_dir: Optional[str] = None,
    checkpoint_every: int = 500,
    resume: bool = False,
) -> Tuple[dde.Model, Dict[str, List[float]]]:
    """Train the configured PINN with Adam followed by L-BFGS.

    Parameters
    ----------
    cfg
        Full experiment config.
    checkpoint_dir
        Directory for checkpoints (None disables).
    checkpoint_every
        Checkpoint interval during Adam phase.
    resume
        If True, restore from the latest checkpoint.

    Returns
    -------
    model
        Trained DeepXDE model.
    history
        Per-step total and component losses.

    """
    # Delegate to expanding-window training when configured.
    curriculum_cfg = cfg["pinn"].get("curriculum", {})
    if curriculum_cfg.get("enabled", False):
        return _train_pinn_curriculum(cfg, checkpoint_dir, checkpoint_every, resume)

    seed = int(cfg["pinn"]["seed"])
    dde.config.set_random_seed(seed)
    dde.config.set_default_float(cfg["pinn"]["dtype"])

    model, data = build_model(cfg)
    loss_weights = [float(w) for w in cfg["pinn"]["lambda"]]

    print(f"[PINN] Loss weights: {loss_weights}")

    model_save_path = None
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        model_save_path = os.path.join(checkpoint_dir, "model")

    # Detect the Adam completion marker written by DeepXDE.
    adam_done_ckpt = _find_adam_done_checkpoint(checkpoint_dir) if checkpoint_dir else None
    adam_already_done = resume and adam_done_ckpt is not None

    losshistory_adam = None
    lbfgs_resume_ckpt = None  # Restored after compiling the L-BFGS optimizer.

    # Retain the Adam length for global checkpoint-step interpretation.
    adam_iters_total = int(cfg["pinn"]["adam"]["iters"])

    if adam_already_done:
        # Restore a completed Adam phase and proceed to L-BFGS.
        print("[CKPT] Adam already completed — skipping to L-BFGS")
        restore_path = adam_done_ckpt
        model.compile("adam", lr=1e-3, loss_weights=loss_weights)
        # Initialize DeepXDE's training state before checkpoint restoration.
        model.train(iterations=0, display_every=1)
        model.restore(restore_path, verbose=1)

        # Restore the loss weights retained at the end of Adam.
        weights_file = os.path.join(checkpoint_dir, "loss_weights_adam.json")
        if os.path.isfile(weights_file):
            with open(weights_file) as f:
                saved_weights = json.load(f)
            model.loss_weights = saved_weights
            wstr = ", ".join(f"{w:.4f}" for w in saved_weights)
            print(f"[CKPT] Restored gradient-balanced weights: [{wstr}]")

        # Locate a later L-BFGS checkpoint; restoration follows compilation.
        lbfgs_resume_ckpt = _find_latest_checkpoint(
            checkpoint_dir, exclude_prefix="model-adam_done"
        )
        if lbfgs_resume_ckpt is not None:
            print(f"[CKPT] Will restore L-BFGS checkpoint: {lbfgs_resume_ckpt}")

    else:
        # Adam phase.
        adam_cfg = cfg["pinn"]["adam"]
        adam_iters = int(adam_cfg["iters"])
        lr = float(adam_cfg["lr"])
        resample_period = int(adam_cfg["resample_period"])

        callbacks_adam: List = []

        # Configure residual-based or uniform collocation resampling.
        adaptive_cfg = cfg["pinn"].get("adaptive_sampling", {})
        if adaptive_cfg.get("enabled", False):
            method = adaptive_cfg.get("method", "RAD")
            rad_period = int(adaptive_cfg.get("period", 1000))
            num_cand = int(adaptive_cfg.get("num_candidates", 50000))
            k = float(adaptive_cfg.get("k", 1.0))
            c = float(adaptive_cfg.get("c", 1.0))
            num_add = int(adaptive_cfg.get("num_add", 160))
            eval_bs = int(adaptive_cfg.get("eval_batch_size", 5000))

            pde_residual = _make_pde_residual_only(cfg)
            if method == "greedy":
                greedy_frac = float(adaptive_cfg.get("greedy_fraction", 0.5))
                callbacks_adam.append(
                    GreedyResampler(
                        pde_residual=pde_residual,
                        period=rad_period,
                        num_candidates=num_cand,
                        greedy_fraction=greedy_frac,
                        eval_batch_size=eval_bs,
                    )
                )
                print(f"[PINN] Adaptive sampling: greedy "
                      f"(period={rad_period}, greedy_fraction={greedy_frac}, "
                      f"candidates={num_cand})")
            else:
                callbacks_adam.append(
                    ResidualAdaptiveResampler(
                        pde_residual=pde_residual,
                        period=rad_period,
                        num_candidates=num_cand,
                        k=k, c=c,
                        method=method,
                        num_add=num_add,
                        eval_batch_size=eval_bs,
                    )
                )
                print(f"[PINN] Adaptive sampling: {method} "
                      f"(period={rad_period}, k={k}, c={c}, "
                      f"candidates={num_cand})")
        else:
            callbacks_adam.append(
                dde.callbacks.PDEPointResampler(period=resample_period)
            )

        # Configure optional gradient balancing.
        grad_bal_cfg = cfg["pinn"].get("gradient_balancing", {})
        if grad_bal_cfg.get("enabled", False):
            gb_period = int(grad_bal_cfg.get("period", 100))
            gb_alpha = float(grad_bal_cfg.get("alpha", 0.9))
            callbacks_adam.append(
                GradientBalancing(period=gb_period, alpha=gb_alpha)
            )
            print(f"[PINN] Gradient balancing enabled "
                  f"(period={gb_period}, alpha={gb_alpha})")

        # Monitor causal weights during Adam.
        if getattr(model, '_causal_weighter', None) is not None:
            callbacks_adam.append(
                CausalTrainingMonitor(model._causal_weighter, period=100)
            )

        if model_save_path:
            callbacks_adam.append(
                dde.callbacks.ModelCheckpoint(
                    model_save_path,
                    save_better_only=False,
                    period=checkpoint_every,
                )
            )

        # Resume from the most recent Adam checkpoint when available.
        model_restore_path = None
        if resume and checkpoint_dir:
            ckpt = _find_latest_checkpoint(checkpoint_dir)
            if ckpt is not None:
                model_restore_path = ckpt
                print(f"[CKPT] Restoring from {ckpt}")

        model.compile("adam", lr=lr, loss_weights=loss_weights)

        print(f"[PINN] Adam: {adam_iters} iters, lr={lr}, "
              f"resample every {resample_period}")
        losshistory_adam, _ = model.train(
            iterations=adam_iters,
            callbacks=callbacks_adam,
            display_every=100,
            model_save_path=model_save_path,
            model_restore_path=model_restore_path,
        )

        if model_save_path:
            model.save(model_save_path + "-adam_done")
            print("[CKPT] Adam complete -- checkpoint saved")
            # Persist the final Adam loss weights for L-BFGS and resume.
            weights_file = os.path.join(checkpoint_dir, "loss_weights_adam.json")
            with open(weights_file, "w") as f:
                json.dump(list(model.loss_weights), f)
            print(f"[CKPT] Gradient-balanced weights saved to {weights_file}")

    # L-BFGS phase.
    lbfgs_cfg = cfg["pinn"]["lbfgs"]
    lbfgs_iters = int(lbfgs_cfg["iters"])

    # Hold the final Adam loss weights fixed during L-BFGS.
    lbfgs_loss_weights = list(model.loss_weights)
    wstr = ", ".join(f"{w:.4f}" for w in lbfgs_loss_weights)
    print(f"[PINN] L-BFGS loss weights (frozen from Adam): [{wstr}]")

    # Determine the remaining L-BFGS iterations from the checkpoint step.
    lbfgs_iters_done = 0
    if lbfgs_resume_ckpt is not None:
        m = re.search(r"model-(\d+)\.pt$", lbfgs_resume_ckpt)
        if m:
            ckpt_step = int(m.group(1))
            lbfgs_iters_done = max(0, ckpt_step - adam_iters_total)
            if lbfgs_iters_done > 0:
                print(f"[CKPT] L-BFGS iterations already done: {lbfgs_iters_done}")
            else:
                print(f"[CKPT] Checkpoint {lbfgs_resume_ckpt} is from Adam phase — skipping")
                lbfgs_resume_ckpt = None

    iters_remaining = lbfgs_iters - lbfgs_iters_done
    if iters_remaining <= 0:
        print("[PINN] L-BFGS already completed.")
        return model, _convert_loss_history(
            losshistory_adam,
            loss_weights=loss_weights,
            phase="adam",
        ) if losshistory_adam else {}

    print(f"[PINN] L-BFGS: {iters_remaining} iterations remaining")

    # Configure the remaining L-BFGS optimisation.
    dde.optimizers.set_LBFGS_options(
        maxcor=100,
        maxiter=iters_remaining,
        ftol=0,
        gtol=1e-8,
        maxls=50,
    )
    
    # DeepXDE normally executes L-BFGS in one closure. Limit iterations per
    # callback step so checkpointing and optional resampling can run without
    # recreating the optimizer.
    lbfgs_resample_period = int(lbfgs_cfg.get("resample_period", 0))
    if lbfgs_resample_period > 0:
        step_size = min(checkpoint_every, lbfgs_resample_period, iters_remaining)
    else:
        step_size = min(checkpoint_every, iters_remaining)

    from deepxde.optimizers.config import LBFGS_options as _lbfgs_opts
    _lbfgs_opts["iter_per_step"] = step_size
    _lbfgs_opts["fun_per_step"] = int(_lbfgs_opts["iter_per_step"] * 1.25)

    model.compile("L-BFGS", loss_weights=lbfgs_loss_weights)

    if lbfgs_resume_ckpt is not None:
        print(f"[CKPT] Restoring model weights from {lbfgs_resume_ckpt}")
        checkpoint = torch.load(lbfgs_resume_ckpt, weights_only=True)
        model.net.load_state_dict(checkpoint["model_state_dict"])

    callbacks_lbfgs = []
    if model_save_path:
        callbacks_lbfgs.append(
            dde.callbacks.ModelCheckpoint(
                model_save_path,
                save_better_only=False,
                period=checkpoint_every,
            )
        )
    
    # Resample collocation points during L-BFGS only when configured.
    if lbfgs_resample_period > 0:
        callbacks_lbfgs.append(
            dde.callbacks.PDEPointResampler(period=lbfgs_resample_period)
        )
        print(f"[PINN] L-BFGS: resampling collocation points every {lbfgs_resample_period} iterations")

    # Retain the reported protocol by disabling causal weighting during L-BFGS.
    if getattr(model, '_causal_weighter', None) is not None:
        model._causal_weighter.enabled = False
        print("[Causal] Disabled causal weighting for L-BFGS phase")

    losshistory_lbfgs, _ = model.train(
        iterations=iters_remaining,
        callbacks=callbacks_lbfgs,
        display_every=100
    )

    if model_save_path:
        model.save(model_save_path + "-final")
        print("[CKPT] Training complete -- final checkpoint saved")

    # Combine histories from the executed optimisation phases.
    if losshistory_adam is not None:
        history = _combine_loss_histories(
            losshistory_adam, losshistory_lbfgs,
            loss_weights_adam=loss_weights,
            loss_weights_lbfgs=lbfgs_loss_weights,
        )
    else:
        history = _convert_loss_history(
            losshistory_lbfgs,
            loss_weights=lbfgs_loss_weights,
            phase="lbfgs",
        )

    return model, history


# Checkpoint helpers.

def _find_latest_checkpoint(
    checkpoint_dir: str, exclude_prefix: Optional[str] = None
) -> Optional[str]:
    """Return the most recently modified DeepXDE checkpoint.

    Parameters
    ----------
    checkpoint_dir
        Directory to search.
    exclude_prefix
        If given, skip checkpoints whose filename starts with this prefix.

    """
    if not os.path.isdir(checkpoint_dir):
        return None
    candidates = []
    for f in os.listdir(checkpoint_dir):
        if not f.endswith(".pt"):
            continue
        if exclude_prefix and f.startswith(exclude_prefix):
            continue
        candidates.append(os.path.join(checkpoint_dir, f))
    if not candidates:
        return None
    latest = max(candidates, key=os.path.getmtime)
    return latest


def _find_adam_done_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """Return the Adam-completion checkpoint, when present."""
    if not os.path.isdir(checkpoint_dir):
        return None
    for f in os.listdir(checkpoint_dir):
        if f.startswith("model-adam_done") and f.endswith(".pt"):
            return os.path.join(checkpoint_dir, f)
    return None


def _find_final_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """Return the final L-BFGS checkpoint, when present.

    DeepXDE appends the step number when saving, so the actual file is
    ``model-final-{step}.pt``, not ``model-final.pt``.
    """
    if not os.path.isdir(checkpoint_dir):
        return None
    for f in os.listdir(checkpoint_dir):
        if f.startswith("model-final-") and f.endswith(".pt"):
            return os.path.join(checkpoint_dir, f)
    return None


def _restore_weights_only(net: torch.nn.Module, checkpoint_path: str,
                          verbose: int = 0) -> None:
    """Restore network weights without restoring optimizer state.

    This permits a checkpoint produced by one optimization phase to initialize
    a model compiled with a different optimizer.
    """
    if verbose > 0:
        print(f"  Loading weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=True)
    net.load_state_dict(checkpoint["model_state_dict"])


def _get_checkpoint_step(filepath: str) -> Optional[int]:
    """Extract the step number from a DeepXDE checkpoint filename.

    Examples
    --------
    >>> _get_checkpoint_step("model-500.pt")
    500
    >>> _get_checkpoint_step("model-adam_done-2000.pt")
    2000
    >>> _get_checkpoint_step("model-final-5000.pt")
    5000

    """
    basename = os.path.basename(filepath)
    m = re.search(r"-(\d+)\.pt$", basename)
    return int(m.group(1)) if m else None


# Loss-history conversion.

def _convert_loss_history(
    losshistory,
    loss_weights: Optional[List[float]] = None,
    phase: str = "adam",
) -> Dict[str, List]:
    """Convert one DeepXDE loss history to the project result schema.

    DeepXDE stores weighted training losses. Dividing by the applicable loss
    weights recovers the unweighted component MSEs written to JSON and figures.

    Order: [PDE outputs ..., IC/BCs ...] = [r, r_x, r_t, ic, iv, bl, br].
    """
    loss_names = ["Lr", "Lrx", "Lrt", "Lic", "Liv", "Lbl", "Lbr"]
    history: Dict[str, List] = {name: [] for name in loss_names}
    history["L_total"] = []
    history["w_min"] = []
    history["steps"] = []
    history["phase"] = []

    steps = losshistory.steps
    losses = np.array(losshistory.loss_train)

    # Construct per-component divisors for the stored weighted losses.
    n_components = losses.shape[1] if losses.ndim > 1 else len(loss_names)
    if loss_weights is not None and len(loss_weights) >= n_components:
        weights = np.array(loss_weights[:n_components], dtype=float)
        weights[weights == 0] = 1.0  # Preserve zero-weight components safely.
    else:
        weights = np.ones(n_components)

    for i in range(len(steps)):
        total = 0.0
        for j, name in enumerate(loss_names):
            if j < losses.shape[1]:
                val = float(losses[i, j]) / weights[j]
            else:
                val = 0.0
            history[name].append(val)
            total += val
        history["L_total"].append(total)
        history["w_min"].append(1.0)
        history["steps"].append(int(steps[i]))
        history["phase"].append(phase)

    return history


def _combine_loss_histories(
    lh_adam,
    lh_lbfgs,
    loss_weights_adam: Optional[List[float]] = None,
    loss_weights_lbfgs: Optional[List[float]] = None,
) -> Dict[str, List]:
    """Concatenate Adam and L-BFGS loss histories with monotonic steps.

    Fixes non-monotonic step numbering that occurs when RAD/resampling
    inflates Adam's step counter beyond the requested iteration count.
    """
    h1 = _convert_loss_history(lh_adam, loss_weights=loss_weights_adam, phase="adam")
    h2 = _convert_loss_history(lh_lbfgs, loss_weights=loss_weights_lbfgs, phase="lbfgs")

    # Offset L-BFGS steps when DeepXDE restarts its displayed counter.
    if h1["steps"] and h2["steps"] and h2["steps"][0] <= h1["steps"][-1]:
        offset = h1["steps"][-1] - h2["steps"][0] + 1
        h2["steps"] = [s + offset for s in h2["steps"]]

    combined: Dict[str, List] = {}
    for key in h1:
        combined[key] = h1[key] + h2[key]
    return combined


# Evaluation.

def eval_on_grid(
    model, x: np.ndarray, t: np.ndarray, dtype: str = "float64",
    decay_factor_tau: float = 0.0,
) -> np.ndarray:
    """Evaluate a DeepXDE or PyTorch model on a full space-time grid.

    ``decay_factor_tau`` converts a decay-factored network output back to the
    physical field. The result has shape ``(len(t), len(x))``.
    """
    X_list = []
    for ti in t:
        X_list.append(np.stack([x, np.full_like(x, ti)], axis=1))
    X = np.concatenate(X_list, axis=0)

    if isinstance(model, dde.Model):
        y = model.predict(X)
        y = y.reshape(len(t), len(x))
        if decay_factor_tau > 0.0:
            y = y * np.exp(-t / decay_factor_tau)[:, None]
        return y

    # Evaluate a raw PyTorch network when a DeepXDE model is not supplied.
    device = next(model.parameters()).device
    tdtype = torch.float64 if dtype == "float64" else torch.float32
    X_t = torch.tensor(X, dtype=tdtype, device=device)
    with torch.no_grad():
        y = model(X_t).cpu().numpy()
    y = y.reshape(len(t), len(x))
    if decay_factor_tau > 0.0:
        y = y * np.exp(-t / decay_factor_tau)[:, None]
    return y
