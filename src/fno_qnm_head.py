"""Analytic QNM decoder coupled to a Fourier neural operator trunk.

The FNO trunk represents the prompt and transient field. A convolutional head
embeds the initial displacement and velocity profiles and predicts global mode
frequencies and damping times together with position-dependent amplitudes and
phases. These parameters define a damped-sinusoid tail,

``Phi_tail(x,t) = sum_n A_n(x) exp(-Delta t/tau_n)
cos(omega_n Delta t + phi_n(x))``.

The final field blends trunk and tail with a sigmoid centred at ``t_split``.
This architecture is selected only when ``fno.model_type`` is ``qnm_head``.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNMHead(nn.Module):
    """Predict modal parameters and spatial profiles from initial data.

    ``ic_profile`` has shape ``(B, 2, Nx)`` and contains initial displacement
    and velocity. ``x_grid`` supplies the spatial coordinate used by the
    profile network.
    """

    def __init__(
        self,
        n_modes: int = 2,
        ic_embed_dim: int = 32,
        spatial_hidden: int = 64,
        omega_init: float = 0.3,
        tau_init: float = 10.0,
        omega_min: float = 0.10,
        omega_max: float = 0.60,
        tau_min: float = 1.0,
        tau_max: float = 50.0,
    ) -> None:
        """Initialize the initial-data encoder and modal/profile networks."""
        super().__init__()
        self.n_modes = int(n_modes)
        self.ic_embed_dim = int(ic_embed_dim)
        # Bounded sigmoid maps prevent modal parameters from entering
        # non-physical ranges during optimisation.
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.tau_min   = float(tau_min)
        self.tau_max   = float(tau_max)

        # Encode the two initial-data channels into one vector per sample.
        self.ic_encoder = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, ic_embed_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),  # (B, ic_embed_dim, 1)
        )

        # Predict pre-sigmoid logits for global frequencies and damping times.
        self.mode_net = nn.Sequential(
            nn.Linear(ic_embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2 * self.n_modes),
        )
        # Initialize the bounded maps near the requested modal values.
        with torch.no_grad():
            self.mode_net[-1].weight.zero_()
            b = self.mode_net[-1].bias
            b[: self.n_modes].fill_(
                self._inverse_sigmoid_map(omega_init, self.omega_min, self.omega_max))
            b[self.n_modes:].fill_(
                self._inverse_sigmoid_map(tau_init, self.tau_min, self.tau_max))

        # Predict amplitudes and phases from normalized position and the embedding.
        self.spatial_net = nn.Sequential(
            nn.Linear(1 + ic_embed_dim, spatial_hidden),
            nn.GELU(),
            nn.Linear(spatial_hidden, spatial_hidden),
            nn.GELU(),
            nn.Linear(spatial_hidden, 2 * self.n_modes),
        )
        # Begin with a small tail so early optimisation is dominated by the trunk.
        with torch.no_grad():
            self.spatial_net[-1].weight.mul_(0.01)
            self.spatial_net[-1].bias.zero_()

    @staticmethod
    def _inverse_softplus(y: float) -> float:
        """Return the inverse softplus of a positive scalar."""
        import math
        y = max(float(y), 1e-6)
        return math.log(math.exp(y) - 1.0)

    @staticmethod
    def _inverse_sigmoid_map(y: float, lo: float, hi: float) -> float:
        """Invert an affine sigmoid map from the real line to ``(lo, hi)``."""
        import math
        u = (float(y) - float(lo)) / (float(hi) - float(lo))
        u = min(max(u, 1e-6), 1.0 - 1e-6)
        return math.log(u / (1.0 - u))

    def forward(
        self,
        ic_profile: torch.Tensor,   # (B, 2, Nx)
        x_grid: torch.Tensor,       # (Nx,)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict frequencies, damping times, amplitudes, and phases."""
        B = ic_profile.shape[0]
        Nx = ic_profile.shape[-1]
        N = self.n_modes

        emb = self.ic_encoder(ic_profile).squeeze(-1)   # (B, ic_embed_dim)

        mp = self.mode_net(emb)                          # (B, 2N)
        # Map global modal parameters into their configured intervals.
        omega = self.omega_min + (self.omega_max - self.omega_min) * torch.sigmoid(mp[:, :N])
        tau   = self.tau_min   + (self.tau_max   - self.tau_min)   * torch.sigmoid(mp[:, N:])

        x_norm = (x_grid - x_grid.mean()) / (x_grid.std() + 1e-12)  # (Nx,)
        x_in = x_norm.view(1, Nx, 1).expand(B, Nx, 1)
        e_in = emb.view(B, 1, -1).expand(B, Nx, self.ic_embed_dim)
        sp_in = torch.cat([x_in, e_in], dim=-1)          # (B, Nx, 1+E)
        sp_out = self.spatial_net(sp_in)                  # (B, Nx, 2N)
        A    = sp_out[..., :N]                            # (B, Nx, N)
        phi0 = sp_out[..., N:]                            # (B, Nx, N)
        return omega, tau, A, phi0


class FNOWithQNMHead(nn.Module):
    """Blend an FNO field with a QNM-decoder tail across time."""

    def __init__(
        self,
        trunk: nn.Module,
        t_grid: torch.Tensor,
        x_grid: torch.Tensor,
        n_modes: int = 2,
        t_split: float = 20.0,
        crossover_sharpness: float = 2.0,
        ic_embed_dim: int = 32,
        spatial_hidden: int = 64,
        omega_init: float = 0.3,
        tau_init: float = 10.0,
        omega_min: float = 0.10,
        omega_max: float = 0.60,
        tau_min: float = 1.0,
        tau_max: float = 50.0,
    ) -> None:
        """Initialize the trunk, decoder, coordinate grids, and crossover."""
        super().__init__()
        self.trunk = trunk
        self.head = QNMHead(
            n_modes=n_modes,
            ic_embed_dim=ic_embed_dim,
            spatial_hidden=spatial_hidden,
            omega_init=omega_init,
            tau_init=tau_init,
            omega_min=omega_min,
            omega_max=omega_max,
            tau_min=tau_min,
            tau_max=tau_max,
        )
        self.t_split = float(t_split)
        self.crossover_sharpness = float(crossover_sharpness)
        # Coordinate buffers follow the module device but are not trainable.
        self.register_buffer("t_grid", t_grid.float())
        self.register_buffer("x_grid", x_grid.float())
        # Retain detached modal parameters from the most recent forward pass.
        self._last_omega: torch.Tensor | None = None
        self._last_tau:   torch.Tensor | None = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Predict a field for inputs with shape ``(B, C, Nt, Nx)``."""
        B, _, Nt, Nx = X.shape
        N = self.head.n_modes

        trunk_out = self.trunk(X)                         # (B, 1, Nt, Nx)
        ic = X[:, 0:2, 0, :]                              # (B, 2, Nx) — Phi0, Pi0
        omega, tau, A, phi0 = self.head(ic, self.x_grid)  # global + per-x
        self._last_omega = omega.detach()
        self._last_tau   = tau.detach()

        # Construct the analytic damped-sinusoid tail.
        t_shift = (self.t_grid - self.t_split).clamp(min=0.0)         # (Nt,)
        # Broadcast modal factors to ``(B, N, Nt, Nx)``.
        ts = t_shift.view(1, 1, Nt, 1)
        decay = torch.exp(-ts / tau.view(B, N, 1, 1))                  # (B,N,Nt,1)
        phase = (omega.view(B, N, 1, 1) * ts                            # (B,N,Nt,1)
                 + phi0.permute(0, 2, 1).view(B, N, 1, Nx))             # +(B,N,1,Nx)
        osc   = torch.cos(phase)                                        # (B,N,Nt,Nx)
        amp   = A.permute(0, 2, 1).view(B, N, 1, Nx)                    # (B,N,1,Nx)
        tail  = (amp * decay * osc).sum(dim=1, keepdim=True)            # (B,1,Nt,Nx)

        # Blend from trunk to analytic tail across ``t_split``.
        w = torch.sigmoid((self.t_split - self.t_grid) / self.crossover_sharpness)
        w = w.to(dtype=trunk_out.dtype).view(1, 1, Nt, 1)
        return w * trunk_out + (1.0 - w) * tail

    def last_qnm_params(self) -> Dict[str, torch.Tensor] | None:
        """Return detached modal parameters from the latest forward pass."""
        if self._last_omega is None:
            return None
        return {"omega": self._last_omega.cpu(),    # (B, N)
                "tau":   self._last_tau.cpu()}      # (B, N)
