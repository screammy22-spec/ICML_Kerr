"""Fourier neural operator for correcting a numerical Schwarzschild prior.

The model predicts an additive correction to the interpolated ``k=4``
numerical prior. In the reported training protocol, the target is the
Richardson-extrapolated field constructed from the aligned ``k=2`` and ``k=4``
solutions, minus the interpolated ``k=4`` prior. The fine-grid field is
reserved for evaluation. The hFNO field is the numerical prior plus the
learned correction.

Channel layout (in_channels = 5):
    ch 0 : upsampled Phi_coarse(x, t)        — the physics-informed prior
    ch 1 : Phi_coarse(x, 0) broadcast        — initial displacement (fine grid)
    ch 2 : V_fine(x; M, l) broadcast over t  — per-sample potential
    ch 3 : M broadcast over (x, t)           — scalar BH mass
    ch 4 : Phi_coarse_t(x, 0) broadcast      — initial velocity (finite-diff from coarse)

Output (out_channels = 1):
    delta(x, t) — additive correction; hybrid prediction is
                  Phi_hybrid = upsample(Phi_coarse) + delta.

``fno.extra_channels: [grad_prior]`` optionally appends the index-space gradient
magnitude of channel 0. This feature is computed deterministically from the
numerical prior during every forward pass.

The hybrid input convention is defined independently of the direct FNO model.
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

HYBRID_IN_CHANNELS = 5
HYBRID_OUT_CHANNELS = 1

# Derived channels are computed from the numerical prior during the forward pass.
_EXTRA_CHANNEL_WIDTH = {
    "grad_prior": 1,  # Index-space gradient magnitude of the prior.
}


def _require_neuralop() -> None:
    """Raise an actionable error when ``neuraloperator`` is unavailable."""
    try:
        from neuralop.models import FNO  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "neuraloperator is required for the hybrid FNO pipeline. "
            "Install it into the project venv: pip install neuraloperator"
        ) from exc


class _PriorFeatureFNO(nn.Module):
    """Augment an FNO with deterministic prior features and an output gate.

    Features are computed from channel 0, the interpolated numerical prior, on
    every call. Training, evaluation, and plotting therefore use identical
    feature construction.

    ``grad_prior`` appends ``sqrt(d_t prior^2 + d_x prior^2)`` with unit index
    spacing. When configured, the same magnitude defines a deterministic gate
    that attenuates corrections away from resolved wavefronts.
    """

    def __init__(self, fno: nn.Module, extra: List[str],
                 gate: Dict[str, float] | None = None):
        """Initialize the wrapped FNO, derived channels, and optional gate."""
        super().__init__()
        self.fno = fno
        self.extra = list(extra)
        self.gate = dict(gate) if gate else None

    @staticmethod
    def _grad_mag(prior: torch.Tensor) -> torch.Tensor:
        """Return the prior's index-space gradient magnitude."""
        g_t = torch.gradient(prior, dim=2)[0]
        g_x = torch.gradient(prior, dim=3)[0]
        return torch.sqrt(g_t * g_t + g_x * g_x + 1e-24)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the residual correction for a batch of hybrid inputs."""
        prior = x[:, 0:1]                       # (B, 1, Nt, Nx)
        gmag = None
        if "grad_prior" in self.extra or self.gate is not None:
            gmag = self._grad_mag(prior)
        feats = [x]
        if "grad_prior" in self.extra:
            feats.append(gmag)
        out = self.fno(torch.cat(feats, dim=1) if len(feats) > 1 else x)
        if self.gate is not None:
            # The deterministic gate g = |grad prior|/(|grad prior| + scale)
            # smoothly attenuates the correction in low-gradient regions.
            g = gmag / (gmag + self.gate["scale"])
            out = g * out
        return out


def build_hybrid_fno(cfg: Dict[str, Any]) -> nn.Module:
    """Build the two-dimensional residual operator.

    The ``fno`` configuration section controls spectral modes, hidden width,
    layer count, padding, positional embedding, derived channels, and the
    optional gradient gate.
    """
    _require_neuralop()
    from neuralop.models import FNO

    fcfg = cfg["fno"]
    n_modes = (int(fcfg.get("modes_t", 16)), int(fcfg.get("modes_x", 32)))
    hidden = int(fcfg.get("hidden_channels", 32))
    n_layers = int(fcfg.get("n_layers", 4))
    domain_padding = float(fcfg.get("domain_padding", 0.10))
    pos_emb = fcfg.get("positional_embedding", "grid")

    extra = list(fcfg.get("extra_channels", []) or [])
    for name in extra:
        if name not in _EXTRA_CHANNEL_WIDTH:
            raise ValueError(
                f"unknown extra_channels entry {name!r}; "
                f"known: {sorted(_EXTRA_CHANNEL_WIDTH)}"
            )
    n_extra = sum(_EXTRA_CHANNEL_WIDTH[name] for name in extra)

    # Configure the optional gradient-dependent output gate.
    gate_cfg = fcfg.get("output_gate")
    gate = None
    if gate_cfg:
        scale = float(gate_cfg.get("scale", 1.0e-4))
        if scale <= 0.0:
            raise ValueError(f"output_gate.scale must be > 0 (got {scale})")
        gate = {"scale": scale}

    fno = FNO(
        n_modes=n_modes,
        in_channels=HYBRID_IN_CHANNELS + n_extra,
        out_channels=HYBRID_OUT_CHANNELS,
        hidden_channels=hidden,
        n_layers=n_layers,
        domain_padding=domain_padding,
        positional_embedding=pos_emb,
    )
    if n_extra or gate is not None:
        return _PriorFeatureFNO(fno, extra, gate)
    return fno


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable model parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
