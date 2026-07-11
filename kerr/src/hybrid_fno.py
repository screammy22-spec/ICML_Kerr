"""Fourier neural operator for the complex Kerr residual field.

The network maps four real input channels—the normalised real and imaginary
parts of the numerical prior, the dimensionless spin, and the real initial
profile—to the two components of a normalised complex correction. The physical
field is reconstructed additively as ``psi_hybrid=psi_prior+s*delta``.

Temporal and compactified-radial Fourier modes are configured independently to
represent the anisotropic space-time residual. Unlike the Schwarzschild model,
the reported Kerr architecture does not apply a gradient gate because the
hyperboloidal field occupies the full computational domain.
"""
from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

HYBRID_IN_CHANNELS = 4
HYBRID_OUT_CHANNELS = 2


def _require_neuralop() -> None:
    """Raise an informative error when ``neuraloperator`` is unavailable."""
    try:
        from neuralop.models import FNO  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "neuraloperator is required for the Kerr hybrid FNO pipeline. "
            "Install it into the project venv: pip install neuraloperator"
        ) from exc


def build_hybrid_fno(cfg: Dict[str, Any]) -> nn.Module:
    """Build the two-dimensional FNO residual operator.

    The ``fno`` configuration supplies the retained temporal and radial modes,
    hidden width, number of Fourier layers, non-periodic domain padding and
    positional-embedding convention.
    """
    _require_neuralop()
    from neuralop.models import FNO

    fcfg = cfg["fno"]
    n_modes = (int(fcfg.get("modes_tau", 64)), int(fcfg.get("modes_sigma", 24)))
    hidden = int(fcfg.get("hidden_channels", 48))
    n_layers = int(fcfg.get("n_layers", 4))

    dp = fcfg.get("domain_padding", [0.08, 0.08])
    if isinstance(dp, (list, tuple)):
        domain_padding: Any = [float(x) for x in dp]
    else:
        domain_padding = float(dp)

    pos_emb = fcfg.get("positional_embedding", "grid")

    return FNO(
        n_modes=n_modes,
        in_channels=HYBRID_IN_CHANNELS,
        out_channels=HYBRID_OUT_CHANNELS,
        hidden_channels=hidden,
        n_layers=n_layers,
        domain_padding=domain_padding,
        positional_embedding=pos_emb,
    )


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
