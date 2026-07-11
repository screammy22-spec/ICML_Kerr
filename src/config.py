"""Load YAML configurations for numerical and neural ringdown experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import yaml


def load_config(path: str) -> Dict[str, Any]:
    """Load a UTF-8 YAML configuration file.

    Parameters
    ----------
    path
        Path to the configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration mapping.

    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
