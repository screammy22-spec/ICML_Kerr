"""Strict, deterministic serialization helpers for research artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def finite_json_value(value: Any) -> Any:
    """Convert an object to strict-JSON-compatible values.

    Non-finite floats are represented by ``null``. Producers should add an
    accompanying status or failure-reason field when a missing value is
    scientifically meaningful.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): finite_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return finite_json_value(value.item())
        except (TypeError, ValueError):
            pass
    return value


def write_json(path: Path, payload: Any) -> None:
    """Write strict, consistently formatted JSON using an atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(finite_json_value(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON document from ``path``."""
    return json.loads(path.read_text(encoding="utf-8"))
