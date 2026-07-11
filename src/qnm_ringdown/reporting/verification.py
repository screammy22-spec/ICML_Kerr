"""Compare tracked result files with the versioned reference-metrics ledger."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..serialization import read_json, write_json


@dataclass(frozen=True)
class Comparison:
    """Result of comparing one reported metric with its tracked source.

    ``observed`` is ``None`` when the source file or a finite numerical value is
    unavailable. ``tolerance`` is the absolute tolerance declared by the
    reference ledger.
    """

    identifier: str
    expected: float
    observed: float | None
    tolerance: float
    passed: bool
    source: str


def _get(payload: Any, dotted_path: str) -> Any:
    """Resolve a dotted mapping path, allowing integer list components."""
    current = payload
    for component in dotted_path.split("."):
        if isinstance(current, list):
            current = current[int(component)]
        else:
            current = current[component]
    return current


def verify_summary(expected_path: Path, repo: Path, destination: Path) -> bool:
    """Verify all reference metrics against their declared tracked sources.

    Parameters
    ----------
    expected_path
        JSON ledger containing expected values, source paths, and tolerances.
    repo
        Repository root used to resolve source paths.
    destination
        JSON file that receives the comparison results.

    Returns
    -------
    bool
        ``True`` only when every finite source value is within tolerance.

    """
    ledger = read_json(expected_path)
    comparisons: list[Comparison] = []
    for item in ledger["metrics"]:
        source = repo / item["source_file"]
        observed: float | None = None
        if source.is_file():
            value = _get(read_json(source), item["source_key"])
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                observed = float(value)
        expected = float(item["expected"])
        tolerance = float(item["absolute_tolerance"])
        passed = observed is not None and abs(observed - expected) <= tolerance
        comparisons.append(
            Comparison(
                identifier=item["id"],
                expected=expected,
                observed=observed,
                tolerance=tolerance,
                passed=passed,
                source=str(source.relative_to(repo)),
            )
        )

    write_json(
        destination,
        {
            "passed": all(item.passed for item in comparisons),
            "comparisons": [item.__dict__ for item in comparisons],
        },
    )
    return all(item.passed for item in comparisons)
