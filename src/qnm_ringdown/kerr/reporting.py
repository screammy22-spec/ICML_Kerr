"""QNM reporting rules for the Kerr hFNO experiment.

The report presents a retrospective lower envelope over the complete
per-estimator table.  Frequency and damping time are selected independently.
This quantity differs from the target-mode consensus: the 12 percent
mode-identification gate is applied when forming the consensus, but not during
the subsequent retrospective selection. The functions below implement and
audit both definitions explicitly.

The retrospective selection is a reporting statistic, not a prospectively
selected extraction protocol.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PathLike = str | Path


@dataclass(frozen=True)
class RetrospectiveSelection:
    """Leaver-closest frequency and damping-time entries in a method table.

    Frequency and damping time are selected independently and may therefore
    originate from different estimators. Candidate counts record the number of
    finite values available for each quantity.
    """

    omega_method: str | None
    omega: float | None
    omega_error_pct: float | None
    tau_method: str | None
    tau: float | None
    tau_error_pct: float | None
    n_omega_candidates: int
    n_tau_candidates: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return asdict(self)


def _finite_float(value: Any) -> float | None:
    """Convert a scalar to a finite float, returning ``None`` otherwise."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _normalise_methods(
    methods: Iterable[Sequence[Any]],
) -> list[tuple[str, float | None, float | None]]:
    """Validate method records and normalise their numerical values."""
    normalised: list[tuple[str, float | None, float | None]] = []
    for index, method in enumerate(methods):
        if not isinstance(method, Sequence) or isinstance(method, (str, bytes)):
            raise TypeError("each per-method record must be a three-item sequence")
        if len(method) != 3:
            raise ValueError(
                f"per-method record at index {index} has length {len(method)}; expected 3"
            )
        normalised.append((str(method[0]), _finite_float(method[1]), _finite_float(method[2])))
    return normalised


def select_retrospective_lower_envelope(
    methods: Iterable[Sequence[Any]],
    *,
    omega_reference: float,
    tau_reference: float,
) -> RetrospectiveSelection:
    """Select the reported Kerr lower envelope from a method table.

    All finite frequency candidates in ``methods`` are eligible for the
    frequency selection, and all finite damping-time candidates are eligible
    for the damping-time selection.  The two quantities may therefore select
    different estimators.  In particular, this function intentionally does
    not apply the consensus mode-identification gate to the damping-time lower
    envelope; this matches the calculation in
    ``kerr/scripts/train_eval_hybrid_kerr.py``.
    """
    omega_ref = float(omega_reference)
    tau_ref = float(tau_reference)
    if not math.isfinite(omega_ref) or omega_ref == 0.0:
        raise ValueError("omega_reference must be finite and non-zero")
    if not math.isfinite(tau_ref) or tau_ref == 0.0:
        raise ValueError("tau_reference must be finite and non-zero")

    table = _normalise_methods(methods)
    omega_candidates = [(label, omega) for label, omega, _ in table if omega is not None]
    tau_candidates = [(label, tau) for label, _, tau in table if tau is not None]

    if omega_candidates:
        omega_method, omega = min(omega_candidates, key=lambda item: abs(item[1] - omega_ref))
        omega_error = abs(omega - omega_ref) / abs(omega_ref) * 100.0
    else:
        omega_method, omega, omega_error = None, None, None

    if tau_candidates:
        tau_method, tau = min(tau_candidates, key=lambda item: abs(item[1] - tau_ref))
        tau_error = abs(tau - tau_ref) / abs(tau_ref) * 100.0
    else:
        tau_method, tau, tau_error = None, None, None

    return RetrospectiveSelection(
        omega_method=omega_method,
        omega=omega,
        omega_error_pct=omega_error,
        tau_method=tau_method,
        tau=tau,
        tau_error_pct=tau_error,
        n_omega_candidates=len(omega_candidates),
        n_tau_candidates=len(tau_candidates),
    )


def _same_optional_number(left: Any, right: float | None, tolerance: float) -> bool:
    """Compare optional finite values using a common absolute and relative tolerance."""
    parsed = _finite_float(left)
    if parsed is None or right is None:
        return parsed is None and right is None
    return math.isclose(parsed, right, rel_tol=tolerance, abs_tol=tolerance)


def audit_retrospective_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    sources: Sequence[str] = ("prior", "hybrid", "richardson", "fine"),
    tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    """Check stored per-sample ``best_*`` fields against the reported rule.

    Returns a structured summary containing the number of source records
    inspected and a field-level description of every mismatch.
    """
    mismatches: list[dict[str, Any]] = []
    audited = 0
    for row_index, row in enumerate(rows):
        omega_ref = row.get("leaver_Mw")
        tau_ref = row.get("leaver_tau")
        qnm = row.get("qnm")
        if not isinstance(qnm, Mapping):
            mismatches.append(
                {"row": row_index, "source": None, "field": "qnm", "reason": "missing"}
            )
            continue

        for source in sources:
            stored = qnm.get(source)
            if not isinstance(stored, Mapping):
                mismatches.append(
                    {
                        "row": row_index,
                        "source": source,
                        "field": "source",
                        "reason": "missing",
                    }
                )
                continue
            try:
                selected = select_retrospective_lower_envelope(
                    stored.get("per_method", []),
                    omega_reference=float(omega_ref),
                    tau_reference=float(tau_ref),
                )
            except (TypeError, ValueError) as exc:
                mismatches.append(
                    {
                        "row": row_index,
                        "source": source,
                        "field": "per_method",
                        "reason": str(exc),
                    }
                )
                continue

            checks = (
                ("best_Mw_method", stored.get("best_Mw_method"), selected.omega_method),
                ("best_tau_method", stored.get("best_tau_method"), selected.tau_method),
            )
            for field, observed, expected in checks:
                if observed != expected:
                    mismatches.append(
                        {
                            "row": row_index,
                            "source": source,
                            "field": field,
                            "observed": observed,
                            "expected": expected,
                        }
                    )

            numeric_checks = (
                (
                    "best_Mw_err_pct",
                    stored.get("best_Mw_err_pct"),
                    selected.omega_error_pct,
                ),
                (
                    "best_tau_err_pct",
                    stored.get("best_tau_err_pct"),
                    selected.tau_error_pct,
                ),
            )
            for field, observed, expected in numeric_checks:
                if not _same_optional_number(observed, expected, tolerance):
                    mismatches.append(
                        {
                            "row": row_index,
                            "source": source,
                            "field": field,
                            "observed": observed,
                            "expected": expected,
                        }
                    )
            audited += 1

    return {
        "rows": len(rows),
        "source_records_audited": audited,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "historical_rule": "complete-table retrospective lower envelope",
    }


def audit_consensus_gate(
    report: Mapping[str, Any],
    *,
    field_threshold: float,
    omega_threshold: float,
    tau_threshold: float,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Verify that the acceptance gate uses consensus rather than ``*_best``.

    ``omega_threshold`` and ``tau_threshold`` are fractions, matching the YAML
    configuration.  QNM errors in ``report.json`` are percentages.
    """
    field_value = float(report["field_rl2"]["hybrid"]["median"])
    omega_value = float(report["qnm_Mw_err_pct"]["hybrid"]["median"])
    tau_value = float(report["qnm_tau_err_pct"]["hybrid"]["median"])

    expected_field = field_value <= field_threshold + tolerance
    expected_qnm = (
        omega_value <= omega_threshold * 100.0 + tolerance
        and tau_value <= tau_threshold * 100.0 + tolerance
    )
    expected_overall = expected_field and expected_qnm

    stored = report.get("acceptance_gate", {})
    observed_field = bool(stored.get("field_pass"))
    observed_qnm = bool(stored.get("qnm_pass"))
    observed_overall = bool(stored.get("overall_pass"))
    matches = (
        observed_field == expected_field
        and observed_qnm == expected_qnm
        and observed_overall == expected_overall
    )
    return {
        "matches": matches,
        "inputs": {
            "field_rl2_hybrid_median": field_value,
            "qnm_Mw_consensus_error_median_pct": omega_value,
            "qnm_tau_consensus_error_median_pct": tau_value,
        },
        "expected": {
            "field_pass": expected_field,
            "qnm_pass": expected_qnm,
            "overall_pass": expected_overall,
        },
        "observed": {
            "field_pass": observed_field,
            "qnm_pass": observed_qnm,
            "overall_pass": observed_overall,
        },
        "gate_scope": "consensus only; retrospective best values excluded",
    }


def load_and_audit_reported_artifacts(
    per_sample_path: PathLike,
    report_path: PathLike,
    *,
    field_threshold: float,
    omega_threshold: float,
    tau_threshold: float,
    strict: bool = True,
) -> dict[str, Any]:
    """Load Kerr result files and audit both reporting invariants.

    Parameters
    ----------
    per_sample_path, report_path
        JSON files containing per-configuration and aggregate results.
    field_threshold, omega_threshold, tau_threshold
        Acceptance thresholds from the reported configuration. QNM thresholds
        are expressed as fractions and converted to percentages for comparison.
    strict
        Raise :class:`ValueError` when an invariant fails.

    Returns
    -------
    dict[str, Any]
        Retrospective-selection and consensus-gate audit results.

    """
    with Path(per_sample_path).open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    with Path(report_path).open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(rows, list):
        raise TypeError("per_sample.json must contain a list")
    if not isinstance(report, Mapping):
        raise TypeError("report.json must contain an object")

    retrospective = audit_retrospective_rows(rows)
    gate = audit_consensus_gate(
        report,
        field_threshold=field_threshold,
        omega_threshold=omega_threshold,
        tau_threshold=tau_threshold,
    )
    passed = retrospective["mismatch_count"] == 0 and gate["matches"]
    audit = {
        "passed": passed,
        "retrospective": retrospective,
        "consensus_gate": gate,
    }
    if strict and not passed:
        raise ValueError(
            f"Kerr reporting audit failed: {retrospective['mismatch_count']} "
            f"lower-envelope mismatches; consensus gate matches={gate['matches']}"
        )
    return audit
