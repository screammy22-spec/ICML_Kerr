import json
from pathlib import Path

from qnm_ringdown.reporting.verification import verify_summary

REPO = Path(__file__).resolve().parents[1]


def test_frozen_report_metrics_match_tracked_sources(tmp_path):
    destination = tmp_path / "verification.json"
    passed = verify_summary(
        REPO / "results" / "reference" / "v1.0.0" / "expected_metrics.json",
        REPO,
        destination,
    )
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert passed
    assert payload["passed"]
    assert len(payload["comparisons"]) == 24


def test_reference_ledgers_are_strict_json():
    root = REPO / "results" / "reference" / "v1.0.0"
    for name in ("expected_metrics.json", "provenance.json"):
        text = (root / name).read_text(encoding="utf-8")
        json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
