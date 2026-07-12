import json
from pathlib import Path

from qnm_ringdown.kerr.reporting import (
    audit_retrospective_rows,
    select_retrospective_lower_envelope,
)

REPO = Path(__file__).resolve().parents[1]


def test_frequency_and_damping_can_select_different_estimators():
    """Verify frequency and damping minima are selected independently.

    The retrospective reporting rule permits distinct estimators for the two
    physical quantities, so this synthetic table protects that semantics.
    """
    selection = select_retrospective_lower_envelope(
        [("M1", 1.01, 15.0), ("M2", 1.2, 10.1)],
        omega_reference=1.0,
        tau_reference=10.0,
    )
    assert selection.omega_method == "M1"
    assert selection.tau_method == "M2"


def test_tracked_kerr_rows_reproduce_historical_lower_envelope():
    """Recompute the historical Kerr selector for every tracked test record.

    A zero-mismatch audit confirms that stored methods and errors follow the
    documented lower-envelope rule across all fields and configurations.
    """
    path = REPO / "kerr" / "outputs" / "_run2_download" / "per_sample.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    audit = audit_retrospective_rows(rows)
    assert audit["rows"] == 128
    assert audit["source_records_audited"] == 512
    assert audit["mismatch_count"] == 0
