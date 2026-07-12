import json
import math

from qnm_ringdown.serialization import finite_json_value, write_json


def test_nonfinite_values_become_strict_json_null(tmp_path):
    """Ensure non-finite numerical outputs serialize as strict JSON nulls.

    Workflow manifests must remain readable by standards-compliant parsers even
    when an estimator returns NaN or either infinity.
    """
    payload = {
        "finite": 1.5,
        "values": [math.nan, math.inf, -math.inf],
    }
    destination = tmp_path / "result.json"

    write_json(destination, payload)

    text = destination.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    assert json.loads(text) == {"finite": 1.5, "values": [None, None, None]}


def test_finite_json_value_preserves_nested_finite_values():
    """Preserve valid nested values while normalizing tuples to JSON arrays.

    Sanitization must not alter finite scientific values or their hierarchy.
    """
    assert finite_json_value({"a": (1, 2.0)}) == {"a": [1, 2.0]}
