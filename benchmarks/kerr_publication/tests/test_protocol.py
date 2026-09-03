"""Unit tests that do not require a GPU, checkpoint, or field archive."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks.kerr_publication.protocol import (
    bootstrap_interval,
    relative_l2_complex,
    select_spin_stratified,
    stratified_bootstrap_interval,
)
from benchmarks.kerr_publication.runner import (
    DEFAULT_CONFIG,
    _case_execution_order,
    _construct_input,
    _construct_richardson_target,
    _critical_source_files,
    _protocol_signature,
    _read_raw_records,
    _summarise_timing_records,
    _upsample,
)


class ProtocolTests(unittest.TestCase):
    """Check deterministic selection, complex error, and bootstrap rules."""

    def test_relative_l2_complex_uses_both_components(self) -> None:
        """The complex metric must combine real and imaginary residuals."""
        pred_re = np.array([2.0, 0.0])
        pred_im = np.array([0.0, 2.0])
        ref_re = np.array([1.0, 0.0])
        ref_im = np.array([0.0, 1.0])
        self.assertAlmostEqual(relative_l2_complex(pred_re, pred_im, ref_re, ref_im), 1.0)

    def test_spin_selection_uses_fixed_mid_quantiles(self) -> None:
        """Two cases per bin select ranks two and six from eight sorted samples."""
        spin = np.concatenate(
            [
                np.linspace(0.01, 0.29, 8),
                np.linspace(0.31, 0.59, 8),
                np.linspace(0.61, 0.79, 8),
                np.linspace(0.81, 0.94, 8),
            ]
        )
        parameters = np.column_stack((spin, np.ones_like(spin), np.ones_like(spin)))
        self.assertEqual(
            select_spin_stratified(parameters, count=8),
            [2, 6, 10, 14, 18, 22, 26, 30],
        )

    def test_bootstraps_are_reproducible(self) -> None:
        """Identical seeds produce byte-for-byte identical interval dictionaries."""
        values = [1.0, 2.0, 3.0, 4.0]
        first = bootstrap_interval(values, draws=100, seed=17)
        second = bootstrap_interval(values, draws=100, seed=17)
        self.assertEqual(first, second)
        stratified_first = stratified_bootstrap_interval(
            values, [0, 0, 1, 1], draws=100, seed=17
        )
        stratified_second = stratified_bootstrap_interval(
            values, [0, 0, 1, 1], draws=100, seed=17
        )
        self.assertEqual(stratified_first, stratified_second)

    def test_execution_order_interleaves_spin_bins(self) -> None:
        """Each four-case block contains one configuration from every spin bin."""
        spin = np.concatenate(
            [
                np.linspace(0.01, 0.29, 4),
                np.linspace(0.31, 0.59, 4),
                np.linspace(0.61, 0.79, 4),
                np.linspace(0.81, 0.94, 4),
            ]
        )
        parameters = np.column_stack((spin, np.ones_like(spin), np.ones_like(spin)))
        order = _case_execution_order(
            {"parameters_stored": parameters}, list(range(16)), repetition=0, seed=5
        )
        self.assertEqual(sorted(order), list(range(16)))
        for start in range(0, 16, 4):
            bins = {index // 4 for index in order[start : start + 4]}
            self.assertEqual(bins, {0, 1, 2, 3})

    def test_critical_source_manifest_references_active_repository_files(self) -> None:
        """Every provenance path must exist in the active repository checkout."""
        sources = _critical_source_files(DEFAULT_CONFIG)
        missing = [str(path) for path in sources.values() if not path.is_file()]
        self.assertEqual(missing, [])
        self.assertEqual(sources["kerr_solver_helpers"].name, "kv3_qnm.py")

    def test_source_digest_changes_protocol_signature(self) -> None:
        """Changing a critical source digest must invalidate resumable timings."""
        args = SimpleNamespace(
            repetitions=3,
            maximum_repetitions=5,
            noise_threshold=0.05,
            seed=7,
            warmup_iterations=5,
            solver_consistency_atol=1.0e-6,
            live_accuracy_atol=1.0e-5,
            device="cuda",
        )
        first = _protocol_signature(
            {"test": "a"}, [1], args, {"critical_files": {"runner": {"sha256": "a"}}}
        )
        second = _protocol_signature(
            {"test": "a"}, [1], args, {"critical_files": {"runner": {"sha256": "b"}}}
        )
        self.assertNotEqual(first, second)


class PreprocessingTests(unittest.TestCase):
    """Check the float64-interpolation/float32-normalisation inference path."""

    def test_upsample_casts_to_float32(self) -> None:
        """The fixed matrix is applied in float64 and its field output is float32."""
        matrix = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
        field = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        result = _upsample(matrix, field)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])

    def test_input_channels_match_training_layout(self) -> None:
        """Input channels contain the scaled complex prior, spin, and initial field."""
        prior_re = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        prior_im = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        inputs, scale = _construct_input(prior_re, prior_im, spin=0.7)
        expected_scale = np.sqrt(np.mean(prior_re**2 + prior_im**2))
        self.assertEqual(inputs.shape, (1, 4, 2, 2))
        self.assertEqual(scale.dtype, np.float32)
        self.assertEqual(float(scale), float(expected_scale))
        np.testing.assert_allclose(inputs[0, 0], prior_re / scale)
        np.testing.assert_allclose(inputs[0, 1], prior_im / scale)
        np.testing.assert_array_equal(inputs[0, 2], np.full((2, 2), np.float32(0.7)))
        np.testing.assert_allclose(inputs[0, 3], np.repeat(prior_re[0:1] / scale, 2, axis=0))

    def test_richardson_target_uses_401_as_the_finer_rung(self) -> None:
        """The target is (16*N401 - N201)/15 minus the N101 prior."""
        one = np.ones((2, 2), dtype=np.float32)
        target_re, target_im = _construct_richardson_target(
            up201_re=one,
            up201_im=2.0 * one,
            up401_re=3.0 * one,
            up401_im=4.0 * one,
            prior_re=0.5 * one,
            prior_im=0.25 * one,
        )
        np.testing.assert_allclose(target_re, (47.0 / 15.0 - 0.5) * one)
        np.testing.assert_allclose(target_im, (62.0 / 15.0 - 0.25) * one)

    def test_resume_rejects_a_different_protocol_signature(self) -> None:
        """Raw timing records cannot be combined across execution fingerprints."""
        with TemporaryDirectory() as directory:
            output = Path(directory)
            raw = output / "raw"
            raw.mkdir()
            (raw / "timing_i000_r00.json").write_text(
                '{"protocol_signature": "old", "test_index": 0, "repetition": 0}\n',
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                _read_raw_records(output, signature="new")


class AggregationTests(unittest.TestCase):
    """Check that repetitions are collapsed before cross-sample aggregation."""

    @staticmethod
    def _record(index: int, repetition: int) -> dict:
        """Construct one complete synthetic raw timing record."""
        hybrid = float(index + repetition + 1)
        reference = 4.0 * hybrid
        return {
            "test_index": index,
            "repetition": repetition,
            "end_to_end_s": {
                "hybrid": hybrid,
                "reference": reference,
                "richardson_target_only": 1.0,
                "richardson_training_example": 2.0,
                "direct_fine_training_example": 6.0,
            },
            "solver": {
                "prior": {"elapsed_s": 1.0},
                "rung_201": {"elapsed_s": 2.0},
                "rung_401": {"elapsed_s": 3.0},
                "reference": {"elapsed_s": 10.0},
            },
            "hybrid_components_s": {
                "interpolation": 0.1,
                "input_construction": 0.1,
                "host_to_device": 0.1,
                "hfno": 0.1,
                "device_to_host": 0.1,
                "reconstruction": 0.1,
                "waveform_extraction": 0.1,
            },
            "reference_waveform_extraction_s": 0.1,
            "paired_ratios": {
                "solver_101_over_801": 0.1,
                "solver_201_plus_401_over_801": 0.5,
                "solver_101_plus_201_plus_401_over_801": 0.6,
                "direct_over_richardson_training_example": 3.0,
            },
            "point_update_ratios": {
                "prior_over_reference": 0.016,
                "rungs_over_reference": 0.313,
                "prior_and_rungs_over_reference": 0.329,
            },
            "live_accuracy": {
                "field_relative_l2": 0.01 + index,
                "waveform_relative_l2": 0.02 + index,
            },
        }

    def test_paired_speedup_is_ratio_of_per_sample_medians(self) -> None:
        """Each configuration contributes one paired speedup, irrespective of repeats."""
        records = [self._record(index, repetition) for index in range(4) for repetition in range(3)]
        selection = {
            "cases": [
                {
                    "test_index": index,
                    "spin_bin": index,
                    "parameters_exact": [0.1 + 0.2 * index, 9.0, 1.2],
                }
                for index in range(4)
            ]
        }
        with TemporaryDirectory() as directory:
            output = Path(directory)
            accuracy_rows = ["test_index,field_relative_l2,waveform_relative_l2"]
            accuracy_rows.extend(f"{index},{0.01 + index},{0.02 + index}" for index in range(4))
            (output / "accuracy_per_sample.csv").write_text(
                "\n".join(accuracy_rows) + "\n", encoding="utf-8"
            )
            args = SimpleNamespace(
                output=output,
                noise_threshold=0.05,
                maximum_repetitions=5,
                bootstrap_draws=100,
                seed=7,
                live_accuracy_atol=1.0e-12,
            )
            summary = _summarise_timing_records(records, selection, args)
            self.assertEqual(summary["paired_speedup"]["median"], 4.0)
            self.assertTrue((Path(directory) / "timing_per_sample.csv").is_file())


if __name__ == "__main__":
    unittest.main()
