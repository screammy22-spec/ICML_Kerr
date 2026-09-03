"""Pure numerical utilities for the Kerr publication benchmark.

This module deliberately contains no solver or PyTorch imports.  Keeping the
selection and aggregation rules independent makes them inexpensive to test and
allows the raw benchmark records to be summarised again without rerunning the
Teukolsky solver.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

PROTOCOL_VERSION = "1.0.1"
SPIN_BINS = (0.0, 0.3, 0.6, 0.8, 0.95)


def relative_l2_complex(
    pred_re: np.ndarray,
    pred_im: np.ndarray,
    ref_re: np.ndarray,
    ref_im: np.ndarray,
) -> float:
    """Return the relative Euclidean error of a complex-valued array."""
    pred_re = np.asarray(pred_re)
    pred_im = np.asarray(pred_im)
    ref_re = np.asarray(ref_re)
    ref_im = np.asarray(ref_im)
    if not (pred_re.shape == pred_im.shape == ref_re.shape == ref_im.shape):
        raise ValueError("real and imaginary arrays must have identical shapes")
    numerator = np.sqrt(
        np.sum((pred_re - ref_re) ** 2 + (pred_im - ref_im) ** 2, dtype=np.float64)
    )
    denominator = np.sqrt(np.sum(ref_re**2 + ref_im**2, dtype=np.float64))
    return float(numerator / max(float(denominator), 1.0e-30))


def _bin_mask(values: np.ndarray, lower: float, upper: float, final: bool) -> np.ndarray:
    """Return membership in one half-open spin bin (closed for the last bin)."""
    if final:
        return (values >= lower) & (values <= upper)
    return (values >= lower) & (values < upper)


def select_spin_stratified(
    parameters: np.ndarray,
    count: int,
    bins: Sequence[float] = SPIN_BINS,
) -> list[int]:
    """Select a deterministic, approximately balanced subset across spin bins.

    Equal allocation across the four spin intervals is used whenever the
    requested count permits it.  Within each interval, samples are sorted by
    spin and the order statistics nearest the equally spaced mid-quantiles are
    selected.  Selection therefore depends only on the test parameters and
    cannot favour configurations according to their measured runtime.  The live
    runner independently rotates execution order across repetitions.
    """
    parameters = np.asarray(parameters)
    if parameters.ndim != 2 or parameters.shape[1] < 1:
        raise ValueError("parameters must have shape (n, d) with spin in column zero")
    if count < 1 or count > parameters.shape[0]:
        raise ValueError(f"count must lie in [1, {parameters.shape[0]}], got {count}")
    if len(bins) < 2 or np.any(np.diff(np.asarray(bins, dtype=float)) <= 0):
        raise ValueError("spin-bin edges must be strictly increasing")

    spin = np.asarray(parameters[:, 0], dtype=float)
    groups: list[np.ndarray] = []
    for i, (lower, upper) in enumerate(zip(bins[:-1], bins[1:], strict=True)):
        groups.append(np.flatnonzero(_bin_mask(spin, lower, upper, i == len(bins) - 2)))
    if any(group.size == 0 for group in groups):
        raise ValueError("every requested spin bin must contain at least one test sample")

    allocation = np.full(len(groups), count // len(groups), dtype=int)
    allocation[: count % len(groups)] += 1
    # If a very small bin cannot meet its nominal allocation, redistribute the
    # shortfall one sample at a time to bins with remaining capacity.
    shortfall = 0
    for i, group in enumerate(groups):
        if allocation[i] > group.size:
            shortfall += int(allocation[i] - group.size)
            allocation[i] = group.size
    while shortfall:
        candidates = [i for i, group in enumerate(groups) if allocation[i] < group.size]
        if not candidates:
            raise ValueError("insufficient samples for the requested stratified subset")
        for i in candidates:
            if not shortfall:
                break
            allocation[i] += 1
            shortfall -= 1

    selected: list[int] = []
    for group, take in zip(groups, allocation, strict=True):
        if take:
            ordered = group[np.argsort(spin[group], kind="stable")]
            ranks = np.floor(
                (np.arange(int(take), dtype=np.float64) + 0.5) * ordered.size / int(take)
            ).astype(int)
            selected.extend(int(ordered[rank]) for rank in ranks)
    return selected


def finite_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    """Summarise finite values without silently counting failed measurements."""
    raw = np.asarray(list(values), dtype=np.float64)
    finite = raw[np.isfinite(raw)]
    result: dict[str, float | int | None] = {
        "n_total": int(raw.size),
        "n_finite": int(finite.size),
        "mean": None,
        "std": None,
        "min": None,
        "p05": None,
        "p25": None,
        "median": None,
        "p75": None,
        "p90": None,
        "p95": None,
        "max": None,
    }
    if not finite.size:
        return result
    quantiles = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.9, 0.95])
    result.update(
        mean=float(np.mean(finite)),
        std=float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        min=float(np.min(finite)),
        p05=float(quantiles[0]),
        p25=float(quantiles[1]),
        median=float(quantiles[2]),
        p75=float(quantiles[3]),
        p90=float(quantiles[4]),
        p95=float(quantiles[5]),
        max=float(np.max(finite)),
    )
    return result


def stratified_bootstrap_interval(
    values: Sequence[float],
    strata: Sequence[int],
    *,
    statistic: str = "median",
    confidence: float = 0.95,
    draws: int = 10_000,
    seed: int = 0,
) -> dict[str, float | int | str | None]:
    """Bootstrap a statistic while preserving the number drawn from each stratum."""
    values_array = np.asarray(values, dtype=np.float64)
    strata_array = np.asarray(strata)
    if values_array.ndim != 1 or strata_array.shape != values_array.shape:
        raise ValueError("values and strata must be one-dimensional arrays of equal length")
    keep = np.isfinite(values_array)
    values_array = values_array[keep]
    strata_array = strata_array[keep]
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be 'mean' or 'median'")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if draws < 1:
        raise ValueError("draws must be positive")
    result: dict[str, float | int | str | None] = {
        "statistic": statistic,
        "confidence": float(confidence),
        "draws": int(draws),
        "n": int(values_array.size),
        "n_strata": int(np.unique(strata_array).size),
        "estimate": None,
        "lower": None,
        "upper": None,
    }
    if not values_array.size:
        return result
    reducer = np.mean if statistic == "mean" else np.median
    estimate = float(reducer(values_array))
    if values_array.size == 1:
        result.update(estimate=estimate, lower=estimate, upper=estimate)
        return result
    groups = [np.flatnonzero(strata_array == label) for label in np.unique(strata_array)]
    rng = np.random.default_rng(seed)
    sampled = np.empty((draws, values_array.size), dtype=np.float64)
    offset = 0
    for group in groups:
        width = int(group.size)
        picks = rng.choice(group, size=(draws, width), replace=True)
        sampled[:, offset : offset + width] = values_array[picks]
        offset += width
    statistics = reducer(sampled, axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(statistics, [alpha, 1.0 - alpha])
    result.update(estimate=estimate, lower=float(lower), upper=float(upper))
    return result


def bootstrap_interval(
    values: Iterable[float],
    *,
    statistic: str = "median",
    confidence: float = 0.95,
    draws: int = 10_000,
    seed: int = 0,
) -> dict[str, float | int | str | None]:
    """Return a deterministic percentile bootstrap interval.

    Live repetitions are first collapsed to one median per parameter setting by
    the runner.  This function therefore resamples parameter settings, which are
    the independent experimental units, rather than treating timing repetitions
    as independent observations.
    """
    values_array = np.asarray(list(values), dtype=np.float64)
    values_array = values_array[np.isfinite(values_array)]
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be 'mean' or 'median'")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if draws < 1:
        raise ValueError("draws must be positive")
    result: dict[str, float | int | str | None] = {
        "statistic": statistic,
        "confidence": float(confidence),
        "draws": int(draws),
        "n": int(values_array.size),
        "estimate": None,
        "lower": None,
        "upper": None,
    }
    if not values_array.size:
        return result
    reducer = np.mean if statistic == "mean" else np.median
    estimate = float(reducer(values_array))
    if values_array.size == 1:
        result.update(estimate=estimate, lower=estimate, upper=estimate)
        return result
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values_array.size, size=(draws, values_array.size))
    samples = reducer(values_array[indices], axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    result.update(estimate=estimate, lower=float(lower), upper=float(upper))
    return result


def median_by_sample(records: Sequence[dict[str, Any]], key: str) -> dict[int, float]:
    """Collapse repeated live timings to one median for each test sample."""
    grouped: dict[int, list[float]] = {}
    for record in records:
        value: Any = record
        for part in key.split("."):
            value = value[part]
        grouped.setdefault(int(record["test_index"]), []).append(float(value))
    return {index: float(np.median(values)) for index, values in grouped.items()}
