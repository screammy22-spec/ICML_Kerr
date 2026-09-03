"""Run the publication benchmark for the Kerr hFNO.

The benchmark has deliberately separate stages.  The supplied Slurm script
runs those stages as separate Python processes in one allocation: accuracy uses
the existing test archive, live timing generates only the small prescribed
subset, and the two memory probes remain isolated from archive decompression.
No stage imports the training entry point, loads the training corpus, or updates
model parameters.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.qnm_ringdown.serialization import finite_json_value, read_json, write_json

from .protocol import (
    PROTOCOL_VERSION,
    SPIN_BINS,
    bootstrap_interval,
    finite_summary,
    median_by_sample,
    relative_l2_complex,
    select_spin_stratified,
    stratified_bootstrap_interval,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPOSITORY_ROOT / "kerr" / "configs" / "hybrid_kerr_l4_decoupled.yaml"
EXPECTED_MODEL_PARAMETERS = 7_697_042
EXPECTED_FIELD_MEDIAN = 0.007770239841192961
EXPECTED_DATASET_SHA256 = "474c0f98f85716c348352ecc469c02972ad3fd6c95a1074783c76337efaa697a"
EXPECTED_CHECKPOINT_SHA256 = "e01b3433c18deabc911ec694d41452506c3faf6342f9522388f0d905d011c920"
EXPECTED_ARCHIVE = {
    "split": "test",
    "n": 128,
    "ell": 4,
    "m": 2,
    "t_store": 220.0,
    "dt_store": 0.25,
    "ntau": 881,
    "fine_N": 801,
    "coarse_N": {2: 401, 4: 201, 8: 101},
    "grid_order": {1: 4, 2: 4, 4: 4, 8: 2},
}
GRID_SPECS = {
    "prior": {"N": 101, "order": 2, "archive_tag": "k8"},
    "rung_201": {"N": 201, "order": 4, "archive_tag": "k4"},
    "rung_401": {"N": 401, "order": 4, "archive_tag": "k2"},
    "reference": {"N": 801, "order": 4, "archive_tag": "fine"},
}
THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest without loading a large artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _timed(callable_: Any) -> tuple[Any, float]:
    """Return ``(result, elapsed_seconds)`` using a monotonic high-resolution clock."""
    start = time.perf_counter_ns()
    result = callable_()
    return result, (time.perf_counter_ns() - start) * 1.0e-9


def _sync(torch_module: Any, device: Any) -> None:
    """Synchronise pending CUDA work when the selected device is a GPU."""
    if device.type == "cuda":
        torch_module.cuda.synchronize(device)


def _rss_peak_mb() -> float | None:
    """Return the process peak resident set size on Linux and macOS."""
    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return peak / (1024.0 * 1024.0)
        return peak / 1024.0
    except (ImportError, OSError):
        return None


def _rss_current_mb() -> float | None:
    """Return the current Linux process resident set size, if available."""
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return None


class _RSSSampler:
    """Sample Linux RSS during a specific untimed memory-probe interval."""

    def __init__(self, interval_seconds: float = 0.01) -> None:
        self.interval_seconds = interval_seconds
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        """Poll current RSS until the probe interval ends."""
        while not self._stop.is_set():
            value = _rss_current_mb()
            if value is not None:
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> _RSSSampler:
        """Start the background sampler."""
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the sampler and include the final resident-set observation."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        value = _rss_current_mb()
        if value is not None:
            self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)


def _command_output(command: Sequence[str]) -> str | None:
    """Run a read-only provenance command and return stripped output on success."""
    try:
        result = subprocess.run(
            list(command),
            cwd=REPOSITORY_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(name: str) -> str | None:
    """Return an installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model() -> str | None:
    """Read the Linux CPU model name used for the live solver."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _load_config(path: Path) -> dict[str, Any]:
    """Load the reported hFNO configuration and verify its scientific settings."""
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data = config.get("data", {})
    fno = config.get("fno", {})
    expected = {
        "target_mode": "richardson",
        "prior_grid": "k8",
        "richardson_p": 4,
        "norm_mode": "scalar",
        "residual_gate": False,
        "modes_tau": 64,
        "modes_sigma": 24,
        "hidden_channels": 48,
        "n_layers": 4,
        "domain_padding": (0.08, 0.08),
        "positional_embedding": "grid",
    }
    padding = fno.get("domain_padding", [0.08, 0.08])
    if not isinstance(padding, (list, tuple)):
        padding = (float(padding), float(padding))
    observed = {
        "target_mode": data.get("target_mode"),
        "prior_grid": data.get("prior_grid"),
        "richardson_p": int(data.get("richardson_p", -1)),
        "norm_mode": data.get("norm_mode", "scalar"),
        "residual_gate": bool(data.get("residual_gate", False)),
        "modes_tau": int(fno.get("modes_tau", -1)),
        "modes_sigma": int(fno.get("modes_sigma", -1)),
        "hidden_channels": int(fno.get("hidden_channels", -1)),
        "n_layers": int(fno.get("n_layers", -1)),
        "domain_padding": tuple(float(value) for value in padding),
        "positional_embedding": fno.get("positional_embedding", "grid"),
    }
    if observed != expected:
        raise ValueError(f"configuration differs from the reported Kerr model: {observed}")
    return config


def _normalise_int_mapping(value: Any) -> dict[int, int]:
    """Convert JSON mapping keys and values to integers."""
    return {int(key): int(item) for key, item in dict(value or {}).items()}


def _expected_test_parameters() -> np.ndarray:
    """Reconstruct the original float64 Sobol test parameters without solver imports."""
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=3, scramble=True, seed=0)
    all_parameters = sampler.random(n=2048)
    lower = np.array([0.0, 8.0, 1.0], dtype=np.float64)
    upper = np.array([0.95, 11.0, 1.5], dtype=np.float64)
    scaled = lower + all_parameters * (upper - lower)
    # Split sizes are train=1024, validation=128, test=128.
    return scaled[1152:1280]


def _archive_header(path: Path) -> dict[str, Any]:
    """Read small archive members and validate the reported test-corpus metadata."""
    with np.load(path, allow_pickle=True) as archive:
        files = set(archive.files)
        metadata = json.loads(str(archive["meta_json"]))
        split = str(metadata.get("split", "test"))
        required = {
            "tau",
            "sigma_fine",
            "sigma_k2",
            "sigma_k4",
            "sigma_k8",
            "scri_idx_fine",
            "scri_idx_k2",
            "scri_idx_k4",
            "scri_idx_k8",
            f"{split}_P",
            f"{split}_psi_fine_re",
            f"{split}_psi_fine_im",
            f"{split}_psi_k2_re",
            f"{split}_psi_k2_im",
            f"{split}_psi_k4_re",
            f"{split}_psi_k4_im",
            f"{split}_psi_k8_re",
            f"{split}_psi_k8_im",
        }
        missing = sorted(required - files)
        if missing:
            raise ValueError(f"test archive is missing required members: {missing}")
        tau = np.asarray(archive["tau"], dtype=np.float64)
        sigma = {
            1: np.asarray(archive["sigma_fine"], dtype=np.float64),
            2: np.asarray(archive["sigma_k2"], dtype=np.float64),
            4: np.asarray(archive["sigma_k4"], dtype=np.float64),
            8: np.asarray(archive["sigma_k8"], dtype=np.float64),
        }
        scri = {
            1: int(archive["scri_idx_fine"]),
            2: int(archive["scri_idx_k2"]),
            4: int(archive["scri_idx_k4"]),
            8: int(archive["scri_idx_k8"]),
        }
        parameters = np.asarray(archive[f"{split}_P"], dtype=np.float32)

    checks = {
        "split": metadata.get("split") == EXPECTED_ARCHIVE["split"],
        "n": int(metadata.get("n", -1)) == EXPECTED_ARCHIVE["n"],
        "ell": int(metadata.get("ell", -1)) == EXPECTED_ARCHIVE["ell"],
        "m": int(metadata.get("m", -1)) == EXPECTED_ARCHIVE["m"],
        "t_store": np.isclose(float(metadata.get("t_store", np.nan)), 220.0),
        "dt_store": np.isclose(float(metadata.get("dt_store", np.nan)), 0.25),
        "ntau": tau.shape == (881,) and np.allclose(tau, np.arange(881) * 0.25),
        "fine_N": int(metadata.get("fine_N", -1)) == 801,
        "coarse_N": _normalise_int_mapping(metadata.get("coarse_N"))
        == EXPECTED_ARCHIVE["coarse_N"],
        "grid_order": _normalise_int_mapping(metadata.get("grid_order"))
        == EXPECTED_ARCHIVE["grid_order"],
        "parameter_shape": parameters.shape == (128, 3),
        "grid_shapes": {key: axis.size for key, axis in sigma.items()}
        == {1: 801, 2: 401, 4: 201, 8: 101},
        "nested_grids": all(np.array_equal(sigma[1][::key], sigma[key]) for key in (2, 4, 8)),
        "ascending_grids": all(np.all(np.diff(axis) > 0.0) for axis in sigma.values()),
        "scri_indices": all(0 <= scri[key] < sigma[key].size for key in scri),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"test archive failed metadata checks: {failed}")

    parameters_exact = _expected_test_parameters()
    if not np.array_equal(parameters, parameters_exact.astype(np.float32)):
        raise ValueError("stored test parameters do not match the deterministic Sobol test split")
    return {
        "metadata": metadata,
        "split": split,
        "tau": tau,
        "sigma": sigma,
        "scri": scri,
        "parameters_stored": parameters,
        "parameters_exact": parameters_exact,
        "checks": checks,
    }


def _unwrap_state_dict(payload: Any) -> dict[str, Any]:
    """Extract a model state dictionary from common checkpoint wrappers."""
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must contain a state dictionary")
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            payload = candidate
            break
    if not payload or not all(isinstance(key, str) for key in payload):
        raise TypeError("checkpoint does not contain a valid model state dictionary")
    state = payload
    for prefix in ("module.", "model."):
        if state and all(key.startswith(prefix) for key in state):
            state_type = type(state)
            state = state_type((key[len(prefix) :], value) for key, value in state.items())
            metadata = getattr(payload, "_metadata", None)
            if metadata is not None:
                state._metadata = {
                    (key[len(prefix) :] if key.startswith(prefix) else key): value
                    for key, value in metadata.items()
                }
    return state


def _load_model(
    config: dict[str, Any], checkpoint: Path, device_name: str, expected_parameters: int
) -> tuple[Any, Any, dict[str, Any]]:
    """Strictly load the hFNO checkpoint once and place it in evaluation mode."""
    import torch

    from kerr.src.hybrid_fno import build_hybrid_fno, count_parameters

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch installation cannot access a GPU")
    device = torch.device(device_name)
    model = build_hybrid_fno(config)
    parameter_count = count_parameters(model)
    if parameter_count != expected_parameters:
        raise ValueError(
            f"model has {parameter_count:,} trainable parameters; expected {expected_parameters:,}"
        )
    # neuraloperator 2.0 stores two known globals in the state-dict metadata.
    # They are explicitly allowlisted while PyTorch's weights-only unpickler
    # remains enabled; the benchmark never falls back to unrestricted pickle.
    from neuralop.layers.spectral_convolution import SpectralConv

    safe_items = [torch._C._nn.gelu, SpectralConv]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe_items):
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = _unwrap_state_dict(payload)
    model.load_state_dict(state, strict=True)
    del payload, state
    model.to(device)
    model.eval()
    torch.set_num_threads(1)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    details = {
        "parameter_count": int(parameter_count),
        "checkpoint_safe_weights_only_load": True,
        "device": str(device),
        "dtype": "float32",
        "batch_size": 1,
        "evaluation_mode": not model.training,
        "matmul_precision": "highest",
        "tf32": {"cuda_matmul": False, "cudnn": False},
    }
    return model, device, details


def _system_manifests(torch_module: Any | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect hardware and software provenance for the benchmark record."""
    hardware: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "slurm": {
            key: os.environ.get(key)
            for key in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NAME",
                "SLURM_JOB_PARTITION",
                "SLURM_JOB_ACCOUNT",
                "SLURM_CPUS_PER_TASK",
                "SLURM_JOB_NODELIST",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENVIRONMENT},
    }
    if torch_module is not None and torch_module.cuda.is_available():
        index = torch_module.cuda.current_device()
        properties = torch_module.cuda.get_device_properties(index)
        hardware["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": f"{properties.major}.{properties.minor}",
            "device_index": int(index),
        }
    else:
        hardware["gpu"] = None
    software = {
        "python": sys.version,
        "executable": sys.executable,
        "packages": {
            name: _package_version(name)
            for name in (
                "numpy",
                "scipy",
                "torch",
                "neuraloperator",
                "tensorly-torch",
                "qnm",
                "pyyaml",
            )
        },
        "cuda_runtime": getattr(getattr(torch_module, "version", None), "cuda", None),
        "cudnn": (
            int(torch_module.backends.cudnn.version())
            if torch_module is not None and torch_module.backends.cudnn.is_available()
            else None
        ),
        "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status_porcelain": _command_output(["git", "status", "--porcelain"]),
        "pip_freeze": _command_output([sys.executable, "-m", "pip", "freeze", "--all"]),
    }
    return hardware, software


def _upsample(W: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Apply the same float64 matrix path used by the reported data pipeline."""
    field = np.asarray(field)
    if field.ndim != 2 or field.shape[1] != W.shape[1]:
        raise ValueError(
            f"field shape {field.shape} is incompatible with interpolation matrix {W.shape}"
        )
    batched = np.einsum(
        "fc,ntc->ntf", W, field[None].astype(np.float64), optimize=True
    ).astype(np.float32)
    return batched[0]


def _construct_input(
    prior_re: np.ndarray, prior_im: np.ndarray, spin: float
) -> tuple[np.ndarray, np.float32]:
    """Construct the four batch-one hFNO channels exactly as in training."""
    scale = np.sqrt(np.mean(prior_re**2 + prior_im**2)).astype(np.float32)
    scale = np.maximum(scale, np.float32(1.0e-30))
    inputs = np.empty((1, 4, *prior_re.shape), dtype=np.float32)
    inputs[0, 0] = prior_re / scale
    inputs[0, 1] = prior_im / scale
    inputs[0, 2] = np.float32(spin)
    inputs[0, 3] = prior_re[0:1] / scale
    return inputs, scale


def _construct_richardson_target(
    *,
    up201_re: np.ndarray,
    up201_im: np.ndarray,
    up401_re: np.ndarray,
    up401_im: np.ndarray,
    prior_re: np.ndarray,
    prior_im: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the fourth-order Richardson field correction to the N=101 prior."""
    richardson_re = (16.0 * up401_re - up201_re) / 15.0
    richardson_im = (16.0 * up401_im - up201_im) / 15.0
    return richardson_re - prior_re, richardson_im - prior_im


def _correct_prior(
    *,
    coarse_field: np.ndarray,
    interpolation_matrix: np.ndarray,
    spin: float,
    model: Any,
    device: Any,
    measure: bool,
    scri_index: int,
) -> dict[str, Any]:
    """Interpolate and correct one completed ``N=101`` field.

    When ``measure`` is true, every per-configuration component is timed and
    CUDA is synchronised at the boundaries of GPU-containing regions.  Model
    loading, interpolation-matrix construction, warm-up, and disk I/O are not
    included.
    """
    import torch

    if coarse_field.ndim != 2 or coarse_field.shape[1] != 101:
        raise ValueError(f"expected an (Ntau, 101) prior field, got {coarse_field.shape}")
    if device.type == "cuda" and measure:
        torch.cuda.reset_peak_memory_stats(device)
        _sync(torch, device)
        gpu_baseline_allocated = int(torch.cuda.memory_allocated(device))
        gpu_baseline_reserved = int(torch.cuda.memory_reserved(device))
    else:
        gpu_baseline_allocated = None
        gpu_baseline_reserved = None

    total_start = time.perf_counter_ns()
    start = time.perf_counter_ns()
    # Corpus generation splits each complex solver field into float32 real and
    # imaginary arrays before interpolation. Preserve that numerical boundary
    # for live inference and include the conversion in the measured latency.
    coarse_re = coarse_field.real.astype(np.float32)
    coarse_im = coarse_field.imag.astype(np.float32)
    prior_re = _upsample(interpolation_matrix, coarse_re)
    prior_im = _upsample(interpolation_matrix, coarse_im)
    interpolation_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    start = time.perf_counter_ns()
    inputs, scale = _construct_input(prior_re, prior_im, spin)
    input_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    _sync(torch, device)
    start = time.perf_counter_ns()
    input_tensor = torch.from_numpy(inputs).to(device)
    _sync(torch, device)
    host_to_device_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    _sync(torch, device)
    start = time.perf_counter_ns()
    with torch.inference_mode():
        prediction_tensor = model(input_tensor)
    _sync(torch, device)
    fno_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    _sync(torch, device)
    start = time.perf_counter_ns()
    prediction = prediction_tensor.detach().cpu().numpy()[0]
    _sync(torch, device)
    device_to_host_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    start = time.perf_counter_ns()
    corrected_re = prior_re + scale * prediction[0]
    corrected_im = prior_im + scale * prediction[1]
    reconstruction_seconds = (time.perf_counter_ns() - start) * 1.0e-9

    start = time.perf_counter_ns()
    if not 0 <= scri_index < corrected_re.shape[1]:
        raise ValueError(f"scri index {scri_index} is outside the corrected radial grid")
    waveform_re = corrected_re[:, scri_index].copy()
    waveform_im = corrected_im[:, scri_index].copy()
    waveform_seconds = (time.perf_counter_ns() - start) * 1.0e-9
    total_seconds = (time.perf_counter_ns() - total_start) * 1.0e-9

    if device.type == "cuda" and measure:
        _sync(torch, device)
        gpu_memory = {
            "baseline_allocated_bytes": gpu_baseline_allocated,
            "baseline_reserved_bytes": gpu_baseline_reserved,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
        gpu_memory["incremental_peak_allocated_bytes"] = int(
            gpu_memory["peak_allocated_bytes"] - (gpu_baseline_allocated or 0)
        )
        gpu_memory["incremental_peak_reserved_bytes"] = int(
            gpu_memory["peak_reserved_bytes"] - (gpu_baseline_reserved or 0)
        )
    else:
        gpu_memory = None
    del input_tensor, prediction_tensor, prediction, inputs
    return {
        "prior_re": prior_re,
        "prior_im": prior_im,
        "corrected_re": corrected_re,
        "corrected_im": corrected_im,
        "waveform_re": waveform_re,
        "waveform_im": waveform_im,
        "scale": float(scale),
        "components_s": {
            "interpolation": interpolation_seconds,
            "input_construction": input_seconds,
            "host_to_device": host_to_device_seconds,
            "hfno": fno_seconds,
            "device_to_host": device_to_host_seconds,
            "reconstruction": reconstruction_seconds,
            "waveform_extraction": waveform_seconds,
            "post_solver_total": total_seconds,
        },
        "gpu_memory": gpu_memory,
    }


def _warm_up_model(model: Any, device: Any, ntau: int, nfine: int, iterations: int) -> float:
    """Initialise CUDA/cuFFT plans using unreported batch-one evaluations."""
    import torch

    dummy = torch.zeros((1, 4, ntau, nfine), dtype=torch.float32, device=device)
    _sync(torch, device)
    start = time.perf_counter_ns()
    with torch.inference_mode():
        for _ in range(iterations):
            output = model(dummy)
            _sync(torch, device)
    elapsed = (time.perf_counter_ns() - start) * 1.0e-9
    if tuple(output.shape) != (1, 2, ntau, nfine):
        expected = (1, 2, ntau, nfine)
        raise ValueError(f"model returned shape {tuple(output.shape)}, expected {expected}")
    del dummy, output
    return elapsed


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    """Write a compressed NumPy archive atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries as a CSV file atomically."""
    if not rows:
        raise ValueError(f"cannot write empty CSV file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _build_interpolation_matrices(header: dict[str, Any]) -> tuple[dict[int, np.ndarray], float]:
    """Build the fixed quintic interpolation matrices outside measured regions."""
    from kerr.src.hybrid_data_pipe import build_upsample_matrix

    start = time.perf_counter_ns()
    matrices = {
        key: build_upsample_matrix(header["sigma"][key], header["sigma"][1], k=5)
        for key in (2, 4, 8)
    }
    elapsed = (time.perf_counter_ns() - start) * 1.0e-9
    return matrices, elapsed


def _input_digests(args: argparse.Namespace, output: Path) -> dict[str, str]:
    """Compute or reuse the two immutable input digests."""
    digest_path = output / "input_digests.json"
    inputs = {"test_archive": args.test_data, "checkpoint": args.checkpoint}
    fingerprints = {
        name: {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for name, path in inputs.items()
    }
    cached = read_json(digest_path) if digest_path.exists() else {}
    cache_valid = cached.get("fingerprints") == fingerprints
    if cache_valid and not args.recompute_hashes:
        digests = dict(cached["sha256"])
    else:
        print("Computing input SHA-256 digests (one-time setup)...", flush=True)
        digests = {
            "test_archive_sha256": _sha256(args.test_data),
            "checkpoint_sha256": _sha256(args.checkpoint),
        }
        write_json(digest_path, {"fingerprints": fingerprints, "sha256": digests})
    expected = {
        "test_archive_sha256": EXPECTED_DATASET_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
    }
    mismatches = {
        name: {"observed": digests.get(name), "expected": expected_value}
        for name, expected_value in expected.items()
        if digests.get(name, "").lower() != expected_value
    }
    if mismatches and not args.allow_unverified_inputs:
        raise ValueError(
            "input hashes do not match the reported test archive/checkpoint: "
            f"{mismatches}. Pass --allow-unverified-inputs only for an intentional new artifact."
        )
    return {key: str(value).lower() for key, value in digests.items()}


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    """Validate inputs, strict checkpoint loading, GPU access, and output shape."""
    import torch

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for path, label in (
        (args.test_data, "test archive"),
        (args.checkpoint, "checkpoint"),
        (args.config, "configuration"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    digests = _input_digests(args, output)
    header = _archive_header(args.test_data)
    config = _load_config(args.config)
    model, device, model_details = _load_model(
        config, args.checkpoint, args.device, args.expected_parameters
    )
    warmup_seconds = _warm_up_model(model, device, 881, 801, iterations=1)
    hardware, software = _system_manifests(torch)
    source_provenance = _execution_fingerprint(args, hardware, software)
    write_json(output / "hardware.json", hardware)
    write_json(output / "software.json", software)

    command = [sys.executable, "-m", "benchmarks.kerr_publication", *sys.argv[1:]]
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command,
        "repository_root": str(REPOSITORY_ROOT),
        "test_archive": str(args.test_data.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()),
        "input_digests": digests,
        "archive_metadata": header["metadata"],
        "archive_checks": header["checks"],
        "model": model_details,
        "source_provenance": source_provenance,
        "validation_forward_seconds": warmup_seconds,
        "fixed_settings": {
            "ell": 4,
            "m": 2,
            "batch_size": 1,
            "inference_dtype": "float32",
            "interpolation": "precomputed quintic B-spline matrix",
            "timing_clock": "time.perf_counter_ns",
            "cuda_synchronisation": True,
            "disk_io_in_latency": False,
            "training_invoked": False,
            "qnm_evaluation_invoked": False,
        },
    }
    write_json(output / "manifest.json", manifest)
    print(
        f"Validation passed: test n={header['parameters_stored'].shape[0]}, "
        f"model parameters={model_details['parameter_count']:,}, device={device}.",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def _accuracy(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate the checkpoint on all 128 stored test fields without new solves."""
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    _input_digests(args, args.output)
    header = _archive_header(args.test_data)
    config = _load_config(args.config)
    model, device, model_details = _load_model(
        config, args.checkpoint, args.device, args.expected_parameters
    )
    matrices, matrix_seconds = _build_interpolation_matrices(header)
    warmup_seconds = _warm_up_model(model, device, 881, 801, args.warmup_iterations)

    split = header["split"]
    print("Loading only N=101 and N=801 fields from the test archive...", flush=True)
    with np.load(args.test_data, allow_pickle=True) as archive:
        prior_re_all = np.asarray(archive[f"{split}_psi_k8_re"], dtype=np.float32)
        prior_im_all = np.asarray(archive[f"{split}_psi_k8_im"], dtype=np.float32)
        reference_re_all = np.asarray(archive[f"{split}_psi_fine_re"], dtype=np.float32)
        reference_im_all = np.asarray(archive[f"{split}_psi_fine_im"], dtype=np.float32)
    expected_shapes = {
        "prior_re": (128, 881, 101),
        "prior_im": (128, 881, 101),
        "reference_re": (128, 881, 801),
        "reference_im": (128, 881, 801),
    }
    observed_shapes = {
        "prior_re": prior_re_all.shape,
        "prior_im": prior_im_all.shape,
        "reference_re": reference_re_all.shape,
        "reference_im": reference_im_all.shape,
    }
    if observed_shapes != expected_shapes:
        raise ValueError(f"test field shapes differ from the reported corpus: {observed_shapes}")

    n = prior_re_all.shape[0]
    corrected_waveform_re = np.empty((n, 881), dtype=np.float32)
    corrected_waveform_im = np.empty((n, 881), dtype=np.float32)
    reference_waveform_re = np.empty((n, 881), dtype=np.float32)
    reference_waveform_im = np.empty((n, 881), dtype=np.float32)
    rows: list[dict[str, Any]] = []
    scri = int(header["scri"][1])
    for index in range(n):
        if not (
            np.all(np.isfinite(prior_re_all[index]))
            and np.all(np.isfinite(prior_im_all[index]))
            and np.all(np.isfinite(reference_re_all[index]))
            and np.all(np.isfinite(reference_im_all[index]))
        ):
            raise FloatingPointError(f"non-finite stored field at test index {index}")
        result = _correct_prior(
            coarse_field=prior_re_all[index].astype(np.float64)
            + 1j * prior_im_all[index].astype(np.float64),
            interpolation_matrix=matrices[8],
            spin=float(header["parameters_stored"][index, 0]),
            model=model,
            device=device,
            measure=False,
            scri_index=scri,
        )
        reference_re = reference_re_all[index]
        reference_im = reference_im_all[index]
        field_error = relative_l2_complex(
            result["corrected_re"],
            result["corrected_im"],
            reference_re,
            reference_im,
        )
        corrected_waveform_re[index] = result["corrected_re"][:, scri]
        corrected_waveform_im[index] = result["corrected_im"][:, scri]
        reference_waveform_re[index] = reference_re[:, scri]
        reference_waveform_im[index] = reference_im[:, scri]
        waveform_error = relative_l2_complex(
            corrected_waveform_re[index],
            corrected_waveform_im[index],
            reference_waveform_re[index],
            reference_waveform_im[index],
        )
        parameters = header["parameters_stored"][index]
        rows.append(
            {
                "test_index": index,
                "a_over_M": float(parameters[0]),
                "r0_over_M": float(parameters[1]),
                "width_over_M": float(parameters[2]),
                "field_relative_l2": field_error,
                "waveform_relative_l2": waveform_error,
            }
        )
        if (index + 1) % 8 == 0 or index + 1 == n:
            print(f"Accuracy: {index + 1}/{n} test samples", flush=True)

    field_values = [float(row["field_relative_l2"]) for row in rows]
    waveform_values = [float(row["waveform_relative_l2"]) for row in rows]
    observed_median = float(np.median(field_values))
    median_difference = observed_median - args.expected_field_median
    reproduced = abs(median_difference) <= args.accuracy_atol
    accuracy = {
        "protocol_version": PROTOCOL_VERSION,
        "n_test": n,
        "model": model_details,
        "field_relative_l2": finite_summary(field_values),
        "waveform_relative_l2": finite_summary(waveform_values),
        "waveform_median_bootstrap_95": bootstrap_interval(
            waveform_values,
            statistic="median",
            confidence=0.95,
            draws=args.bootstrap_draws,
            seed=args.seed,
        ),
        "reported_field_median": args.expected_field_median,
        "observed_minus_reported_field_median": median_difference,
        "accuracy_tolerance_absolute": args.accuracy_atol,
        "reported_accuracy_reproduced": reproduced,
        "one_time_setup_s": {
            "interpolation_matrix_construction": matrix_seconds,
            "model_warmup": warmup_seconds,
        },
        "waveform_definition": {
            "grid_index": scri,
            "time_interval": [float(header["tau"][0]), float(header["tau"][-1])],
            "time_step": float(header["tau"][1] - header["tau"][0]),
            "alignment": "none",
            "metric": "relative complex L2 over the complete stored interval",
        },
    }
    _write_csv(args.output / "accuracy_per_sample.csv", rows)
    _atomic_npz(
        args.output / "waveforms.npz",
        tau=header["tau"],
        parameters=header["parameters_stored"],
        test_indices=np.arange(n, dtype=np.int64),
        corrected_re=corrected_waveform_re,
        corrected_im=corrected_waveform_im,
        reference_re=reference_waveform_re,
        reference_im=reference_waveform_im,
    )
    write_json(args.output / "accuracy.json", accuracy)
    if not reproduced:
        raise RuntimeError(
            "checkpoint failed the published-accuracy integrity check: "
            f"median={observed_median:.10g}, expected={args.expected_field_median:.10g}, "
            f"absolute tolerance={args.accuracy_atol:.3g}"
        )
    print(
        "Accuracy reproduced: median field relative L2 "
        f"{100.0 * observed_median:.4f}%; median waveform relative L2 "
        f"{100.0 * float(np.median(waveform_values)):.4f}%.",
        flush=True,
    )
    del model, prior_re_all, prior_im_all, reference_re_all, reference_im_all
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return accuracy


def _set_reported_mode() -> Any:
    """Set and assert the reported ``(ell,m)=(4,2)`` live-solver sector."""
    import kerr.src.kerr_dataset as kd

    kd.ELL = 4
    kd.MM = 2
    if (kd.ELL, kd.MM) != (4, 2):
        raise RuntimeError("failed to configure the live solver for (ell,m)=(4,2)")
    return kd


def _warm_solver(spin: float) -> float:
    """Initialise the cached ``(4,2,0)`` QNM sequence outside measured regions."""
    from kerr.src.qnm_kerr_reference import kerr_qnm

    _, elapsed = _timed(lambda: kerr_qnm(float(spin), ell=4, m=2, n=0))
    return elapsed


def _live_evolution(
    *,
    parameters: np.ndarray,
    N: int,
    order: int,
    expected_tau: np.ndarray,
    expected_sigma: np.ndarray,
) -> dict[str, Any]:
    """Run and time one complete live Teukolsky field evolution."""
    kd = _set_reported_mode()
    spin, r0, width = (float(value) for value in parameters)
    start = time.perf_counter_ns()
    tau, field, operator, info = kd.evolve_full_field(
        spin,
        N,
        r0,
        width,
        t_store=220.0,
        dt_store=0.25,
        order=order,
    )
    elapsed = (time.perf_counter_ns() - start) * 1.0e-9
    if (kd.ELL, kd.MM) != (4, 2):
        raise RuntimeError("live solver mode changed during the benchmark")
    if field.shape != (881, N) or not bool(info["finite"]):
        raise FloatingPointError(f"invalid live N={N} field with shape {field.shape}")
    if not np.array_equal(tau, expected_tau):
        raise ValueError(f"live N={N} time axis differs from the test corpus")
    if not np.allclose(operator.sigma, expected_sigma, rtol=0.0, atol=1.0e-14):
        raise ValueError(f"live N={N} radial grid differs from the test corpus")
    if int(info["scri_idx"]) != 0:
        # This is not used as the extraction index, which is read from the
        # archive, but a changed solver boundary convention must be visible.
        raise ValueError(f"unexpected live N={N} scri index: {info['scri_idx']}")
    return {
        "tau": tau,
        "field": field,
        "elapsed_s": elapsed,
        "info": {
            "N": int(info["N"]),
            "order": int(order),
            "dt": float(info["dt"]),
            "n_steps": int(info["n_steps"]),
            "record_every": int(info["record_every"]),
            "scri_idx": int(info["scri_idx"]),
            "rk_stages": 4,
            "rk_stage_point_updates": int(4 * N * int(info["n_steps"])),
        },
    }


def _solver_archive_consistency(
    args: argparse.Namespace,
    header: dict[str, Any],
    test_index: int,
) -> dict[str, Any]:
    """Compare one excluded warm-up evolution per grid with the archived fields."""
    split = header["split"]
    grid_key = {101: 8, 201: 4, 401: 2, 801: 1}
    grid_results: dict[str, Any] = {}
    total_seconds = 0.0
    for name, specification in GRID_SPECS.items():
        N = int(specification["N"])
        key = grid_key[N]
        tag = str(specification["archive_tag"])
        live = _live_evolution(
            parameters=header["parameters_exact"][test_index],
            N=N,
            order=int(specification["order"]),
            expected_tau=header["tau"],
            expected_sigma=header["sigma"][key],
        )
        with np.load(args.test_data, allow_pickle=True) as archive:
            stored_re = np.asarray(
                archive[f"{split}_psi_{tag}_re"][test_index], dtype=np.float32
            )
            stored_im = np.asarray(
                archive[f"{split}_psi_{tag}_im"][test_index], dtype=np.float32
            )
        error = relative_l2_complex(
            live["field"].real,
            live["field"].imag,
            stored_re,
            stored_im,
        )
        passed = error <= args.solver_consistency_atol
        grid_results[name] = {
            "N": N,
            "order": int(specification["order"]),
            "relative_l2": error,
            "excluded_warmup_seconds": live["elapsed_s"],
            "passed": passed,
        }
        total_seconds += float(live["elapsed_s"])
        del live, stored_re, stored_im
        gc.collect()
        if not passed:
            raise RuntimeError(
                f"live N={N} solver does not reproduce its archived field: "
                f"relative L2={error:.3g}, tolerance={args.solver_consistency_atol:.3g}"
            )
    result = {
        "test_index": int(test_index),
        "absolute_tolerance": args.solver_consistency_atol,
        "passed": all(bool(value["passed"]) for value in grid_results.values()),
        "excluded_warmup_seconds_total": total_seconds,
        "parameters_exact": [float(value) for value in header["parameters_exact"][test_index]],
        "grids": grid_results,
    }
    return result


def _nested_value(record: dict[str, Any], key: str) -> float:
    """Read one dot-separated numeric value from a raw timing record."""
    value: Any = record
    for part in key.split("."):
        value = value[part]
    return float(value)


def _robust_relative_dispersion(values: Sequence[float]) -> float:
    """Return the normal-consistent median absolute deviation divided by the median."""
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    if abs(median) < 1.0e-30:
        return float("inf")
    mad = float(np.median(np.abs(array - median)))
    return 1.4826 * mad / abs(median)


def _protocol_signature(
    digests: dict[str, str],
    selection: Sequence[int],
    args: argparse.Namespace,
    execution_fingerprint: dict[str, Any],
) -> str:
    """Hash settings that must match before raw timing records may be resumed."""
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "digests": digests,
        "selection": list(selection),
        "base_repetitions": args.repetitions,
        "maximum_repetitions": args.maximum_repetitions,
        "noise_threshold": args.noise_threshold,
        "seed": args.seed,
        "warmup_iterations": args.warmup_iterations,
        "solver_consistency_atol": args.solver_consistency_atol,
        "live_accuracy_atol": args.live_accuracy_atol,
        "device": args.device,
        "ell": 4,
        "m": 2,
        "grids": GRID_SPECS,
        "execution_fingerprint": execution_fingerprint,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _critical_source_files(config: Path) -> dict[str, Path]:
    """Return the active model and solver sources that determine benchmark results."""
    candidates = {
        "benchmark_entrypoint": Path(__file__).with_name("__main__.py"),
        "benchmark_runner": Path(__file__),
        "benchmark_protocol": Path(__file__).with_name("protocol.py"),
        "result_serialization": (
            REPOSITORY_ROOT / "src" / "qnm_ringdown" / "serialization.py"
        ),
        "model_config": config,
        "kerr_dataset": REPOSITORY_ROOT / "kerr" / "src" / "kerr_dataset.py",
        "hybrid_data_pipe": REPOSITORY_ROOT / "kerr" / "src" / "hybrid_data_pipe.py",
        "hybrid_fno": REPOSITORY_ROOT / "kerr" / "src" / "hybrid_fno.py",
        "kerr_solver_helpers": (
            REPOSITORY_ROOT / "kerr" / "scripts" / "kv3_qnm.py"
        ),
        "teukolsky_operator": (
            REPOSITORY_ROOT / "kerr" / "src" / "teukolsky_minimal_gauge.py"
        ),
        "spheroidal_separation": REPOSITORY_ROOT / "kerr" / "src" / "spheroidal.py",
        "imported_waveform_extractor": (
            REPOSITORY_ROOT / "kerr" / "src" / "extractor_m4.py"
        ),
        "rk4": REPOSITORY_ROOT / "kerr" / "src" / "mol_rk4.py",
        "finite_difference_stencils": REPOSITORY_ROOT / "kerr" / "src" / "fd_stencils.py",
        "dissipation": REPOSITORY_ROOT / "kerr" / "src" / "dissipation.py",
        "qnm_reference_wrapper": (
            REPOSITORY_ROOT / "kerr" / "src" / "qnm_kerr_reference.py"
        ),
        "slurm_publication": (
            REPOSITORY_ROOT / "benchmarks" / "kerr_publication" / "slurm" / "publication.sbatch"
        ),
        "slurm_environment": (
            REPOSITORY_ROOT / "benchmarks" / "kerr_publication" / "slurm" / "common.sh"
        ),
    }
    repository = REPOSITORY_ROOT.resolve()
    resolved: dict[str, Path] = {}
    for name, candidate in candidates.items():
        path = candidate.resolve()
        if not path.is_relative_to(repository):
            raise ValueError(f"critical source lies outside the repository: {path}")
        resolved[name] = path
    return resolved


def _execution_fingerprint(
    args: argparse.Namespace, hardware: dict[str, Any], software: dict[str, Any]
) -> dict[str, Any]:
    """Bind resumable timing records to one allocation and exact code state."""
    critical_files = _critical_source_files(args.config)
    missing = [str(path) for path in critical_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"critical benchmark source files are missing: {missing}")
    critical_file_records = {
        name: {
            "path": path.relative_to(REPOSITORY_ROOT.resolve()).as_posix(),
            "sha256": _sha256(path),
        }
        for name, path in critical_files.items()
    }
    return {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_account": os.environ.get("SLURM_JOB_ACCOUNT"),
        "cpu_model": hardware.get("cpu_model"),
        "gpu": hardware.get("gpu"),
        "python": software.get("python"),
        "packages": software.get("packages"),
        "pip_freeze": software.get("pip_freeze"),
        "cuda_runtime": software.get("cuda_runtime"),
        "cudnn": software.get("cudnn"),
        "git_commit": software.get("git_commit"),
        "git_status_porcelain": software.get("git_status_porcelain"),
        "critical_files": critical_file_records,
    }


def _raw_record_path(output: Path, test_index: int, repetition: int) -> Path:
    """Return the resumable raw-record path for one paired measurement."""
    return output / "raw" / f"timing_i{test_index:03d}_r{repetition:02d}.json"


def _read_raw_records(output: Path, signature: str) -> list[dict[str, Any]]:
    """Load completed records for the active benchmark signature."""
    records: list[dict[str, Any]] = []
    for path in sorted((output / "raw").glob("timing_i*_r*.json")):
        record = read_json(path)
        if record.get("protocol_signature") != signature:
            raise RuntimeError(
                f"raw record {path} belongs to a different protocol; use a new output directory"
            )
        records.append(record)
    return records


def _rewrite_jsonl(output: Path, records: Sequence[dict[str, Any]]) -> None:
    """Rebuild the portable JSON-lines record from atomic per-run files."""
    path = output / "timings.jsonl"
    temporary = path.with_suffix(path.suffix + ".tmp")
    ordered = sorted(records, key=lambda row: (int(row["test_index"]), int(row["repetition"])))
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in ordered:
            line = json.dumps(finite_json_value(record), sort_keys=True, allow_nan=False)
            handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _spin_bin_index(spin: float) -> int:
    """Return the paper spin-bin index for one parameter value."""
    for index, (lower, upper) in enumerate(zip(SPIN_BINS[:-1], SPIN_BINS[1:], strict=True)):
        if lower <= spin < upper or (index == len(SPIN_BINS) - 2 and spin <= upper):
            return index
    raise ValueError(f"spin {spin} lies outside the benchmark domain")


def _measure_pair(
    *,
    args: argparse.Namespace,
    header: dict[str, Any],
    matrices: dict[int, np.ndarray],
    model: Any,
    device: Any,
    test_index: int,
    repetition: int,
    position: int,
    signature: str,
    execution_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """Measure all live pipelines once for one test configuration."""
    parameters = header["parameters_exact"][test_index]
    grid_key = {101: 8, 201: 4, 401: 2, 801: 1}
    stage_names = ["hybrid", "rung_201", "rung_401", "reference"]
    offset = (repetition + position) % len(stage_names)
    execution_order = stage_names[offset:] + stage_names[:offset]
    live: dict[str, dict[str, Any]] = {}
    correction: dict[str, Any] | None = None
    reference_extraction_s = 0.0

    for stage in execution_order:
        if stage == "hybrid":
            evolution = _live_evolution(
                parameters=parameters,
                N=101,
                order=2,
                expected_tau=header["tau"],
                expected_sigma=header["sigma"][8],
            )
            correction = _correct_prior(
                coarse_field=evolution["field"],
                interpolation_matrix=matrices[8],
                spin=float(parameters[0]),
                model=model,
                device=device,
                measure=True,
                scri_index=int(header["scri"][1]),
            )
            live["prior"] = evolution
        elif stage == "reference":
            evolution = _live_evolution(
                parameters=parameters,
                N=801,
                order=4,
                expected_tau=header["tau"],
                expected_sigma=header["sigma"][1],
            )
            start = time.perf_counter_ns()
            scri_index = int(header["scri"][1])
            reference_waveform = evolution["field"][:, scri_index].copy()
            reference_extraction_s = (time.perf_counter_ns() - start) * 1.0e-9
            evolution["waveform"] = reference_waveform
            live["reference"] = evolution
        else:
            N = 201 if stage == "rung_201" else 401
            order = 4
            evolution = _live_evolution(
                parameters=parameters,
                N=N,
                order=order,
                expected_tau=header["tau"],
                expected_sigma=header["sigma"][grid_key[N]],
            )
            live[stage] = evolution

    if correction is None or set(live) != {"prior", "rung_201", "rung_401", "reference"}:
        raise RuntimeError("incomplete paired timing measurement")

    start = time.perf_counter_ns()
    up201_re = _upsample(
        matrices[4], live["rung_201"]["field"].real.astype(np.float32)
    )
    up201_im = _upsample(
        matrices[4], live["rung_201"]["field"].imag.astype(np.float32)
    )
    up401_re = _upsample(
        matrices[2], live["rung_401"]["field"].real.astype(np.float32)
    )
    up401_im = _upsample(
        matrices[2], live["rung_401"]["field"].imag.astype(np.float32)
    )
    pair_interpolation_s = (time.perf_counter_ns() - start) * 1.0e-9

    start = time.perf_counter_ns()
    richardson_target_re, richardson_target_im = _construct_richardson_target(
        up201_re=up201_re,
        up201_im=up201_im,
        up401_re=up401_re,
        up401_im=up401_im,
        prior_re=correction["prior_re"],
        prior_im=correction["prior_im"],
    )
    richardson_algebra_s = (time.perf_counter_ns() - start) * 1.0e-9

    start = time.perf_counter_ns()
    direct_target_re = live["reference"]["field"].real.astype(np.float32) - correction["prior_re"]
    direct_target_im = live["reference"]["field"].imag.astype(np.float32) - correction["prior_im"]
    direct_target_algebra_s = (time.perf_counter_ns() - start) * 1.0e-9
    # Use all target arrays so an optimiser cannot elide their construction.
    if not all(
        np.all(np.isfinite(array))
        for array in (
            richardson_target_re,
            richardson_target_im,
            direct_target_re,
            direct_target_im,
        )
    ):
        raise FloatingPointError("non-finite live target construction")

    components = correction["components_s"]
    hybrid_total_s = live["prior"]["elapsed_s"] + components["post_solver_total"]
    reference_total_s = live["reference"]["elapsed_s"] + reference_extraction_s
    common_prior_preparation_s = components["interpolation"] + components["input_construction"]
    richardson_target_only_s = (
        live["rung_201"]["elapsed_s"]
        + live["rung_401"]["elapsed_s"]
        + pair_interpolation_s
        + richardson_algebra_s
    )
    richardson_example_s = (
        live["prior"]["elapsed_s"] + common_prior_preparation_s + richardson_target_only_s
    )
    direct_example_s = (
        live["prior"]["elapsed_s"]
        + common_prior_preparation_s
        + live["reference"]["elapsed_s"]
        + direct_target_algebra_s
    )
    field_error = relative_l2_complex(
        correction["corrected_re"],
        correction["corrected_im"],
        live["reference"]["field"].real,
        live["reference"]["field"].imag,
    )
    waveform_error = relative_l2_complex(
        correction["waveform_re"],
        correction["waveform_im"],
        live["reference"]["waveform"].real,
        live["reference"]["waveform"].imag,
    )
    updates = {
        name: int(live[name]["info"]["rk_stage_point_updates"])
        for name in ("prior", "rung_201", "rung_401", "reference")
    }
    record = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_signature": signature,
        "execution_fingerprint": execution_fingerprint,
        "test_index": int(test_index),
        "repetition": int(repetition),
        "spin_bin": _spin_bin_index(float(parameters[0])),
        "parameters_exact": [float(value) for value in parameters],
        "execution_order": execution_order,
        "solver": {
            name: {"elapsed_s": float(live[name]["elapsed_s"]), **live[name]["info"]}
            for name in ("prior", "rung_201", "rung_401", "reference")
        },
        "hybrid_components_s": components,
        "reference_waveform_extraction_s": reference_extraction_s,
        "target_components_s": {
            "pair_interpolation": pair_interpolation_s,
            "richardson_algebra_and_prior_subtraction": richardson_algebra_s,
            "direct_target_algebra": direct_target_algebra_s,
        },
        "end_to_end_s": {
            "hybrid": hybrid_total_s,
            "reference": reference_total_s,
            "richardson_target_only": richardson_target_only_s,
            "richardson_training_example": richardson_example_s,
            "direct_fine_training_example": direct_example_s,
        },
        "paired_ratios": {
            "hybrid_speedup": reference_total_s / hybrid_total_s,
            "solver_101_over_801": live["prior"]["elapsed_s"]
            / live["reference"]["elapsed_s"],
            "solver_201_plus_401_over_801": (
                live["rung_201"]["elapsed_s"] + live["rung_401"]["elapsed_s"]
            )
            / live["reference"]["elapsed_s"],
            "solver_101_plus_201_plus_401_over_801": (
                live["prior"]["elapsed_s"]
                + live["rung_201"]["elapsed_s"]
                + live["rung_401"]["elapsed_s"]
            )
            / live["reference"]["elapsed_s"],
            "direct_over_richardson_training_example": direct_example_s / richardson_example_s,
        },
        "rk_stage_point_updates": updates,
        "point_update_ratios": {
            "prior_over_reference": updates["prior"] / updates["reference"],
            "rungs_over_reference": (updates["rung_201"] + updates["rung_401"])
            / updates["reference"],
            "prior_and_rungs_over_reference": (
                updates["prior"] + updates["rung_201"] + updates["rung_401"]
            )
            / updates["reference"],
        },
        "live_accuracy": {
            "field_relative_l2": field_error,
            "waveform_relative_l2": waveform_error,
        },
        "gpu_memory": correction["gpu_memory"],
        "host_peak_rss_mb_after_record": _rss_peak_mb(),
    }
    if repetition == 0:
        _atomic_npz(
            args.output / "live_waveforms" / f"test_i{test_index:03d}.npz",
            tau=header["tau"],
            parameters_exact=np.asarray(parameters, dtype=np.float64),
            corrected_re=correction["waveform_re"],
            corrected_im=correction["waveform_im"],
            reference_re=live["reference"]["waveform"].real.astype(np.float32),
            reference_im=live["reference"]["waveform"].imag.astype(np.float32),
        )
    del live, correction
    gc.collect()
    return record


def _selection_payload(
    header: dict[str, Any], indices: Sequence[int], args: argparse.Namespace
) -> dict[str, Any]:
    """Describe the parameter-only rule and its resolved timing configurations."""
    cases = []
    for position, index in enumerate(indices):
        exact = header["parameters_exact"][index]
        stored = header["parameters_stored"][index]
        cases.append(
            {
                "position": position,
                "test_index": int(index),
                "spin_bin": _spin_bin_index(float(exact[0])),
                "parameters_exact": [float(value) for value in exact],
                "parameters_stored_float32": [float(value) for value in stored],
            }
        )
    return {
        "rule": (
            "Within each paper spin bin, sort by spin and select the order statistics "
            "nearest the equally spaced mid-quantiles."
        ),
        "spin_bins": list(SPIN_BINS),
        "requested_count": args.timing_samples,
        "resolved_indices": [int(index) for index in indices],
        "selection_uses_runtime": False,
        "cases": cases,
    }


def _case_execution_order(
    header: dict[str, Any], indices: Sequence[int], repetition: int, seed: int
) -> list[int]:
    """Interleave spin bins in a fixed pre-timing order for one repetition."""
    groups: dict[int, list[int]] = {index: [] for index in range(len(SPIN_BINS) - 1)}
    for index in indices:
        spin = float(header["parameters_stored"][index, 0])
        groups[_spin_bin_index(spin)].append(int(index))
    rng = np.random.default_rng(seed + repetition)
    for group in groups.values():
        rng.shuffle(group)
    bin_order = list(range(len(groups)))
    rng.shuffle(bin_order)
    ordered: list[int] = []
    for rank in range(max(len(group) for group in groups.values())):
        for spin_bin in bin_order:
            if rank < len(groups[spin_bin]):
                ordered.append(groups[spin_bin][rank])
    if sorted(ordered) != sorted(int(index) for index in indices):
        raise RuntimeError(
            "case execution order does not contain the selected indices exactly once"
        )
    return ordered


def _summarise_timing_records(
    records: Sequence[dict[str, Any]],
    selection: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Aggregate repetitions at the sample level and bootstrap across samples."""
    if not records:
        raise ValueError("no raw timing records were produced")
    keys = {
        "hybrid_end_to_end_s": "end_to_end_s.hybrid",
        "reference_end_to_end_s": "end_to_end_s.reference",
        "solver_101_s": "solver.prior.elapsed_s",
        "solver_201_s": "solver.rung_201.elapsed_s",
        "solver_401_s": "solver.rung_401.elapsed_s",
        "solver_801_s": "solver.reference.elapsed_s",
        "interpolation_s": "hybrid_components_s.interpolation",
        "input_construction_s": "hybrid_components_s.input_construction",
        "host_to_device_s": "hybrid_components_s.host_to_device",
        "hfno_s": "hybrid_components_s.hfno",
        "device_to_host_s": "hybrid_components_s.device_to_host",
        "reconstruction_s": "hybrid_components_s.reconstruction",
        "hybrid_waveform_extraction_s": "hybrid_components_s.waveform_extraction",
        "reference_waveform_extraction_s": "reference_waveform_extraction_s",
        "richardson_target_only_s": "end_to_end_s.richardson_target_only",
        "richardson_training_example_s": "end_to_end_s.richardson_training_example",
        "direct_fine_training_example_s": "end_to_end_s.direct_fine_training_example",
        "solver_101_over_801": "paired_ratios.solver_101_over_801",
        "solver_201_plus_401_over_801": "paired_ratios.solver_201_plus_401_over_801",
        "solver_101_plus_201_plus_401_over_801": (
            "paired_ratios.solver_101_plus_201_plus_401_over_801"
        ),
        "direct_over_richardson_training_example": (
            "paired_ratios.direct_over_richardson_training_example"
        ),
        "point_updates_101_over_801": "point_update_ratios.prior_over_reference",
        "point_updates_201_plus_401_over_801": "point_update_ratios.rungs_over_reference",
        "point_updates_101_plus_201_plus_401_over_801": (
            "point_update_ratios.prior_and_rungs_over_reference"
        ),
        "live_field_relative_l2": "live_accuracy.field_relative_l2",
        "live_waveform_relative_l2": "live_accuracy.waveform_relative_l2",
    }
    sample_medians = {name: median_by_sample(records, key) for name, key in keys.items()}
    sample_medians["solver_101_over_801"] = {
        index: sample_medians["solver_101_s"][index]
        / sample_medians["solver_801_s"][index]
        for index in sample_medians["solver_101_s"]
    }
    sample_medians["solver_201_plus_401_over_801"] = {
        index: (
            sample_medians["solver_201_s"][index]
            + sample_medians["solver_401_s"][index]
        )
        / sample_medians["solver_801_s"][index]
        for index in sample_medians["solver_201_s"]
    }
    sample_medians["solver_101_plus_201_plus_401_over_801"] = {
        index: (
            sample_medians["solver_101_s"][index]
            + sample_medians["solver_201_s"][index]
            + sample_medians["solver_401_s"][index]
        )
        / sample_medians["solver_801_s"][index]
        for index in sample_medians["solver_101_s"]
    }
    sample_medians["direct_over_richardson_training_example"] = {
        index: sample_medians["direct_fine_training_example_s"][index]
        / sample_medians["richardson_training_example_s"][index]
        for index in sample_medians["direct_fine_training_example_s"]
    }
    hybrid_by_sample = sample_medians["hybrid_end_to_end_s"]
    reference_by_sample = sample_medians["reference_end_to_end_s"]
    indices = [int(case["test_index"]) for case in selection["cases"]]
    speedups = {
        index: reference_by_sample[index] / hybrid_by_sample[index] for index in indices
    }
    strata = [int(case["spin_bin"]) for case in selection["cases"]]
    speedup_values = [speedups[index] for index in indices]

    records_by_sample: dict[int, list[dict[str, Any]]] = {index: [] for index in indices}
    for record in records:
        records_by_sample[int(record["test_index"])].append(record)
    noise: dict[int, dict[str, Any]] = {}
    per_sample_rows: list[dict[str, Any]] = []
    for case in selection["cases"]:
        index = int(case["test_index"])
        sample_records = records_by_sample[index]
        hybrid_dispersion = _robust_relative_dispersion(
            [_nested_value(record, "end_to_end_s.hybrid") for record in sample_records]
        )
        reference_dispersion = _robust_relative_dispersion(
            [_nested_value(record, "end_to_end_s.reference") for record in sample_records]
        )
        unstable = max(hybrid_dispersion, reference_dispersion) > args.noise_threshold
        noise[index] = {
            "repetitions": len(sample_records),
            "hybrid_robust_relative_dispersion": hybrid_dispersion,
            "reference_robust_relative_dispersion": reference_dispersion,
            "unstable_after_final_repetition": unstable,
        }
        row: dict[str, Any] = {
            "test_index": index,
            "spin_bin": int(case["spin_bin"]),
            "a_over_M": float(case["parameters_exact"][0]),
            "r0_over_M": float(case["parameters_exact"][1]),
            "width_over_M": float(case["parameters_exact"][2]),
            "repetitions": len(sample_records),
            "hybrid_end_to_end_median_s": hybrid_by_sample[index],
            "reference_end_to_end_median_s": reference_by_sample[index],
            "paired_speedup": speedups[index],
            "unstable": unstable,
        }
        for name in (
            "solver_101_s",
            "solver_201_s",
            "solver_401_s",
            "solver_801_s",
            "richardson_training_example_s",
            "direct_fine_training_example_s",
        ):
            row[f"{name.removesuffix('_s')}_median_s"] = sample_medians[name][index]
        per_sample_rows.append(row)

    archive_accuracy_path = args.output / "accuracy_per_sample.csv"
    if not archive_accuracy_path.is_file():
        raise FileNotFoundError(
            "accuracy_per_sample.csv is required to verify the live timing fields"
        )
    with archive_accuracy_path.open(encoding="utf-8", newline="") as handle:
        archive_rows = {
            int(row["test_index"]): row for row in csv.DictReader(handle)
        }
    consistency_rows = []
    for index in indices:
        if index not in archive_rows:
            raise ValueError(f"accuracy table is missing timing test index {index}")
        field_difference = abs(
            sample_medians["live_field_relative_l2"][index]
            - float(archive_rows[index]["field_relative_l2"])
        )
        waveform_difference = abs(
            sample_medians["live_waveform_relative_l2"][index]
            - float(archive_rows[index]["waveform_relative_l2"])
        )
        consistency_rows.append(
            {
                "test_index": index,
                "field_error_absolute_difference": field_difference,
                "waveform_error_absolute_difference": waveform_difference,
            }
        )
    maximum_live_difference = max(
        max(row["field_error_absolute_difference"], row["waveform_error_absolute_difference"])
        for row in consistency_rows
    )
    if maximum_live_difference > args.live_accuracy_atol:
        raise RuntimeError(
            "live timing fields do not reproduce the archived selected-sample errors: "
            f"maximum absolute difference={maximum_live_difference:.3g}, "
            f"tolerance={args.live_accuracy_atol:.3g}"
        )

    metric_summaries = {
        name: finite_summary([per_sample[index] for index in indices])
        for name, per_sample in sample_medians.items()
    }
    timing = {
        "protocol_version": PROTOCOL_VERSION,
        "n_configurations": len(indices),
        "n_raw_records": len(records),
        "aggregation": (
            "Median over repetitions for each configuration, followed by summaries across "
            "configurations; repetitions are not treated as independent samples."
        ),
        "latency": metric_summaries,
        "paired_speedup": finite_summary(speedup_values),
        "paired_speedup_stratified_bootstrap_95": stratified_bootstrap_interval(
            speedup_values,
            strata,
            statistic="median",
            confidence=0.95,
            draws=args.bootstrap_draws,
            seed=args.seed,
        ),
        "noise_assessment": {
            "metric": "1.4826 * median absolute deviation / median",
            "adaptive_repeat_threshold": args.noise_threshold,
            "maximum_repetitions": args.maximum_repetitions,
            "samples": noise,
            "n_flagged_after_final_repetition": sum(
                int(value["unstable_after_final_repetition"]) for value in noise.values()
            ),
        },
        "live_accuracy_consistency": {
            "absolute_tolerance": args.live_accuracy_atol,
            "maximum_absolute_difference": maximum_live_difference,
            "passed": True,
            "per_sample": consistency_rows,
        },
        "timing_inclusions": {
            "hybrid": [
                "N=101 operator construction and evolution",
                "precomputed quintic interpolation application",
                "normalisation and four-channel input construction",
                "host-to-device transfer",
                "synchronised hFNO evaluation",
                "device-to-host transfer",
                "physical-field reconstruction",
                "waveform extraction",
            ],
            "reference": ["N=801 operator construction and evolution", "waveform extraction"],
        },
        "timing_exclusions": [
            "imports",
            "test-archive and checkpoint loading",
            "QNM-sequence warm-up",
            "interpolation-matrix construction",
            "model and post-solver pipeline warm-up",
            "accuracy evaluation",
            "disk writes",
        ],
    }
    _write_csv(args.output / "timing_per_sample.csv", per_sample_rows)
    return timing


def _timing(args: argparse.Namespace) -> dict[str, Any]:
    """Run paired live latency measurements on the fixed spin-stratified subset."""
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    digests = _input_digests(args, args.output)
    header = _archive_header(args.test_data)
    config = _load_config(args.config)
    model, device, model_details = _load_model(
        config, args.checkpoint, args.device, args.expected_parameters
    )
    hardware, software = _system_manifests(torch)
    if args.indices:
        indices = [int(index) for index in args.indices]
        if len(indices) != len(set(indices)) or any(index < 0 or index >= 128 for index in indices):
            raise ValueError("--indices must be unique test indices in [0, 127]")
        args.timing_samples = len(indices)
    else:
        indices = select_spin_stratified(header["parameters_stored"], args.timing_samples)
    selection = _selection_payload(header, indices, args)
    execution_fingerprint = _execution_fingerprint(args, hardware, software)
    signature = _protocol_signature(digests, indices, args, execution_fingerprint)
    selection["protocol_signature"] = signature
    selection["slurm_job_id"] = execution_fingerprint["slurm_job_id"]
    selection["hostname"] = execution_fingerprint["hostname"]
    execution_orders = {
        str(repetition): _case_execution_order(header, indices, repetition, args.seed)
        for repetition in range(args.maximum_repetitions)
    }
    selection["execution_rule"] = (
        "For each repetition, deterministically shuffle within spin bins and the bin order, "
        "then interleave bins; the seed is fixed before timing."
    )
    selection["execution_seed"] = args.seed
    selection["planned_execution_orders"] = execution_orders
    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records = _read_raw_records(args.output, signature)
    _rewrite_jsonl(args.output, records)
    write_json(args.output / "hardware.json", hardware)
    write_json(args.output / "software.json", software)
    write_json(args.output / "selection.json", selection)

    matrices, matrix_seconds = _build_interpolation_matrices(header)
    qnm_warmup_seconds = _warm_solver(float(header["parameters_exact"][indices[0], 0]))
    solver_consistency = _solver_archive_consistency(args, header, indices[0])
    model_warmup_seconds = _warm_up_model(
        model, device, 881, 801, args.warmup_iterations
    )
    pipeline_warmup, pipeline_warmup_seconds = _timed(
        lambda: _correct_prior(
            coarse_field=np.zeros((881, 101), dtype=np.complex128),
            interpolation_matrix=matrices[8],
            spin=float(header["parameters_exact"][indices[0], 0]),
            model=model,
            device=device,
            measure=False,
            scri_index=int(header["scri"][1]),
        )
    )
    del pipeline_warmup
    setup = {
        "protocol_signature": signature,
        "execution_fingerprint": execution_fingerprint,
        "model": model_details,
        "excluded_setup_s": {
            "interpolation_matrix_construction": matrix_seconds,
            "qnm_sequence_warmup": qnm_warmup_seconds,
            "solver_archive_consistency_evolutions": solver_consistency[
                "excluded_warmup_seconds_total"
            ],
            "model_warmup": model_warmup_seconds,
            "complete_post_solver_pipeline_warmup": pipeline_warmup_seconds,
        },
        "solver_archive_consistency": solver_consistency,
    }
    write_json(args.output / "timing_setup.json", setup)

    def measure_if_needed(test_index: int, repetition: int, position: int) -> None:
        """Measure and persist one pair unless it already exists in this allocation."""
        if any(
            int(record["test_index"]) == test_index
            and int(record["repetition"]) == repetition
            for record in records
        ):
            print(f"Resume: test {test_index}, repetition {repetition} already complete")
            return
        print(
            f"Timing test {test_index} (execution position {position + 1}), "
            f"repetition {repetition + 1}",
            flush=True,
        )
        record = _measure_pair(
            args=args,
            header=header,
            matrices=matrices,
            model=model,
            device=device,
            test_index=test_index,
            repetition=repetition,
            position=position,
            signature=signature,
            execution_fingerprint=execution_fingerprint,
        )
        write_json(_raw_record_path(args.output, test_index, repetition), record)
        records.append(record)
        _rewrite_jsonl(args.output, records)

    # Repeat-major execution prevents all measurements for one spin range from
    # being concentrated in one contiguous period of the several-hour job.
    for repetition in range(args.repetitions):
        for position, test_index in enumerate(execution_orders[str(repetition)]):
            measure_if_needed(test_index, repetition, position)

    noisy_indices: list[int] = []
    for test_index in indices:
        sample_records = [
            record
            for record in records
            if int(record["test_index"]) == test_index
            and int(record["repetition"]) < args.repetitions
        ]
        if len(sample_records) != args.repetitions:
            raise RuntimeError(f"test index {test_index} has incomplete base repetitions")
        base_hybrid = [
            _nested_value(record, "end_to_end_s.hybrid") for record in sample_records
        ]
        base_reference = [
            _nested_value(record, "end_to_end_s.reference") for record in sample_records
        ]
        if (
            max(
                _robust_relative_dispersion(base_hybrid),
                _robust_relative_dispersion(base_reference),
            )
            > args.noise_threshold
        ):
            noisy_indices.append(test_index)

    for repetition in range(args.repetitions, args.maximum_repetitions):
        noisy_order = [
            index
            for index in execution_orders[str(repetition)]
            if index in set(noisy_indices)
        ]
        for position, test_index in enumerate(noisy_order):
            print(
                f"Adaptive repeat for noisy test {test_index}: "
                f"repetition {repetition + 1}/{args.maximum_repetitions}",
                flush=True,
            )
            measure_if_needed(test_index, repetition, position)

    timing = _summarise_timing_records(records, selection, args)
    timing["setup"] = setup
    write_json(args.output / "timing.json", timing)
    print(
        f"Timing complete: median paired speedup "
        f"{timing['paired_speedup']['median']:.3f}x.",
        flush=True,
    )
    return timing


def _memory(args: argparse.Namespace) -> dict[str, Any]:
    """Run one isolated peak-memory probe for the selected live pipeline."""
    args.output.mkdir(parents=True, exist_ok=True)
    _input_digests(args, args.output)
    header = _archive_header(args.test_data)
    indices = (
        [int(index) for index in args.indices]
        if args.indices
        else select_spin_stratified(header["parameters_stored"], args.timing_samples)
    )
    test_index = indices[0]
    parameters = header["parameters_exact"][test_index]
    qnm_warmup_seconds = _warm_solver(float(parameters[0]))
    process_entry_rss = _rss_current_mb()
    started = time.perf_counter_ns()
    if args.memory_pipeline == "hybrid":
        import torch

        config = _load_config(args.config)
        model, device, model_details = _load_model(
            config, args.checkpoint, args.device, args.expected_parameters
        )
        matrices, matrix_seconds = _build_interpolation_matrices(header)
        model_warmup_seconds = _warm_up_model(
            model, device, 881, 801, args.warmup_iterations
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            _sync(torch, device)
            torch.cuda.reset_peak_memory_stats(device)
            model_resident_allocated = int(torch.cuda.memory_allocated(device))
            model_resident_reserved = int(torch.cuda.memory_reserved(device))
        else:
            model_resident_allocated = None
            model_resident_reserved = None
        pipeline_start_rss = _rss_current_mb()
        with _RSSSampler() as rss_sampler:
            evolution = _live_evolution(
                parameters=parameters,
                N=101,
                order=2,
                expected_tau=header["tau"],
                expected_sigma=header["sigma"][8],
            )
            correction = _correct_prior(
                coarse_field=evolution["field"],
                interpolation_matrix=matrices[8],
                spin=float(parameters[0]),
                model=model,
                device=device,
                measure=True,
                scri_index=int(header["scri"][1]),
            )
        pipeline_details = {
            "solver_s": evolution["elapsed_s"],
            "post_solver_s": correction["components_s"]["post_solver_total"],
            "model": model_details,
            "gpu": correction["gpu_memory"],
            "model_resident_allocated_bytes": model_resident_allocated,
            "model_resident_reserved_bytes": model_resident_reserved,
            "excluded_interpolation_matrix_construction_s": matrix_seconds,
            "excluded_model_warmup_s": model_warmup_seconds,
        }
        del model, evolution, correction
    else:
        pipeline_start_rss = _rss_current_mb()
        with _RSSSampler() as rss_sampler:
            evolution = _live_evolution(
                parameters=parameters,
                N=801,
                order=4,
                expected_tau=header["tau"],
                expected_sigma=header["sigma"][1],
            )
            start = time.perf_counter_ns()
            waveform = evolution["field"][:, int(header["scri"][1])].copy()
            extraction_s = (time.perf_counter_ns() - start) * 1.0e-9
            if not np.all(np.isfinite(waveform)):
                raise FloatingPointError("non-finite reference waveform in memory probe")
        pipeline_details = {
            "solver_s": evolution["elapsed_s"],
            "waveform_extraction_s": extraction_s,
            "gpu": None,
        }
        del evolution, waveform
    elapsed = (time.perf_counter_ns() - started) * 1.0e-9
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "pipeline_name": args.memory_pipeline,
        "test_index": int(test_index),
        "parameters_exact": [float(value) for value in parameters],
        "isolated_process": True,
        "host_rss_mb": {
            "current_after_common_setup": process_entry_rss,
            "current_before_live_pipeline": pipeline_start_rss,
            "sampled_peak_during_live_pipeline": rss_sampler.peak_mb,
            "whole_process_peak_including_initialisation": _rss_peak_mb(),
            "sampling_interval_seconds": rss_sampler.interval_seconds,
        },
        "measurements": pipeline_details,
        "probe_wall_s": elapsed,
        "excluded_qnm_warmup_s": qnm_warmup_seconds,
    }
    write_json(args.output / f"memory_{args.memory_pipeline}.json", result)
    print(
        f"{args.memory_pipeline.capitalize()} memory probe complete: "
        "sampled live-pipeline peak host RSS="
        f"{result['host_rss_mb']['sampled_peak_during_live_pipeline']} MB.",
        flush=True,
    )
    return result


def _summarise(args: argparse.Namespace) -> dict[str, Any]:
    """Combine completed stages into publication-ready JSON and CSV tables."""
    required = {
        "accuracy": args.output / "accuracy.json",
        "timing": args.output / "timing.json",
        "memory_hybrid": args.output / "memory_hybrid.json",
        "memory_reference": args.output / "memory_reference.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"cannot summarise an incomplete benchmark; missing: {missing}")
    payload = {name: read_json(path) for name, path in required.items()}
    accuracy = payload["accuracy"]
    timing = payload["timing"]
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "field_relative_l2": accuracy["field_relative_l2"],
        "waveform_relative_l2": accuracy["waveform_relative_l2"],
        "waveform_median_bootstrap_95": accuracy["waveform_median_bootstrap_95"],
        "reported_accuracy_reproduced": accuracy["reported_accuracy_reproduced"],
        "hybrid_end_to_end_s": timing["latency"]["hybrid_end_to_end_s"],
        "reference_end_to_end_s": timing["latency"]["reference_end_to_end_s"],
        "paired_speedup": timing["paired_speedup"],
        "paired_speedup_stratified_bootstrap_95": timing[
            "paired_speedup_stratified_bootstrap_95"
        ],
        "solver_wall_time_ratios": {
            "N101_over_N801": timing["latency"]["solver_101_over_801"],
            "N201_plus_N401_over_N801": timing["latency"][
                "solver_201_plus_401_over_801"
            ],
            "N101_plus_N201_plus_N401_over_N801": timing["latency"][
                "solver_101_plus_201_plus_401_over_801"
            ],
        },
        "target_construction": {
            "richardson_training_example_s": timing["latency"][
                "richardson_training_example_s"
            ],
            "direct_fine_training_example_s": timing["latency"][
                "direct_fine_training_example_s"
            ],
            "direct_over_richardson": timing["latency"][
                "direct_over_richardson_training_example"
            ],
        },
        "point_update_ratios": {
            "N101_over_N801": timing["latency"]["point_updates_101_over_801"],
            "N201_plus_N401_over_N801": timing["latency"][
                "point_updates_201_plus_401_over_801"
            ],
            "N101_plus_N201_plus_N401_over_N801": timing["latency"][
                "point_updates_101_plus_201_plus_401_over_801"
            ],
        },
        "memory": {
            "hybrid": payload["memory_hybrid"],
            "reference": payload["memory_reference"],
        },
        "noise_assessment": timing["noise_assessment"],
        "live_accuracy_consistency": timing["live_accuracy_consistency"],
        "selection_file": "selection.json",
        "raw_timing_file": "timings.jsonl",
        "accuracy_per_sample_file": "accuracy_per_sample.csv",
        "waveform_archive": "waveforms.npz",
    }
    write_json(args.output / "memory.json", summary["memory"])
    write_json(args.output / "summary.json", summary)

    flat_rows = [
        {
            "metric": "field_relative_l2_median",
            "value": summary["field_relative_l2"]["median"],
            "unit": "fraction",
        },
        {
            "metric": "waveform_relative_l2_median",
            "value": summary["waveform_relative_l2"]["median"],
            "unit": "fraction",
        },
        {
            "metric": "hybrid_end_to_end_median",
            "value": summary["hybrid_end_to_end_s"]["median"],
            "unit": "seconds",
        },
        {
            "metric": "reference_end_to_end_median",
            "value": summary["reference_end_to_end_s"]["median"],
            "unit": "seconds",
        },
        {
            "metric": "paired_speedup_median",
            "value": summary["paired_speedup"]["median"],
            "unit": "times",
        },
        {
            "metric": "N101_over_N801_solver_time_median",
            "value": summary["solver_wall_time_ratios"]["N101_over_N801"]["median"],
            "unit": "ratio",
        },
        {
            "metric": "direct_over_richardson_training_example_median",
            "value": summary["target_construction"]["direct_over_richardson"]["median"],
            "unit": "times",
        },
    ]
    _write_csv(args.output / "summary.csv", flat_rows)

    accuracy_cost_rows = [
        {
            "method": "hFNO-corrected field",
            "median_field_relative_l2": summary["field_relative_l2"]["median"],
            "median_wall_time_s": summary["hybrid_end_to_end_s"]["median"],
            "median_paired_speedup": summary["paired_speedup"]["median"],
        },
        {
            "method": "N=801 finite-difference reference",
            "median_field_relative_l2": 0.0,
            "median_wall_time_s": summary["reference_end_to_end_s"]["median"],
            "median_paired_speedup": 1.0,
        },
    ]
    _write_csv(args.output / "accuracy_cost.csv", accuracy_cost_rows)
    print(f"Publication summary written to {args.output / 'summary.json'}", flush=True)
    return summary


def _parser() -> argparse.ArgumentParser:
    """Construct the benchmark command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("validate", "accuracy", "timing", "memory", "summarise"),
        help="independent benchmark stage; the Slurm script runs all stages in order",
    )
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--timing-samples", type=int, default=16)
    parser.add_argument("--indices", type=int, nargs="+", default=None)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--maximum-repetitions", type=int, default=5)
    parser.add_argument("--noise-threshold", type=float, default=0.05)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--expected-parameters", type=int, default=EXPECTED_MODEL_PARAMETERS)
    parser.add_argument("--expected-field-median", type=float, default=EXPECTED_FIELD_MEDIAN)
    parser.add_argument("--accuracy-atol", type=float, default=5.0e-6)
    parser.add_argument("--solver-consistency-atol", type=float, default=1.0e-6)
    parser.add_argument("--live-accuracy-atol", type=float, default=1.0e-5)
    parser.add_argument("--allow-unverified-inputs", action="store_true")
    parser.add_argument("--recompute-hashes", action="store_true")
    parser.add_argument("--memory-pipeline", choices=("hybrid", "reference"), default="hybrid")
    return parser


def _validate_cli(args: argparse.Namespace) -> None:
    """Reject protocol settings that would make the statistical summary invalid."""
    if not 1 <= args.timing_samples <= 128:
        raise ValueError("--timing-samples must lie in [1, 128]")
    if args.repetitions < 3:
        raise ValueError("at least three timing repetitions are required")
    if args.maximum_repetitions < args.repetitions:
        raise ValueError("--maximum-repetitions cannot be smaller than --repetitions")
    if not 0.0 < args.noise_threshold < 1.0:
        raise ValueError("--noise-threshold must lie strictly between zero and one")
    if args.warmup_iterations < 1 or args.bootstrap_draws < 1:
        raise ValueError("warm-up iterations and bootstrap draws must be positive")
    if (
        args.accuracy_atol <= 0.0
        or args.solver_consistency_atol <= 0.0
        or args.live_accuracy_atol <= 0.0
    ):
        raise ValueError("accuracy tolerances must be positive")


def main() -> None:
    """Dispatch one benchmark stage."""
    args = _parser().parse_args()
    args.test_data = args.test_data.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    _validate_cli(args)
    dispatch = {
        "validate": _validate,
        "accuracy": _accuracy,
        "timing": _timing,
        "memory": _memory,
        "summarise": _summarise,
    }
    dispatch[args.stage](args)
