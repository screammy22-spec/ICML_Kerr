"""Record software, hardware, and version-control provenance for a run."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .serialization import write_json

RECORDED_PACKAGES = (
    "deepxde",
    "matplotlib",
    "neuraloperator",
    "numpy",
    "qnm",
    "scipy",
    "torch",
    "tqdm",
)


def _git(repo: Path, *arguments: str) -> str | None:
    """Return stripped output from a Git command, or ``None`` on failure."""
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _package_versions(packages: Iterable[str]) -> dict[str, str | None]:
    """Resolve installed versions for the requested distribution names."""
    resolved: dict[str, str | None] = {}
    for package in packages:
        try:
            resolved[package] = version(package)
        except PackageNotFoundError:
            resolved[package] = None
    return resolved


def _host_memory_bytes() -> int | None:
    """Return the host's physical memory in bytes, when available."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def capture_environment(repo: Path) -> dict[str, object]:
    """Collect code, platform, dependency, and accelerator provenance.

    Parameters
    ----------
    repo
        Repository whose Git revision and working-tree status are recorded.

    Notes
    -----
    Accelerator discovery is best-effort. If PyTorch or the CUDA runtime is
    unavailable, the returned mapping records the reason instead of failing the
    workflow.

    """
    accelerator: dict[str, object] = {}
    try:
        import torch

        devices = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": [properties.major, properties.minor],
                }
            )
        accelerator = {
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu_count": torch.cuda.device_count(),
            "gpus": devices,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "default_dtype": str(torch.get_default_dtype()),
        }
    except (ImportError, RuntimeError) as exc:
        accelerator = {"available": False, "reason": str(exc)}

    status = _git(repo, "status", "--porcelain")
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "branch", "--show-current"),
            "dirty": bool(status),
        },
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "host_memory_bytes": _host_memory_bytes(),
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "DDE_BACKEND",
                "MPLBACKEND",
                "PYTHONHASHSEED",
                "PYTORCH_CUDA_ALLOC_CONF",
            )
        },
        "packages": _package_versions(RECORDED_PACKAGES),
        "accelerator": accelerator,
    }


def write_environment(repo: Path, destination: Path) -> None:
    """Write :func:`capture_environment` output as deterministic JSON."""
    write_json(destination, capture_environment(repo))
