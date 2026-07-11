"""Orchestrate the reported Kerr radial-model hFNO experiment.

This module provides an explicit, reproducible interface to the numerical and
learning programs in ``kerr/`` without duplicating their physics or training
logic in a notebook. It supports three modes:

``reported``
    Load saved corpora and a checkpoint, verify the corpus, rerun evaluation,
    regenerate the report figures with ``replot_kerr_paper_figs.py``, and verify
    the reporting rules.
``train``
    Build the full 1024/128/128 corpus, train/evaluate with the reported YAML,
    regenerate the report figures, and verify the outputs.
``smoke``
    Build a small, shortened corpus and exercise the two-epoch smoke-test path.
    These outputs validate execution only and are not scientific results.

The reported QNM semantics are preserved. The consensus uses the
mode-identification gate, whereas the retrospective lower
envelope searches the complete per-method table independently for frequency
and damping time.  See :mod:`qnm_ringdown.kerr.reporting`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from qnm_ringdown.kerr.artifacts import (
    ArtifactRestoreHook,
    KerrArtifactLayout,
    apply_restore_hooks,
    artifact_inventory,
    require_artifacts,
    restore_from_directory,
    sha256_file,
)
from qnm_ringdown.kerr.reporting import load_and_audit_reported_artifacts
from qnm_ringdown.provenance import capture_environment

PathLike = str | Path
REPORTED_CONFIG_RELATIVE = Path("kerr/configs/hybrid_kerr_l4_decoupled.yaml")
BUILD_SCRIPT_RELATIVE = Path("kerr/scripts/build_kerr_dataset_lscan.py")
TRAIN_SCRIPT_RELATIVE = Path("kerr/scripts/train_eval_hybrid_kerr.py")
REPLOT_SCRIPT_RELATIVE = Path("kerr/scripts/replot_kerr_paper_figs.py")

FULL_SPLIT_SIZES = {"train": 1024, "val": 128, "test": 128}
SMOKE_SPLIT_SIZES = {"train": 8, "val": 4, "test": 4}
SPLITS = ("train", "val", "test")


class WorkflowMode(str, Enum):
    """Available data and training modes for the Kerr hFNO workflow."""

    REPORTED = "reported"
    TRAIN = "train"
    SMOKE = "smoke"


class WorkflowStage(str, Enum):
    """Independently executable stages of the Kerr hFNO workflow."""

    ALL = "all"
    RESTORE = "restore"
    BUILD = "build"
    TRAIN = "train"
    EVALUATE = "evaluate"
    REPLOT = "replot"
    AUDIT = "audit"


@dataclass(frozen=True)
class CommandSpec:
    """One subprocess command and the files it is expected to create.

    Parameters
    ----------
    stage
        Workflow stage associated with the command.
    argv
        Complete argument vector, including the Python executable.
    expected_outputs
        Files that must exist after successful execution.
    description
        Concise description included in the workflow manifest.

    """

    stage: str
    argv: tuple[str, ...]
    expected_outputs: tuple[str, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable command description."""
        return {
            "stage": self.stage,
            "argv": list(self.argv),
            "expected_outputs": list(self.expected_outputs),
            "description": self.description,
        }


@dataclass(frozen=True)
class KerrWorkflowConfig:
    """Resolved execution settings for one Kerr workflow run.

    Physics, discretisation, and model hyperparameters remain in
    ``source_config``; this object contains only orchestration settings and
    resolved paths.
    """

    mode: WorkflowMode
    stage: WorkflowStage
    repo_dir: Path
    run_dir: Path
    python_executable: str
    workers: int
    source_config: Path
    reuse_existing: bool = True
    strict_audit: bool = True
    hash_artifacts: bool = False

    @property
    def layout(self) -> KerrArtifactLayout:
        """Canonical file layout derived from the repository and run paths."""
        return KerrArtifactLayout(repo_dir=self.repo_dir, run_dir=self.run_dir)


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _find_repo_dir(repo_dir: PathLike | None) -> Path:
    """Resolve a repository containing the reported Kerr configuration."""
    if repo_dir is not None:
        candidate = Path(repo_dir).expanduser().resolve()
        if not (candidate / REPORTED_CONFIG_RELATIVE).is_file():
            raise FileNotFoundError(
                f"repo_dir does not contain {REPORTED_CONFIG_RELATIVE}: {candidate}"
            )
        return candidate

    candidates = [Path.cwd(), *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / REPORTED_CONFIG_RELATIVE).is_file():
            return candidate.resolve()
    raise FileNotFoundError("could not locate the repository root; pass repo_dir explicitly")


def _coerce_mode(mode: str | WorkflowMode) -> WorkflowMode:
    """Return ``mode`` as a :class:`WorkflowMode`."""
    return mode if isinstance(mode, WorkflowMode) else WorkflowMode(str(mode))


def _coerce_stage(stage: str | WorkflowStage) -> WorkflowStage:
    """Return ``stage`` as a :class:`WorkflowStage`."""
    return stage if isinstance(stage, WorkflowStage) else WorkflowStage(str(stage))


def _resolve_workflow_config(
    *,
    mode: str | WorkflowMode,
    stage: str | WorkflowStage,
    repo_dir: PathLike | None,
    run_dir: PathLike | None,
    python_executable: str | None,
    workers: int | None,
    source_config: PathLike | None,
    reuse_existing: bool,
    strict_audit: bool,
    hash_artifacts: bool,
) -> KerrWorkflowConfig:
    """Validate user options and construct resolved workflow settings."""
    resolved_mode = _coerce_mode(mode)
    resolved_stage = _coerce_stage(stage)
    repo = _find_repo_dir(repo_dir)
    run = (
        Path(run_dir).expanduser().resolve()
        if run_dir is not None
        else (repo / "runs" / "kerr_hfno" / resolved_mode.value).resolve()
    )
    config = (
        Path(source_config).expanduser().resolve()
        if source_config is not None
        else repo / REPORTED_CONFIG_RELATIVE
    )
    if not config.is_file():
        raise FileNotFoundError(f"reported Kerr config not found: {config}")
    n_workers = int(workers if workers is not None else (os.cpu_count() or 1))
    if n_workers < 1:
        raise ValueError("workers must be at least one")
    return KerrWorkflowConfig(
        mode=resolved_mode,
        stage=resolved_stage,
        repo_dir=repo,
        run_dir=run,
        python_executable=python_executable or sys.executable,
        workers=n_workers,
        source_config=config,
        reuse_existing=bool(reuse_existing),
        strict_audit=bool(strict_audit),
        hash_artifacts=bool(hash_artifacts),
    )


def _nested_value(config: Mapping[str, Any], path: Sequence[str]) -> Any:
    """Read a required value from a nested configuration mapping."""
    value: Any = config
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"reported config is missing {'.'.join(path)}")
        value = value[key]
    return value


def _validate_reported_config(config: Mapping[str, Any]) -> None:
    """Verify parameters that identify the Kerr configuration used in the report."""
    expected = {
        ("seed",): 1234,
        ("data", "target_mode"): "richardson",
        ("data", "prior_grid"): "k8",
        ("data", "richardson_p"): 4,
        ("fno", "modes_tau"): 64,
        ("fno", "modes_sigma"): 24,
        ("fno", "hidden_channels"): 48,
        ("fno", "n_layers"): 4,
        ("fno", "domain_padding"): [0.08, 0.08],
        ("fno", "positional_embedding"): "grid",
        ("train", "epochs"): 200,
        ("train", "lr"): 1.0e-3,
        ("train", "weight_decay"): 1.0e-6,
        ("train", "batch_size"): 8,
        ("train", "patience"): 30,
        ("eval", "qnm_workers"): 16,
        ("acceptance", "field_rl2"): 0.05,
        ("acceptance", "qnm_Mw"): 0.01,
        ("acceptance", "qnm_tau"): 0.05,
    }
    mismatches = []
    for path, expected_value in expected.items():
        observed = _nested_value(config, path)
        if observed != expected_value:
            mismatches.append(f"{'.'.join(path)}={observed!r} (expected {expected_value!r})")
    data = config.get("data", {})
    optional_defaults = {
        "norm_mode": "scalar",
        "residual_gate": False,
    }
    for key, expected_value in optional_defaults.items():
        observed = data.get(key, expected_value)
        if observed != expected_value:
            mismatches.append(f"data.{key}={observed!r} (expected {expected_value!r})")
    if mismatches:
        mismatch_list = "\n  - ".join(mismatches)
        raise ValueError(f"config is not the reported Kerr l=4 decoupled run:\n  - {mismatch_list}")


def _load_source_config(path: Path) -> dict[str, Any]:
    """Load the Kerr YAML configuration and validate its reported parameters."""
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        raise TypeError("Kerr YAML must contain a mapping")
    config = dict(loaded)
    _validate_reported_config(config)
    return config


def _write_resolved_config(source: Mapping[str, Any], layout: KerrArtifactLayout) -> Path:
    """Write the reported YAML with run-specific data and output paths.

    All scientific parameters are preserved. The returned file isolates one
    run's products without modifying the source configuration.
    """
    # The YAML round trip creates independent nested mappings before path edits.
    config = yaml.safe_load(yaml.safe_dump(dict(source), sort_keys=False))
    config["data"]["dir"] = str(layout.data_dir)
    config["logging"]["out_dir"] = str(layout.output_dir)
    layout.create_directories()
    with layout.resolved_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return layout.resolved_config


def _build_command(config: KerrWorkflowConfig, split: str, *, smoke: bool) -> CommandSpec:
    """Describe corpus generation for one data split."""
    layout = config.layout
    argv: list[str] = [
        config.python_executable,
        str(BUILD_SCRIPT_RELATIVE),
        "--ell",
        "4",
        "--m",
        "2",
        "--split",
        split,
        "--seed",
        "0",
        "--ks",
        "2",
        "4",
        "8",
        "--coarse-n",
        "2:401,4:201,8:101",
        "--grid-order",
        "1:4,2:4,4:4,8:2",
        "--out",
        str(layout.dataset(split)),
        "--workers",
        str(config.workers),
    ]
    if smoke:
        argv.extend(("--n", str(SMOKE_SPLIT_SIZES[split]), "--smoke"))
    return CommandSpec(
        stage="build",
        argv=tuple(argv),
        expected_outputs=(str(layout.dataset(split)),),
        description=(
            f"build {split} Kerr corpus split "
            f"({'smoke' if smoke else 'reported resolution and size'})"
        ),
    )


def _train_command(config: KerrWorkflowConfig, *, smoke: bool) -> CommandSpec:
    """Describe Kerr hFNO training and its declared products."""
    argv = [
        config.python_executable,
        str(TRAIN_SCRIPT_RELATIVE),
        "--config",
        str(config.layout.resolved_config),
    ]
    if smoke:
        argv.append("--smoke")
    return CommandSpec(
        stage="train",
        argv=tuple(argv),
        expected_outputs=tuple(
            str(path)
            for path in (
                config.layout.model,
                config.layout.history,
                config.layout.report,
                config.layout.per_sample,
            )
        ),
        description="train, evaluate, and make preliminary Kerr figures",
    )


def _verify_corpus_command(config: KerrWorkflowConfig) -> CommandSpec:
    """Describe post-build corpus validation without recomputing fields."""
    manifest = config.layout.corpus_manifest
    return CommandSpec(
        stage="build",
        argv=(
            config.python_executable,
            str(BUILD_SCRIPT_RELATIVE),
            "--ell",
            "4",
            "--m",
            "2",
            "--coarse-n",
            "2:401,4:201,8:101",
            "--grid-order",
            "1:4,2:4,4:4,8:2",
            "--verify-corpus",
            "--out",
            str(config.layout.dataset("train")),
        ),
        expected_outputs=(str(manifest),),
        description="verify full Kerr corpus shapes, finiteness, and split disjointness",
    )


def _evaluate_command(config: KerrWorkflowConfig) -> CommandSpec:
    """Describe evaluation of an existing Kerr hFNO checkpoint."""
    argv = [
        config.python_executable,
        str(TRAIN_SCRIPT_RELATIVE),
        "--config",
        str(config.layout.resolved_config),
        "--eval-only",
    ]
    if config.mode is WorkflowMode.SMOKE:
        argv.append("--smoke")
    return CommandSpec(
        stage="evaluate",
        argv=tuple(argv),
        expected_outputs=(
            str(config.layout.report),
            str(config.layout.per_sample),
        ),
        description="reevaluate the saved Kerr checkpoint",
    )


def _replot_command(config: KerrWorkflowConfig) -> CommandSpec:
    """Describe regeneration of the Kerr hFNO report figures."""
    layout = config.layout
    return CommandSpec(
        stage="replot",
        argv=(
            config.python_executable,
            str(REPLOT_SCRIPT_RELATIVE),
            "--dataset",
            str(layout.dataset("test")),
            "--model",
            str(layout.model),
            "--per-sample",
            str(layout.per_sample),
            "--fig-dir",
            str(layout.figure_dir),
        ),
        expected_outputs=tuple(
            str(layout.figure_dir / filename)
            for filename in (
                "hybrid_ringdown_scri.png",
                "hybrid_pointwise_error_baseline.png",
                "hybrid_pointwise_error_hybrid.png",
                "hybrid_field_vs_spin.png",
                "hybrid_qnm_vs_spin.png",
                "hybrid_tau_vs_spin.png",
            )
        ),
        description="regenerate the reported Kerr figures",
    )


def _commands_for(config: KerrWorkflowConfig) -> list[CommandSpec]:
    """Return the ordered commands required by the selected mode and stage."""
    mode, stage = config.mode, config.stage
    if stage in (WorkflowStage.RESTORE, WorkflowStage.AUDIT):
        return []
    if stage is WorkflowStage.BUILD:
        commands = [
            _build_command(config, split, smoke=mode is WorkflowMode.SMOKE) for split in SPLITS
        ]
        if mode is not WorkflowMode.SMOKE:
            commands.append(_verify_corpus_command(config))
        return commands
    if stage is WorkflowStage.TRAIN:
        return [_train_command(config, smoke=mode is WorkflowMode.SMOKE)]
    if stage is WorkflowStage.EVALUATE:
        return [_evaluate_command(config)]
    if stage is WorkflowStage.REPLOT:
        if mode is WorkflowMode.SMOKE:
            raise ValueError(
                "the report-figure script constructs the full width-48 model and "
                "cannot load the width-16 smoke checkpoint"
            )
        return [_replot_command(config)]

    if mode is WorkflowMode.REPORTED:
        return [
            _verify_corpus_command(config),
            _evaluate_command(config),
            _replot_command(config),
        ]
    if mode is WorkflowMode.TRAIN:
        return [
            *[_build_command(config, split, smoke=False) for split in SPLITS],
            _verify_corpus_command(config),
            _train_command(config, smoke=False),
            _replot_command(config),
        ]
    # The replotter constructs the reported width-48 architecture, whereas smoke
    # mode uses width 16. Training already generates the figures needed to
    # validate smoke mode, so the incompatible replot command is omitted.
    return [
        *[_build_command(config, split, smoke=True) for split in SPLITS],
        _train_command(config, smoke=True),
    ]


def build_plan(
    *,
    mode: str | WorkflowMode = WorkflowMode.REPORTED,
    stage: str | WorkflowStage = WorkflowStage.ALL,
    repo_dir: PathLike | None = None,
    run_dir: PathLike | None = None,
    python_executable: str | None = None,
    workers: int | None = None,
    source_config: PathLike | None = None,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Return a JSON-serialisable Kerr execution plan.

    Plan construction validates paths and configuration identity but does not
    create corpora, load a checkpoint, or launch a subprocess.
    """
    config = _resolve_workflow_config(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        workers=workers,
        source_config=source_config,
        reuse_existing=reuse_existing,
        strict_audit=True,
        hash_artifacts=False,
    )
    split_sizes = SMOKE_SPLIT_SIZES if config.mode is WorkflowMode.SMOKE else FULL_SPLIT_SIZES
    return {
        "workflow": "kerr_hfno",
        "mode": config.mode.value,
        "stage": config.stage.value,
        "repo_dir": str(config.repo_dir),
        "run_dir": str(config.run_dir),
        "source_config": str(config.source_config),
        "resolved_config": str(config.layout.resolved_config),
        "workers": config.workers,
        "split_sizes": dict(split_sizes),
        "reported_semantics": {
            "mode": [4, 2, 0],
            "prior": "N=101, second order",
            "richardson_pair": "N=401/201, fourth order, p=4",
            "reporting": "retrospective lower envelope over complete per-method table",
            "acceptance_gate": "consensus only",
        },
        "commands": [command.to_dict() for command in _commands_for(config)],
        "declared_artifacts": {
            name: str(path) for name, path in config.layout.named_artifacts().items()
        },
        "reuse_existing": config.reuse_existing,
    }


def _required_before(command: CommandSpec, layout: KerrArtifactLayout) -> Sequence[str]:
    """Return the named products required before a command can run."""
    if command.stage == "build" and "--verify-corpus" in command.argv:
        return ("dataset_train", "dataset_val", "dataset_test")
    if command.stage == "train":
        return ("dataset_train", "dataset_val", "dataset_test", "resolved_config")
    if command.stage == "evaluate":
        return (
            "dataset_train",
            "dataset_val",
            "dataset_test",
            "model",
            "resolved_config",
        )
    if command.stage == "replot":
        return ("dataset_test", "model", "per_sample")
    return ()


def _run_command(
    command: CommandSpec,
    config: KerrWorkflowConfig,
    *,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Execute one command and return its manifest record.

    Existing corpus splits may be reused when requested. Subprocess failures
    are represented in the returned record so the caller can persist the
    partial execution history before re-raising the exception.
    """
    if command.stage == "build" and "--verify-corpus" not in command.argv and config.reuse_existing:
        outputs = [Path(path) for path in command.expected_outputs]
        if outputs and all(path.is_file() for path in outputs):
            return {
                **command.to_dict(),
                "status": "skipped",
                "reason": "all declared outputs already exist",
            }

    require_artifacts(config.layout, _required_before(command, config.layout))
    started = _utc_now()
    tick = time.monotonic()
    try:
        completed = subprocess.run(
            list(command.argv),
            cwd=str(config.repo_dir),
            env=dict(env),
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        return {
            **command.to_dict(),
            "status": "failed",
            "started_at": started,
            "finished_at": _utc_now(),
            "elapsed_seconds": time.monotonic() - tick,
            "returncode": exc.returncode,
            "exception": exc,
        }

    missing_outputs = [path for path in command.expected_outputs if not Path(path).is_file()]
    if missing_outputs:
        missing_list = "\n  - ".join(missing_outputs)
        raise FileNotFoundError(
            f"command succeeded but declared outputs are missing:\n  - {missing_list}"
        )
    return {
        **command.to_dict(),
        "status": "completed",
        "started_at": started,
        "finished_at": _utc_now(),
        "elapsed_seconds": time.monotonic() - tick,
        "returncode": completed.returncode,
    }


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write the workflow manifest using an atomic file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _preflight_qnm_reference() -> dict[str, Any]:
    """Verify access to the Kerr QNM reference before a corpus build.

    If the local :mod:`qnm` cache is unavailable, the package data are fetched
    once and the reference mode is evaluated again.
    """
    import qnm

    def probe() -> complex:
        """Evaluate the ``(4, 2, 0)`` reference frequency at ``a/M=0.9``."""
        sequence = qnm.modes_cache(s=-2, l=4, m=2, n=0)
        omega, _, _ = sequence(a=0.9)
        return complex(omega)

    downloaded = False
    try:
        reference = probe()
    except Exception as first_error:
        qnm.download_data()
        downloaded = True
        try:
            reference = probe()
        except Exception as second_error:
            raise RuntimeError(
                "Kerr QNM reference preflight failed after qnm.download_data(); "
                "do not start corpus construction."
            ) from second_error
        initial_error = f"{type(first_error).__name__}: {first_error}"
    else:
        initial_error = None
    return {
        "status": "ready",
        "downloaded": downloaded,
        "initial_error": initial_error,
        "probe": {
            "a_over_M": 0.9,
            "mode": [4, 2, 0],
            "M_omega_R": reference.real,
            "M_omega_I": reference.imag,
        },
    }


def run(
    *,
    mode: str | WorkflowMode = WorkflowMode.REPORTED,
    stage: str | WorkflowStage = WorkflowStage.ALL,
    repo_dir: PathLike | None = None,
    run_dir: PathLike | None = None,
    python_executable: str | None = None,
    workers: int | None = None,
    source_config: PathLike | None = None,
    artifact_sources: Sequence[PathLike] = (),
    restore_hooks: Sequence[ArtifactRestoreHook] = (),
    reuse_existing: bool = True,
    strict_audit: bool = True,
    hash_artifacts: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the Kerr hFNO workflow and return its run manifest.

    Restoration hooks receive the canonical :class:`KerrArtifactLayout`. They
    may download or copy run products from external storage but must place them
    at the layout paths. Every numerical
    subprocess is invoked with an argument vector, the repository as its
    working directory and ``check=True``.

    ``reported`` mode evaluates an existing corpus and checkpoint; ``train``
    constructs the declared corpus before training; ``smoke`` uses reduced
    split sizes. Setting ``dry_run=True`` returns the resolved plan without
    creating directories or launching commands.
    """
    config = _resolve_workflow_config(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        workers=workers,
        source_config=source_config,
        reuse_existing=reuse_existing,
        strict_audit=strict_audit,
        hash_artifacts=hash_artifacts,
    )
    plan = build_plan(
        mode=config.mode,
        stage=config.stage,
        repo_dir=config.repo_dir,
        run_dir=config.run_dir,
        python_executable=config.python_executable,
        workers=config.workers,
        source_config=config.source_config,
        reuse_existing=config.reuse_existing,
    )
    manifest: dict[str, Any] = {
        **plan,
        "status": "dry-run" if dry_run else "running",
        "started_at": _utc_now(),
        "source_config_sha256": sha256_file(config.source_config),
        "environment": None,
        "restoration": [],
        "executions": [],
        "audit": None,
        "qnm_reference_preflight": None,
    }
    if dry_run:
        return manifest

    layout = config.layout
    layout.create_directories()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    manifest["environment"] = capture_environment(config.repo_dir)
    source_yaml = _load_source_config(config.source_config)
    _write_resolved_config(source_yaml, layout)
    commands = _commands_for(config)
    if any(command.stage in ("build", "train", "evaluate") for command in commands):
        try:
            manifest["qnm_reference_preflight"] = _preflight_qnm_reference()
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["qnm_reference_preflight"] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            manifest["finished_at"] = _utc_now()
            manifest["artifacts"] = artifact_inventory(layout, hashes=config.hash_artifacts)
            _write_manifest(layout.manifest, manifest)
            raise

    # Restore tracked metrics and figures first; optional sources can then add
    # the larger model and corpus files required for downstream-only execution.
    if config.mode is WorkflowMode.REPORTED or config.stage is WorkflowStage.RESTORE:
        manifest["restoration"].append(
            {
                "tracked_repository_artifacts": restore_from_directory(
                    config.repo_dir,
                    layout,
                    names=("history", "report", "per_sample"),
                    overwrite=False,
                    include_figures=True,
                )
            }
        )
    for source in artifact_sources:
        manifest["restoration"].append(
            {
                "directory_source": restore_from_directory(
                    source, layout, overwrite=False, include_figures=True
                )
            }
        )
    if restore_hooks:
        manifest["restoration"].extend(apply_restore_hooks(restore_hooks, layout))

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    manifest["subprocess_environment"] = {
        key: env[key]
        for key in (
            "MPLBACKEND",
            "PYTHONUNBUFFERED",
            "PYTHONHASHSEED",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "PYTORCH_CUDA_ALLOC_CONF",
        )
    }

    try:
        for command in commands:
            result = _run_command(command, config, env=env)
            exception = result.pop("exception", None)
            manifest["executions"].append(result)
            if exception is not None:
                raise exception

        should_audit = config.stage in (WorkflowStage.ALL, WorkflowStage.AUDIT)
        if should_audit:
            require_artifacts(layout, ("report", "per_sample"))
            acceptance = source_yaml["acceptance"]
            manifest["audit"] = load_and_audit_reported_artifacts(
                layout.per_sample,
                layout.report,
                field_threshold=float(acceptance["field_rl2"]),
                omega_threshold=float(acceptance["qnm_Mw"]),
                tau_threshold=float(acceptance["qnm_tau"]),
                strict=config.strict_audit,
            )
        manifest["status"] = "completed"
    except Exception:
        manifest["status"] = "failed"
        raise
    finally:
        manifest["finished_at"] = _utc_now()
        manifest["artifacts"] = artifact_inventory(layout, hashes=config.hash_artifacts)
        _write_manifest(layout.manifest, manifest)

    return manifest


run_kerr_hfno = run


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Kerr hFNO workflow from command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[mode.value for mode in WorkflowMode], default="reported")
    parser.add_argument("--stage", choices=[stage.value for stage in WorkflowStage], default="all")
    parser.add_argument("--repo-dir")
    parser.add_argument("--run-dir")
    parser.add_argument("--python", dest="python_executable")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--source-config")
    parser.add_argument("--artifact-source", action="append", default=[])
    parser.add_argument("--no-reuse-existing", action="store_true")
    parser.add_argument("--no-strict-audit", action="store_true")
    parser.add_argument("--hash-artifacts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    manifest = run(
        mode=args.mode,
        stage=args.stage,
        repo_dir=args.repo_dir,
        run_dir=args.run_dir,
        python_executable=args.python_executable,
        workers=args.workers,
        source_config=args.source_config,
        artifact_sources=args.artifact_source,
        reuse_existing=not args.no_reuse_existing,
        strict_audit=not args.no_strict_audit,
        hash_artifacts=args.hash_artifacts,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
