"""Workflow planning and execution support for the Schwarzschild models.

The module describes each calculation as an ordered sequence of commands,
file copies, or JSON writes. It validates declared inputs and outputs, invokes
the numerical programs without a shell, and records execution metadata in a
machine-readable manifest.

Notes
-----
The numerical and plotting programs write to ``<repo_dir>/outputs`` because
their paths are relative to the repository. ``run_dir`` therefore stores the
workflow manifest and generated smoke-test configurations rather than a second
copy of the numerical outputs.

"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODES = ("reported", "train", "smoke")


class WorkflowError(RuntimeError):
    """Base class for orchestration failures."""


class WorkflowInputError(WorkflowError):
    """Raised when an input required by a workflow step is absent."""


class WorkflowOutputError(WorkflowError):
    """Raised when a successful step does not create its declared outputs."""


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _path_payload(path: Path, repo_dir: Path) -> dict[str, Any]:
    """Describe a path for inclusion in an execution manifest."""
    path = path.expanduser().resolve()
    try:
        relative = path.relative_to(repo_dir).as_posix()
    except ValueError:
        relative = None
    payload: dict[str, Any] = {
        "path": str(path),
        "repo_relative": relative,
        "exists": path.exists(),
    }
    if path.is_file():
        payload["size_bytes"] = path.stat().st_size
    return payload


@dataclass(frozen=True)
class WorkflowStep:
    """One deterministic orchestration action.

    ``action`` is one of ``command``, ``copy`` or ``write_json``. Numerical
    programs always use ``command`` and are executed without a shell.

    Parameters
    ----------
    name
        Unique step identifier within a plan.
    action
        Operation type: ``command``, ``copy``, or ``write_json``.
    description
        Concise, audience-facing description of the operation.
    requires, produces
        Files required before execution and expected after completion.
    argv
        Argument vector for a command step.
    source, destination, payload
        Inputs specific to copy and JSON-writing steps.
    scientific_role
        Optional description of the output's role in the reported analysis.

    """

    name: str
    action: str
    description: str
    requires: tuple[Path, ...] = ()
    produces: tuple[Path, ...] = ()
    argv: tuple[str, ...] = ()
    source: Path | None = None
    destination: Path | None = None
    payload: Mapping[str, Any] | None = None
    scientific_role: str | None = None

    @classmethod
    def command(
        cls,
        name: str,
        argv: Sequence[str | os.PathLike[str]],
        *,
        description: str,
        requires: Sequence[Path] = (),
        produces: Sequence[Path] = (),
        scientific_role: str | None = None,
    ) -> WorkflowStep:
        """Construct a subprocess step from an explicit argument vector."""
        return cls(
            name=name,
            action="command",
            description=description,
            requires=tuple(Path(p) for p in requires),
            produces=tuple(Path(p) for p in produces),
            argv=tuple(os.fspath(arg) for arg in argv),
            scientific_role=scientific_role,
        )

    @classmethod
    def copy(
        cls,
        name: str,
        source: Path,
        destination: Path,
        *,
        description: str,
        scientific_role: str | None = None,
    ) -> WorkflowStep:
        """Construct a metadata-preserving file-copy step."""
        return cls(
            name=name,
            action="copy",
            description=description,
            requires=(Path(source),),
            produces=(Path(destination),),
            source=Path(source),
            destination=Path(destination),
            scientific_role=scientific_role,
        )

    @classmethod
    def write_json(
        cls,
        name: str,
        destination: Path,
        payload: Mapping[str, Any],
        *,
        description: str,
    ) -> WorkflowStep:
        """Construct a step that writes a JSON configuration or metadata file."""
        return cls(
            name=name,
            action="write_json",
            description=description,
            produces=(Path(destination),),
            destination=Path(destination),
            payload=payload,
        )

    def as_dict(self, repo_dir: Path) -> dict[str, Any]:
        """Return a JSON-serialisable description of this step."""
        item: dict[str, Any] = {
            "name": self.name,
            "action": self.action,
            "description": self.description,
            "scientific_role": self.scientific_role,
            "requires": [_path_payload(p, repo_dir) for p in self.requires],
            "produces": [_path_payload(p, repo_dir) for p in self.produces],
        }
        if self.argv:
            item["argv"] = list(self.argv)
        if self.source is not None:
            item["source"] = _path_payload(self.source, repo_dir)
        if self.destination is not None:
            item["destination"] = _path_payload(self.destination, repo_dir)
        if self.payload is not None:
            item["payload"] = dict(self.payload)
        return item


@dataclass(frozen=True)
class WorkflowPlan:
    """Serialisable execution plan for one workflow mode and stage.

    A plan is side-effect free until passed to :func:`execute_plan`. It records
    the ordered steps, scientific contract, execution directories, and Python
    interpreter needed to reproduce a calculation.
    """

    workflow: str
    mode: str
    stage: str
    repo_dir: Path
    run_dir: Path
    steps: tuple[WorkflowStep, ...]
    contract: Mapping[str, Any]
    notes: tuple[str, ...] = ()
    python_executable: str = field(default_factory=lambda: sys.executable)

    def __post_init__(self) -> None:
        """Validate the selected workflow mode."""
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    @property
    def manifest_path(self) -> Path:
        """Path of the execution manifest associated with this plan."""
        return self.run_dir / f"{self.workflow}_{self.mode}_manifest.json"

    def as_dict(self) -> dict[str, Any]:
        """Return the planned workflow and declared artifacts as JSON data."""
        artifacts = sorted(
            {p.expanduser().resolve() for step in self.steps for p in step.produces},
            key=str,
        )
        return {
            "schema_version": 1,
            "workflow": self.workflow,
            "mode": self.mode,
            "stage": self.stage,
            "status": "planned",
            "repo_dir": str(self.repo_dir),
            "run_dir": str(self.run_dir),
            "manifest_path": str(self.manifest_path),
            "python_executable": self.python_executable,
            "compatibility_boundary": (
                "Numerical scripts write below <repo_dir>/outputs; "
                "run_dir stores orchestration metadata and generated smoke "
                "configurations only."
            ),
            "contract": dict(self.contract),
            "notes": list(self.notes),
            "steps": [step.as_dict(self.repo_dir) for step in self.steps],
            "artifacts": [_path_payload(path, self.repo_dir) for path in artifacts],
            "executions": [],
        }


def default_repo_dir() -> Path:
    """Return the repository root that contains the ``scripts`` directory."""
    return Path(__file__).resolve().parents[3]


def resolve_directories(
    workflow: str,
    mode: str,
    repo_dir: str | os.PathLike[str] | None,
    run_dir: str | os.PathLike[str] | None,
) -> tuple[Path, Path]:
    """Resolve and validate repository and workflow-metadata directories.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Absolute repository and run-metadata paths.

    Raises
    ------
    WorkflowInputError
        If the repository lacks the expected ``scripts`` and ``configs``
        directories.

    """
    repo = Path(repo_dir).expanduser().resolve() if repo_dir else default_repo_dir()
    if not (repo / "scripts").is_dir() or not (repo / "configs").is_dir():
        raise WorkflowInputError(f"Not a QNM project root: {repo} (expected scripts/ and configs/)")
    metadata = Path(run_dir).expanduser().resolve() if run_dir else repo / "runs" / workflow / mode
    return repo, metadata


def python_command(
    python_executable: str,
    repo_dir: Path,
    script: str,
    *arguments: str | os.PathLike[str],
) -> tuple[str, ...]:
    """Build the argument vector for a Python program in ``scripts``."""
    script_path = repo_dir / "scripts" / script
    return (
        python_executable,
        str(script_path),
        *(os.fspath(argument) for argument in arguments),
    )


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write a workflow manifest using an atomic file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _refresh_artifacts(manifest: dict[str, Any], plan: WorkflowPlan) -> None:
    """Refresh file-presence metadata after a workflow step."""
    paths = sorted(
        {p.expanduser().resolve() for step in plan.steps for p in step.produces},
        key=str,
    )
    manifest["artifacts"] = [_path_payload(path, plan.repo_dir) for path in paths]
    step_lookup = {step.name: step for step in plan.steps}
    for step_item in manifest["steps"]:
        step = step_lookup[step_item["name"]]
        step_item["requires"] = [_path_payload(path, plan.repo_dir) for path in step.requires]
        step_item["produces"] = [_path_payload(path, plan.repo_dir) for path in step.produces]


def execute_plan(
    plan: WorkflowPlan,
    *,
    dry_run: bool = False,
    verify_outputs: bool = True,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute ``plan`` and return the same JSON object written to its manifest.

    Every numerical program is launched with ``subprocess.run(...,
    check=True)`` and without ``shell=True``.  On failure, the partial manifest
    is written before the original exception is re-raised.
    """
    plan.run_dir.mkdir(parents=True, exist_ok=True)
    manifest = plan.as_dict()
    manifest["created_at_utc"] = _utc_now()
    try:
        # Delay provenance imports so plan construction remains lightweight.
        from qnm_ringdown.provenance import capture_environment

        manifest["environment"] = capture_environment(plan.repo_dir)
    except Exception as exc:  # Provenance failure must not suppress numerical output.
        manifest["environment"] = {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    if dry_run:
        manifest["status"] = "dry-run"
        _write_manifest(plan.manifest_path, manifest)
        return manifest

    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("DDE_BACKEND", "pytorch")
    environment.setdefault("PYTHONHASHSEED", "0")
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    environment.setdefault("PYTHONUNBUFFERED", "1")
    if extra_env:
        environment.update({str(key): str(value) for key, value in extra_env.items()})
    manifest["subprocess_environment"] = {
        key: environment[key]
        for key in (
            "DDE_BACKEND",
            "MPLBACKEND",
            "PYTHONHASHSEED",
            "PYTHONIOENCODING",
            "PYTHONUNBUFFERED",
        )
    }

    manifest["status"] = "running"
    _write_manifest(plan.manifest_path, manifest)

    try:
        for step in plan.steps:
            record: dict[str, Any] = {
                "step": step.name,
                "action": step.action,
                "status": "checking-inputs",
                "started_at_utc": _utc_now(),
            }
            manifest["executions"].append(record)
            missing_inputs = [path for path in step.requires if not path.exists()]
            if missing_inputs:
                rendered = ", ".join(str(path) for path in missing_inputs)
                raise WorkflowInputError(
                    f"Step {step.name!r} is missing required input(s): {rendered}"
                )

            record["status"] = "running"
            started = time.perf_counter()

            if step.action == "command":
                completed = subprocess.run(
                    list(step.argv),
                    cwd=str(plan.repo_dir),
                    env=environment,
                    check=True,
                )
                record["returncode"] = completed.returncode
            elif step.action == "copy":
                if step.source is None or step.destination is None:
                    raise WorkflowError(f"Malformed copy step: {step.name}")
                step.destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(step.source, step.destination)
            elif step.action == "write_json":
                if step.destination is None or step.payload is None:
                    raise WorkflowError(f"Malformed write_json step: {step.name}")
                step.destination.parent.mkdir(parents=True, exist_ok=True)
                step.destination.write_text(
                    json.dumps(dict(step.payload), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            else:
                raise WorkflowError(f"Unsupported action {step.action!r} in step {step.name!r}")

            missing_outputs = [path for path in step.produces if not path.exists()]
            if verify_outputs and missing_outputs:
                rendered = ", ".join(str(path) for path in missing_outputs)
                raise WorkflowOutputError(
                    f"Step {step.name!r} completed but did not create: {rendered}"
                )

            record["status"] = "completed"
            record["finished_at_utc"] = _utc_now()
            record["duration_seconds"] = time.perf_counter() - started
            _refresh_artifacts(manifest, plan)
            _write_manifest(plan.manifest_path, manifest)
    except BaseException as exc:
        if manifest["executions"]:
            record = manifest["executions"][-1]
            if record.get("status") in ("running", "checking-inputs"):
                record["status"] = "failed"
                record["finished_at_utc"] = _utc_now()
                record["error_type"] = type(exc).__name__
                record["error"] = str(exc)
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = _utc_now()
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        _refresh_artifacts(manifest, plan)
        _write_manifest(plan.manifest_path, manifest)
        raise

    manifest["status"] = "completed"
    manifest["finished_at_utc"] = _utc_now()
    _refresh_artifacts(manifest, plan)
    _write_manifest(plan.manifest_path, manifest)
    return manifest


def print_manifest_summary(manifest: Mapping[str, Any]) -> None:
    """Print the principal run fields while retaining details in the manifest."""
    print(
        json.dumps(
            {
                "workflow": manifest["workflow"],
                "mode": manifest["mode"],
                "stage": manifest["stage"],
                "status": manifest["status"],
                "manifest_path": manifest["manifest_path"],
            },
            indent=2,
        )
    )
