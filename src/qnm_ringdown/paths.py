"""Repository and run-directory path handling."""

from __future__ import annotations

from pathlib import Path


def find_repository(start: Path | None = None) -> Path:
    """Return the nearest parent directory containing the project metadata.

    Parameters
    ----------
    start
        File or directory from which to begin the upward search. The current
        working directory is used by default.

    Raises
    ------
    FileNotFoundError
        If no project root is present in the search path.

    """
    current = (start or Path.cwd()).expanduser().resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "report").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate the QNM repository above {current}. "
        "Pass --repo explicitly when running outside the checkout."
    )


def prepare_run_directory(repo: Path, workflow: str, run_id: str) -> Path:
    """Create the standard directory tree for a workflow run.

    The returned directory contains ``logs``, ``checkpoints``, ``metrics``,
    and ``figures`` subdirectories.
    """
    run_dir = repo / "runs" / workflow / run_id
    for relative in ("logs", "checkpoints", "metrics", "figures"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)
    return run_dir
