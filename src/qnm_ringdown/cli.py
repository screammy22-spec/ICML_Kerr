"""Command-line interface for the four reported ringdown workflows."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .paths import find_repository
from .reporting.verification import verify_summary
from .serialization import read_json

WORKFLOW_MODULES = {
    "reproduction": "qnm_ringdown.workflows.reproduction",
    "enhanced-pinn": "qnm_ringdown.workflows.enhanced_pinn",
    "schwarzschild-hfno": "qnm_ringdown.workflows.schwarzschild_hfno",
    "kerr-hfno": "qnm_ringdown.workflows.kerr_hfno",
}


def _parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="qnm-ringdown",
        description=(
            "Run, verify, or restore the four workflows reported in the "
            "black-hole ringdown dissertation."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=[*WORKFLOW_MODULES, "verify-results"],
        help="workflow or repository utility",
    )
    return parser


def _verify_results_command(arguments: Sequence[str]) -> int:
    """Compare tracked result files with the reference metrics ledger."""
    parser = argparse.ArgumentParser(
        prog="qnm-ringdown verify-results",
        description="Compare supplied result files with the versioned report ledger.",
    )
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(arguments)
    repo = find_repository(args.repo)
    output = args.output or repo / "runs" / "verification" / "report_metrics.json"
    passed = verify_summary(
        repo / "results" / "reference" / "v1.0.0" / "expected_metrics.json",
        repo,
        output,
    )
    print(json.dumps(read_json(output), indent=2, sort_keys=True))
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a workflow or repository utility and return its exit status.

    Parameters
    ----------
    argv
        Command-line arguments excluding the executable name. If omitted,
        arguments are read from :data:`sys.argv`.

    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not arguments or arguments[0] in {"-h", "--help"}:
        parser.print_help()
        print("\nRun `qnm-ringdown <workflow> --help` for workflow options.")
        return 0

    command, remainder = arguments[0], arguments[1:]
    if command in WORKFLOW_MODULES:
        module = importlib.import_module(WORKFLOW_MODULES[command])
        return int(module.main(remainder))
    if command == "verify-results":
        return _verify_results_command(remainder)
    parser.error(f"unknown command: {command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
