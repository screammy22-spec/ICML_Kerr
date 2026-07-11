"""Orchestrate the reported Schwarzschild PINN reproduction experiments.

This workflow selects exactly the two controlled-baseline configurations used
in the report: the ``ell=2`` Zerilli and Regge--Wheeler runs. It delegates the
numerical evolution, PINN training, QNM extraction, and plotting to the scripts
that produced the reported results, and records the
commands and artifacts in a JSON manifest.

Modes are ``reported`` (re-extract/replot saved fields), ``train`` (train both
PINNs, then extract/replot), and ``smoke`` (reduced pipeline checks). Stages
allow notebooks to run only ``train``, ``extract``, or ``replot``. Numerical
files remain below ``repo_dir/outputs`` to preserve the paths used by the
reported scripts; ``run_dir`` contains orchestration metadata and generated
smoke-test configurations.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from qnm_ringdown.schwarzschild.workflow_support import (
    WorkflowPlan,
    WorkflowStep,
    execute_plan,
    print_manifest_summary,
    python_command,
    resolve_directories,
)

WORKFLOW_NAME = "reproduction"
REPRODUCTION_RUNS = (
    ("zerilli_l2_paper", "zerilli", "configs/zerilli_l2_paper.yaml"),
    (
        "regge_wheeler_l2_paper",
        "regge_wheeler",
        "configs/regge_wheeler_l2_paper.yaml",
    ),
)


class WorkflowMode(str, Enum):
    """Available data and training modes for the reproduction workflow."""

    REPORTED = "reported"
    TRAIN = "train"
    SMOKE = "smoke"


class WorkflowStage(str, Enum):
    """Independently executable stages of the reproduction workflow."""

    ALL = "all"
    TRAIN = "train"
    EXTRACT = "extract"
    REPLOT = "replot"


def _mode(value: str | WorkflowMode) -> WorkflowMode:
    """Return ``value`` as a :class:`WorkflowMode`."""
    return value if isinstance(value, WorkflowMode) else WorkflowMode(str(value))


def _stage(value: str | WorkflowStage) -> WorkflowStage:
    """Return ``value`` as a :class:`WorkflowStage`."""
    return value if isinstance(value, WorkflowStage) else WorkflowStage(str(value))


def _smoke_config(name: str, potential: str) -> dict[str, Any]:
    """Return a reduced configuration for end-to-end pipeline validation."""
    return {
        "experiment": {"name": name},
        "physics": {
            "M": 1.0,
            "l": 2,
            "potential": potential.replace("_", "-"),
            "pde_sign": "standard",
        },
        "domain": {"xmin": -50.0, "xmax": 150.0, "tmin": 0.0, "tmax": 50.0},
        "initial_data": {
            "A": 1.0,
            "x0": 4.0,
            "sigma": 5.0,
            "velocity_profile": "outgoing",
        },
        "fd": {"dx": 1.0, "dt": 0.5, "scheme": "rk4_mol"},
        "pinn": {
            "seed": 1234,
            "dtype": "float64",
            "chunk_size": 256,
            "Nr": 128,
            "Ni": 32,
            "Nb": 32,
            "hidden_layers": [8, 8],
            "activation": "tanh",
            "output_transform": "tanh_bound",
            "lambda": [100.0, 100.0, 100.0, 1.0, 100.0, 1.0, 1.0],
            "causal": {"enabled": False},
            "gradient_balancing": {"enabled": False},
            "adam": {"lr": 1.0e-3, "iters": 2, "resample_period": 1},
            "lbfgs": {"iters": 2, "resample_period": 1},
        },
        "evaluation": {"xq": 10.0},
        "qnm": {"t_start": 10.0, "t_end": 50.0},
        "workflow_metadata": {
            "source_run": name.removeprefix("smoke_"),
            "reportable": False,
            "purpose": "pipeline smoke test only",
        },
    }


def _field_outputs(repo: Path, run_name: str) -> tuple[Path, ...]:
    """Return the field, metric, and figure products declared by a PINN run."""
    root = repo / "outputs" / "pinn" / run_name
    return tuple(
        root / filename
        for filename in (
            f"{run_name}_fd.npz",
            f"{run_name}_pinn.npz",
            "metrics.json",
            "loss_history.json",
            "snapshots.png",
            "abs_diff_snapshots.png",
            "loss.png",
            "snapshots_zoomed.png",
            "error_heatmap.png",
            "error_heatmap_zoomed.png",
            "ringdown_overlay.png",
        )
    )


def _train_step(
    repo: Path,
    python: str,
    run_name: str,
    config: Path,
    *,
    resume: bool,
) -> WorkflowStep:
    """Describe PINN training and field evaluation for one potential."""
    argv = list(
        python_command(
            python,
            repo,
            "run_pinn.py",
            "--config",
            config,
            "--checkpoint-every",
            "500",
        )
    )
    if resume:
        argv.append("--resume")
    return WorkflowStep.command(
        f"train_{run_name}",
        argv,
        description=f"solve the FD reference, train and evaluate {run_name}",
        requires=(config,),
        produces=_field_outputs(repo, run_name),
        scientific_role="controlled PINN baseline field and field-error metrics",
    )


def _extract_steps(
    repo: Path,
    python: str,
    run_name: str,
    config: Path,
) -> list[WorkflowStep]:
    """Describe the M1/M2 extraction steps for FD and PINN waveforms."""
    pinn_dir = repo / "outputs" / "pinn" / run_name
    qnm_dir = repo / "outputs" / "qnm" / run_name
    fd_source = pinn_dir / f"{run_name}_fd.npz"
    fd_target = repo / "outputs" / "fd" / f"{run_name}_fd.npz"
    pinn_source = pinn_dir / f"{run_name}_pinn.npz"
    steps = [
        WorkflowStep.copy(
            f"stage_fd_for_{run_name}",
            fd_source,
            fd_target,
            description=("copy the FD field to the extractor's compatibility location"),
            scientific_role="byte-identical FD reference used by M1 and M2",
        )
    ]
    for source, required in (("pinn", pinn_source), ("fd", fd_target)):
        steps.append(
            WorkflowStep.command(
                f"extract_{source}_{run_name}",
                python_command(
                    python,
                    repo,
                    "extract_qnm.py",
                    "--config",
                    config,
                    "--source",
                    source,
                ),
                description=f"run the reported M1 and M2 extraction on {source}",
                requires=(config, required),
                produces=(
                    qnm_dir / f"{source}_method1.json",
                    qnm_dir / f"{source}_method2.json",
                    qnm_dir / f"{source}_ringdown.png",
                ),
                scientific_role="M1 FFT/envelope and M2 damped-cosine estimates",
            )
        )
    return steps


def _replot_steps(
    repo: Path,
    python: str,
    run_name: str,
    config: Path,
) -> list[WorkflowStep]:
    """Describe regeneration of field and curve-fitting figures."""
    pinn_dir = repo / "outputs" / "pinn" / run_name
    qnm_dir = repo / "outputs" / "qnm" / run_name
    fd = pinn_dir / f"{run_name}_fd.npz"
    pinn = pinn_dir / f"{run_name}_pinn.npz"
    return [
        WorkflowStep.command(
            f"replot_fields_{run_name}",
            python_command(
                python,
                repo,
                "replot_repro_from_npz.py",
                "--run",
                run_name,
                "--config",
                config,
            ),
            description="regenerate the standard field comparison figures from NPZ",
            requires=(config, fd, pinn),
            produces=(
                pinn_dir / "snapshots.png",
                pinn_dir / "abs_diff_snapshots.png",
                pinn_dir / "error_heatmap.png",
            ),
            scientific_role="field snapshots and pointwise-error figure",
        ),
        WorkflowStep.command(
            f"replot_curve_fit_{run_name}",
            python_command(
                python,
                repo,
                "plot_curve_fitting.py",
                "--config",
                config,
                "--patel-style",
            ),
            description="regenerate the controlled-baseline M1/M2 overlay",
            requires=(
                config,
                fd,
                pinn,
                qnm_dir / "fd_method1.json",
                qnm_dir / "fd_method2.json",
                qnm_dir / "pinn_method1.json",
                qnm_dir / "pinn_method2.json",
            ),
            produces=(qnm_dir / "curve_fitting.png", pinn_dir / "curve_fitting.png"),
            scientific_role="M1/M2 curve-fit comparison figure",
        ),
    ]


def _shared_report_figure_steps(repo: Path, python: str) -> list[WorkflowStep]:
    """Generate report figures shared by the Schwarzschild methods section."""
    zerilli_fd = repo / "outputs" / "pinn" / "zerilli_l2_paper" / "zerilli_l2_paper_fd.npz"
    background = repo / "outputs" / "background"
    pinn = repo / "outputs" / "pinn"
    return [
        WorkflowStep.command(
            "plot_report_background_figures",
            python_command(python, repo, "plot_background_figures.py"),
            description="regenerate the four analytic background figures used by the report",
            produces=tuple(
                background / filename
                for filename in (
                    "zerilli_potential.pdf",
                    "tortoise_map.pdf",
                    "kerr_spectrum.pdf",
                    "kerr_horizons.pdf",
                )
            ),
            scientific_role="analytic Schwarzschild and Kerr background figures",
        ),
        WorkflowStep.command(
            "plot_zerilli_fd_surface_full",
            python_command(
                python,
                repo,
                "plot_3d_waveform.py",
                "--data",
                zerilli_fd,
                "--out",
                pinn / "waveform_3d_full.png",
            ),
            description="regenerate the full-domain Zerilli FD surface",
            requires=(zerilli_fd,),
            produces=(pinn / "waveform_3d_full.png",),
            scientific_role="methods-section FD reference surface",
        ),
        WorkflowStep.command(
            "plot_zerilli_fd_surface_observer_zoom",
            python_command(
                python,
                repo,
                "plot_3d_waveform.py",
                "--data",
                zerilli_fd,
                "--out",
                pinn / "waveform_3d_zoom.png",
                "--zoom-x",
                "-20",
                "80",
            ),
            description="regenerate the report's x/M in [-20, 80] observer-region surface",
            requires=(zerilli_fd,),
            produces=(pinn / "waveform_3d_zoom.png",),
            scientific_role="methods-section observer-region FD surface",
        ),
    ]


def _make_plan(
    *,
    mode: str | WorkflowMode,
    stage: str | WorkflowStage,
    repo_dir: str | os.PathLike[str] | None,
    run_dir: str | os.PathLike[str] | None,
    python_executable: str | None,
    resume: bool,
) -> WorkflowPlan:
    """Construct the selected workflow plan without executing numerical code."""
    selected_mode = _mode(mode)
    selected_stage = _stage(stage)
    repo, metadata = resolve_directories(WORKFLOW_NAME, selected_mode.value, repo_dir, run_dir)
    python = python_executable or sys.executable
    steps: list[WorkflowStep] = []

    if selected_mode is WorkflowMode.SMOKE:
        if selected_stage in (WorkflowStage.EXTRACT,):
            raise ValueError("smoke mode validates fields, not scientific QNM extraction")
        for report_name, potential, _ in REPRODUCTION_RUNS:
            run_name = f"smoke_{report_name}"
            config = metadata / f"{run_name}.yaml"
            if selected_stage in (WorkflowStage.ALL, WorkflowStage.TRAIN):
                steps.extend(
                    (
                        WorkflowStep.write_json(
                            f"write_config_{run_name}",
                            config,
                            _smoke_config(run_name, potential),
                            description="write a reduced, non-reportable PINN config",
                        ),
                        _train_step(repo, python, run_name, config, resume=False),
                    )
                )
            if selected_stage in (WorkflowStage.ALL, WorkflowStage.REPLOT):
                if selected_stage is WorkflowStage.REPLOT:
                    steps.append(
                        WorkflowStep.write_json(
                            f"write_config_{run_name}",
                            config,
                            _smoke_config(run_name, potential),
                            description="restore the reduced smoke config metadata",
                        )
                    )
                # Smoke mode validates field generation and plotting only.
                field_root = repo / "outputs" / "pinn" / run_name
                steps.append(
                    WorkflowStep.command(
                        f"replot_fields_{run_name}",
                        python_command(
                            python,
                            repo,
                            "replot_repro_from_npz.py",
                            "--run",
                            run_name,
                            "--config",
                            config,
                        ),
                        description="verify that smoke fields can be replotted",
                        requires=(
                            config,
                            field_root / f"{run_name}_fd.npz",
                            field_root / f"{run_name}_pinn.npz",
                        ),
                        produces=(
                            field_root / "snapshots.png",
                            field_root / "abs_diff_snapshots.png",
                            field_root / "error_heatmap.png",
                        ),
                    )
                )
    else:
        for run_name, _potential, config_relative in REPRODUCTION_RUNS:
            config = repo / config_relative
            if selected_stage is WorkflowStage.TRAIN or (
                selected_stage is WorkflowStage.ALL and selected_mode is WorkflowMode.TRAIN
            ):
                steps.append(_train_step(repo, python, run_name, config, resume=resume))
            if selected_stage in (WorkflowStage.ALL, WorkflowStage.EXTRACT):
                steps.extend(_extract_steps(repo, python, run_name, config))
            if selected_stage in (WorkflowStage.ALL, WorkflowStage.REPLOT):
                steps.extend(_replot_steps(repo, python, run_name, config))
        if selected_stage in (WorkflowStage.ALL, WorkflowStage.REPLOT):
            steps.extend(_shared_report_figure_steps(repo, python))

    return WorkflowPlan(
        workflow=WORKFLOW_NAME,
        mode=selected_mode.value,
        stage=selected_stage.value,
        repo_dir=repo,
        run_dir=metadata,
        python_executable=python,
        steps=tuple(steps),
        contract={
            "reported_configs": [item[2] for item in REPRODUCTION_RUNS],
            "potentials": ["Zerilli", "Regge-Wheeler"],
            "ell": 2,
            "reported_qnm_methods": ["M1", "M2"],
            "report_selector": (
                "retrospective Leaver-closest value, selected separately for "
                "frequency and damping time over M1/M2"
            ),
            "reference_use": "post-fit error calculation and report selection only",
            "qnm_window": [10.0, 50.0],
            "observer_xq": 10.0,
            "fd_handoff": (
                "run_pinn writes FD NPZ below outputs/pinn; the workflow copies "
                "it to the outputs/fd compatibility path used by extract_qnm"
            ),
            "shared_report_figures": {
                "background": "scripts/plot_background_figures.py",
                "zerilli_surface_zoom": [-20.0, 80.0],
            },
            "smoke_reportable": False,
        },
        notes=(
            "Only M1 and M2 belong to the report's controlled comparison; later "
            "M3-M5 files in the saved output tree are not part of this workflow.",
            "Reported mode loads saved fields and checkpoints from the selected "
            "external run directory.",
        ),
    )


def build_plan(
    *,
    mode: str | WorkflowMode = WorkflowMode.REPORTED,
    stage: str | WorkflowStage = WorkflowStage.ALL,
    repo_dir: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    python_executable: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Return a JSON-serialisable plan without executing it.

    Parameters select the workflow mode and stage, output locations, Python
    interpreter, and whether training should resume from the most recent
    checkpoint.
    """
    return _make_plan(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        resume=resume,
    ).as_dict()


def run(
    *,
    mode: str | WorkflowMode = WorkflowMode.REPORTED,
    stage: str | WorkflowStage = WorkflowStage.ALL,
    repo_dir: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    python_executable: str | None = None,
    resume: bool = False,
    dry_run: bool = False,
    verify_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the selected stages and return their execution manifest.

    Setting ``dry_run=True`` writes the plan without launching a numerical
    program. When ``verify_outputs`` is enabled, each step must create every
    declared product before execution proceeds.
    """
    plan = _make_plan(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        resume=resume,
    )
    return execute_plan(plan, dry_run=dry_run, verify_outputs=verify_outputs)


run_reproduction = run


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reproduction workflow from command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[item.value for item in WorkflowMode], default="reported")
    parser.add_argument("--stage", choices=[item.value for item in WorkflowStage], default="all")
    parser.add_argument("--repo-dir")
    parser.add_argument("--run-dir")
    parser.add_argument("--python", dest="python_executable")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-verify-outputs", action="store_true")
    args = parser.parse_args(argv)
    manifest = run(
        mode=args.mode,
        stage=args.stage,
        repo_dir=args.repo_dir,
        run_dir=args.run_dir,
        python_executable=args.python_executable,
        resume=args.resume,
        dry_run=args.dry_run,
        verify_outputs=not args.no_verify_outputs,
    )
    print_manifest_summary(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
