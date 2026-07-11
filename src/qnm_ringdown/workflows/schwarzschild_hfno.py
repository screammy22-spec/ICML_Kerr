"""Orchestrate the Schwarzschild hybrid Fourier neural operator experiment.

The workflow preserves the interpolation choices used by three parts of the
reported analysis:

* training constructs the Richardson target and numerical prior with quintic
  tensor-product interpolation from the aligned ``k=4`` and ``k=2`` corpora;
* the canonical configuration also uses the quintic prior, with M1--M4 ending
  at ``t=80 M`` and M5 scanning the full ``t=100 M`` domain;
* the 100-configuration population evaluation uses the cubic
  ``assemble_split`` path employed for the reported field and QNM metrics.

Numerical products remain below ``repo_dir/outputs`` because the training and
evaluation programs use repository-relative paths. ``run_dir`` contains the
workflow manifest and generated smoke-test configurations.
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

WORKFLOW_NAME = "schwarzschild_hfno"
DATASET_CONFIG_RELATIVE = Path("configs/hybrid_sw_dataset_t100.yaml")
TRAIN_CONFIG_RELATIVE = Path("configs/hybrid_sw_gate_s1em3_t100.yaml")
DATASET_K4_RELATIVE = Path("outputs/hybrid/dataset_sw_k4_t100.npz")
DATASET_K2_RELATIVE = Path("outputs/hybrid/dataset_sw_k2_t100.npz")
OUTPUT_RELATIVE = Path("outputs/hybrid/fno_sw_gate_s1em3_t100")


class WorkflowMode(str, Enum):
    """Available data and training modes for the Schwarzschild hFNO workflow."""

    REPORTED = "reported"
    TRAIN = "train"
    SMOKE = "smoke"


class WorkflowStage(str, Enum):
    """Independently executable stages of the Schwarzschild hFNO workflow."""

    ALL = "all"
    BUILD = "build"
    TRAIN = "train"
    EVALUATE = "evaluate"
    CANONICAL = "canonical"
    REPLOT = "replot"


def _mode(value: str | WorkflowMode) -> WorkflowMode:
    """Return ``value`` as a :class:`WorkflowMode`."""
    return value if isinstance(value, WorkflowMode) else WorkflowMode(str(value))


def _stage(value: str | WorkflowStage) -> WorkflowStage:
    """Return ``value`` as a :class:`WorkflowStage`."""
    return value if isinstance(value, WorkflowStage) else WorkflowStage(str(value))


def _smoke_dataset_config() -> dict[str, Any]:
    """Return reduced grids compatible with quintic interpolation and FNO modes."""
    return {
        "experiment": {"name": "smoke_hybrid_sw_dataset_t100"},
        "physics": {"M": 1.0, "l": 2, "potential": "zerilli", "pde_sign": "standard"},
        "domain": {"xmin": -20.0, "xmax": 60.0, "tmin": 0.0, "tmax": 10.0},
        "initial_data": {
            "A": 1.0,
            "x0": 4.0,
            "sigma": 5.0,
            "velocity_profile": "outgoing",
        },
        "fd": {"dx": 1.0, "dt": 0.25, "scheme": "rk4_mol"},
        "hybrid_sweep": {
            "M_range": [0.8, 1.2],
            "x0_range": [2.0, 6.0],
            "sigma_range": [3.0, 7.0],
            "n_train": 4,
            "n_val": 2,
            "n_test": 2,
            "seed": 0,
        },
        "workflow_metadata": {
            "source_config": DATASET_CONFIG_RELATIVE.as_posix(),
            "reportable": False,
            "purpose": "pipeline smoke test only",
        },
    }


def _smoke_train_config(dataset_k4: Path, dataset_k2: Path, output_dir: Path) -> dict[str, Any]:
    """Return a reduced hFNO training configuration for pipeline validation."""
    return {
        "experiment": {"name": "smoke_hybrid_sw_gate_s1em3_t100"},
        "dataset": {
            "path": str(dataset_k4),
            "path_k2": str(dataset_k2),
            "target_mode": "richardson",
        },
        "fno": {
            "modes_t": 8,
            "modes_x": 8,
            "hidden_channels": 8,
            "n_layers": 2,
            "domain_padding": 0.10,
            "positional_embedding": "grid",
            "output_gate": {"scale": 1.0e-3},
        },
        "train": {
            "batch_size": 2,
            "epochs_adam": 3,
            "lr_adam": 1.0e-3,
            "weight_decay": 1.0e-6,
            "epochs_lbfgs": 0,
            "lbfgs_max_iter": 2,
            "lbfgs_chunk_size": 2,
            "seed": 1234,
            "device": "cpu",
            "loss": {
                "data_weight": 1.0,
                "physics_weight": 0.0,
                "anchor_weight": 0.0,
            },
        },
        "logging": {"log_every": 1, "out_dir": str(output_dir)},
        "workflow_metadata": {
            "source_config": TRAIN_CONFIG_RELATIVE.as_posix(),
            "reportable": False,
            "purpose": "pipeline smoke test only",
        },
    }


def _build_steps(
    repo: Path,
    python: str,
    dataset_config: Path,
    dataset_k4: Path,
    dataset_k2: Path,
    *,
    smoke: bool,
) -> list[WorkflowStep]:
    """Describe construction of the aligned ``k=4`` and ``k=2`` corpora."""
    steps: list[WorkflowStep] = []
    for k, destination in ((4, dataset_k4), (2, dataset_k2)):
        argv = list(
            python_command(
                python,
                repo,
                "build_hybrid_dataset.py",
                "--config",
                dataset_config,
                "--k",
                str(k),
                "--out",
                destination,
            )
        )
        if smoke:
            argv.append("--smoke")
        steps.append(
            WorkflowStep.command(
                f"build_schwarzschild_k{k}_{'smoke' if smoke else 'reported'}_corpus",
                argv,
                description=(
                    f"build the aligned k={k} coarse/fine corpus "
                    f"({'4/2/2 smoke split' if smoke else '1000/100/100 split'})"
                ),
                requires=(dataset_config,),
                produces=(destination,),
                scientific_role=(
                    "k=4 numerical prior corpus" if k == 4 else "k=2 Richardson partner corpus"
                ),
            )
        )
    return steps


def _training_step(
    repo: Path,
    python: str,
    train_config: Path,
    dataset_k4: Path,
    dataset_k2: Path,
    output_dir: Path,
    *,
    smoke: bool,
    resume: bool,
) -> WorkflowStep:
    """Describe residual-FNO training for the selected corpus and mode."""
    argv = list(
        python_command(
            python,
            repo,
            "train_hybrid_fno.py",
            "--config",
            train_config,
        )
    )
    if smoke:
        argv.append("--smoke")
    elif resume:
        argv.append("--resume")
    return WorkflowStep.command(
        "train_schwarzschild_hfno_smoke" if smoke else "train_schwarzschild_hfno",
        argv,
        description=("train the gated residual FNO against the quintic Richardson target"),
        requires=(train_config, dataset_k4, dataset_k2),
        produces=(
            output_dir / "model_best.pt",
            output_dir / "model_last.pt",
            output_dir / "history.json",
        ),
        scientific_role=("quintic k=4 prior plus p=2 Richardson correction; no fine field in loss"),
    )


def _reported_evaluation_steps(
    repo: Path,
    python: str,
    train_config: Path,
    dataset_config: Path,
    dataset_k4: Path,
    output_dir: Path,
    *,
    processes: int,
) -> list[WorkflowStep]:
    """Describe the reported population field and QNM evaluations."""
    model = output_dir / "model_best.pt"
    eval_dir = output_dir / "eval"
    return [
        WorkflowStep.command(
            "evaluate_reported_population_field_cubic",
            python_command(
                python,
                repo,
                "eval_hybrid_sw.py",
                "--config",
                train_config,
                "--n",
                "100",
                "--xq",
                "2",
                "10",
                "--t_start",
                "10",
                "--t_end",
                "100",
            ),
            description="evaluate all 100 test configurations with the reported cubic protocol",
            requires=(train_config, dataset_k4, model),
            produces=(eval_dir / "summary.json", eval_dir / "per_sample.json"),
            scientific_role=(
                "reported population field errors; assemble_split uses cubic interpolation"
            ),
        ),
        WorkflowStep.command(
            "extract_reported_population_qnm_cubic",
            python_command(
                python,
                repo,
                "eval_hybrid_protocol1.py",
                "--config",
                train_config,
                "--dataset-config",
                dataset_config,
                "--n",
                "100",
                "--t_start",
                "10",
                "--t_end_m4",
                "100",
                "--procs",
                str(processes),
            ),
            description="run the printed M1--M5 protocol on the 100-field cubic population",
            requires=(train_config, dataset_config, dataset_k4, model),
            produces=(
                eval_dir / "protocol1_xq10_m4end100.json",
                eval_dir / "protocol1_xq10_m4end100_per_sample.json",
            ),
            scientific_role=(
                "reported population QNM table; M4 ends at 100 and M5 scans the full domain"
            ),
        ),
    ]


def _smoke_evaluation_step(
    repo: Path,
    python: str,
    train_config: Path,
    dataset_k4: Path,
    output_dir: Path,
) -> WorkflowStep:
    """Describe one reduced hFNO inference and extraction check."""
    return WorkflowStep.command(
        "evaluate_schwarzschild_hfno_smoke",
        python_command(
            python,
            repo,
            "eval_hybrid_sw.py",
            "--config",
            train_config,
            "--n",
            "1",
            "--xq",
            "2",
            "--t_start",
            "1",
            "--t_end",
            "8",
        ),
        description="exercise one smoke inference and the guarded extraction stack",
        requires=(train_config, dataset_k4, output_dir / "model_best.pt"),
        produces=(
            output_dir / "eval" / "summary.json",
            output_dir / "eval" / "per_sample.json",
        ),
        scientific_role="pipeline validation only; resulting metrics are not reportable",
    )


def _canonical_step(
    repo: Path,
    python: str,
    train_config: Path,
    dataset_config: Path,
    output_dir: Path,
) -> WorkflowStep:
    """Describe evaluation of the canonical Schwarzschild configuration."""
    return WorkflowStep.command(
        "evaluate_canonical_configuration_quintic_t80",
        python_command(
            python,
            repo,
            "hybrid_canonical_sweep.py",
            "--config",
            train_config,
            "--dataset-config",
            dataset_config,
            "--xq",
            "10",
            "--t_start",
            "10",
            "--t_end",
            "80",
        ),
        description="evaluate the canonical (M,x0,sigma)=(1,4,5) field at xq=10",
        requires=(train_config, dataset_config, output_dir / "model_best.pt"),
        produces=(output_dir / "eval" / "canonical_sweep.json",),
        scientific_role=("quintic prior; M1--M4 use [10,80] M while M5 scans through 100 M"),
    )


def _replot_steps(
    repo: Path,
    python: str,
    train_config: Path,
    dataset_config: Path,
    output_dir: Path,
) -> list[WorkflowStep]:
    """Describe regeneration of the Schwarzschild hFNO report figures."""
    eval_dir = output_dir / "eval"
    figures = output_dir / "figs"
    cache = output_dir / "field_cache" / "canonical.npz"
    return [
        WorkflowStep.command(
            "replot_schwarzschild_hfno_core_figures",
            python_command(
                python,
                repo,
                "make_hybrid_paper_figs.py",
                "--config",
                train_config,
                "--dataset-cfg",
                dataset_config,
                "--recompute",
            ),
            description="recompute the quintic canonical cache and core paper figures",
            requires=(
                train_config,
                dataset_config,
                output_dir / "model_best.pt",
                output_dir / "history.json",
                eval_dir / "summary.json",
                eval_dir / "per_sample.json",
            ),
            produces=tuple(
                [cache]
                + [
                    figures / filename
                    for filename in (
                        "hybrid_snapshots.png",
                        "hybrid_abs_diff_snapshots.png",
                        "hybrid_pointwise_error.png",
                        "hybrid_pointwise_error_baseline.png",
                        "grad_vs_error.png",
                        "hybrid_ringdown_xq2.png",
                        "hybrid_plateau_m4_xq2.png",
                        "hybrid_plateau_m5_xq2.png",
                        "hybrid_loss.png",
                        "hybrid_population_scatter.png",
                    )
                ]
            ),
            scientific_role="quintic canonical field cache and report field diagnostics",
        ),
        WorkflowStep.command(
            "replot_schwarzschild_hfno_xq10_figures",
            python_command(
                python,
                repo,
                "make_hybrid_figs_xq10.py",
                "--config",
                train_config,
            ),
            description="regenerate final xq=10 canonical and population figures",
            requires=(train_config, cache, eval_dir / "per_sample.json"),
            produces=tuple(
                figures / filename
                for filename in (
                    "hybrid_ringdown_xq10.png",
                    "hybrid_method4_xq10.json",
                    "hybrid_plateau_m4_xq10.png",
                    "hybrid_plateau_m5_xq10.png",
                    "hybrid_population_scatter_xq10.png",
                )
            ),
            scientific_role="final xq=10 figures; canonical M4 uses t_end=80",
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
    processes: int | None,
) -> WorkflowPlan:
    """Construct the selected workflow plan without executing numerical code."""
    selected_mode = _mode(mode)
    selected_stage = _stage(stage)
    repo, metadata = resolve_directories(WORKFLOW_NAME, selected_mode.value, repo_dir, run_dir)
    python = python_executable or sys.executable
    n_processes = int(processes if processes is not None else min(12, os.cpu_count() or 1))
    if n_processes < 1:
        raise ValueError("processes must be at least one")

    smoke = selected_mode is WorkflowMode.SMOKE
    if smoke:
        dataset_config = metadata / "hybrid_sw_dataset_smoke.yaml"
        train_config = metadata / "hybrid_sw_hfno_smoke.yaml"
        smoke_root = repo / "outputs" / "workflow_smoke" / WORKFLOW_NAME
        dataset_k4 = smoke_root / "dataset_sw_k4_smoke.npz"
        dataset_k2 = smoke_root / "dataset_sw_k2_smoke.npz"
        output_dir = smoke_root / "run"
    else:
        dataset_config = repo / DATASET_CONFIG_RELATIVE
        train_config = repo / TRAIN_CONFIG_RELATIVE
        dataset_k4 = repo / DATASET_K4_RELATIVE
        dataset_k2 = repo / DATASET_K2_RELATIVE
        output_dir = repo / OUTPUT_RELATIVE

    steps: list[WorkflowStep] = []
    if smoke:
        steps.extend(
            (
                WorkflowStep.write_json(
                    "write_schwarzschild_hfno_smoke_dataset_config",
                    dataset_config,
                    _smoke_dataset_config(),
                    description="write the reduced coarse/fine corpus config",
                ),
                WorkflowStep.write_json(
                    "write_schwarzschild_hfno_smoke_train_config",
                    train_config,
                    _smoke_train_config(dataset_k4, dataset_k2, output_dir),
                    description="write the reduced gated-FNO training config",
                ),
            )
        )

    include_build = selected_stage is WorkflowStage.BUILD or (
        selected_stage is WorkflowStage.ALL
        and selected_mode in (WorkflowMode.TRAIN, WorkflowMode.SMOKE)
    )
    include_train = selected_stage is WorkflowStage.TRAIN or (
        selected_stage is WorkflowStage.ALL
        and selected_mode in (WorkflowMode.TRAIN, WorkflowMode.SMOKE)
    )
    include_evaluate = selected_stage in (
        WorkflowStage.EVALUATE,
        WorkflowStage.ALL,
    )
    include_canonical = selected_stage is WorkflowStage.CANONICAL or (
        selected_stage is WorkflowStage.ALL and not smoke
    )
    include_replot = selected_stage is WorkflowStage.REPLOT or (
        selected_stage is WorkflowStage.ALL and not smoke
    )

    if include_build:
        steps.extend(
            _build_steps(
                repo,
                python,
                dataset_config,
                dataset_k4,
                dataset_k2,
                smoke=smoke,
            )
        )
    if include_train:
        steps.append(
            _training_step(
                repo,
                python,
                train_config,
                dataset_k4,
                dataset_k2,
                output_dir,
                smoke=smoke,
                resume=resume,
            )
        )
    if include_evaluate:
        if smoke:
            steps.append(_smoke_evaluation_step(repo, python, train_config, dataset_k4, output_dir))
        else:
            steps.extend(
                _reported_evaluation_steps(
                    repo,
                    python,
                    train_config,
                    dataset_config,
                    dataset_k4,
                    output_dir,
                    processes=n_processes,
                )
            )
    if include_canonical:
        if smoke:
            raise ValueError("canonical stage is not defined for shortened smoke fields")
        steps.append(_canonical_step(repo, python, train_config, dataset_config, output_dir))
    if include_replot:
        if smoke:
            raise ValueError("report replot stage is not defined for smoke artifacts")
        steps.extend(_replot_steps(repo, python, train_config, dataset_config, output_dir))

    return WorkflowPlan(
        workflow=WORKFLOW_NAME,
        mode=selected_mode.value,
        stage=selected_stage.value,
        repo_dir=repo,
        run_dir=metadata,
        python_executable=python,
        steps=tuple(steps),
        contract={
            "dataset_config": DATASET_CONFIG_RELATIVE.as_posix(),
            "training_config": TRAIN_CONFIG_RELATIVE.as_posix(),
            "population_size": 100,
            "family": {
                "M": [0.8, 1.2],
                "x0": [2.0, 6.0],
                "sigma": [3.0, 7.0],
            },
            "training": {
                "prior": "k=4 coarse solve",
                "richardson_pair": "k=4 and k=2, p=2",
                "interpolation": "quintic RectBivariateSpline",
                "target": "Phi_R - upsampled k=4 prior",
            },
            "reported_population": {
                "interpolation": "reported cubic assemble_split",
                "field_script": "scripts/eval_hybrid_sw.py --n 100 --t_end 100",
                "qnm_script": ("scripts/eval_hybrid_protocol1.py --n 100 --t_end_m4 100"),
                "qnm_source_of_record": "protocol1 population medians",
                "report_selector": (
                    "M4 has the smallest population-median error for both "
                    "frequency and damping time in the reported table"
                ),
                "tracked_legacy_file": "eval/protocol1_xq10_te100.json",
                "generated_current_file": "eval/protocol1_xq10_m4end100.json",
                "schema_qualification": (
                    "the supplied report record uses the medians schema; "
                    "current runs write the population_medians schema"
                ),
            },
            "canonical": {
                "configuration": {"M": 1.0, "x0": 4.0, "sigma": 5.0},
                "observer_xq": 10.0,
                "interpolation": "quintic RectBivariateSpline",
                "M1_to_M4_window": [10.0, 80.0],
                "M5_window": [10.0, 100.0],
                "report_selector": "M5 frequency and M4 damping time",
            },
            "smoke_reportable": False,
            "processes": n_processes,
        },
        notes=(
            "The cubic population protocol is retained to reproduce the report; "
            "training and canonical evaluation use quintic interpolation.",
            "The canonical and training paths are quintic and must not be "
            "inferred from eval_hybrid_sw.py.",
            "Train mode generates the full corpora and model_best.pt; reported "
            "mode loads them from the selected external run directory.",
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
    processes: int | None = None,
) -> dict[str, Any]:
    """Return the JSON-serialisable workflow plan without executing it.

    The plan records the distinction between the cubic population evaluation
    and quintic training/canonical paths, together with every command and
    expected product.
    """
    return _make_plan(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        resume=resume,
        processes=processes,
    ).as_dict()


def run(
    *,
    mode: str | WorkflowMode = WorkflowMode.REPORTED,
    stage: str | WorkflowStage = WorkflowStage.ALL,
    repo_dir: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    python_executable: str | None = None,
    resume: bool = False,
    processes: int | None = None,
    dry_run: bool = False,
    verify_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the selected stages and return the run manifest.

    ``processes`` controls parallel QNM extraction. ``dry_run`` serialises the
    plan without executing it, and ``verify_outputs`` enforces each step's
    declared products.
    """
    plan = _make_plan(
        mode=mode,
        stage=stage,
        repo_dir=repo_dir,
        run_dir=run_dir,
        python_executable=python_executable,
        resume=resume,
        processes=processes,
    )
    return execute_plan(plan, dry_run=dry_run, verify_outputs=verify_outputs)


run_schwarzschild_hfno = run


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Schwarzschild hFNO workflow from command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[item.value for item in WorkflowMode], default="reported")
    parser.add_argument("--stage", choices=[item.value for item in WorkflowStage], default="all")
    parser.add_argument("--repo-dir")
    parser.add_argument("--run-dir")
    parser.add_argument("--python", dest="python_executable")
    parser.add_argument("--processes", type=int)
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
        processes=args.processes,
        resume=args.resume,
        dry_run=args.dry_run,
        verify_outputs=not args.no_verify_outputs,
    )
    print_manifest_summary(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
