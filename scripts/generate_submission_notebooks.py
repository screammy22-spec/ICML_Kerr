"""Generate the four Colab entry points for the reported workflows.

The notebooks contain environment setup, workflow invocation, result display,
and optional export cells. Numerical commands are defined in
:mod:`qnm_ringdown.workflows`, ensuring that Colab and command-line runs use the
same configurations and execution paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def markdown(source: str) -> dict:
    """Return one notebook markdown cell from dedented source text."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str, *, tags: tuple[str, ...] = ()) -> dict:
    """Return one unexecuted notebook code cell with optional cell tags."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"tags": list(tags)} if tags else {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def common_cells(workflow: str, run_label: str, notes: str) -> list[dict]:
    """Build the setup, environment, and hardware cells shared by all notebooks."""
    return [
        markdown(
            f"""
            # {run_label}

            This is the submission entry point for the **{workflow}** workflow.
            It calls the versioned Python workflow directly; it does not
            reimplement training, evaluation, QNM extraction, or plotting in
            notebook cells.

            {notes}

            `train` rebuilds the workflow from its declared configurations.
            `reported` evaluates restored fields or checkpoints and regenerates
            downstream results. `smoke` validates the execution path at reduced
            settings; its outputs are not used in the report.
            """
        ),
        code(
            f"""
            from pathlib import Path

            REPOSITORY_URL = "https://github.com/ScreaM835/QNM_Project_Fresh.git"
            REVISION = "v1.0.0"  # immutable submission tag
            REPO_DIR = Path("/content/QNM_Project_Fresh")
            RUN_MODE = "train"       # reported | train | smoke
            RUN_STAGE = "all"
            RUN_DIR = Path("/content/qnm-runs/{workflow}") / RUN_MODE
            WORKFLOW = "{workflow}"
            CPU_WORKERS = 2

            MOUNT_GOOGLE_DRIVE = False
            ARTIFACT_SOURCE = ""  # optional directory containing restored large artifacts
            SAVE_TO_DRIVE = False
            DRIVE_EXPORT_ROOT = Path("/content/drive/MyDrive/QNM_submission_runs")
            """,
            tags=("parameters",),
        ),
        code(
            """
            import os
            import subprocess
            import sys

            if MOUNT_GOOGLE_DRIVE:
                from google.colab import drive
                drive.mount("/content/drive")

            if (REPO_DIR / ".git").is_dir():
                subprocess.run(["git", "fetch", "--tags", "origin"], cwd=REPO_DIR, check=True)
            else:
                subprocess.run(["git", "clone", REPOSITORY_URL, str(REPO_DIR)], check=True)
            subprocess.run(["git", "checkout", "--detach", REVISION], cwd=REPO_DIR, check=True)
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True
            ).strip()

            os.chdir(REPO_DIR)
            os.environ.setdefault("DDE_BACKEND", "pytorch")
            os.environ.setdefault("PYTHONIOENCODING", "utf-8")
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements/colab.txt"],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
                check=True,
            )
            print(f"Checked out {commit}")
            """
        ),
        code(
            """
            import os
            import platform
            import shutil
            import torch

            print("Python:", platform.python_version())
            print("PyTorch:", torch.__version__)
            print("CUDA available:", torch.cuda.is_available())
            host_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
            disk_gib = shutil.disk_usage("/content").free / 2**30
            print(f"Host RAM: {host_gib:.1f} GiB")
            print(f"Free /content storage: {disk_gib:.1f} GiB")
            if torch.cuda.is_available():
                print("GPU:", torch.cuda.get_device_name(0))
                gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
                print(f"GPU memory: {gpu_gib:.1f} GiB")
                if WORKFLOW == "kerr-hfno" and RUN_MODE == "train" and gpu_gib <= 40:
                    print(
                        "The full Kerr batch-8 configuration may exceed this GPU's memory. "
                        "Use a higher-memory runtime or evaluate an existing checkpoint."
                    )
            elif RUN_MODE == "train":
                raise RuntimeError("Select a GPU runtime before running full training.")
            """
        ),
    ]


def plan_cell(module: str, extra_arguments: str = "") -> dict:
    """Return a cell that prints the resolved workflow plan."""
    return code(
        f"""
        import json
        from {module} import build_plan

        plan = build_plan(
            mode=RUN_MODE,
            stage=RUN_STAGE,
            repo_dir=REPO_DIR,
            run_dir=RUN_DIR,
            {extra_arguments}
        )
        print(json.dumps(plan, indent=2))
        """
    )


def restore_pinn_cell(run_names: list[str]) -> dict:
    """Return a cell that optionally imports saved PINN run directories."""
    names = repr(run_names)
    return code(
        f"""
        import shutil

        if ARTIFACT_SOURCE:
            source_root = Path(ARTIFACT_SOURCE).expanduser()
            if not source_root.is_dir():
                raise FileNotFoundError(f"Artifact source is not a directory: {{source_root}}")
            exported_pinn_root = source_root / "outputs" / "pinn"
            field_root = exported_pinn_root if exported_pinn_root.is_dir() else source_root
            for run_name in {names}:
                candidate = field_root / run_name
                if not candidate.is_dir() and source_root.name == run_name:
                    candidate = source_root
                if not candidate.is_dir():
                    print("No restored directory found for", run_name)
                    continue
                exported_qnm = source_root / "outputs" / "qnm" / run_name
                qnm_source = exported_qnm if exported_qnm.is_dir() else candidate / "qnm"
                field_destination = REPO_DIR / "outputs" / "pinn" / run_name
                field_destination.mkdir(parents=True, exist_ok=True)
                for item in candidate.iterdir():
                    if item.name == "qnm":
                        continue
                    target = field_destination / item.name
                    if item.is_dir():
                        shutil.copytree(item, target, dirs_exist_ok=True)
                    else:
                        shutil.copy2(item, target)
                if qnm_source.is_dir():
                    shutil.copytree(
                        qnm_source,
                        REPO_DIR / "outputs" / "qnm" / run_name,
                        dirs_exist_ok=True,
                    )
                print("Restored", run_name, "from", candidate)
        """
    )


def restore_schwarzschild_hfno_cell() -> dict:
    """Return a cell that optionally imports Schwarzschild hFNO products."""
    return code(
        """
        import shutil

        if ARTIFACT_SOURCE:
            source_root = Path(ARTIFACT_SOURCE).expanduser()
            if not source_root.is_dir():
                raise FileNotFoundError(f"Artifact source is not a directory: {source_root}")
            exported_hybrid_root = source_root / "outputs" / "hybrid"
            if exported_hybrid_root.is_dir():
                source_root = exported_hybrid_root
            hybrid_root = REPO_DIR / "outputs" / "hybrid"
            hybrid_root.mkdir(parents=True, exist_ok=True)
            for filename in ("dataset_sw_k4_t100.npz", "dataset_sw_k2_t100.npz"):
                source = source_root / filename
                if source.is_file():
                    shutil.copy2(source, hybrid_root / filename)
                    print("Restored", source)
            run_source = source_root / "fno_sw_gate_s1em3_t100"
            if run_source.is_dir():
                shutil.copytree(
                    run_source,
                    hybrid_root / "fno_sw_gate_s1em3_t100",
                    dirs_exist_ok=True,
                )
                print("Restored", run_source)
        """
    )


def run_cell(module: str, function: str, extra_arguments: str = "") -> dict:
    """Return a cell that executes one workflow and prints its manifest path."""
    return code(
        f"""
        from {module} import {function}

        manifest = {function}(
            mode=RUN_MODE,
            stage=RUN_STAGE,
            repo_dir=REPO_DIR,
            run_dir=RUN_DIR,
            {extra_arguments}
        )
        print("Workflow status:", manifest["status"])
        print("Manifest:", manifest.get("manifest_path", RUN_DIR / "workflow_manifest.json"))
        """
    )


def figure_cell(paths: list[str]) -> dict:
    """Return a cell that displays the requested figures when available."""
    rendered = repr(paths)
    return code(
        f"""
        from IPython.display import Image, display

        figure_paths = {rendered}
        for relative in figure_paths:
            path = REPO_DIR / relative
            if path.is_file():
                display(Image(filename=str(path)))
            else:
                print("Missing figure:", path)
        """
    )


def metric_cell(paths: list[str]) -> dict:
    """Return a cell that prints selected JSON metric files."""
    rendered = repr(paths)
    return code(
        f"""
        import json

        metric_paths = {rendered}
        for relative in metric_paths:
            path = REPO_DIR / relative
            print(f"\\n--- {{relative}} ---")
            if path.is_file():
                print(json.dumps(json.loads(path.read_text()), indent=2))
            else:
                print("Missing; inspect the workflow manifest for the failed or skipped stage.")
        """
    )


def export_cell(paths: list[str], *, include_run_dir: bool = True) -> dict:
    """Return a cell for optional timestamped export to Google Drive."""
    rendered = repr(paths)
    run_line = "sources.append(RUN_DIR)" if include_run_dir else ""
    return code(
        f"""
        import shutil
        from datetime import datetime, timezone

        sources = [REPO_DIR / relative for relative in {rendered}]
        {run_line}
        if SAVE_TO_DRIVE:
            if not MOUNT_GOOGLE_DRIVE:
                raise RuntimeError("Set MOUNT_GOOGLE_DRIVE=True before exporting.")
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            destination = (
                DRIVE_EXPORT_ROOT
                / "{Path(paths[0]).parts[1] if paths else "workflow"}"
                / timestamp
            )
            destination.mkdir(parents=True, exist_ok=False)
            for source in sources:
                if not source.exists():
                    print("Skipping missing path:", source)
                    continue
                try:
                    relative = source.relative_to(REPO_DIR)
                except ValueError:
                    relative = Path("run_metadata")
                target = destination / relative
                if source.is_dir():
                    shutil.copytree(source, target)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            print("Saved run artifacts to", destination)
        else:
            print("SAVE_TO_DRIVE=False; outputs remain in the current Colab runtime.")
        """
    )


def write_notebook(name: str, cells: list[dict]) -> None:
    """Write a deterministic version-4 notebook with the supplied cells."""
    payload = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destination = NOTEBOOK_DIR / name
    destination.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    """Generate all four workflow notebooks in the repository notebook directory."""
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

    reproduction = common_cells(
        "reproduction",
        "01 — Controlled PINN reproduction: Zerilli and Regge–Wheeler",
        "Runs both Schwarzschild $\\ell=2$ potentials with the exact controlled-baseline "
        "configurations and restricts the reported comparison to M1 and M2. Optional "
        "saved outputs can be selected from `MyDrive/qnm_repro_zerilli/`.",
    )
    reproduction += [
        restore_pinn_cell(["zerilli_l2_paper", "regge_wheeler_l2_paper"]),
        plan_cell("qnm_ringdown.workflows.reproduction"),
        run_cell("qnm_ringdown.workflows.reproduction", "run_reproduction"),
        metric_cell(
            [
                "outputs/pinn/zerilli_l2_paper/metrics.json",
                "outputs/pinn/regge_wheeler_l2_paper/metrics.json",
                "outputs/qnm/zerilli_l2_paper/pinn_method1.json",
                "outputs/qnm/zerilli_l2_paper/pinn_method2.json",
                "outputs/qnm/regge_wheeler_l2_paper/pinn_method1.json",
                "outputs/qnm/regge_wheeler_l2_paper/pinn_method2.json",
            ]
        ),
        figure_cell(
            [
                "outputs/pinn/zerilli_l2_paper/snapshots.png",
                "outputs/pinn/zerilli_l2_paper/error_heatmap.png",
                "outputs/pinn/zerilli_l2_paper/curve_fitting.png",
                "outputs/pinn/regge_wheeler_l2_paper/snapshots.png",
                "outputs/pinn/regge_wheeler_l2_paper/error_heatmap.png",
                "outputs/pinn/regge_wheeler_l2_paper/curve_fitting.png",
                "outputs/pinn/waveform_3d_full.png",
                "outputs/pinn/waveform_3d_zoom.png",
            ]
        ),
        export_cell(
            [
                "outputs/pinn/zerilli_l2_paper",
                "outputs/pinn/regge_wheeler_l2_paper",
                "outputs/qnm/zerilli_l2_paper",
                "outputs/qnm/regge_wheeler_l2_paper",
                "outputs/fd/zerilli_l2_paper_fd.npz",
                "outputs/fd/regge_wheeler_l2_paper_fd.npz",
                "outputs/pinn/waveform_3d_full.png",
                "outputs/pinn/waveform_3d_zoom.png",
                "outputs/background",
            ]
        ),
    ]
    write_notebook("01_pinn_reproduction.ipynb", reproduction)

    enhanced = common_cells(
        "enhanced-pinn",
        "02 — Enhanced Zerilli PINN",
        "Uses residual-greedy collocation and the reported 30,000-iteration L-BFGS "
        "configuration, then runs the complete M1–M5 extraction suite. Optional "
        "saved outputs can be selected from `MyDrive/qnm_forward_zerilli/`.",
    )
    enhanced += [
        restore_pinn_cell(["zerilli_l2_greedy_f03_lbfgs30k"]),
        plan_cell("qnm_ringdown.workflows.enhanced_pinn"),
        run_cell("qnm_ringdown.workflows.enhanced_pinn", "run_enhanced_pinn"),
        metric_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/metrics.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method2.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method4_two_mode.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method5_2d_scan.json",
            ]
        ),
        figure_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/snapshots.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/error_heatmap.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/loss.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/ringdown_overlay.png",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method4_stability.png",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method5_2d_heatmap.png",
            ]
        ),
        export_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k",
                "outputs/fd/zerilli_l2_greedy_f03_lbfgs30k_fd.npz",
            ]
        ),
    ]
    write_notebook("02_enhanced_pinn.ipynb", enhanced)

    schwarzschild = common_cells(
        "schwarzschild-hfno",
        "03 — Schwarzschild hybrid Fourier neural operator",
        "Training and the canonical calculation use quintic interpolation. The "
        "reported 100-configuration population evaluation retains its cubic "
        "interpolation path. Optional saved outputs can be selected from "
        "`MyDrive/qnm_t100/`.",
    )
    schwarzschild += [
        restore_schwarzschild_hfno_cell(),
        plan_cell(
            "qnm_ringdown.workflows.schwarzschild_hfno",
            "processes=CPU_WORKERS,",
        ),
        run_cell(
            "qnm_ringdown.workflows.schwarzschild_hfno",
            "run_schwarzschild_hfno",
            "processes=CPU_WORKERS,",
        ),
        metric_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/summary.json",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/canonical_sweep.json",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/protocol1_xq10_m4end100.json",
            ]
        ),
        markdown(
            """
            ## Reported Schwarzschild population-QNM summary

            The versioned `te100` result below is the source used for the report
            table and stores its summary under `medians`. The workflow result
            above uses the descriptive `m4end100` filename and stores the same
            class of population statistics under `population_medians`; analyses
            should identify the source file and field name explicitly.
            """
        ),
        metric_cell(["outputs/hybrid/fno_sw_gate_s1em3_t100/eval/protocol1_xq10_te100.json"]),
        figure_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_snapshots.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_pointwise_error_baseline.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_pointwise_error.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_ringdown_xq10.png",
            ]
        ),
        export_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100",
                "outputs/hybrid/dataset_sw_k4_t100.npz",
                "outputs/hybrid/dataset_sw_k2_t100.npz",
            ]
        ),
    ]
    write_notebook("03_schwarzschild_hfno.ipynb", schwarzschild)

    kerr = common_cells(
        "kerr-hfno",
        "04 — Kerr hyperboloidal Teukolsky hFNO",
        "Runs the reported $(\\ell,m)=(4,2)$ radial-field pipeline over spin. "
        "The manifest audits the pre-specified consensus gate separately from the "
        "retrospective per-quantity values displayed in the report. Optional saved "
        "outputs can be selected from `MyDrive/kerr_l4/`.",
    )
    kerr += [
        code(
            """
            # Validate the Kerr QNM reference before beginning corpus generation.
            import qnm
            from kerr.src.qnm_kerr_reference import kerr_qnm

            try:
                reference = kerr_qnm(0.9, 4, 2, 0)
                warmed = False
            except Exception as error:
                print("Preparing qnm reference data after:", repr(error))
                qnm.download_data()
                reference = kerr_qnm(0.9, 4, 2, 0)
                warmed = True
            print(
                "Kerr QNM preflight:",
                f"M*omega_R(a/M=0.9, l=4, m=2, n=0)={reference.M_omega_R:.6f}",
                "(cache downloaded)" if warmed else "(cache ready)",
            )
            """
        ),
        plan_cell("qnm_ringdown.workflows.kerr_hfno", "workers=CPU_WORKERS,"),
        run_cell(
            "qnm_ringdown.workflows.kerr_hfno",
            "run_kerr_hfno",
            "workers=CPU_WORKERS, artifact_sources=([ARTIFACT_SOURCE] if ARTIFACT_SOURCE else []),",
        ),
        code(
            """
            import json

            for name in ("report.json", "per_sample.json"):
                path = RUN_DIR / "output" / name
                print(f"\\n--- {path} ---")
                if path.is_file():
                    payload = json.loads(path.read_text())
                    if name == "per_sample.json":
                        print(f"{len(payload)} held-out records")
                    else:
                        print(json.dumps(payload, indent=2))
                else:
                    print("Missing; inspect workflow_manifest.json.")
            """
        ),
        code(
            """
            from IPython.display import Image, display

            for path in sorted((RUN_DIR / "output" / "figs").glob("*.png")):
                display(Image(filename=str(path)))
            """
        ),
        export_cell([], include_run_dir=True),
    ]
    write_notebook("04_kerr_hfno.ipynb", kerr)


if __name__ == "__main__":
    main()
