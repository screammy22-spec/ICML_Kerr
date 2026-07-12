"""Generate the four Colab entry points for the reported workflows.

The notebooks contain environment setup, workflow invocation, result display,
and optional Drive export cells. Numerical commands are defined in
:mod:`qnm_ringdown.workflows`, ensuring that Colab and command-line runs use the
same configurations and execution paths.
"""

from __future__ import annotations

import hashlib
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
            `smoke` validates the execution path at reduced settings; its
            outputs are not used in the report.

            For full training, prefer a Colab A100 with the High-RAM runtime
            shape or a G4-class high-memory CUDA environment where available.
            Smoke mode can use a smaller compatible CUDA GPU.
            """
        ),
        markdown(
            """
            ## Configure the run

            Set the repository revision, execution mode, workflow stage and output
            locations used by every later cell. For an initial interface check, change
            `RUN_MODE` to `"smoke"` and keep `RUN_STAGE="all"` so the reduced workflow is
            exercised end to end. Google Drive mounting and export are optional and can
            be disabled for a temporary smoke run.
            """
        ),
        code(
            f"""
            from pathlib import Path

            REPOSITORY_URL = "https://gitlab.developers.cam.ac.uk/phy/data-intensive-science-mphil/assessments/projects/ycc44.git"
            REVISION = "main"
            REPO_DIR = Path("/content/ycc44")
            RUN_MODE = "train"       # train | smoke
            RUN_STAGE = "all"
            RUN_DIR = Path("/content/qnm-runs/{workflow}") / RUN_MODE
            WORKFLOW = "{workflow}"
            CPU_WORKERS = 8  # adjust to available CPU cores and RAM

            MOUNT_GOOGLE_DRIVE = True
            SAVE_TO_DRIVE = True
            DRIVE_EXPORT_ROOT = Path("/content/drive/MyDrive/QNM_submission_runs")
            """,
            tags=("parameters",),
        ),
        markdown(
            """
            ## Clone and install the submitted revision

            Authenticate to the private GitLab repository using the `GITLAB_TOKEN`
            Colab Secret, clone or refresh the repository, and detach at the requested
            revision. This cell installs pinned project packages while retaining compatible
            Colab builds of NumPy, SciPy and PyTorch, installs the project in editable mode,
            and exposes its `src` directory to the live kernel without shadowing installed
            packages. It then verifies both `qnm_ringdown` and the external `qnm` package.
            The temporary Git askpass script and token reference are removed after Git.
            """
        ),
        code(
            """
            import os
            import subprocess
            import sys

            if MOUNT_GOOGLE_DRIVE:
                from google.colab import drive
                drive.mount("/content/drive")

            from google.colab import userdata

            try:
                gitlab_token = userdata.get("GITLAB_TOKEN")
            except Exception as error:
                raise RuntimeError(
                    "Grant this notebook access to the GITLAB_TOKEN Colab Secret."
                ) from error
            if not gitlab_token:
                raise RuntimeError(
                    "Add a Colab Secret named GITLAB_TOKEN containing a rotated GitLab "
                    "token with read_repository access."
                )
            askpass_path = Path("/tmp/qnm_gitlab_askpass.sh")
            askpass_lines = [
                "#!/bin/sh",
                'case "$1" in',
                '  *Username*) printf "%s" oauth2 ;;',
                '  *) printf "%s" "$GITLAB_TOKEN" ;;',
                "esac",
            ]
            askpass_path.write_text(chr(10).join(askpass_lines) + chr(10), encoding="utf-8")
            askpass_path.chmod(0o700)
            git_environment = os.environ.copy()
            git_environment.update(
                {
                    "GIT_ASKPASS": str(askpass_path),
                    "GIT_TERMINAL_PROMPT": "0",
                    "GITLAB_TOKEN": gitlab_token,
                }
            )

            try:
                if (REPO_DIR / ".git").is_dir():
                    subprocess.run(
                        ["git", "fetch", "--tags", "origin"],
                        cwd=REPO_DIR,
                        env=git_environment,
                        check=True,
                    )
                else:
                    subprocess.run(
                        ["git", "clone", REPOSITORY_URL, str(REPO_DIR)],
                        env=git_environment,
                        check=True,
                    )
            finally:
                askpass_path.unlink(missing_ok=True)
                git_environment.pop("GITLAB_TOKEN", None)
                del gitlab_token
            checkout_target = f"origin/{REVISION}" if REVISION == "main" else REVISION
            subprocess.run(
                ["git", "checkout", "--detach", checkout_target], cwd=REPO_DIR, check=True
            )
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
            repository_source = str(REPO_DIR / "src")
            if repository_source not in sys.path:
                sys.path.append(repository_source)
            import numpy
            import qnm
            import qnm_ringdown
            import scipy

            print("Package:", qnm_ringdown.__file__)
            print("qnm package:", qnm.__file__)
            print("Numerical stack:", f"NumPy {numpy.__version__}, SciPy {scipy.__version__}")
            print(f"Checked out {commit}")
            """
        ),
        markdown(
            """
            ## Inspect the Colab runtime

            Report the Python, PyTorch, CUDA, host-memory, storage and GPU configuration
            seen by the workflow. Full training stops when no CUDA device is available;
            the Kerr training path also warns when the selected GPU may not have enough
            memory for its reported batch size. Smoke mode remains a reduced execution
            check and does not validate scientific accuracy.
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


def plan_explanation() -> dict:
    """Describe the non-executing workflow-plan preview."""
    return markdown(
        """
        ## Review the resolved workflow plan

        Construct and print the ordered execution plan for the selected mode and stage
        without running the scientific commands. This provides a preflight view of the
        scripts, configuration files, expected inputs and outputs that the workflow
        orchestrator will use. Inspect this JSON before continuing, especially after
        changing `RUN_MODE`, `RUN_STAGE` or the worker count.
        """
    )


def run_explanation() -> dict:
    """Describe canonical workflow execution and its manifest."""
    return markdown(
        """
        ## Execute the workflow

        Run the canonical orchestrator for the selected mode and stage. In `smoke` mode
        this uses deliberately reduced configurations to exercise the execution path; in
        `train` mode it can perform long data-generation, optimisation, evaluation and
        plotting stages. The returned manifest records status, commands, inputs, outputs,
        timings, environment details and the checked-out Git revision. Continue only after
        the cell reports `Workflow status: completed`.
        """
    )


def metric_explanation() -> dict:
    """Describe display of selected JSON metric files."""
    return markdown(
        """
        ## Inspect generated metrics

        Read and print the selected JSON metric files so their field errors, QNM estimates
        and metadata can be inspected without opening files manually. Missing files are
        reported explicitly and should be checked against the workflow manifest. Values
        produced in `smoke` mode validate plumbing only and must not be compared with or
        substituted for the reported scientific results.
        """
    )


def figure_explanation() -> dict:
    """Describe inline rendering of generated PNG figures."""
    return markdown(
        """
        ## Display generated figures

        Load the expected PNG outputs and render each available figure inline for visual
        inspection. A missing path is reported rather than hidden, which helps distinguish
        an intentionally omitted smoke-mode product from an incomplete workflow stage.
        Displaying these files does not recompute or alter the underlying numerical results.
        """
    )


def export_explanation() -> dict:
    """Describe optional timestamped Google Drive export."""
    return markdown(
        """
        ## Optionally export the run outputs

        Copy existing workflow products and the run manifest into a new UTC-timestamped
        directory under `DRIVE_EXPORT_ROOT` when `SAVE_TO_DRIVE=True`. The source tree is
        preserved, missing optional paths are listed, and an existing destination is never
        overwritten. When export is disabled, outputs remain only in the current Colab
        runtime and will disappear when that runtime is deleted.
        """
    )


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


def figure_cell(paths: list[str], *, smoke_paths: list[str] | None = None) -> dict:
    """Return a cell that displays the requested figures when available."""
    rendered = repr(paths)
    path_expression = (
        rendered
        if smoke_paths is None
        else f'{repr(smoke_paths)} if RUN_MODE == "smoke" else {rendered}'
    )
    return code(
        f"""
        from IPython.display import Image, display

        figure_paths = {path_expression}
        if not figure_paths:
            print("No report figures are expected for this smoke workflow.")
        for relative in figure_paths:
            path = REPO_DIR / relative
            if path.is_file():
                display(Image(filename=str(path)))
            else:
                print("Missing figure:", path)
        """
    )


def metric_cell(paths: list[str], *, smoke_paths: list[str] | None = None) -> dict:
    """Return a cell that prints selected JSON metric files."""
    rendered = repr(paths)
    path_expression = (
        rendered
        if smoke_paths is None
        else f'{repr(smoke_paths)} if RUN_MODE == "smoke" else {rendered}'
    )
    return code(
        f"""
        import json

        metric_paths = {path_expression}
        if not metric_paths:
            print("No additional reported metrics are expected for this smoke workflow.")
        missing_metrics = []
        for relative in metric_paths:
            path = REPO_DIR / relative
            print(f"\\n--- {{relative}} ---")
            if path.is_file():
                print(json.dumps(json.loads(path.read_text()), indent=2))
            else:
                missing_metrics.append(relative)
                print("Missing; inspect the workflow manifest for the failed or skipped stage.")
        if missing_metrics:
            current_manifest = globals().get("manifest")
            if current_manifest:
                print(
                    "\\nWorkflow selection:",
                    f"mode={{current_manifest.get('mode')}},",
                    f"stage={{current_manifest.get('stage')}},",
                    f"status={{current_manifest.get('status')}}",
                )
                for execution in current_manifest.get("executions", []):
                    print(
                        " -",
                        execution.get("step"),
                        execution.get("status"),
                        execution.get("error", ""),
                    )
                print("Manifest:", current_manifest.get("manifest_path"))
            else:
                print("Rerun the workflow execution cell before inspecting metrics.")
        """
    )


def export_cell(
    paths: list[str],
    *,
    include_run_dir: bool = True,
    smoke_paths: list[str] | None = None,
    export_group: str | None = None,
) -> dict:
    """Return a cell for optional timestamped export to Google Drive."""
    rendered = repr(paths)
    path_expression = (
        rendered
        if smoke_paths is None
        else f'{repr(smoke_paths)} if RUN_MODE == "smoke" else {rendered}'
    )
    run_line = "sources.append(RUN_DIR)" if include_run_dir else ""
    destination_group = export_group or (Path(paths[0]).parts[1] if paths else "workflow")
    return code(
        f"""
        import shutil
        from datetime import datetime, timezone

        source_paths = {path_expression}
        sources = [REPO_DIR / relative for relative in source_paths]
        {run_line}
        if SAVE_TO_DRIVE:
            if not MOUNT_GOOGLE_DRIVE:
                raise RuntimeError("Set MOUNT_GOOGLE_DRIVE=True before exporting.")
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            destination = (
                DRIVE_EXPORT_ROOT
                / "{destination_group}"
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
            print("Saved run outputs to", destination)
        else:
            print("SAVE_TO_DRIVE=False; outputs remain in the current Colab runtime.")
        """
    )


def write_notebook(name: str, cells: list[dict]) -> None:
    """Write a deterministic version-4 notebook with the supplied cells."""
    for index, cell in enumerate(cells):
        cell_id = hashlib.sha256(f"{name}:{index}:{cell['cell_type']}".encode()).hexdigest()[:8]
        cell["id"] = cell_id
        cell["metadata"]["id"] = cell_id
        cell["metadata"]["language"] = "python" if cell["cell_type"] == "code" else "markdown"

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
    destination.write_bytes((json.dumps(payload, indent=1) + "\n").encode("utf-8"))


def main() -> None:
    """Generate all four workflow notebooks in the repository notebook directory."""
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

    reproduction = common_cells(
        "reproduction",
        "01 — Controlled PINN reproduction: Zerilli and Regge–Wheeler",
        "Runs both Schwarzschild $\\ell=2$ potentials with the exact controlled-baseline "
        "configurations and restricts the reported comparison to M1 and M2.",
    )
    reproduction += [
        plan_explanation(),
        plan_cell("qnm_ringdown.workflows.reproduction"),
        run_explanation(),
        run_cell("qnm_ringdown.workflows.reproduction", "run_reproduction"),
        metric_explanation(),
        metric_cell(
            [
                "outputs/pinn/zerilli_l2_paper/metrics.json",
                "outputs/pinn/regge_wheeler_l2_paper/metrics.json",
                "outputs/qnm/zerilli_l2_paper/pinn_method1.json",
                "outputs/qnm/zerilli_l2_paper/pinn_method2.json",
                "outputs/qnm/regge_wheeler_l2_paper/pinn_method1.json",
                "outputs/qnm/regge_wheeler_l2_paper/pinn_method2.json",
            ],
            smoke_paths=[
                "outputs/pinn/smoke_zerilli_l2_paper/metrics.json",
                "outputs/pinn/smoke_regge_wheeler_l2_paper/metrics.json",
            ],
        ),
        figure_explanation(),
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
            ],
            smoke_paths=[
                "outputs/pinn/smoke_zerilli_l2_paper/snapshots.png",
                "outputs/pinn/smoke_zerilli_l2_paper/error_heatmap.png",
                "outputs/pinn/smoke_regge_wheeler_l2_paper/snapshots.png",
                "outputs/pinn/smoke_regge_wheeler_l2_paper/error_heatmap.png",
            ],
        ),
        export_explanation(),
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
            ],
            smoke_paths=[
                "outputs/pinn/smoke_zerilli_l2_paper",
                "outputs/pinn/smoke_regge_wheeler_l2_paper",
            ],
            export_group="pinn",
        ),
    ]
    write_notebook("01_pinn_reproduction.ipynb", reproduction)

    enhanced = common_cells(
        "enhanced-pinn",
        "02 — Enhanced Zerilli PINN",
        "Uses residual-greedy collocation and the reported 30,000-iteration L-BFGS "
        "configuration, then runs the complete M1–M5 extraction suite.",
    )
    enhanced += [
        plan_explanation(),
        plan_cell("qnm_ringdown.workflows.enhanced_pinn"),
        run_explanation(),
        run_cell("qnm_ringdown.workflows.enhanced_pinn", "run_enhanced_pinn"),
        metric_explanation(),
        metric_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/metrics.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method2.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method4_two_mode.json",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method5_2d_scan.json",
            ],
            smoke_paths=[
                "outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k/metrics.json"
            ],
        ),
        figure_explanation(),
        figure_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/snapshots.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/error_heatmap.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/loss.png",
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k/ringdown_overlay.png",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method4_stability.png",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k/pinn_method5_2d_heatmap.png",
            ],
            smoke_paths=[
                "outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k/snapshots.png",
                "outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k/error_heatmap.png",
                "outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k/loss.png",
            ],
        ),
        export_explanation(),
        export_cell(
            [
                "outputs/pinn/zerilli_l2_greedy_f03_lbfgs30k",
                "outputs/qnm/zerilli_l2_greedy_f03_lbfgs30k",
                "outputs/fd/zerilli_l2_greedy_f03_lbfgs30k_fd.npz",
            ],
            smoke_paths=["outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k"],
            export_group="pinn",
        ),
    ]
    write_notebook("02_enhanced_pinn.ipynb", enhanced)

    schwarzschild = common_cells(
        "schwarzschild-hfno",
        "03 — Schwarzschild hybrid Fourier neural operator",
        "Training and the canonical calculation use quintic interpolation. The "
        "reported 100-configuration population evaluation retains its cubic "
        "interpolation path.",
    )
    schwarzschild += [
        plan_explanation(),
        plan_cell(
            "qnm_ringdown.workflows.schwarzschild_hfno",
            "processes=CPU_WORKERS,",
        ),
        run_explanation(),
        run_cell(
            "qnm_ringdown.workflows.schwarzschild_hfno",
            "run_schwarzschild_hfno",
            "processes=CPU_WORKERS,",
        ),
        metric_explanation(),
        metric_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/summary.json",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/canonical_sweep.json",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/eval/protocol1_xq10_m4end100.json",
            ],
            smoke_paths=[
                "outputs/workflow_smoke/schwarzschild_hfno/run/eval/summary.json",
                "outputs/workflow_smoke/schwarzschild_hfno/run/eval/per_sample.json",
            ],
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
        metric_cell(
            ["outputs/hybrid/fno_sw_gate_s1em3_t100/eval/protocol1_xq10_te100.json"],
            smoke_paths=[],
        ),
        figure_explanation(),
        figure_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_snapshots.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_pointwise_error_baseline.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_pointwise_error.png",
                "outputs/hybrid/fno_sw_gate_s1em3_t100/figs/hybrid_ringdown_xq10.png",
            ],
            smoke_paths=[],
        ),
        export_explanation(),
        export_cell(
            [
                "outputs/hybrid/fno_sw_gate_s1em3_t100",
                "outputs/hybrid/dataset_sw_k4_t100.npz",
                "outputs/hybrid/dataset_sw_k2_t100.npz",
            ],
            smoke_paths=["outputs/workflow_smoke/schwarzschild_hfno"],
            export_group="hybrid",
        ),
    ]
    write_notebook("03_schwarzschild_hfno.ipynb", schwarzschild)

    kerr = common_cells(
        "kerr-hfno",
        "04 — Kerr hyperboloidal Teukolsky hFNO",
        "Runs the reported $(\\ell,m)=(4,2)$ radial-field pipeline over spin. "
        "The manifest audits the pre-specified consensus gate separately from the "
        "retrospective per-quantity values displayed in the report.",
    )
    kerr += [
        markdown(
            """
            ## Validate the Kerr QNM reference

            Evaluate one known $(\\ell,m,n)=(4,2,0)$ Kerr mode at $a/M=0.9$ before
            beginning corpus generation. This confirms that the `qnm` package and its
            continued-fraction reference data are available. If the package cache is
            absent, the cell downloads that reference data once and retries, then prints
            the dimensionless oscillation frequency used for the preflight check.
            """
        ),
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
        plan_explanation(),
        plan_cell("qnm_ringdown.workflows.kerr_hfno", "workers=CPU_WORKERS,"),
        run_explanation(),
        run_cell(
            "qnm_ringdown.workflows.kerr_hfno",
            "run_kerr_hfno",
            "workers=CPU_WORKERS,",
        ),
        markdown(
            """
            ## Inspect Kerr evaluation outputs

            Open the workflow-local `report.json` and `per_sample.json` products. The
            aggregate report is printed in full, while the per-sample file is summarized
            by its number of test records to avoid flooding the notebook. Missing files
            indicate a skipped or failed evaluation stage and should be reconciled with
            `workflow_manifest.json`; smoke-mode values are interface checks only.
            """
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
        markdown(
            """
            ## Display Kerr evaluation figures

            Discover all PNG files produced under the run's `output/figs` directory,
            sort them by filename for deterministic presentation, and render them inline.
            An empty display means that the selected mode or stage produced no figures;
            consult the workflow manifest before treating that as a failure.
            """
        ),
        code(
            """
            from IPython.display import Image, display

            for path in sorted((RUN_DIR / "output" / "figs").glob("*.png")):
                display(Image(filename=str(path)))
            """
        ),
        export_explanation(),
        export_cell([], include_run_dir=True),
    ]
    write_notebook("04_kerr_hfno.ipynb", kerr)


if __name__ == "__main__":
    main()
