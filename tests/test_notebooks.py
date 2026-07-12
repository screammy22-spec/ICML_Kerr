import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED = {
    "01_pinn_reproduction.ipynb",
    "02_enhanced_pinn.ipynb",
    "03_schwarzschild_hfno.ipynb",
    "04_kerr_hfno.ipynb",
}


def test_submission_notebooks_are_valid_json_with_parseable_code():
    """Validate notebook schema, metadata, and Python syntax for all entry points.

    This catches malformed generated JSON or code before a Colab runtime reaches
    dependency installation or an expensive scientific stage.
    """
    for name in EXPECTED:
        path = REPO / "notebooks" / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["metadata"]["accelerator"] == "GPU"
        for index, cell in enumerate(notebook["cells"]):
            assert cell["id"] == cell["metadata"]["id"]
            assert cell["metadata"]["language"] in {"markdown", "python"}
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"{name}:cell-{index}")


def test_every_code_cell_has_a_detailed_markdown_introduction():
    """Require substantive Markdown guidance immediately before every code cell.

    The generated notebooks should explain each operation and its limitations
    before asking a reviewer to execute it.
    """
    for name in EXPECTED:
        notebook = json.loads((REPO / "notebooks" / name).read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            assert index > 0
            introduction = notebook["cells"][index - 1]
            assert introduction["cell_type"] == "markdown"
            text = "".join(introduction["source"]).strip()
            assert text.startswith("## ")
            assert len(text) >= 120


def test_each_notebook_calls_one_canonical_workflow():
    """Protect shared setup, security, hardware, and workflow-entry contracts.

    Each notebook must call the canonical package, authenticate without embedding
    secrets, preserve Colab's numerical stack, and use the documented controls.
    """
    for name in EXPECTED:
        notebook = json.loads((REPO / "notebooks" / name).read_text(encoding="utf-8"))
        text = "".join("".join(cell["source"]) for cell in notebook["cells"])
        assert "qnm_ringdown.workflows" in text
        assert "Colab A100 with the High-RAM runtime" in text
        assert "G4-class high-memory CUDA environment" in text
        assert "RUN_MODE" in text
        assert "RUN_STAGE" in text
        assert "CPU_WORKERS = 8  # adjust to available CPU cores and RAM" in text
        assert "gitlab.developers.cam.ac.uk" in text
        assert 'REVISION = "main"' in text
        assert "replace with the final immutable tag" not in text
        assert 'userdata.get("GITLAB_TOKEN")' in text
        assert 'checkout_target = f"origin/{REVISION}" if REVISION == "main" else REVISION' in text
        assert 'repository_source = str(REPO_DIR / "src")' in text
        assert "sys.path.append(repository_source)" in text
        assert "sys.path.insert(0, repository_source)" not in text
        assert "import qnm\n" in text
        assert "import qnm_ringdown" in text


def test_colab_requirements_preserve_compatible_runtime_packages():
    """Ensure Colab keeps a coherent preinstalled numerical binary stack.

    Compatible ranges avoid replacing already-loaded NumPy, SciPy, and
    Matplotlib binaries while project-specific packages remain reproducible.
    """
    requirements = (REPO / "requirements" / "colab.txt").read_text(encoding="utf-8")
    assert "numpy>=1.25,<3" in requirements
    assert "scipy>=1.10,<2" in requirements
    assert "matplotlib>=3.7,<3.11" in requirements
    assert "numpy==" not in requirements
    assert "scipy==" not in requirements


def test_notebooks_use_mode_specific_smoke_output_paths():
    """Verify each notebook inspects the outputs its smoke workflow creates.

    Mode-specific paths prevent successful reduced runs from reporting false
    missing-file warnings or exporting unrelated full-training products.
    """
    expected_paths = {
        "01_pinn_reproduction.ipynb": (
            "outputs/pinn/smoke_zerilli_l2_paper/metrics.json",
            "outputs/pinn/smoke_regge_wheeler_l2_paper/metrics.json",
        ),
        "02_enhanced_pinn.ipynb": (
            "outputs/pinn/smoke_zerilli_l2_greedy_f03_lbfgs30k/metrics.json",
        ),
        "03_schwarzschild_hfno.ipynb": (
            "outputs/workflow_smoke/schwarzschild_hfno/run/eval/summary.json",
            "outputs/workflow_smoke/schwarzschild_hfno/run/eval/per_sample.json",
        ),
        "04_kerr_hfno.ipynb": ('RUN_DIR / "output"',),
    }
    for name, paths in expected_paths.items():
        notebook = json.loads((REPO / "notebooks" / name).read_text(encoding="utf-8"))
        text = "".join("".join(cell["source"]) for cell in notebook["cells"])
        for path in paths:
            assert path in text

    schwarzschild = json.loads(
        (REPO / "notebooks" / "03_schwarzschild_hfno.ipynb").read_text(encoding="utf-8")
    )
    text = "".join("".join(cell["source"]) for cell in schwarzschild["cells"])
    assert "outputs/workflow_smoke/schwarzschild_hfno" in text
    assert "No report figures are expected for this smoke workflow." in text
