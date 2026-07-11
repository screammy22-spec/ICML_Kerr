from pathlib import Path

from qnm_ringdown.workflows.enhanced_pinn import build_plan as enhanced_plan
from qnm_ringdown.workflows.kerr_hfno import build_plan as kerr_plan
from qnm_ringdown.workflows.reproduction import build_plan as reproduction_plan
from qnm_ringdown.workflows.schwarzschild_hfno import build_plan as schwarzschild_plan

REPO = Path(__file__).resolve().parents[1]


def _argvs(plan):
    """Return command argument vectors from a serialised workflow plan."""
    return [step.get("argv", []) for step in plan["steps"]]


def test_reproduction_plan_contains_both_potentials_and_only_m1_m2(tmp_path):
    plan = reproduction_plan(mode="train", repo_dir=REPO, run_dir=tmp_path / "reproduction")
    assert plan["contract"]["potentials"] == ["Zerilli", "Regge-Wheeler"]
    assert plan["contract"]["reported_qnm_methods"] == ["M1", "M2"]
    commands = _argvs(plan)
    assert sum("run_pinn.py" in " ".join(argv) for argv in commands) == 2
    assert not any("--esprit" in argv for argv in commands)


def test_enhanced_plan_runs_complete_extractor_suite(tmp_path):
    plan = enhanced_plan(mode="train", repo_dir=REPO, run_dir=tmp_path / "enhanced")
    extraction = [argv for argv in _argvs(plan) if "extract_qnm.py" in " ".join(argv)]
    assert len(extraction) == 2
    for argv in extraction:
        assert "--esprit" in argv
        assert argv[argv.index("--esprit-K") + 1] == "6"
        assert "--two-mode" in argv
        assert "--two-mode-2d" in argv


def test_schwarzschild_plan_preserves_mixed_interpolation_history(tmp_path):
    plan = schwarzschild_plan(
        mode="train",
        repo_dir=REPO,
        run_dir=tmp_path / "schwarzschild",
        processes=1,
    )
    contract = plan["contract"]
    assert contract["training"]["interpolation"] == "quintic RectBivariateSpline"
    assert contract["reported_population"]["interpolation"] == "reported cubic assemble_split"
    assert contract["canonical"]["M1_to_M4_window"] == [10.0, 80.0]
    assert contract["canonical"]["M5_window"] == [10.0, 100.0]


def test_kerr_plan_contains_exact_ladder_verifier_and_reporting_rules(tmp_path):
    plan = kerr_plan(mode="train", repo_dir=REPO, run_dir=tmp_path / "kerr", workers=1)
    commands = plan["commands"]
    build_commands = [item for item in commands if item["stage"] == "build"]
    assert len(build_commands) == 4
    assert any("--verify-corpus" in item["argv"] for item in build_commands)
    assert plan["reported_semantics"]["prior"] == "N=101, second order"
    assert plan["reported_semantics"]["acceptance_gate"] == "consensus only"


def test_kerr_reported_mode_verifies_then_reevaluates_before_replot(tmp_path):
    plan = kerr_plan(mode="reported", repo_dir=REPO, run_dir=tmp_path / "kerr", workers=1)
    commands = plan["commands"]
    assert [item["stage"] for item in commands] == ["build", "evaluate", "replot"]
    assert "--verify-corpus" in commands[0]["argv"]
    assert "--eval-only" in commands[1]["argv"]
