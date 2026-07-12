from qnm_ringdown.cli import main


def test_top_level_help(capsys):
    """Verify the installed CLI advertises every supported workflow.

    Help must exit successfully without importing or running numerical stages.
    """
    assert main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "reproduction" in output
    assert "enhanced-pinn" in output
    assert "schwarzschild-hfno" in output
    assert "kerr-hfno" in output
