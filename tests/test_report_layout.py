import json
import re
from pathlib import Path

from qnm_ringdown.artifacts import load_manifest, verify
from qnm_ringdown.paths import find_repository

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "report"
SOURCE = REPORT / "src"


def _graphic_paths() -> list[str]:
    """Return every ``includegraphics`` path declared by the report sources."""
    pattern = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
    paths: list[str] = []
    for tex in sorted(SOURCE.rglob("*.tex")):
        paths.extend(pattern.findall(tex.read_text(encoding="utf-8")))
    return paths


def test_submission_report_root_has_only_deliverables_and_source_directory():
    assert not (REPO / "paper").exists()
    assert {path.name for path in REPORT.iterdir()} == {
        "executive_summary.pdf",
        "report.pdf",
        "src",
    }


def test_report_source_tree_is_complete():
    expected = {
        "Makefile",
        "cambridge_logo.png",
        "executive_summary.tex",
        "main.bbl",
        "main.tex",
        "refs.bib",
        "sections/discussion.tex",
        "sections/methods.tex",
        "sections/results.tex",
        "sections/supplementary_appendix.tex",
    }
    actual = {path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob("*") if path.is_file()}
    assert actual == expected


def test_report_front_matter_contract():
    text = (SOURCE / "main.tex").read_text(encoding="utf-8")
    markers = [
        "\\begin{titlepage}",
        "\\pagenumbering{roman}",
        "\\begin{abstract}",
        "\\tableofcontents",
        "\\pagenumbering{arabic}",
        "\\section{Introduction}",
    ]
    positions = [text.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert "\\singlespacing\n\\setcounter{tocdepth}{2}\n\\tableofcontents" in text


def test_ai_declaration_follows_bibliography_on_a_new_page():
    text = (SOURCE / "main.tex").read_text(encoding="utf-8")
    bibliography = text.index("\\bibliography{refs}")
    page_break = text.index("\\clearpage", bibliography)
    declaration = text.index("\\section*{Declaration on the use of generative AI}")
    assert bibliography < page_break < declaration
    assert "\\addcontentsline{toc}{section}{Declaration on the use of generative AI}" in text
    assert "\\section{Use of auto-generation tools}" not in text

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "## Declaration on the use of generative AI" in readme


def test_report_uses_rebased_graphic_paths():
    output_paths = [path for path in _graphic_paths() if "outputs/" in path]
    assert output_paths
    assert all(path.startswith("../../outputs/") for path in output_paths)


def test_all_tex_graphics_resolve_from_report_source_directory():
    missing = [path for path in _graphic_paths() if not (SOURCE / path).resolve().is_file()]
    assert missing == []


def test_report_build_targets_publish_to_report_root():
    makefile = (SOURCE / "Makefile").read_text(encoding="utf-8")
    assert "all: ../report.pdf ../executive_summary.pdf" in makefile
    assert "mv $(PAPER).pdf $@" in makefile
    assert "mv $(EXECUTIVE).pdf $@" in makefile


def test_readme_links_and_build_command_use_report_layout():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "[report](report/report.pdf)" in readme
    assert "[executive summary](report/executive_summary.pdf)" in readme
    assert "cd report/src\nmake" in readme


def test_manifest_report_paths_are_present():
    records = load_manifest(REPO / "artifacts" / "manifest.yaml", REPO)
    for identifier in (
        "report-main-pdf",
        "report-executive-summary-pdf",
        "report-tex-sources",
        "report-title-logo",
    ):
        assert verify(records[identifier])[0]


def test_reference_ledgers_use_migrated_report_paths():
    root = REPO / "results" / "reference" / "v1.0.0"
    expected = json.loads((root / "expected_metrics.json").read_text(encoding="utf-8"))
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert expected["report_source"] == "report/src/sections/results.tex"
    assert provenance["global_references"]["schwarzschild_qnm"]["report_location"] == (
        "report/src/sections/results.tex"
    )
    assert provenance["authority_order"]["reported_display_and_method_claims"] == [
        "report/src/main.tex and report/src/sections/*.tex",
        "report/src/executive_summary.tex",
    ]


def test_repository_discovery_uses_report_directory():
    assert find_repository(REPO / "src" / "qnm_ringdown") == REPO


def test_submission_metadata_contains_no_stale_paper_paths():
    paths = [
        REPO / "README.md",
        REPO / "pyproject.toml",
        REPO / "artifacts" / "manifest.yaml",
        REPO / "docs" / "FIGURE_MAP.md",
        REPO / "results" / "reference" / "v1.0.0" / "expected_metrics.json",
        REPO / "results" / "reference" / "v1.0.0" / "provenance.json",
        REPO / "src" / "qnm_ringdown" / "paths.py",
        REPO / "kerr" / "src" / "kerr_dataset.py",
        REPO / "kerr" / "src" / "teukolsky_minimal_gauge.py",
    ]
    stale = re.compile(r"paper/(?:main|executive_summary|sections|cambridge_logo)|blob/main/paper/")
    matches = [
        path.relative_to(REPO).as_posix() for path in paths if stale.search(path.read_text())
    ]
    assert matches == []


def test_report_pdf_deliverables_are_nonempty_and_distinct():
    report = (REPORT / "report.pdf").read_bytes()
    summary = (REPORT / "executive_summary.pdf").read_bytes()
    assert report.startswith(b"%PDF-")
    assert summary.startswith(b"%PDF-")
    assert len(report) > 1_000_000
    assert len(summary) > 100_000
    assert report != summary
