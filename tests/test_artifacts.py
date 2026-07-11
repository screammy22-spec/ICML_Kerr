from pathlib import Path

from qnm_ringdown.artifacts import load_manifest, verify
from qnm_ringdown.kerr.artifacts import KerrArtifactLayout, restore_from_directory

REPO = Path(__file__).resolve().parents[1]


def test_manifest_has_unique_identifiers():
    records = load_manifest(REPO / "artifacts" / "manifest.yaml", REPO)
    assert len(records) == 31
    assert len(records) == len(set(records))


def test_tracked_file_and_brace_pattern_are_present():
    records = load_manifest(REPO / "artifacts" / "manifest.yaml", REPO)
    assert verify(records["report-main-pdf"])[0]
    assert verify(records["pinn-report-configs"])[0]


def test_missing_checkpoint_is_reported_without_placeholder_url():
    records = load_manifest(REPO / "artifacts" / "manifest.yaml", REPO)
    record = records["kerr-hfno-checkpoint"]
    valid, reason = verify(record)
    assert not valid
    assert reason == "missing"
    assert record.url is None


def test_kerr_restore_accepts_historical_drive_layout(tmp_path):
    source = tmp_path / "kerr_l4"
    source.mkdir()
    historical_files = {
        "dataset_train_n1024.npz": b"train",
        "dataset_val_n128.npz": b"val",
        "dataset_test_n128.npz": b"test",
        "fno_hybrid_kerr/model.pt": b"model",
    }
    for relative, contents in historical_files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    layout = KerrArtifactLayout(repo_dir=REPO, run_dir=tmp_path / "run")
    result = restore_from_directory(
        source,
        layout,
        names=("dataset_train", "dataset_val", "dataset_test", "model"),
        include_figures=False,
    )

    assert not result["not_found_in_source"]
    assert layout.dataset("train").read_bytes() == b"train"
    assert layout.dataset("val").read_bytes() == b"val"
    assert layout.dataset("test").read_bytes() == b"test"
    assert layout.model.read_bytes() == b"model"


def test_kerr_restore_accepts_its_notebook_export_root(tmp_path):
    source = tmp_path / "timestamped_export"
    exported = source / "run_metadata"
    files = {
        "data/dataset_train.npz": b"train",
        "data/dataset_val.npz": b"val",
        "data/dataset_test.npz": b"test",
        "output/model.pt": b"model",
    }
    for relative, contents in files.items():
        path = exported / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    layout = KerrArtifactLayout(repo_dir=REPO, run_dir=tmp_path / "restored")
    result = restore_from_directory(
        source,
        layout,
        names=("dataset_train", "dataset_val", "dataset_test", "model"),
        include_figures=False,
    )

    assert not result["not_found_in_source"]
    assert layout.dataset("train").read_bytes() == b"train"
    assert layout.model.read_bytes() == b"model"
