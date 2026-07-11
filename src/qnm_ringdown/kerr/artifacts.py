"""File layout, validation, and restoration for the Kerr hFNO workflow."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

PathLike = str | Path


@dataclass(frozen=True)
class KerrArtifactLayout:
    """Canonical file locations for one isolated Kerr hFNO run.

    Parameters
    ----------
    repo_dir
        Root of the source repository.
    run_dir
        Directory that receives the resolved configuration, datasets, model,
        metrics, and figures for this run.

    """

    repo_dir: Path
    run_dir: Path

    @property
    def data_dir(self) -> Path:
        """Directory containing the train, validation, and test corpora."""
        return self.run_dir / "data"

    @property
    def output_dir(self) -> Path:
        """Directory containing trained models and evaluation products."""
        return self.run_dir / "output"

    @property
    def figure_dir(self) -> Path:
        """Directory containing figures generated from the run."""
        return self.output_dir / "figs"

    @property
    def config_dir(self) -> Path:
        """Directory containing the resolved run configuration."""
        return self.run_dir / "config"

    @property
    def resolved_config(self) -> Path:
        """Resolved Kerr configuration used for the run."""
        return self.config_dir / "hybrid_kerr_l4_decoupled.resolved.yaml"

    @property
    def manifest(self) -> Path:
        """Workflow execution manifest."""
        return self.run_dir / "workflow_manifest.json"

    @property
    def corpus_manifest(self) -> Path:
        """Corpus validation manifest."""
        return self.data_dir / "corpus_manifest.json"

    @property
    def model(self) -> Path:
        """Trained hFNO checkpoint."""
        return self.output_dir / "model.pt"

    @property
    def history(self) -> Path:
        """Training-history record."""
        return self.output_dir / "history.json"

    @property
    def report(self) -> Path:
        """Aggregate evaluation metrics."""
        return self.output_dir / "report.json"

    @property
    def per_sample(self) -> Path:
        """Per-configuration evaluation metrics."""
        return self.output_dir / "per_sample.json"

    def dataset(self, split: str) -> Path:
        """Return the corpus path for ``train``, ``val``, or ``test``."""
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown Kerr split: {split!r}")
        return self.data_dir / f"dataset_{split}.npz"

    def create_directories(self) -> None:
        """Create every directory required by the workflow layout."""
        for directory in (
            self.run_dir,
            self.data_dir,
            self.output_dir,
            self.figure_dir,
            self.config_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def named_artifacts(self) -> dict[str, Path]:
        """Return the principal run products indexed by stable names."""
        return {
            "dataset_train": self.dataset("train"),
            "dataset_val": self.dataset("val"),
            "dataset_test": self.dataset("test"),
            "corpus_manifest": self.corpus_manifest,
            "model": self.model,
            "history": self.history,
            "report": self.report,
            "per_sample": self.per_sample,
            "resolved_config": self.resolved_config,
        }


class ArtifactRestoreHook(Protocol):
    """Interface for restoring run products from an external data store."""

    def __call__(self, layout: KerrArtifactLayout) -> Mapping[str, Any] | None:
        """Restore files into ``layout`` and optionally return a summary."""
        ...


def _json_safe(value: Any) -> Any:
    """Convert hook output to values accepted by the workflow manifest."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return repr(value)


def sha256_file(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file read in fixed-size chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_inventory(layout: KerrArtifactLayout, *, hashes: bool = False) -> dict[str, Any]:
    """Describe the run products without loading their numerical contents.

    Parameters
    ----------
    layout
        Run layout to inspect.
    hashes
        Compute SHA-256 digests when ``True``. Hashing is disabled by default
        because the corpora and checkpoints can be large.

    """
    inventory: dict[str, Any] = {}
    for name, path in layout.named_artifacts().items():
        exists = path.is_file()
        item: dict[str, Any] = {
            "path": str(path),
            "exists": exists,
            "size_bytes": path.stat().st_size if exists else None,
        }
        if exists and hashes:
            item["sha256"] = sha256_file(path)
        inventory[name] = item

    figures: list[dict[str, Any]] = []
    if layout.figure_dir.is_dir():
        for path in sorted(layout.figure_dir.glob("*.png")):
            item = {
                "path": str(path),
                "exists": True,
                "size_bytes": path.stat().st_size,
            }
            if hashes:
                item["sha256"] = sha256_file(path)
            figures.append(item)
    inventory["figures"] = figures
    return inventory


def require_artifacts(layout: KerrArtifactLayout, names: Sequence[str]) -> None:
    """Require the named run products to exist as regular files.

    Raises
    ------
    ValueError
        If ``names`` contains an unknown artifact identifier.
    FileNotFoundError
        If a requested file is absent.

    """
    known = layout.named_artifacts()
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(f"unknown artifact names: {', '.join(unknown)}")
    missing = [str(known[name]) for name in names if not known[name].is_file()]
    if missing:
        missing_list = "\n  - ".join(missing)
        raise FileNotFoundError(f"required Kerr artifacts are missing:\n  - {missing_list}")


def _candidate_paths(source: Path, artifact_name: str, destination: Path) -> Iterable[Path]:
    """Yield supported source layouts for one artifact."""
    filename = destination.name
    relative_candidates = [
        Path(filename),
        Path("data") / filename,
        Path("output") / filename,
        Path("run_metadata") / filename,
        Path("run_metadata") / "data" / filename,
        Path("run_metadata") / "output" / filename,
        Path("fno_hybrid_kerr") / filename,
        Path("artifacts") / filename,
        Path("kerr") / "outputs" / "_run2_download" / filename,
        Path("kerr") / "outputs" / "phase_c_l4_decoupled" / filename,
        Path("kerr") / "outputs" / "phase_c_l4_decoupled" / "fno_hybrid_kerr" / filename,
    ]
    if artifact_name.startswith("dataset_"):
        split = artifact_name.removeprefix("dataset_")
        historical_size = {"train": 1024, "val": 128, "test": 128}.get(split)
        if historical_size is not None:
            relative_candidates.insert(0, Path(f"dataset_{split}_n{historical_size}.npz"))
        relative_candidates.insert(0, Path("datasets") / filename)
    seen = set()
    for relative in relative_candidates:
        candidate = source / relative
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


def restore_from_directory(
    source_dir: PathLike,
    layout: KerrArtifactLayout,
    *,
    names: Sequence[str] | None = None,
    overwrite: bool = False,
    include_figures: bool = True,
) -> dict[str, Any]:
    """Copy available run products from a local directory.

    The function recognises the canonical ``data/`` and ``output/`` layout as
    well as the directory names used by the original Kerr runs. Storage-specific
    download logic can be implemented as an :class:`ArtifactRestoreHook` and
    delegated to this function after transfer.

    Returns
    -------
    dict[str, Any]
        Source path and lists of copied, skipped, and unavailable products.

    """
    source = Path(source_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"artifact source is not a directory: {source}")
    layout.create_directories()
    destinations = layout.named_artifacts()
    selected = list(names) if names is not None else list(destinations)
    unknown = sorted(set(selected) - set(destinations))
    if unknown:
        raise ValueError(f"unknown artifact names: {', '.join(unknown)}")

    copied: dict[str, str] = {}
    missing: list[str] = []
    skipped: dict[str, str] = {}
    for name in selected:
        destination = destinations[name]
        if destination.exists() and not overwrite:
            skipped[name] = str(destination)
            continue
        candidate = next(
            (path for path in _candidate_paths(source, name, destination) if path.is_file()),
            None,
        )
        if candidate is None:
            missing.append(name)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, destination)
        copied[name] = str(candidate)

    copied_figures: list[str] = []
    if include_figures:
        figure_sources = (
            source / "figs",
            source / "output" / "figs",
            source / "run_metadata" / "output" / "figs",
            source / "fno_hybrid_kerr" / "figs",
            source / "outputs" / "kerr" / "figs",
        )
        figure_source = next((path for path in figure_sources if path.is_dir()), None)
        if figure_source is not None:
            for figure in sorted(figure_source.glob("*.png")):
                destination = layout.figure_dir / figure.name
                if destination.exists() and not overwrite:
                    continue
                shutil.copy2(figure, destination)
                copied_figures.append(str(figure))

    return {
        "source": str(source),
        "copied": copied,
        "copied_figures": copied_figures,
        "skipped_existing": skipped,
        "not_found_in_source": missing,
    }


def apply_restore_hooks(
    hooks: Sequence[ArtifactRestoreHook], layout: KerrArtifactLayout
) -> list[dict[str, Any]]:
    """Run restoration hooks in order and return manifest-safe summaries."""
    summaries: list[dict[str, Any]] = []
    for index, hook in enumerate(hooks):
        result = hook(layout)
        summaries.append(
            {
                "index": index,
                "hook": getattr(hook, "__name__", hook.__class__.__name__),
                "result": _json_safe(result),
            }
        )
    return summaries


def directory_restore_hook(
    source_dir: PathLike,
    *,
    overwrite: bool = False,
) -> ArtifactRestoreHook:
    """Create a restoration hook backed by a local directory.

    Parameters
    ----------
    source_dir
        Directory containing one of the layouts accepted by
        :func:`restore_from_directory`.
    overwrite
        Replace files already present in the run directory.

    """
    source = Path(source_dir)

    def restore(layout: KerrArtifactLayout) -> Mapping[str, Any]:
        """Restore products from the configured source directory."""
        return restore_from_directory(source, layout, overwrite=overwrite)

    restore.__name__ = f"restore_from_{source.name or 'directory'}"
    return restore
