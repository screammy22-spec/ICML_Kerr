"""Locate, verify, and restore files declared in an artifact manifest."""

from __future__ import annotations

import glob
import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Artifact:
    """Manifest record for a data product or model file.

    Parameters
    ----------
    identifier
        Stable name used by the command-line interface.
    role
        Scientific or computational role of the file.
    path_spec
        Repository-relative path or glob pattern declared by the manifest.
    destination
        Resolved local path, when the record names a concrete destination.
    status
        Availability status recorded in the manifest.
    sha256, url, size_bytes
        Optional integrity and retrieval metadata.

    """

    identifier: str
    role: str
    path_spec: str | None
    destination: Path | None
    status: str
    sha256: str | None = None
    url: str | None = None
    size_bytes: int | None = None


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file read in fixed-size chunks.

    Parameters
    ----------
    path
        File to hash.
    chunk_size
        Number of bytes read per iteration.

    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path, repo: Path) -> dict[str, Artifact]:
    """Load artifact records and resolve their paths against a repository.

    Parameters
    ----------
    path
        YAML manifest to read.
    repo
        Repository root used to resolve relative paths.

    Returns
    -------
    dict[str, Artifact]
        Records indexed by their manifest identifiers.

    """
    payload: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    records: dict[str, Artifact] = {}
    for item in payload.get("artifacts", []):
        path_spec = item.get("path", item.get("destination"))
        destination: Path | None = None
        if path_spec is not None:
            candidate = Path(str(path_spec))
            if not candidate.is_absolute():
                candidate = repo / candidate
            destination = candidate
        record = Artifact(
            identifier=str(item["id"]),
            role=str(item.get("kind", item.get("role", "unknown"))),
            path_spec=None if path_spec is None else str(path_spec),
            destination=destination,
            status=str(item.get("status", "unknown")),
            sha256=item.get("sha256"),
            url=item.get("archive_url", item.get("url")),
            size_bytes=item.get("size_bytes"),
        )
        records[record.identifier] = record
    return records


def _expand_braces(value: str) -> list[str]:
    """Expand the small ``{a,b}`` notation used by the release manifest."""
    opening = value.find("{")
    if opening < 0:
        return [value]
    closing = value.find("}", opening)
    if closing < 0:
        return [value]
    prefix, suffix = value[:opening], value[closing + 1 :]
    alternatives = value[opening + 1 : closing].split(",")
    expanded: list[str] = []
    for alternative in alternatives:
        expanded.extend(_expand_braces(prefix + alternative + suffix))
    return expanded


def _matching_paths(record: Artifact) -> list[Path]:
    """Resolve the concrete paths matched by an artifact record."""
    if record.destination is None or record.path_spec is None:
        return []
    if "<" in record.path_spec:
        return []
    matches: list[Path] = []
    for pattern in _expand_braces(str(record.destination)):
        if any(token in pattern for token in ("*", "?", "[")):
            matches.extend(Path(item) for item in glob.glob(pattern))
        else:
            matches.append(Path(pattern))
    return sorted(set(matches))


def verify(record: Artifact) -> tuple[bool, str]:
    """Check the presence, size, and checksum declared for an artifact.

    The returned message describes the strongest verification supported by the
    manifest record. Glob patterns are checked for presence but cannot provide
    a single-file checksum result.

    Returns
    -------
    tuple[bool, str]
        Verification status and a concise diagnostic message.

    """
    if record.destination is None:
        return False, "no repository path declared"
    if record.path_spec and "<" in record.path_spec:
        return False, "path contains an unresolved placeholder"
    matches = _matching_paths(record)
    if not matches or any(not path.exists() for path in matches):
        return False, "missing"
    if len(matches) != 1 or not matches[0].is_file():
        return True, f"{len(matches)} path(s) present; per-file checksums undeclared"
    destination = matches[0]
    if record.size_bytes is not None and destination.stat().st_size != record.size_bytes:
        return False, "size mismatch"
    if record.sha256 and sha256(destination) != record.sha256:
        return False, "checksum mismatch"
    if record.sha256:
        return True, "checksum verified"
    return True, "present; checksum undeclared"


def restore(record: Artifact, source: Path | None = None) -> Path:
    """Restore and verify one artifact from a local file or public URL.

    Parameters
    ----------
    record
        Manifest record with one concrete destination.
    source
        Optional local source. If omitted, ``record.url`` is used.

    Returns
    -------
    pathlib.Path
        Destination of the verified file.

    Raises
    ------
    ValueError
        If the record has no concrete destination or verification fails.
    FileNotFoundError
        If neither a local source nor a URL is available.

    """
    if record.destination is None or (
        record.path_spec and any(token in record.path_spec for token in ("*", "?", "{", "<"))
    ):
        raise ValueError(f"Artifact {record.identifier!r} does not name one concrete destination.")
    record.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = record.destination.with_suffix(record.destination.suffix + ".partial")
    if source is not None:
        shutil.copyfile(source, temporary)
    elif record.url:
        with urllib.request.urlopen(record.url) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    else:
        raise FileNotFoundError(
            f"Artifact {record.identifier!r} has neither a local source nor a public URL."
        )
    temporary.replace(record.destination)
    valid, reason = verify(record)
    if not valid:
        raise ValueError(f"Artifact {record.identifier!r} failed verification: {reason}")
    return record.destination
