"""Small, dependency-free provenance helpers shared by experiment runners."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any


def canonical_sha256(payload: Any) -> str:
    """Hash JSON-compatible data independently of dictionary insertion order."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def content_sha256(payload: Mapping[str, Any]) -> str:
    """Hash a record while omitting its self-referential content digest."""

    return canonical_sha256(
        {key: value for key, value in payload.items() if key != "content_sha256"}
    )


def file_sha256(path: str | Path) -> str:
    """Stream one file into SHA-256 without loading it all into memory."""

    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(paths: Iterable[str | Path], *, root: str | Path) -> dict[str, Any]:
    """Return a content-addressed source manifest rooted at ``root``."""

    root_path = Path(root).resolve()
    files: dict[str, str] = {}
    for path in paths:
        candidate = Path(path)
        absolute = candidate if candidate.is_absolute() else root_path / candidate
        relative = str(absolute.resolve().relative_to(root_path))
        files[relative] = file_sha256(absolute)
    return {"files": files, "sha256": canonical_sha256(files)}


def runtime_metadata() -> dict[str, Any]:
    """Capture runtime facts useful when comparing measurements.

    Host names are not recorded, so released outputs do not identify machines.
    """

    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": None,
        "pid": os.getpid(),
    }


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Atomically replace a JSON record in the destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = dict(payload)
    document["content_sha256"] = content_sha256(document)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(document, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(destination)
