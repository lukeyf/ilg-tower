"""Retain the independent CPU test outcome and exact operator source hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    paths = [
        directory / name
        for name in ("incidence_color_matvec.py", "test_incidence_color_matvec.py", "run_audit.py")
    ]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    command = [sys.executable, "-m", "pytest", str(paths[1]), "-q"]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name] for path in paths):
        raise RuntimeError("source changed during the audit")
    receipt = {
        "schema": "ilg-tower-incidence-first-color-matvec-cpu-audit-v1",
        "scope": (
            "Integer exactness on literal small graphs; no GPU, training or full pair compiler"
        ),
        "source_sha256": hashes,
        "command": command,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
