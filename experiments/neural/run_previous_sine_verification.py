"""Run the unchanged ILG-WL sine runner with its authentic historical oracle.

The released runner pins a historical semantic oracle digest while its loader
requires current oracle source bytes. Those bytes changed during documentation
cleanup. This bridge validates the original aggregate against the exact old
source files and replaces only the report-oracle loader in memory. Neural
computation, seeds, graph selection, result records, and summary rules remain
the released runner's own code. A separate receipt discloses the bridge.

Example (all paths may be absolute)::

    python -m experiments.neural.run_previous_sine_verification \
      --old-repo-root ../ilg-wl --historical-source-root /path/to/oracle-source \
      --bootstrap-dir /path/to/results/bootstrap -- \
      --phase run --oracle-path /path/to/original-oracle.json \
      --output-dir /path/to/results --threads 4 --resume

The historical source directory needs only the four pinned files below.
Generated neural results are fresh; the report-only oracle remains historical.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_OLD_HEAD = "da9411000217794142058583d9d4c67179971faf"
EXPECTED_NEURAL_SOURCE_SHA256 = "a00717f47658c25e594c3d8904b65b7188b6133c04c50984deaebfd58f0e44a3"
EXPECTED_ORACLE_SHA256 = "eedf63c52a4bf35d512426ee7650fcbf15b0d8289ec4dab4a4ed710f0f5cc375"
HISTORICAL_SOURCE_FILES = {
    "experiments/brec/pair_runner.py": (
        "f40b492bf73e329822751dcfedbe7aed33e8315be2f5673343e8c23182311348"
    ),
    "experiments/brec/run_brec_ilg3_parallel.py": (
        "052f4f8b7cba707abd3461f8f4035ffd63e91ffbf290f2c5afa03f1efa1690ca"
    ),
    "ilg_wl/algorithms/graphs.py": (
        "facd6c93dc4d265e55500327766507f40ab86caa48726f92ac3360cec5269f08"
    ),
    "ilg_wl/provenance.py": "4137334ee10854c1e7959599bdb0a37623583b02272fbb286afab8dac652574a",
}
EXPECTED_NEGATIVES = set(range(320, 360)) | {380}


def canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha256(value):
    return canonical_sha256({k: v for k, v in value.items() if k != "content_sha256"})


def verify_historical_sources(historical_root):
    historical_root = Path(historical_root).resolve()
    for relative, expected in HISTORICAL_SOURCE_FILES.items():
        path = historical_root / relative
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"historical oracle source mismatch: {relative}")
    return dict(HISTORICAL_SOURCE_FILES)


def load_pinned_historical_oracle(oracle_path, historical_root, validator, oracle_type):
    """Validate old receipts as old receipts, without rewriting their provenance."""
    oracle_path = Path(oracle_path).resolve()
    historical_root = Path(historical_root).resolve()
    files = verify_historical_sources(historical_root)
    payload = json.loads(oracle_path.read_text(encoding="utf-8"))
    if payload.get("content_sha256") != content_sha256(payload):
        raise ValueError("historical oracle content digest mismatch")
    provenance = payload.get("provenance", {})
    if provenance.get("source_files_sha256") != files or provenance.get(
        "source_sha256"
    ) != canonical_sha256(files):
        raise ValueError("oracle does not bind the authentic historical source manifest")
    outcomes, digest = validator(payload, require_complete=True, repo_root=historical_root)
    if digest != EXPECTED_ORACLE_SHA256 or payload.get("oracle_sha256") != EXPECTED_ORACLE_SHA256:
        raise ValueError("unexpected historical oracle semantic identity")
    if (
        set(outcomes) != set(range(400))
        or any(type(flag) is not bool for flag in outcomes.values())
        or {index for index, flag in outcomes.items() if not flag} != EXPECTED_NEGATIVES
    ):
        raise ValueError("historical oracle must retain all 400 original outcomes")
    oracle = oracle_type(outcomes, oracle_sha256=digest, source_files=(str(oracle_path),))
    binding = {
        "path": str(oracle_path),
        "file_sha256": file_sha256(oracle_path),
        "content_sha256": payload["content_sha256"],
        "semantic_sha256": digest,
        "source_files_sha256": files,
        "source_sha256": canonical_sha256(files),
        "historical_source_root": str(historical_root),
        "computed_outcomes": 400,
        "positive_outcomes": 359,
        "negative_outcomes": 41,
        "freshly_recomputed_by_this_launcher": False,
    }
    return oracle, binding


def bound_loader(oracle_path, historical_root, validator, oracle_type):
    """Accept exactly the declared historical aggregate, for reporting only."""
    oracle_path = Path(oracle_path).resolve()

    def load(oracle_files, *, require_complete=True):
        paths = [Path(path).expanduser().resolve() for path in oracle_files]
        if require_complete is not True or paths != [oracle_path]:
            raise ValueError("bridge accepts only its one complete pinned oracle")
        return load_pinned_historical_oracle(oracle_path, historical_root, validator, oracle_type)[
            0
        ]

    return load


def _write_receipt(directory, payload):
    payload = {**payload, "content_sha256": content_sha256(payload)}
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"bootstrap_{payload['content_sha256']}.json"
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError("existing bootstrap receipt differs")
        return path
    descriptor, temporary = tempfile.mkstemp(prefix=".bootstrap-", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def prepare_bridge(
    runner, validator, *, old_root, historical_root, oracle_path, runner_args, bootstrap_dir
):
    old_root = Path(old_root).resolve()
    source = runner._source_payload(old_root)
    if source.get("source_sha256") != EXPECTED_NEURAL_SOURCE_SHA256 or source[
        "source_sha256"
    ] != canonical_sha256(source["files_sha256"]):
        raise ValueError("current neural source differs from unchanged ILG-WL da94110")
    if runner.EXPECTED_ORACLE_SHA256 != EXPECTED_ORACLE_SHA256:
        raise ValueError("released runner's expected oracle identity changed")
    _, oracle_binding = load_pinned_historical_oracle(
        oracle_path, historical_root, validator, runner.BrecILG3Oracle
    )
    observed_head = None
    if (old_root / ".git").exists():
        observed_head = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(old_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if observed_head != EXPECTED_OLD_HEAD:
            raise ValueError("old repository HEAD differs from da94110")
    receipt = _write_receipt(
        bootstrap_dir,
        {
            "schema": "previous-sine-historical-oracle-bridge-v1",
            "status": "validated-bootstrap-only",
            "scope": (
                "Fresh execution of the unchanged released neural runner with an "
                "explicit historical report-oracle compatibility bridge. This receipt "
                "does not certify execution completion or any neural score."
            ),
            "launcher_file_sha256": file_sha256(__file__),
            "expected_old_repository_head": EXPECTED_OLD_HEAD,
            "observed_git_head": observed_head,
            "neural_repository_root": str(old_root),
            "neural_source": source,
            "oracle": oracle_binding,
            "runner_arguments_unchanged": list(runner_args),
            "working_directory": str(old_root),
            "python_executable": sys.executable,
            "intervention": {
                "only_replaced_callable": "run_untrained_ilg3_brec.load_brec_ilg3_oracle",
                "validation_source_root": "authentic historical four-file source manifest",
                "oracle_used_for_selection": False,
                "oracle_used_for_neural_decision": False,
                "neural_computation_changed": False,
                "historical_receipts_rewritten": False,
                "runtime_bound_in_neural_cell_receipts": True,
            },
        },
    )
    return receipt, bound_loader(oracle_path, historical_root, validator, runner.BrecILG3Oracle)


def invoke_unchanged_main(runner, loader, runner_args):
    """Install only the compatibility loader, forwarding every runner argument."""
    original_loader, original_argv = runner.load_brec_ilg3_oracle, sys.argv
    try:
        runner.load_brec_ilg3_oracle = loader
        sys.argv = [str(runner.__file__), *runner_args]
        runner.main()
    finally:
        runner.load_brec_ilg3_oracle = original_loader
        sys.argv = original_argv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-repo-root", type=Path, required=True)
    parser.add_argument("--historical-source-root", type=Path, required=True)
    parser.add_argument("--bootstrap-dir", type=Path, required=True)
    parser.add_argument("--isolated-child", action="store_true", help=argparse.SUPPRESS)
    args, runner_args = parser.parse_known_args(argv)
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]
    old_root = args.old_repo_root.expanduser().resolve()
    historical_root = args.historical_source_root.expanduser().resolve()
    bootstrap_dir = args.bootstrap_dir.expanduser().resolve()
    if not args.isolated_child:
        # Each repository has an `experiments` package. A clean interpreter
        # prevents a python -m invocation from importing the wrong package.
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--isolated-child",
            "--old-repo-root",
            str(old_root),
            "--historical-source-root",
            str(historical_root),
            "--bootstrap-dir",
            str(bootstrap_dir),
            "--",
            *runner_args,
        ]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.call(command, env=environment)
    if any(name == "experiments" or name.startswith("experiments.") for name in sys.modules):
        raise RuntimeError("the compatibility child must start with isolated imports")
    sys.path.insert(0, str(old_root))
    os.chdir(old_root)
    runner = importlib.import_module("experiments.neural_expressivity.run_untrained_ilg3_brec")
    if Path(runner.__file__).resolve() != (
        old_root / "experiments/neural_expressivity/run_untrained_ilg3_brec.py"
    ):
        raise RuntimeError("import resolved outside the declared old repository")
    oracle_parser = argparse.ArgumentParser(add_help=False)
    oracle_parser.add_argument("--oracle-path", type=Path, default=runner.DEFAULT_ORACLE_PATH)
    oracle_args, _ = oracle_parser.parse_known_args(runner_args)
    validator = importlib.import_module(
        "experiments.brec.pair_runner"
    ).validate_brec_ilg3_oracle_payload
    receipt, loader = prepare_bridge(
        runner,
        validator,
        old_root=old_root,
        historical_root=historical_root,
        oracle_path=oracle_args.oracle_path.expanduser().resolve(),
        runner_args=runner_args,
        bootstrap_dir=bootstrap_dir,
    )
    print(json.dumps({"compatibility_bootstrap_receipt": str(receipt)}), flush=True)
    invoke_unchanged_main(runner, loader, runner_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
