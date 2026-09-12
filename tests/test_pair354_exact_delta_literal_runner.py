from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.brec import evaluate_pair354_exact_delta_literal as runner


def _write_bound_request(path: Path, *, manifest: dict[str, object] | None = None) -> dict:
    source = runner._live_source_manifest() if manifest is None else manifest
    request = {
        "schema": runner.REQUEST_SCHEMA,
        "source_manifest": source,
        "source_sha256": source["sha256"],
        "nonce": 7,
    }
    request["config_sha256"] = runner._request_config_sha256(request)
    runner.atomic_write_json(path, request)
    return json.loads(path.read_text(encoding="utf-8"))


def _signed_worker(binding: dict[str, str]) -> dict[str, object]:
    worker: dict[str, object] = {
        "schema": runner.WORKER_SCHEMA,
        "status": "ok",
        "request_binding": binding,
    }
    worker["content_sha256"] = runner.content_sha256(worker)
    return worker


def test_private_run_directories_are_unique_and_private(tmp_path: Path) -> None:
    left = runner._private_run_directory(tmp_path)
    right = runner._private_run_directory(tmp_path)

    assert left != right
    assert left.parent == right.parent == tmp_path / "runs"
    assert left.stat().st_mode & 0o077 == 0
    assert right.stat().st_mode & 0o077 == 0


def test_verified_request_binds_content_config_and_live_source(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    expected = _write_bound_request(path)

    observed, binding = runner._load_verified_request(path)

    assert observed == expected
    assert binding == {
        "content_sha256": expected["content_sha256"],
        "config_sha256": expected["config_sha256"],
        "source_sha256": expected["source_sha256"],
    }


def test_verified_request_rejects_content_and_config_tampering(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    request = _write_bound_request(path)
    request["nonce"] = 8
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(runner.Pair354LiteralError, match="content digest"):
        runner._load_verified_request(path)

    request = _write_bound_request(path)
    request["nonce"] = 8
    runner.atomic_write_json(path, request)
    with pytest.raises(runner.Pair354LiteralError, match="config digest"):
        runner._load_verified_request(path)


def test_verified_request_rejects_a_different_source_manifest(tmp_path: Path) -> None:
    manifest = runner._live_source_manifest()
    files = dict(manifest["files"])
    driver = str(runner.DRIVER.resolve().relative_to(runner.REPO_ROOT))
    files[driver] = "0" * 64
    forged_manifest: dict[str, object] = {
        "files": files,
        "sha256": runner.canonical_sha256(files),
    }
    path = tmp_path / "request.json"
    _write_bound_request(path, manifest=forged_manifest)

    with pytest.raises(runner.Pair354LiteralError, match="live literal evaluator source"):
        runner._load_verified_request(path)


def test_worker_receipt_must_echo_the_exact_request_binding(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    request = _write_bound_request(path)
    binding = runner._request_binding(request)
    worker = _signed_worker(binding)
    runner._verify_worker_receipt(worker, binding)

    wrong = dict(binding)
    wrong["config_sha256"] = "f" * 64
    with pytest.raises(runner.Pair354LiteralError, match="not bound"):
        runner._verify_worker_receipt(worker, wrong)


def test_native_coverage_gate_is_branch_independent() -> None:
    routed_weight = 123_456
    complete = {
        "all_fibres_completed": 1,
        "processed_left_references": runner.EXPECTED_ROUTED_REFERENCES,
        "processed_right_references": runner.EXPECTED_ROUTED_REFERENCES,
        "processed_left_routed_weight": routed_weight,
        "processed_right_routed_weight": routed_weight,
    }
    runner._require_complete_native_coverage(complete, routed_weight)

    incomplete = dict(complete)
    incomplete["all_fibres_completed"] = 0
    with pytest.raises(runner.Pair354LiteralError, match="complete routed histogram"):
        runner._require_complete_native_coverage(incomplete, routed_weight)


def test_tool_timeout_is_forwarded_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, object] = {}

    def timeout_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        observed.update(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", timeout_run)
    with pytest.raises(runner.Pair354LiteralError, match="probe reached timeout 17s"):
        runner._run_tool(["clang++", "--version"], phase="probe", timeout_seconds=17)
    assert observed["timeout"] == 17


def test_compile_rejects_a_non_clang_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner.shutil, "which", lambda _compiler: sys.executable)
    monkeypatch.setattr(
        runner,
        "_run_tool",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [sys.executable, "--version"], 0, stdout="GCC 15.1", stderr=""
        ),
    )

    with pytest.raises(runner.Pair354LiteralError, match="requires Clang"):
        runner._compile("c++", tmp_path, timeout_seconds=10)


def test_kill_group_escalates_and_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    signals: list[signal.Signals] = []

    class FakeProcess:
        pid = 12345
        returncode: int | None = None
        timed_waits = 0

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            if timeout is None:
                return 0 if self.returncode is None else self.returncode
            self.timed_waits += 1
            if self.timed_waits == 1:
                raise subprocess.TimeoutExpired("worker", timeout)
            self.returncode = -int(signal.SIGKILL)
            return self.returncode

        def kill(self) -> None:
            self.returncode = -int(signal.SIGKILL)

    process = FakeProcess()
    monkeypatch.setattr(runner.os, "killpg", lambda _pid, value: signals.append(value))

    runner._kill_group(process)  # type: ignore[arg-type]
    runner._kill_group(process)  # type: ignore[arg-type]

    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.returncode == -int(signal.SIGKILL)
