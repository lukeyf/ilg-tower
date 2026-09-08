"""The paid probe controller must fail before launch or reap its process group."""

import json
import os
import signal
import subprocess
import sys

import pytest

from experiments.neural import run_probe_queue as queue


def job(tmp_path, **overrides):
    return {
        "name": "pilot",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "log": str(tmp_path / "pilot.log"),
        "timeout_seconds": 30,
        **overrides,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": True},
        {"max_host_rss_bytes": -1},
        {"command": [123]},
        {"name": ""},
        {"log": ""},
    ],
)
def test_invalid_plan(tmp_path, change):
    with pytest.raises(ValueError):
        queue.validate_plan([job(tmp_path, **change)], tmp_path / "out.json", tmp_path / "plan")


def test_later_existing_log_prevents_any_launch(tmp_path, monkeypatch):
    existing = tmp_path / "existing.log"
    existing.write_text("preserved")
    jobs = [job(tmp_path), job(tmp_path, name="second", log=str(existing))]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(jobs))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(SystemExit):
        queue.main([str(plan), "--output", str(tmp_path / "out.json")])
    assert existing.read_text() == "preserved"
    assert not (tmp_path / "out.json").exists()


def test_duplicate_result_and_log_rejected(tmp_path):
    with pytest.raises(ValueError, match="conflicts"):
        queue.validate_plan(
            [job(tmp_path, result=str(tmp_path / "pilot.log"))],
            tmp_path / "out.json",
            tmp_path / "plan",
        )


def test_predecessor_disappearing_and_spaced_command(monkeypatch):
    def vanished(self):
        raise ProcessLookupError()

    monkeypatch.setattr(queue.Path, "read_text", vanished)
    assert not queue.predecessor_alive(123)
    monkeypatch.setattr(queue.Path, "read_text", lambda self: "123 (odd (worker) name) Z 1 2")
    assert not queue.predecessor_alive(123)
    monkeypatch.setattr(queue.Path, "read_text", lambda self: "123 (odd (worker) name) S 1 2")
    assert queue.predecessor_alive(123)


def test_kill_race_is_harmless_and_attempts_worker_cleanup(monkeypatch):
    calls = []

    def vanished(pid, sig):
        calls.append(sig)
        raise ProcessLookupError()

    class Finished:
        pid = 123

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(os, "killpg", vanished)
    queue.stop_process_group(Finished())
    assert calls == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
@pytest.mark.parametrize("failure", ["monitor", "rss"])
def test_guard_or_monitor_failure_reaps_real_child(tmp_path, monkeypatch, failure):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([job(tmp_path, max_host_rss_bytes=1)]))
    output = tmp_path / "out.json"
    children = []
    original_popen = subprocess.Popen

    def launch(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        return child

    def bad_telemetry():
        raise RuntimeError("telemetry failed")

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(
        queue, "sampled_gpu_bytes", bad_telemetry if failure == "monitor" else lambda: 0
    )
    monkeypatch.setattr(queue, "process_rss", lambda pid: 2)
    assert queue.main([str(plan), "--output", str(output)]) == (1 if failure == "monitor" else 0)
    assert len(children) == 1
    assert children[0].poll() is not None
    row = json.loads(output.read_text())["jobs"][0]
    assert row["status"] == ("monitor_error" if failure == "monitor" else "host_memory_guard")
    assert row["returncode"] is not None
