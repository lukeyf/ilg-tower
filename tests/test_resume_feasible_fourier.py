"""The feasibility queue preserves evidence and attempts every runnable pair."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.neural import resume_feasible_fourier as queue


@pytest.fixture
def harness(tmp_path, monkeypatch):
    previous, out = tmp_path / "previous", tmp_path / "out"
    previous.mkdir()
    binding = {"source_manifest": {"files": {}}, "allow_estimate_over_budget": False}
    queue.atomic_json(previous / "binding.json", binding)
    config = dict(
        previous_out=str(previous),
        out=str(out),
        cache=str(tmp_path / "cache"),
        archive_dir=str(tmp_path / "archive"),
        cwd=str(tmp_path),
        expected_binding=dict(binding, allow_estimate_over_budget=True),
        pairs=[320, 321, 322, 323, 324, 325, 326],
        argv=["python", "--cache", str(tmp_path / "cache"), "--pairs", "320"],
        shutdown_argv=["shutdown"],
    )
    old, new, errors, launches, events = {}, {}, {}, [], []

    def result(directory, pair, expected, *, require_pass):
        assert require_pass is False
        if Path(directory) == previous:
            assert expected == binding
            return old.get(pair)
        assert expected == config["expected_binding"]
        if pair in errors and pair in launches:
            raise ValueError(errors[pair])
        return new.get(pair) if pair in launches else None

    def launch(argv, *, stdout, start_new_session, **kwargs):
        assert start_new_session
        pair = int(argv[-1])
        launches.append(pair)
        events.append(("launch", pair))
        if errors.get(pair, "").startswith("CUDA"):
            stdout.write(errors[pair].encode())
            code = 1
        else:
            code = 0
        return SimpleNamespace(pid=1000 + pair, returncode=code, poll=lambda: code)

    def archive(path, destination):
        events.append(("archive", str(path)))
        return {"archive": str(destination), "manifest_sha256": "verified"}

    monkeypatch.setattr(queue, "verify_machine", lambda *args, **kwargs: None)
    monkeypatch.setattr(queue.signal, "signal", lambda *args: None)
    monkeypatch.setattr(queue, "checked_result", result)
    monkeypatch.setattr(queue.subprocess, "Popen", launch)
    monkeypatch.setattr(queue, "stop_child", lambda child: None)
    monkeypatch.setattr(queue, "archive_output", archive)
    monkeypatch.setattr(queue, "shutdown_guard", lambda config: nullcontext())
    monkeypatch.setattr(queue, "execute_shutdown", lambda argv: events.append(("shutdown",)))
    return SimpleNamespace(
        config=config, old=old, new=new, errors=errors, launches=launches, events=events, out=out
    )


def test_preserves_four_prior_cells_and_continues_oom_and_valid_negative(harness):
    h = harness
    h.old.update({p: {"passed": True, "seconds": 1} for p in range(320, 324)})
    h.errors[324] = "CUDA out of memory"
    h.new[325] = {"passed": False, "seconds": 1}
    h.new[326] = {"passed": True, "seconds": 1}
    state = queue.run(h.config)
    assert h.launches == [324, 325, 326]
    assert state["completed"] == [320, 321, 322, 323, 325, 326]
    assert state["skipped"] == [324] and state["nonseparated"] == [325]
    assert state["outcomes"]["324"]["kind"] == "cuda_oom"
    assert state["percent"] == 100 and state["status"] == "all_attempted"
    assert h.events[-1] == ("shutdown",)
    assert max(i for i, e in enumerate(h.events) if e[0] == "launch") < min(
        i for i, e in enumerate(h.events) if e[0] == "archive"
    )


def test_own_control_failure_is_not_a_valid_negative_and_does_not_stop_queue(harness):
    h = harness
    h.config["pairs"] = [324, 325]
    h.errors[324] = "pair 324: own-control failed (T2=100, own=100)"
    h.new[325] = {"passed": True, "seconds": 1}
    state = queue.run(h.config)
    assert h.launches == [324, 325]
    assert state["outcomes"]["324"]["kind"] == "own_control_failed"
    assert state["completed"] == [325] and state["nonseparated"] == []


def test_failed_receipt_is_resumed_before_revalidating_failed_result(harness, monkeypatch):
    h = harness
    h.config["pairs"] = [324]
    failed = h.out / "supervision/pair324-failed.json"
    queue.atomic_json(failed, dict(status="skipped", pair=324, kind="own_control_failed"))

    def result(directory, *args, **kwargs):
        if Path(directory) == h.out:
            pytest.fail("failed result revalidated instead of using its saved outcome")
        return None

    monkeypatch.setattr(queue, "checked_result", result)
    state = queue.run(h.config)
    assert h.launches == [] and state["skipped"] == [324]
    assert state["status"] == "all_attempted"


@pytest.mark.parametrize("already_complete", [False, True])
def test_stop_never_launches_or_shuts_down_even_if_every_cell_was_completed(
    harness, already_complete
):
    h = harness
    h.config["pairs"] = [324]
    if already_complete:
        h.old[324] = {"passed": True, "seconds": 1}
    stop = h.out / "supervision/STOP"
    stop.parent.mkdir(parents=True)
    stop.touch()
    state = queue.run(h.config)
    assert state["status"] == "stopped"
    assert h.launches == [] and h.events == []


def test_stop_arriving_during_archive_prevents_shutdown(harness, monkeypatch):
    h = harness
    h.config["pairs"] = [324]
    h.old[324] = {"passed": True, "seconds": 1}

    def archive(*args):
        (h.out / "supervision/STOP").touch()
        return {"manifest_sha256": "verified"}

    monkeypatch.setattr(queue, "archive_output", archive)
    state = queue.run(h.config)
    assert state["status"] == "stopped" and h.events == []
