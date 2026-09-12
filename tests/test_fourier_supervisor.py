"""Supervision must preserve provenance, controls, and unfinished evidence."""

import json
import errno
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.neural import supervise_fourier as supervisor


def test_shutdown_supports_provider_script_without_shebang(tmp_path):
    script = tmp_path / "shutdown"
    receipt = tmp_path / "receipt"
    script.write_text('printf "%s\\n" "$@" > "$1"\n')
    script.chmod(0o755)
    supervisor.execute_shutdown([str(script), str(receipt), "literal; argument"])
    assert receipt.read_text().splitlines() == [str(receipt), "literal; argument"]


def test_shutdown_does_not_retry_permission_error(monkeypatch):
    calls = []

    def denied(*args, **kwargs):
        calls.append(args)
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(supervisor.subprocess, "run", denied)
    with pytest.raises(PermissionError):
        supervisor.execute_shutdown(["shutdown", "-h", "now"])
    assert len(calls) == 1


def test_failed_cell_does_not_authorize_shutdown_before_cost_deadline():
    assert not supervisor.shutdown_permitted(dict(status="stopped", deadline_unix=100), now=50)
    assert supervisor.shutdown_permitted(dict(status="complete", deadline_unix=100), now=50)
    assert supervisor.shutdown_permitted(dict(status="stopped", deadline_unix=100), now=100)


def completed_cell(out, pair=345, *, passed=True):
    binding = {"config": {"model": "jointilg3"}, "seed": 100}
    directory = out / f"pair{pair:03d}"
    directory.mkdir(parents=True)
    (directory / "weights.pt").write_bytes(b"saved weights")
    np.savez(directory / "embeddings.npz", main=np.zeros((64, 16)), reliability=np.zeros((64, 16)))
    receipt = {
        name: [{"raw_index": i} for i in range(begin, begin + 64)]
        for name, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64))
    }
    receipt["base_roots"] = ["finished-left", "finished-right"]
    supervisor.atomic_json(directory / "cohorts.json", receipt)
    record = dict(status="complete", binding=dict(binding, pair=pair), pair=pair,
                  model="jointilg3", finite=True, t2_main=100.0,
                  t2_reliability=0.0 if passed else 100.0,
                  passed=passed, separated=passed, reliable=passed,
                  artifacts={name: supervisor.sha256(directory / name) for name in supervisor.ARTIFACTS})
    supervisor.atomic_json(directory / "result.json", record)
    return binding


def plan(cache, number, root):
    path = cache / f"fourier-v1-{number:064x}-r3.npz"
    np.savez(path, metadata=np.asarray(json.dumps(dict(
        schema="ilg-neural-fourier-v1", depth=3, root_digest=root))))
    return path


def test_pair_selection_preserves_all_other_argv():
    argv = ["/env/python", "-m", "experiments.neural.run_canonical_fourier",
            "--model", "g2n2", "--pairs", "320", "321", "--seed", "100",
            "--untrained", "--out", "/saved/run"]
    actual = supervisor.pair_argv(argv, 345)
    assert actual == argv[:5] + argv[8:] + ["--pairs", "345"]
    assert supervisor.pair_argv(["python", "--pairs=320", "321", "--seed", "100"], 352) == [
        "python", "--seed", "100", "--pairs", "352"]


def test_resume_requires_own_control_binding_and_all_artifact_checksums(tmp_path):
    binding = completed_cell(tmp_path)
    assert supervisor.checked_result(tmp_path, 345, binding)["passed"]
    assert supervisor.checked_result(tmp_path, 352, binding) is None
    with pytest.raises(ValueError, match="binding"):
        supervisor.checked_result(tmp_path, 345, dict(binding, seed=101))
    (tmp_path / "pair345" / "weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        supervisor.checked_result(tmp_path, 345, binding)
    binding = completed_cell(tmp_path / "failed", passed=False)
    with pytest.raises(ValueError, match="own-control failed"):
        supervisor.checked_result(tmp_path / "failed", 345, binding)


def test_valid_nonseparation_is_completed_reusable_evidence(tmp_path):
    binding = completed_cell(tmp_path)
    path = tmp_path / "pair345/result.json"
    record = supervisor.read_json(path)
    record.update(t2_main=0.807305, t2_reliability=0.782161,
                  passed=False, separated=False, reliable=True)
    supervisor.atomic_json(path, record)
    assert not supervisor.checked_result(tmp_path, 345, binding, require_pass=False)["passed"]
    with pytest.raises(ValueError, match="separation/own-control failed"):
        supervisor.checked_result(tmp_path, 345, binding)
    record["passed"] = True
    supervisor.atomic_json(path, record)
    with pytest.raises(ValueError, match="flags disagree"):
        supervisor.checked_result(tmp_path, 345, binding, require_pass=False)


def test_supervisor_resumes_completed_negative_without_rerunning(tmp_path, monkeypatch):
    out = tmp_path / "out"
    binding = completed_cell(out, 345)
    completed_cell(out, 352)
    path = out / "pair345/result.json"
    record = supervisor.read_json(path)
    record.update(t2_main=0.807305, t2_reliability=0.782161,
                  passed=False, separated=False, reliable=True)
    supervisor.atomic_json(path, record)
    monkeypatch.setattr(supervisor, "verify_config", lambda _: None)
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *a, **kw: pytest.fail("completed cell rerun"))
    state = supervisor.supervise(dict(out=str(out), archive_dir=str(tmp_path / "archive"),
        model="jointilg3", pairs=[345, 352], expected_binding=binding,
        original_start_unix=supervisor.time.time(), max_hours=1))
    assert state["status"] == "complete"
    assert state["completed"] == [345, 352] and state["nonseparated"] == [345]


def test_close_exclusion_uses_torch_additive_relative_and_absolute_tolerance(tmp_path):
    binding = completed_cell(tmp_path)
    path = tmp_path / "pair345/result.json"
    record = supervisor.read_json(path)
    # Both pass the threshold conditions, but torch.isclose excludes the cell.
    # math.isclose uses max(tolerances), which would incorrectly allow this.
    record.update(t2_main=72.34036, t2_reliability=72.339636,
                  separated=False, passed=False)
    supervisor.atomic_json(path, record)
    with pytest.raises(ValueError, match="own-control failed"):
        supervisor.checked_result(tmp_path, 345, binding)
    assert not supervisor.checked_result(tmp_path, 345, binding, require_pass=False)["passed"]


def test_cache_eviction_never_touches_incomplete_unknown_or_result_files(tmp_path, monkeypatch):
    completed = plan(tmp_path, 1, "finished")
    unfinished = plan(tmp_path, 2, "unfinished")
    unknown = tmp_path / "unknown-cache.npz"
    unknown.write_bytes(b"unrecognized")
    result = tmp_path / "result.json"
    result.write_text("preserve")
    total = sum(p.stat().st_size for p in tmp_path.iterdir())
    monkeypatch.setattr(supervisor.shutil, "disk_usage", lambda _: SimpleNamespace(free=100000))
    receipt = supervisor.cache_preflight(tmp_path, {"finished"}, incoming_bytes=0,
                                        cache_limit=total - completed.stat().st_size, free_floor=0)
    assert receipt["removed"] == [completed.name]
    assert unfinished.exists() and unknown.exists() and result.exists()
    with pytest.raises(OSError, match="cannot safely admit"):
        supervisor.cache_preflight(tmp_path, set(), incoming_bytes=100000, cache_limit=200000, free_floor=1)
    assert unfinished.exists() and unknown.exists() and result.exists()


def test_archive_is_separate_complete_and_checksum_verified(tmp_path, monkeypatch):
    out = tmp_path / "out"
    completed_cell(out)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    with pytest.raises(ValueError, match="separate"):
        supervisor.archive_output(out, out / "archive")
    receipt = supervisor.archive_output(out, tmp_path / "persistent")
    archive = Path(receipt["archive"])
    manifest = archive / "SHA256.json"
    assert supervisor.sha256(manifest) == receipt["manifest_sha256"]
    hashes = supervisor.read_json(manifest)
    assert "pair345/result.json" in hashes and "pair345/weights.pt" in hashes
    for name, digest in hashes.items():
        assert supervisor.sha256(archive / name) == digest


def test_original_deadline_prevents_new_work_and_archives_partial_results(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    config = dict(out=str(out), cache=str(tmp_path / "cache"), cwd=str(tmp_path),
                  model="jointilg3", pairs=[320, 345, 352], expected_binding={},
                  argv=["do-not-launch"], original_start_unix=0, max_hours=1,
                  archive_dir=str(tmp_path / "persistent"))
    monkeypatch.setattr(supervisor, "verify_config", lambda _: None)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("worker started past deadline"))
    state = supervisor.supervise(config)
    assert state["status"] == "stopped" and "deadline" in state["error"]
    assert (out / "supervision/READY_FOR_SHUTDOWN.json").exists()


def test_failed_existing_control_stops_queue_before_launch(tmp_path, monkeypatch):
    out = tmp_path / "out"
    binding = completed_cell(out, passed=False)
    config = dict(out=str(out), cache=str(tmp_path / "cache"), cwd=str(tmp_path),
                  model="jointilg3", pairs=[345, 352], expected_binding=binding,
                  argv=["do-not-launch"], original_start_unix=supervisor.time.time(), max_hours=1,
                  archive_dir=str(tmp_path / "persistent"))
    monkeypatch.setattr(supervisor, "verify_config", lambda _: None)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("worker started after failed control"))
    state = supervisor.supervise(config)
    assert state["status"] == "stopped" and "own-control failed" in state["error"]


def test_gates_run_first_and_validated_completed_pairs_are_not_repeated(tmp_path, monkeypatch):
    out = tmp_path / "out"
    binding = completed_cell(out, pair=320)
    config = dict(out=str(out), cache=str(tmp_path / "cache"), cwd=str(tmp_path),
                  model="jointilg3", pairs=[320, 321, 352, 345], expected_binding=binding,
                  argv=["frozen-python", "--seed", "100", "--pairs", "320", "321"],
                  original_start_unix=supervisor.time.time(), max_hours=1,
                  archive_dir=str(tmp_path / "persistent"), env={"PYTHONPATH": "src:."})
    launched = []

    def launch(argv, **kwargs):
        pair = int(argv[-1])
        assert argv[:3] == ["frozen-python", "--seed", "100"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["PYTHONPATH"] == "src:."
        launched.append(pair)
        completed_cell(out, pair=pair)
        return SimpleNamespace(pid=123, returncode=0, poll=lambda: 0)

    monkeypatch.setattr(supervisor, "verify_config", lambda _: None)
    monkeypatch.setattr(supervisor, "cache_preflight", lambda *_: {})
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)
    monkeypatch.setattr(supervisor.subprocess, "Popen", launch)
    state = supervisor.supervise(config)
    assert launched == [345, 352, 321]
    assert state["status"] == "complete" and state["percent"] == 100


def test_shutdown_identity_guard_rejects_replacement_gpu_and_foreign_work(monkeypatch):
    config = dict(expected_hostname="original-host", expected_gpu_uuid="GPU-original")
    monkeypatch.setattr(supervisor.socket, "gethostname", lambda: "original-host")
    monkeypatch.setattr(supervisor.subprocess, "check_output", lambda *_a, **_k: "GPU-replacement\n")
    with pytest.raises(ValueError, match="GPU identity"):
        supervisor.verify_machine(config, require_idle=True)

    def query(argv, **_):
        return "GPU-original\n" if "--query-gpu=uuid" in argv else "4567\n"

    monkeypatch.setattr(supervisor.subprocess, "check_output", query)
    with pytest.raises(ValueError, match="another GPU process"):
        supervisor.verify_machine(config, require_idle=True)


def test_shutdown_guard_holds_worker_lock_through_command(tmp_path, monkeypatch):
    out, proc = tmp_path / "out", tmp_path / "proc"
    out.mkdir()
    proc.mkdir()
    monkeypatch.setattr(supervisor, "verify_machine", lambda *_a, **_k: None)
    # The controller's own Python command must not prevent its final shutdown.
    own = proc / str(supervisor.os.getpid())
    own.mkdir()
    (own / "cmdline").write_bytes(b"python\0-m\0experiments.neural.supervise_fourier\0")
    with supervisor.shutdown_guard(dict(out=str(out)), proc=proc):
        with (out / ".worker.lock").open("a") as competing:
            with pytest.raises(BlockingIOError):
                supervisor.fcntl.flock(competing, supervisor.fcntl.LOCK_EX | supervisor.fcntl.LOCK_NB)
    with (out / ".worker.lock").open("a") as existing_worker:
        supervisor.fcntl.flock(existing_worker, supervisor.fcntl.LOCK_EX | supervisor.fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            with supervisor.shutdown_guard(dict(out=str(out)), proc=proc):
                pytest.fail("shutdown allowed while output worker active")


@pytest.mark.parametrize("worker", [
    b"python\0-m\0experiments.neural.run_canonical_ilg_root\0--out\0/another/output\0",
    b"python\0-m\0experiments.neural.run_canonical_fourier\0",
    b"python\0/repo/experiments/neural/run_canonical_fourier.py\0",
])
def test_shutdown_guard_detects_cpu_only_workers_in_other_outputs(tmp_path, monkeypatch, worker):
    proc = tmp_path / "proc"
    foreign = proc / str(supervisor.os.getpid() + 10000)
    foreign.mkdir(parents=True)
    (foreign / "cmdline").write_bytes(worker)
    monkeypatch.setattr(supervisor, "verify_machine", lambda *_a, **_k: None)
    with pytest.raises(ValueError, match="neural worker PID"):
        with supervisor.shutdown_guard(dict(out=str(tmp_path)), proc=proc):
            pytest.fail("shutdown allowed during another worker's CPU preparation")
