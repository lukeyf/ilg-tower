"""The lower-depth queue must preserve finite negative evidence and strict scope."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.neural import supervise_untrained_lower as supervisor


def cell(config, job, pair, *, passed=False, reliable=True):
    out = Path(config["out"]) / job["key"]
    binding = supervisor.expected_binding(config, job)
    directory = out / f"pair{pair:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    supervisor.atomic_json(out / "binding.json", binding)
    (directory / "weights.pt").write_bytes(b"fixed untrained weights")
    np.savez(directory / "embeddings.npz", main=np.zeros((64, 16)), reliability=np.zeros((64, 16)))
    receipt = {
        name: [{"raw_index": i} for i in range(begin, begin + 64)]
        for name, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64))
    }
    supervisor.atomic_json(directory / "cohorts.json", receipt)
    main = 100.0 if passed else 0.5
    own = 0.0 if reliable else 100.0
    separated = main > 72.34 and abs(main - own) > 1e-6 + 1e-5 * abs(own)
    record = dict(
        status="complete",
        binding=dict(binding, pair=pair),
        pair=pair,
        model=job["model"],
        finite=True,
        t2_main=main,
        t2_reliability=own,
        separated=separated,
        reliable=reliable,
        passed=separated and reliable,
        artifacts={
            name: supervisor.sha256(directory / name)
            for name in ("weights.pt", "embeddings.npz", "cohorts.json")
        },
    )
    supervisor.atomic_json(directory / "result.json", record)
    return record


def setup_queue(tmp_path, monkeypatch, pairs=(0, 1)):
    job = dict(model="ppgnpp", depth=0, seed=100, pairs=list(pairs), key="ppgnpp/r0/seed100")
    config = dict(
        out=str(tmp_path / "out"),
        cwd=str(tmp_path),
        python="/python",
        data=str(tmp_path / "data.npy"),
        env={"OMP_NUM_THREADS": "4"},
        archive_dir=str(tmp_path / "persistent"),
        original_start_unix=supervisor.time.time(),
        max_hours=24,
        expected_binding_templates={"ppgnpp:r0": {"config": {"model": "ppgnpp", "depth": 0}}},
    )
    monkeypatch.setattr(supervisor, "schedule", lambda: [job])
    monkeypatch.setattr(supervisor, "verify_config", lambda _: None)
    monkeypatch.setattr(supervisor, "shutdown_guard", lambda _: nullcontext())
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    return config, job


def test_exact_ten_seed_scope_and_all_round_cohorts():
    jobs = supervisor.schedule()
    assert len(jobs) == 80
    assert sum(len(job["pairs"]) for job in jobs) == 13810
    assert {job["seed"] for job in jobs} == set(range(100, 1001, 100))
    assert len({job["key"] for job in jobs}) == 80
    for job in jobs:
        pairs = job["pairs"]
        assert len(pairs) == len(set(pairs))
        if job["depth"] == 2:
            assert pairs == [380]
        elif job["model"] == "jointilg3":
            assert job["depth"] == 1 and pairs == list(range(400))
        elif job["depth"] == 0:
            assert pairs == list(range(400))
        else:
            assert pairs == [*range(110, 160), *range(360, 380), *range(381, 400)]
            assert len(pairs) == 89


def test_valid_negative_is_reused_and_only_one_grouped_worker_runs(tmp_path, monkeypatch):
    config, job = setup_queue(tmp_path, monkeypatch)
    cell(config, job, 0, passed=False)
    launches = []

    def launch(argv, **kwargs):
        assert argv[argv.index("--pairs") + 1 :] == ["0", "1"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["OMP_NUM_THREADS"] == "4"
        launches.append(argv)
        cell(config, job, 1, passed=True)
        return SimpleNamespace(pid=123, returncode=0, poll=lambda: 0)

    monkeypatch.setattr(supervisor.subprocess, "Popen", launch)
    state = supervisor.supervise(config)
    assert len(launches) == 1
    assert state["status"] == "complete"
    assert (state["completed"], state["passed"], state["valid_negative"]) == (2, 1, 1)
    monkeypatch.setattr(
        supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("completed job rerun")
    )
    assert supervisor.supervise(config)["completed_jobs"] == 1


def test_changed_profile_or_original_deadline_cannot_resume(tmp_path):
    control = tmp_path / "supervision"
    original = dict(original_start_unix=123, expected_binding_templates={"p": {"depth": 1}})
    supervisor.freeze_config(control, original)
    with pytest.raises(ValueError, match="immutable"):
        supervisor.freeze_config(control, dict(original, original_start_unix=124))
    with pytest.raises(ValueError, match="immutable"):
        supervisor.freeze_config(
            control, dict(original, expected_binding_templates={"p": {"depth": 2}})
        )
    assert supervisor.read_json(control / "config.json") == original


def test_changed_artifact_or_binding_pauses_before_any_worker(tmp_path, monkeypatch):
    config, job = setup_queue(tmp_path, monkeypatch)
    cell(config, job, 0)
    (Path(config["out"]) / job["key"] / "pair000/weights.pt").write_bytes(b"altered")
    monkeypatch.setattr(
        supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("bad evidence reused")
    )
    state = supervisor.supervise(config)
    assert state["status"] == "paused" and "checksum" in state["error"]
    cell(config, job, 0)
    path = Path(config["out"]) / job["key"] / "binding.json"
    supervisor.atomic_json(path, {"config": {"model": "ppgnpp", "depth": 1}})
    state = supervisor.supervise(config)
    assert state["status"] == "paused" and "binding" in state["error"]


def test_own_control_issue_preserved_and_failure_never_shuts_down(tmp_path, monkeypatch):
    config, job = setup_queue(tmp_path, monkeypatch)
    config.update(shutdown_argv=["provider-shutdown"], allow_persistent_only_shutdown=True)
    cell(config, job, 0, reliable=False)
    monkeypatch.setattr(
        supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("failed control continued")
    )
    monkeypatch.setattr(
        supervisor, "execute_shutdown", lambda *_: pytest.fail("failed queue shut down")
    )
    state = supervisor.supervise(config)
    assert state["status"] == "paused" and "own-control failed" in state["error"]
    assert len(state["own_control_issues"]) == 1
    control = Path(config["out"]) / "supervision"
    assert (control / "PARTIAL_BACKUP.json").exists()
    assert not (control / "READY_FOR_SHUTDOWN.json").exists()
    archive = Path(state["backup"]["archive"])
    assert (archive / job["key"] / "pair000/result.json").exists()


def test_deadline_prevents_launch_and_archives_partial_evidence(tmp_path, monkeypatch):
    config, _ = setup_queue(tmp_path, monkeypatch)
    config["original_start_unix"] = 0
    monkeypatch.setattr(
        supervisor.subprocess, "Popen", lambda *_a, **_k: pytest.fail("launched after deadline")
    )
    state = supervisor.supervise(config)
    assert state["status"] == "deadline"
    assert state["completed"] == 0
    assert (Path(config["out"]) / "supervision/READY_FOR_SHUTDOWN.json").exists()


def test_exact_archive_digest_required_before_shutdown(tmp_path, monkeypatch):
    config, job = setup_queue(tmp_path, monkeypatch, pairs=(0,))
    cell(config, job, 0)
    config["shutdown_argv"] = ["provider-shutdown"]
    control = Path(config["out"]) / "supervision"
    control.mkdir()
    (control / "BACKUP_OK").write_text("wrong digest")
    calls = []

    def acknowledge(_):
        ready = supervisor.read_json(control / "READY_FOR_SHUTDOWN.json")
        (control / "BACKUP_OK").write_text(ready["manifest_sha256"])
        calls.append("ack")

    monkeypatch.setattr(supervisor.time, "sleep", acknowledge)
    monkeypatch.setattr(supervisor, "execute_shutdown", lambda _: calls.append("shutdown"))
    state = supervisor.supervise(config)
    assert calls == ["ack", "shutdown"]
    assert state["shutdown_reason"] == "local-backup-verified"
