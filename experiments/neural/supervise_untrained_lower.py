"""Serial, resumable ten-seed lower-depth experiment queue.

Run ``python -m experiments.neural.supervise_untrained_lower CONFIG.json``.
CONFIG pins cwd/python/out/data/env, expected host/GPU, original_start_unix,
max_hours (at most 24), archive_dir, execution_source_manifest, and eight
expected_binding_templates (the worker bindings without their seed fields).
Template keys are MODEL:rDEPTH. Optional shutdown_argv and
allow_persistent_only_shutdown enable guarded closure after verified backup.
Create out/supervision/STOP to pause and preserve the current worker's evidence.
The immutable scope is 80 grouped workers and 13,810 independently checked cells.
"""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from experiments._provenance import canonical_sha256
from experiments.neural.supervise_fourier import (
    archive_output,
    atomic_json,
    checked_result,
    execute_shutdown,
    read_json,
    sha256,
    shutdown_guard,
    shutdown_permitted,
    stop_child,
    verify_machine,
)

SEEDS = tuple(range(100, 1001, 100))
R1_BACKBONE = (*range(110, 160), *range(360, 380), *range(381, 400))
ROUNDS = (
    ("jointilg3", 1, tuple(range(400))),
    ("ppgnpp", 0, tuple(range(400))),
    ("g2n2", 0, tuple(range(400))),
    ("jointilg3", 2, (380,)),
    ("ppgnpp", 1, R1_BACKBONE),
    ("g2n2", 1, R1_BACKBONE),
    ("ppgnpp", 2, (380,)),
    ("g2n2", 2, (380,)),
)
OFFICIAL_SHA256 = "6975d172d27aedcdf4eb2c747450ede7928c111caeb2689fbc67e6b62fbd5562"


def schedule():
    return [
        dict(
            model=model,
            depth=depth,
            seed=seed,
            pairs=list(pairs),
            key=f"{model}/r{depth}/seed{seed}",
        )
        for seed in SEEDS
        for model, depth, pairs in ROUNDS
    ]


def expected_binding(config, job):
    return dict(
        config["expected_binding_templates"][f"{job['model']}:r{job['depth']}"], seed=job["seed"]
    )


def worker_argv(config, job):
    return [
        config["python"],
        "-m",
        "experiments.neural.run_untrained_lower",
        "--model",
        job["model"],
        "--depth",
        str(job["depth"]),
        "--seed",
        str(job["seed"]),
        "--data",
        config["data"],
        "--out",
        str(Path(config["out"]) / job["key"]),
        "--device",
        "cuda",
        "--micro-batch",
        "2",
        "--hard-device-gb",
        "30",
        "--cpu-plan-gb",
        "8",
        "--pairs",
        *map(str, job["pairs"]),
    ]


def verify_config(config):
    """Reject altered cohorts, bindings, source bytes, data, and cost boundaries."""
    verify_machine(config)
    for name in ("cwd", "python", "out", "data", "archive_dir"):
        if not isinstance(config[name], str) or not Path(config[name]).is_absolute():
            raise ValueError(f"{name} must be an absolute path")
    if not 0 < config["max_hours"] <= 24:
        raise ValueError("max_hours must be positive and at most 24")
    start = config["original_start_unix"]
    if not math.isfinite(start) or start > time.time() + 60:
        raise ValueError("original_start_unix must be a finite past start time")
    if config.get("seeds", list(SEEDS)) != list(SEEDS):
        raise ValueError("the authorized scope uses exactly ten seeds 100 through 1000")
    if "jobs" in config and config["jobs"] != schedule():
        raise ValueError("jobs disagree with the authorized model/depth/cohort scope")
    if any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in config.get("env", {}).items()
    ):
        raise ValueError("environment overrides must be strings")
    out, archive = (Path(config[name]).resolve() for name in ("out", "archive_dir"))
    if out == archive or out in archive.parents or archive in out.parents:
        raise ValueError("output and archive must be separate directories")
    if sha256(config["data"]) != OFFICIAL_SHA256:
        raise ValueError("official BREC data checksum mismatch")
    manifest = config["execution_source_manifest"]
    if canonical_sha256(manifest["files"]) != manifest["sha256"]:
        raise ValueError("execution source manifest checksum mismatch")
    required = {
        "experiments/neural/run_untrained_lower.py",
        "experiments/neural/supervise_untrained_lower.py",
        "experiments/neural/supervise_fourier.py",
        "experiments/_provenance.py",
    }
    if not required.issubset(manifest["files"]):
        raise ValueError("execution manifest omits runner or supervisor sources")
    for name, digest in manifest["files"].items():
        path = Path(config["cwd"]) / name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
            raise ValueError(f"unsafe source manifest entry: {name}")
        if sha256(path) != digest:
            raise ValueError(f"frozen execution source changed: {name}")
    templates = config["expected_binding_templates"]
    if set(templates) != {f"{model}:r{depth}" for model, depth, _ in ROUNDS}:
        raise ValueError("exactly eight model/depth binding templates are required")
    for model, depth, _ in ROUNDS:
        binding = templates[f"{model}:r{depth}"]
        if "seed" in binding or binding["config"]["model"] != model:
            raise ValueError("binding template model mismatch or seed was not removed")
        if binding["config"].get("depth") != depth:
            raise ValueError("binding template depth mismatch")
        if binding["data_sha256"] != OFFICIAL_SHA256 or binding["device"] != "cuda:0":
            raise ValueError("binding template data/device mismatch")
        sources = binding["source_manifest"]
        if canonical_sha256(sources["files"]) != sources["sha256"]:
            raise ValueError("worker source manifest checksum mismatch")
        if any(manifest["files"].get(name) != digest for name, digest in sources["files"].items()):
            raise ValueError("worker binding sources differ from frozen execution manifest")
    shutdown = config.get("shutdown_argv")
    if shutdown is not None and (
        not isinstance(shutdown, list)
        or not shutdown
        or any(not isinstance(x, str) for x in shutdown)
    ):
        raise ValueError("shutdown_argv must be a nonempty string list")


def freeze_config(control, config):
    """The first start owns the cost deadline and every subsequent execution setting."""
    path = Path(control) / "config.json"
    if path.exists() and read_json(path) != config:
        raise ValueError(
            "immutable queue configuration changed; original profile/deadline retained"
        )
    if not path.exists():
        atomic_json(path, config)


def scan_job(config, job, records):
    """Validate new completed cells; cached records were already checked this run."""
    out = Path(config["out"]) / job["key"]
    binding_path = out / "binding.json"
    binding = expected_binding(config, job)
    if binding_path.exists():
        if read_json(binding_path) != binding:
            raise ValueError(f"{job['key']}: immutable worker binding mismatch")
    elif any(out.glob("pair*/result.json")):
        raise ValueError(f"{job['key']}: results lack a worker binding")
    else:
        return
    for pair in job["pairs"]:
        if pair in records:
            continue
        try:
            result = checked_result(out, pair, binding, require_pass=False)
        except (ValueError, OSError, KeyError) as error:
            raise ValueError(f"{job['key']}: {error}") from error
        if result is not None:
            records[pair] = result["passed"]


def progress(jobs, records):
    """Compact counters for each model/depth/seed and the overall experiment."""
    groups = {}
    for job in jobs:
        cells = records[job["key"]]
        groups[job["key"]] = dict(
            model=job["model"],
            depth=job["depth"],
            seed=job["seed"],
            total=len(job["pairs"]),
            completed=len(cells),
            passed=sum(cells.values()),
            valid_negative=sum(not value for value in cells.values()),
        )
    total = sum(group["total"] for group in groups.values())
    completed = sum(group["completed"] for group in groups.values())
    models = {}
    for model, _, _ in ROUNDS:
        members = [group for group in groups.values() if group["model"] == model]
        models[model] = {
            name: sum(group[name] for group in members)
            for name in ("total", "completed", "passed", "valid_negative")
        }
    return dict(
        groups=groups,
        models=models,
        total=total,
        completed=completed,
        passed=sum(group["passed"] for group in groups.values()),
        valid_negative=sum(group["valid_negative"] for group in groups.values()),
        completed_jobs=sum(group["completed"] == group["total"] for group in groups.values()),
        total_jobs=len(jobs),
        percent=100 * completed / total,
    )


def close_after_backup(config, control, state, publish):
    """A queue failure alone can never authorize shutdown or its fallback timer."""
    receipt = archive_output(config["out"], config["archive_dir"])
    eligible = shutdown_permitted(state)
    marker = "READY_FOR_SHUTDOWN.json" if eligible else "PARTIAL_BACKUP.json"
    atomic_json(control / marker, dict(receipt, outcome=state["status"]))
    publish(backup=receipt, awaiting_backup_ack=eligible)
    if not config.get("shutdown_argv"):
        return
    if not eligible:
        publish(shutdown_deferred="Paused work requires inspection; queue exit is not completion")
        return
    fallback_at = min(state["deadline_unix"], time.time() + 600)
    while True:
        ack = control / "BACKUP_OK"
        acknowledged = ack.is_file() and ack.read_text().strip() == receipt["manifest_sha256"]
        fallback = (
            config.get("allow_persistent_only_shutdown", False) and time.time() >= fallback_at
        )
        if acknowledged or fallback:
            try:
                with shutdown_guard(config):
                    publish(
                        awaiting_backup_ack=False,
                        shutdown_reason="local-backup-verified"
                        if acknowledged
                        else "verified-persistent-backup-fallback",
                    )
                    execute_shutdown(config["shutdown_argv"])
            except Exception as error:
                publish(shutdown_blocked=f"{type(error).__name__}: {error}")
                raise
            return
        time.sleep(5)


def supervise(config):
    out = Path(config["out"])
    control = out / "supervision"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / ".supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (control / "config.json").exists():
        freeze_config(control, config)
    verify_config(config)
    freeze_config(control, config)
    # Reject unrelated workers, including workers still preparing on the CPU.
    with shutdown_guard(config):
        pass
    jobs = schedule()
    records = {job["key"]: {} for job in jobs}
    deadline = config["original_start_unix"] + 3600 * config["max_hours"]
    state = dict(
        status="starting",
        deadline_unix=deadline,
        supervisor_pid=os.getpid(),
        original_start_unix=config["original_start_unix"],
        worker_pid=None,
        own_control_issues=[],
        **progress(jobs, records),
    )
    child = None

    def publish(**updates):
        state.update(progress(jobs, records), **updates, updated_unix=time.time())
        for key, group in state["groups"].items():
            group["status"] = (
                "complete"
                if group["completed"] == group["total"]
                else state["status"]
                if key == state.get("active_job")
                else "pending"
            )
        live = state.get("worker_live") or {}
        state["active_views"] = (
            128
            if live.get("phase") == "complete"
            else live.get("graphs_completed", 0)
            + (64 if live.get("cohort") == "reliability" else 0)
        )
        state["active_views_total"] = 128 if state.get("active_job") else None
        atomic_json(control / "status.json", state)

    def interrupted():
        if (control / "STOP").exists():
            raise RuntimeError("STOP marker received")
        if time.time() >= deadline:
            raise TimeoutError("original experiment deadline reached")

    signal.signal(signal.SIGTERM, lambda *_: (control / "STOP").touch())
    signal.signal(signal.SIGINT, lambda *_: (control / "STOP").touch())
    publish()
    try:
        for job in jobs:
            scan_job(config, job, records[job["key"]])
        publish(status="validated_existing_results")
        for job in jobs:
            if len(records[job["key"]]) == len(job["pairs"]):
                continue
            interrupted()
            # Check immutable code and identity again before each grouped launch.
            verify_config(config)
            with shutdown_guard(config):
                pass
            interrupted()
            command = worker_argv(config, job)
            publish(status="running", active_job=job["key"], worker_live=None, argv=command)
            log_path = control / (job["key"].replace("/", "-") + ".log")
            with log_path.open("ab", buffering=0) as log:
                child = subprocess.Popen(
                    command,
                    cwd=config["cwd"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, **config.get("env", {})},
                )
                publish(worker_pid=child.pid)
                next_progress = 0
                while child.poll() is None:
                    interrupted()
                    if time.time() >= next_progress:
                        scan_job(config, job, records[job["key"]])
                        live = out / job["key"] / "live.json"
                        publish(worker_live=read_json(live) if live.exists() else None)
                        next_progress = time.time() + 30
                    time.sleep(min(5, max(0, deadline - time.time())))
                scan_job(config, job, records[job["key"]])
                if child.returncode:
                    raise RuntimeError(
                        f"{job['key']}: worker exited {child.returncode}; see {log_path.name}"
                    )
            if len(records[job["key"]]) != len(job["pairs"]):
                raise ValueError(
                    f"{job['key']}: worker exited without completing every scheduled cell"
                )
            publish(worker_pid=None)
        publish(status="complete", active_job=None, worker_pid=None, worker_live=None)
    except Exception as error:
        stop_child(child)
        message = f"{type(error).__name__}: {error}"
        own_issue = "own-control" in message or "reliab" in message.lower()
        publish(
            status="deadline" if isinstance(error, TimeoutError) else "paused",
            error=message,
            worker_pid=None,
            own_control_issues=[dict(job=state.get("active_job"), error=message)]
            if own_issue
            else [],
        )
    finally:
        stop_child(child)
    try:
        close_after_backup(config, control, state, publish)
    except Exception as error:
        publish(backup_or_shutdown_error=f"{type(error).__name__}: {error}")
        raise
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    state = supervise(read_json(args.config))
    if state["status"] == "paused":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
