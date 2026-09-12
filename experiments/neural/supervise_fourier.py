"""External, one-pair-at-a-time supervision of a frozen Fourier experiment.

Invoke with ``python -m experiments.neural.supervise_fourier CONFIG.json``.
CONFIG supplies argv, cwd, out, cache, model, pairs, expected_binding,
expected_hostname, expected_gpu_uuid, original_start_unix, max_hours, and
archive_dir (a separate persistent directory). Existing workers must be stopped
by their owner first. This controller never changes model/runner source files.

Optional env preserves declared worker environment overrides. shutdown_argv
executes only after checksum-matching BACKUP_OK, or an explicitly allowed
persistent-backup fallback at the deadline (or configured grace period).
Create out/supervision/STOP to stop cleanly and archive partial results.
"""

from __future__ import annotations

import argparse
import errno
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time
import zipfile

import numpy as np

GIB = 1024**3
PLAN_NAME = re.compile(r"fourier-v1-[0-9a-f]{64}-r3\.npz\Z")
ARTIFACTS = {"weights.pt", "embeddings.npz", "cohorts.json"}


def execute_shutdown(argv):
    """AutoDL may supply an executable shell script without a shebang."""
    try:
        return subprocess.run(argv, check=True)
    except OSError as error:
        if error.errno != errno.ENOEXEC:
            raise
        executable = shutil.which(argv[0])
        if executable is None:
            raise
        return subprocess.run(["/bin/bash", executable, *argv[1:]], check=True)


def shutdown_permitted(state, *, now=None):
    """A failed cell requires review; completion or the cost deadline closes."""
    return state.get("status") == "complete" or (
        time.time() if now is None else now
    ) >= state["deadline_unix"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def pair_argv(argv, pair):
    """Replace only the variable-length --pairs argument, preserving all else."""
    answer, index = [], 0
    while index < len(argv):
        token = argv[index]
        if token == "--pairs" or token.startswith("--pairs="):
            index += 1
            while index < len(argv) and not argv[index].startswith("--"):
                index += 1
            continue
        answer.append(token)
        index += 1
    return [*answer, "--pairs", str(pair)]


def checked_result(out, pair, binding, *, require_pass=True):
    directory = Path(out) / f"pair{pair:03d}"
    result = directory / "result.json"
    if not result.exists():
        return None
    record = read_json(result)
    if record.get("status") != "complete" or record.get("binding") != dict(binding, pair=pair):
        raise ValueError(f"pair {pair}: result binding/status mismatch")
    if record.get("pair") != pair or record.get("model") != binding["config"]["model"]:
        raise ValueError(f"pair {pair}: result identity mismatch")
    if set(record.get("artifacts", {})) != ARTIFACTS:
        raise ValueError(f"pair {pair}: missing artifact checksums")
    for name, digest in record["artifacts"].items():
        path = directory / name
        if path.is_symlink() or sha256(path) != digest:
            raise ValueError(f"pair {pair}: artifact checksum mismatch: {name}")
    with np.load(directory / "embeddings.npz", allow_pickle=False) as embeddings:
        for cohort in ("main", "reliability"):
            array = embeddings[cohort]
            if array.shape != (64, 16) or not np.isfinite(array).all():
                raise ValueError(f"pair {pair}: invalid {cohort} embeddings")
    receipt = read_json(directory / "cohorts.json")
    for name, begin in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        if [row["raw_index"] for row in receipt[name]] != list(range(begin, begin + 64)):
            raise ValueError(f"pair {pair}: invalid stored {name} cohort")
    first, own = record["t2_main"], record["t2_reliability"]
    if not record.get("finite") or not all(math.isfinite(x) for x in (first, own)):
        raise ValueError(f"pair {pair}: nonfinite result")
    # Match torch.isclose(input=first, other=own, atol=1e-6), including its
    # asymmetric relative tolerance, exactly at the scalar decision boundary.
    close = abs(first - own) <= 1e-6 + 1e-5 * abs(own)
    separated, reliable = first > 72.34 and not close, own < 72.34
    passed = separated and reliable
    expected = dict(separated=separated, reliable=reliable, passed=passed)
    if any(record.get(name) is not value for name, value in expected.items()):
        raise ValueError(f"pair {pair}: separation/own-control flags disagree with raw statistics")
    if not reliable:
        raise ValueError(f"pair {pair}: own-control failed (T2={first}, own={own})")
    if require_pass and not passed:
        raise ValueError(f"pair {pair}: separation/own-control failed (T2={first}, own={own})")
    return record


def cache_preflight(cache, completed_roots, *, incoming_bytes=11 * GIB,
                    cache_limit=25 * GIB, free_floor=10 * GIB):
    """Evict only recognized plans for artifact-verified completed cells."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    files = [p for p in cache.iterdir() if p.is_file() and not p.is_symlink()]
    total = sum(p.stat().st_size for p in files)
    removed = []
    for path in sorted(files, key=lambda p: p.stat().st_mtime):
        if total + incoming_bytes <= cache_limit and shutil.disk_usage(cache).free >= free_floor + incoming_bytes:
            break
        if not PLAN_NAME.fullmatch(path.name):
            continue
        try:
            with zipfile.ZipFile(path) as stored:
                if stored.getinfo("metadata.npy").file_size > 1024**2:
                    continue
                with stored.open("metadata.npy") as handle:
                    meta = json.loads(str(np.load(handle, allow_pickle=False)))
            if (meta.get("schema") != "ilg-neural-fourier-v1" or meta.get("depth") != 3
                    or meta.get("root_digest") not in completed_roots):
                continue
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            continue
        size = path.stat().st_size
        path.unlink()
        total -= size
        removed.append(path.name)
    free = shutil.disk_usage(cache).free
    if total + incoming_bytes > cache_limit or free < free_floor + incoming_bytes:
        raise OSError(f"cache cannot safely admit next pair: {total / GIB:.1f} GiB cache, {free / GIB:.1f} GiB free")
    return dict(removed=removed, retained_bytes=total, free_bytes=free)


def archive_output(out, archive_dir):
    """Copy all evidence (never caches) and verify every copied file hash."""
    out, archive_dir = Path(out).resolve(), Path(archive_dir).resolve()
    if out == archive_dir or out in archive_dir.parents or archive_dir in out.parents:
        raise ValueError("archive must be separate from the live output directory")
    target = archive_dir / f"{out.name}-{time.time_ns()}"
    target.mkdir(parents=True)
    files = {}
    for source in sorted(out.rglob("*")):
        if source.is_symlink():
            raise ValueError(f"refusing archive symlink: {source}")
        if not source.is_file() or source.name in {".worker.lock", ".supervisor.lock"}:
            continue
        relative = source.relative_to(out)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        digest = sha256(source)
        if sha256(destination) != digest:
            raise OSError(f"archive verification failed: {relative}")
        files[str(relative)] = digest
    manifest = target / "SHA256.json"
    atomic_json(manifest, files)
    os.sync()
    return dict(archive=str(target), manifest_sha256=sha256(manifest), files=len(files))


def stop_child(child):
    """Only signal a process group created and still owned by this supervisor."""
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait(timeout=20)
        return
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=20)


def verify_machine(config, *, require_idle=False):
    if socket.gethostname() != config["expected_hostname"]:
        raise ValueError("host identity mismatch; no worker or shutdown launched")
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    if uuids != [config["expected_gpu_uuid"]]:
        raise ValueError("GPU identity mismatch; no worker or shutdown launched")
    if require_idle:
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
        ).strip()
        if active:
            raise ValueError(f"refusing shutdown while another GPU process is active: {active}")


@contextmanager
def shutdown_guard(config, proc=Path("/proc")):
    """Hold this output lock and reject other neural workers, including CPU prep."""
    with (Path(config["out"]) / ".worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_machine(config, require_idle=True)
        if not proc.is_dir():
            raise OSError("cannot inspect processes before shutdown")
        for command in proc.glob("[0-9]*/cmdline"):
            if int(command.parent.name) == os.getpid():
                continue
            try:
                argv = command.read_bytes().split(b"\0")
            except (FileNotFoundError, ProcessLookupError):
                continue
            if any(token.startswith(b"experiments.neural.") or
                   (b"experiments/neural/" in token and token.endswith(b".py")) for token in argv):
                raise ValueError(f"refusing shutdown while neural worker PID {command.parent.name} exists")
        yield


def verify_config(config):
    if config.get("existing_pid"):
        raise ValueError("stop the existing worker safely before starting this supervisor")
    verify_machine(config)
    binding = config["expected_binding"]
    if read_json(Path(config["out"]) / "binding.json") != binding:
        raise ValueError("frozen output binding mismatch")
    if binding["config"]["model"] != config["model"]:
        raise ValueError("model identity mismatch")
    for name, digest in binding["source_manifest"]["files"].items():
        if sha256(Path(config["cwd"]) / name) != digest:
            raise ValueError(f"frozen source changed: {name}")
    argv = config["argv"]
    if not isinstance(argv, list) or not argv or any(not isinstance(x, str) for x in argv):
        raise ValueError("argv must be a nonempty list of strings")
    for flag, expected in (("--out", config["out"]), ("--cache", config["cache"]), ("--model", config["model"])):
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != expected:
            raise ValueError(f"frozen argv disagrees with {flag}")
    if not 0 < config["max_hours"] <= 168:
        raise ValueError("max_hours must be positive and at most 168")
    if not math.isfinite(config["original_start_unix"]) or config["original_start_unix"] > time.time() + 60:
        raise ValueError("original_start_unix must be a finite past start time")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in config.get("env", {}).items()):
        raise ValueError("declared environment overrides must be strings")
    grace = config.get("persistent_backup_grace_seconds")
    if grace is not None and not 60 <= grace <= 3600:
        raise ValueError("persistent backup grace must be between 60 and 3600 seconds")
    directories = [Path(config[name]).resolve() for name in ("out", "cache", "archive_dir")]
    for index, first in enumerate(directories):
        for second in directories[index + 1:]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError("output, cache, and archive must be separate directories")
    pairs = config["pairs"]
    if len(pairs) != len(set(pairs)) or any(p not in set(range(320, 360)) - {354} for p in pairs):
        raise ValueError("invalid or duplicated r3 pairs")
    if not {345, 352}.issubset(pairs):
        raise ValueError("the 345 and 352 validation gates must be scheduled")


def supervise(config):
    verify_config(config)
    out = Path(config["out"])
    control = out / "supervision"
    control.mkdir(exist_ok=True)
    lock = (control / ".supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Check the runner's own exclusion lock; do not adopt or interrupt an unknown PID.
    with (out / ".worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_json(control / "config.json", config)
    deadline = config["original_start_unix"] + 3600 * config["max_hours"]
    state = dict(status="starting", model=config["model"], deadline_unix=deadline,
                 supervisor_pid=os.getpid(), completed=[], nonseparated=[], total=len(config["pairs"]))
    child = None

    def publish(**updates):
        state.update(updates, updated_unix=time.time())
        state["percent"] = 100 * len(state["completed"]) / state["total"]
        atomic_json(control / "status.json", state)

    def interrupted():
        if (control / "STOP").exists():
            raise RuntimeError("STOP marker received")
        if time.time() >= deadline:
            raise TimeoutError("original experiment deadline reached")

    signal.signal(signal.SIGTERM, lambda *_: (control / "STOP").touch())
    signal.signal(signal.SIGINT, lambda *_: (control / "STOP").touch())
    try:
        roots = set()
        for pair in config["pairs"]:
            record = checked_result(out, pair, config["expected_binding"], require_pass=False)
            if record:
                state["completed"].append(pair)
                if not record["passed"]:
                    state["nonseparated"].append(pair)
                roots.update(read_json(out / f"pair{pair:03d}" / "cohorts.json")["base_roots"])
        order = [345, 352, *[p for p in config["pairs"] if p not in {345, 352}]]
        for pair in order:
            if pair in state["completed"]:
                continue
            interrupted()
            eviction = cache_preflight(config["cache"], roots)
            command = pair_argv(config["argv"], pair)
            publish(status="running", pair=pair, argv=command, cache=eviction)
            with (control / f"pair{pair:03d}.log").open("ab", buffering=0) as log:
                child = subprocess.Popen(command, cwd=config["cwd"], stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True,
                                         env={**os.environ, **config.get("env", {})})
                publish(worker_pid=child.pid)
                while child.poll() is None:
                    interrupted()
                    live = out / f"pair{pair:03d}" / "live.json"
                    publish(worker_live=read_json(live) if live.exists() else None)
                    time.sleep(min(10, max(0, deadline - time.time())))
                if child.returncode:
                    raise RuntimeError(f"pair {pair}: worker exited {child.returncode}; see per-pair log")
            record = checked_result(out, pair, config["expected_binding"], require_pass=False)
            if record is None:
                raise ValueError(f"pair {pair}: worker exited without a completed result")
            state["completed"].append(pair)
            if not record["passed"]:
                state["nonseparated"].append(pair)
            roots.update(read_json(out / f"pair{pair:03d}" / "cohorts.json")["base_roots"])
        publish(status="complete", worker_pid=None)
    except Exception as error:
        stop_child(child)
        publish(status="stopped", error=f"{type(error).__name__}: {error}", worker_pid=None)
    finally:
        stop_child(child)
    # No shutdown is allowed if persistent archiving/verification itself fails.
    receipt = archive_output(out, config["archive_dir"])
    atomic_json(control / "READY_FOR_SHUTDOWN.json", dict(receipt, outcome=state["status"]))
    publish(backup=receipt, awaiting_backup_ack=True)
    shutdown = config.get("shutdown_argv")
    if not shutdown:
        return state
    if not shutdown_permitted(state):
        publish(shutdown_deferred="Diagnosis required; a stopped queue is not completed work")
        return state
    fallback_at = deadline
    if config.get("persistent_backup_grace_seconds") is not None:
        fallback_at = min(deadline, time.time() + config["persistent_backup_grace_seconds"])
    while True:
        ack = control / "BACKUP_OK"
        acknowledged = ack.is_file() and ack.read_text().strip() == receipt["manifest_sha256"]
        fallback = config.get("allow_persistent_only_shutdown", False) and time.time() >= fallback_at
        if acknowledged or fallback:
            # Never shut down a replacement machine or another agent's new job.
            try:
                with shutdown_guard(config):
                    publish(awaiting_backup_ack=False, shutdown_reason="local-backup-verified" if acknowledged else "explicit-persistent-backup-deadline")
                    execute_shutdown(shutdown)
            except Exception as error:
                publish(shutdown_blocked=str(error))
                raise
            return state
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    supervise(read_json(args.config))


if __name__ == "__main__":
    main()
