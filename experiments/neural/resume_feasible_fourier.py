"""Finish a fixed cohort, retaining prior cells and continuing failed attempts.

The frozen worker/model is unchanged. Each attempted pair owns a disposable
cache and a separate child process. No pair-count or elapsed-time cutoff is
applied. Shutdown requires an outcome for every pair and a verified archive.
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import statistics
import subprocess
import time
from pathlib import Path

from experiments.neural.supervise_fourier import (
    archive_output,
    atomic_json,
    checked_result,
    execute_shutdown,
    pair_argv,
    read_json,
    sha256,
    shutdown_guard,
    stop_child,
    verify_machine,
)


def failure_kind(message):
    text = message.lower()
    if "own-control failed" in text:
        return "own_control_failed"
    if "out of memory" in text or "cuda error: memory allocation" in text:
        return "cuda_oom" if "cuda" in text else "memory_failure"
    if "memoryerror" in text or "exceeds" in text and "budget" in text:
        return "resource_guard"
    if "no space left" in text:
        return "disk_full"
    return "execution_error"


def run(config):
    verify_machine(config, require_idle=True)
    out = Path(config["out"]).resolve()
    previous = Path(config["previous_out"]).resolve()
    cache = Path(config["cache"]).resolve()
    if any(
        a == b or a in b.parents or b in a.parents
        for a, b in [(out, previous), (out, cache), (previous, cache)]
    ):
        raise ValueError("prior output, new output and cache must be separate")
    prior_binding = read_json(previous / "binding.json")
    binding = config["expected_binding"]
    expected = dict(prior_binding, allow_estimate_over_budget=True)
    if binding != expected:
        raise ValueError("only the preflight-override policy may change")
    for name, digest in binding["source_manifest"]["files"].items():
        if sha256(Path(config["cwd"]) / name) != digest:
            raise ValueError(f"frozen worker source mismatch: {name}")
    pairs = config["pairs"]
    if (
        not pairs
        or len(set(pairs)) != len(pairs)
        or any(p not in set(range(320, 360)) - {354} for p in pairs)
    ):
        raise ValueError("invalid cohort")
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    control = out / "supervision"
    control.mkdir(exist_ok=True)
    lock = (control / ".supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "binding.json").exists() and read_json(out / "binding.json") != binding:
        raise ValueError("existing output binding mismatch")
    atomic_json(out / "binding.json", binding)
    atomic_json(control / "config.json", config)
    state = dict(
        status="starting",
        total=len(pairs),
        completed=[],
        skipped=[],
        nonseparated=[],
        outcomes={},
        worker_pid=None,
        supervisor_pid=os.getpid(),
        started_unix=time.time(),
        controller_sha256=sha256(Path(__file__)),
    )
    records, child = {}, None
    stop = control / "STOP"
    signal.signal(signal.SIGTERM, lambda *_: stop.touch())
    signal.signal(signal.SIGINT, lambda *_: stop.touch())

    def publish(**updates):
        state.update(updates, updated_unix=time.time())
        done = set(state["completed"]) | set(state["skipped"])
        state["percent"] = 100 * len(done) / len(pairs)
        refs = config.get("reference_seconds", {})
        ratios = [r["seconds"] / refs[str(p)] for p, r in records.items() if str(p) in refs]
        if ratios:
            seconds = statistics.median(ratios) * sum(
                refs.get(str(p), 0) for p in pairs if p not in done
            )
            live = state.get("worker_live") or {}
            seconds = max(0, seconds - live.get("elapsed_seconds", 0))
            state["eta_unix"] = time.time() + seconds
            state["eta_scope"] = "Approximate; measured V100/A800 cell ratios, not a deadline"
        atomic_json(control / "status.json", state)

    def accept(pair, directory, result):
        records[pair] = result
        state["completed"].append(pair)
        if not result["passed"]:
            state["nonseparated"].append(pair)
        state["outcomes"][str(pair)] = dict(
            status="complete",
            passed=result["passed"],
            result=str(directory / f"pair{pair:03d}" / "result.json"),
        )

    try:
        for pair in pairs:
            old = checked_result(previous, pair, prior_binding, require_pass=False)
            if old:
                accept(pair, previous, old)
                continue
            failed = control / f"pair{pair:03d}-failed.json"
            if failed.exists():
                state["skipped"].append(pair)
                state["outcomes"][str(pair)] = read_json(failed)
                continue
            record = checked_result(out, pair, binding, require_pass=False)
            if record:
                accept(pair, out, record)
                continue
        publish()
        for pair in pairs:
            if pair in state["completed"] or pair in state["skipped"]:
                continue
            if stop.exists():
                raise InterruptedError("STOP requested")
            pair_cache = cache / f"pair{pair:03d}"
            pair_cache.mkdir(exist_ok=True)
            command = pair_argv(config["argv"], pair)
            command[command.index("--cache") + 1] = str(pair_cache)
            logfile = control / f"pair{pair:03d}.log"
            try:
                publish(status="running", pair=pair, worker_live=None, argv=command)
                with logfile.open("ab", buffering=0) as log:
                    child = subprocess.Popen(
                        command,
                        cwd=config["cwd"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env={**os.environ, **config.get("env", {})},
                    )
                    publish(worker_pid=child.pid)
                    while child.poll() is None:
                        if stop.exists():
                            raise InterruptedError("STOP requested")
                        live = out / f"pair{pair:03d}" / "live.json"
                        publish(worker_live=read_json(live) if live.exists() else None)
                        time.sleep(10)
                if child.returncode:
                    raise RuntimeError(
                        f"worker exit {child.returncode}: "
                        + logfile.read_text(errors="replace")[-4000:]
                    )
                result = checked_result(out, pair, binding, require_pass=False)
                if result is None:
                    raise ValueError("worker exited without a result")
                accept(pair, out, result)
            except InterruptedError:
                raise
            except Exception as error:
                issue = dict(
                    status="skipped",
                    kind=failure_kind(str(error)),
                    error=str(error),
                    pair=pair,
                    recorded_unix=time.time(),
                    log=str(logfile),
                )
                atomic_json(control / f"pair{pair:03d}-failed.json", issue)
                state["skipped"].append(pair)
                state["outcomes"][str(pair)] = issue
            finally:
                stop_child(child)
                child = None
                # This directory contains only this queue's regenerable plans.
                if not pair_cache.is_symlink() and pair_cache.parent == cache:
                    shutil.rmtree(pair_cache)
                publish(worker_pid=None, worker_live=None)
        if stop.exists():
            raise InterruptedError("STOP requested")
        publish(status="all_attempted", pair=None)
    except Exception as error:
        stop_child(child)
        publish(status="stopped", error=str(error), worker_pid=None)
        return state
    finally:
        stop_child(child)
    if set(state["outcomes"]) != {str(p) for p in pairs}:
        raise ValueError("cannot close an incomplete cohort")
    # Retain old and new bindings separately in the persistent backup.
    backups = [archive_output(path, config["archive_dir"]) for path in (previous, out)]
    atomic_json(control / "READY_FOR_SHUTDOWN.json", dict(outcome="all_attempted", backups=backups))
    publish(backups=backups)
    if config.get("shutdown_argv"):
        if stop.exists():
            publish(status="stopped", error="STOP requested")
            return state
        with shutdown_guard(config):
            publish(shutdown_requested=True)
            execute_shutdown(config["shutdown_argv"])
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(read_json(args.config))), flush=True)
