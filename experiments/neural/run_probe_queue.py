"""Run a finite, serial CUDA probe queue with time and host-RSS guards.

Commands and logs are retained. GPU memory is capped by each probe runner;
sampled device memory here is only a lower bound on its true peak. This utility
never shuts down a machine or starts an unlisted experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def process_rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def sampled_gpu_bytes():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode:
        return None
    try:
        return int(result.stdout.strip().splitlines()[0]) * 1024**2
    except (ValueError, IndexError):
        return None


def predecessor_alive(pid):
    try:
        # The command name in parentheses can contain spaces and parentheses.
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def stop_process_group(process):
    """Reap the leader and stop its workers, including after a monitor failure."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)
    # The leader can exit before a worker; wait() alone does not reap workers.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def validate_plan(jobs, output, plan):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("plan must be a nonempty list")
    destinations = {output.resolve(), plan.resolve()}
    names = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("each job must be an object")
        name = job.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("each job needs a unique nonempty name")
        names.add(name)
        command = job.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) and "\0" not in arg for arg in command)
            or not command[0]
        ):
            raise ValueError("each job needs a string argument-vector command")
        timeout = job.get("timeout_seconds", 900)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeouts must be finite and positive")
        rss_limit = job.get("max_host_rss_bytes", 100_000_000_000)
        if type(rss_limit) is not int or rss_limit <= 0:
            raise ValueError("host memory limits must be positive integers")
        for key in ("log", "result"):
            if key == "result" and key not in job:
                continue
            value = job.get(key)
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise ValueError(f"each job needs a valid {key} path")
            path = Path(value).resolve()
            if path in destinations or path.exists():
                raise ValueError(f"{key} path exists or conflicts with another output: {path}")
            destinations.add(path)


def _interrupt(signum, frame):
    raise InterruptedError(f"queue received signal {signum}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--wait-timeout", type=int, default=1200)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("queue output already exists")
    if args.wait_timeout <= 0 or (args.wait_pid is not None and args.wait_pid <= 0):
        parser.error("wait timeout and predecessor PID must be positive")
    try:
        jobs = json.loads(args.plan.read_text())
        validate_plan(jobs, args.output, args.plan)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": "ilg-bounded-probe-queue-v1", "jobs": [], "planned": len(jobs)}
    write_json(args.output, record)
    before = time.monotonic()
    while args.wait_pid and predecessor_alive(args.wait_pid):
        if time.monotonic() - before > args.wait_timeout:
            record["status"] = "predecessor_wait_timeout"
            write_json(args.output, record)
            return 1
        time.sleep(5)
    for job in jobs:
        row = dict(
            job,
            status="running",
            started_unix=time.time(),
            max_host_rss_bytes=0,
            sampled_device_peak_bytes=0,
        )
        record["jobs"].append(row)
        write_json(args.output, record)
        log = Path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        print(f"Starting {job['name']}", flush=True)
        process = None
        previous_term = signal.signal(signal.SIGTERM, _interrupt)
        try:
            with log.open("x") as handle:
                process = subprocess.Popen(
                    job["command"], stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
                )
                row["pid"] = process.pid
                while process.poll() is None:
                    rss = process_rss(process.pid)
                    row["max_host_rss_bytes"] = max(row["max_host_rss_bytes"], rss)
                    gpu = sampled_gpu_bytes()
                    row["sampled_device_peak_bytes"] = max(
                        row["sampled_device_peak_bytes"], gpu or 0
                    )
                    elapsed = time.monotonic() - started
                    row["elapsed_seconds"] = elapsed
                    reason = None
                    if elapsed > job.get("timeout_seconds", 900):
                        reason = "time_guard"
                    if rss > job.get("max_host_rss_bytes", 100_000_000_000):
                        reason = "host_memory_guard"
                    if reason:
                        row["status"] = reason
                        break
                    write_json(args.output, record)
                    time.sleep(5)
        except (Exception, KeyboardInterrupt) as error:
            row["status"] = "monitor_error"
            row["error"] = f"{type(error).__name__}: {error}"
        finally:
            # Cleanup precedes all further file/JSON operations, which can fail.
            try:
                if process is not None:
                    stop_process_group(process)
                    row["returncode"] = process.returncode
            finally:
                signal.signal(signal.SIGTERM, previous_term)
        if row["status"] == "monitor_error":
            row["elapsed_seconds"] = time.monotonic() - started
            record["status"] = "monitor_error"
            write_json(args.output, record)
            return 1
        if row["status"] == "running":
            row["status"] = "exited"
        row["elapsed_seconds"] = time.monotonic() - started
        result_path = Path(job["result"]) if "result" in job else None
        if result_path is not None and result_path.exists():
            try:
                result = json.loads(result_path.read_text())
                row["probe_status"] = result.get("status")
                row["probe_error"] = result.get("error")
            except (OSError, ValueError, AttributeError) as error:
                row["result_error"] = f"{type(error).__name__}: {error}"
        write_json(args.output, record)
        print(f"Finished {job['name']}: {row['status']} / {row.get('probe_status')}", flush=True)
    record["status"] = "finished"
    write_json(args.output, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
