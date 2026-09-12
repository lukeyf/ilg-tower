#!/usr/bin/env python3
"""Progress, per-seed passes and ETA for the sorted-reduction ILG-3-GNN run on the AutoDL V100, in London time.

The run lives in /root/autodl-tmp/ilg-three-change-20260912 and belongs to another session: 4,010 cells (400 BREC
pairs at depth 1 plus pair 380 at depth 2, 10 seeds) under the revised profile — width 16, 5 layers, no hidden
normalization, parameter-free output LayerNorm, sin(5x), FP64 — with order-stabilized sums. This reader only reads
that run's progress file, queue log and completion marker; it never writes there. Its controller powers the
instance off ten minutes after completion unless other training processes are still running.
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")
HERE = os.path.dirname(os.path.abspath(__file__))
HISTORY = os.path.join(HERE, "three_change_history.jsonl")
TOTAL, RATE_CNY = 4010, 1.88
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/ilg_autodl_20260908"), "-o", "IdentitiesOnly=yes", "-o",
       "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-p", "12357",
       "root@region-46.seetacloud.com", "/root/miniconda3/bin/python -"]
REMOTE = r'''
import glob, json, os, subprocess, time
D = "/root/autodl-tmp/ilg-three-change-20260912"
def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
def tail(path, count):
    try:
        with open(path) as f:
            return f.read().splitlines()[-count:]
    except OSError:
        return []
out = dict(now=time.time(), progress=read_json(f"{D}/progress.json"), completion=read_json(f"{D}/completion.json"),
           shutdown=read_json(f"{D}/shutdown.json"), blocked=read_json(f"{D}/shutdown-blocked.json"),
           queue_log=tail(f"{D}/queue.log", 6),
           records=sorted(glob.glob(f"{D}/**/*.jsonl", recursive=True))[:3],
           record_count=len(glob.glob(f"{D}/**/*.jsonl", recursive=True)))
procs = []
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode() for a in f.read().split(b"\0") if a]
    except OSError:
        continue
    if any("run_queue.py" in a for a in argv):
        procs.append("controller")
    elif any("run_cell_chunk.py" in a for a in argv):
        seed = argv[argv.index("--seed") + 1] if "--seed" in argv else "?"
        depth = argv[argv.index("--depth") + 1] if "--depth" in argv else "?"
        procs.append(f"cell r{depth} seed {seed}")
    elif any(a.endswith("brec_canonical_ilg.py") for a in argv):
        procs.append("our harness (unexpected)")
out["procs"] = procs
out["gpu"] = []
for _ in range(3):
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    try:
        out["gpu"].append([float(x) for x in q.strip().split(",")])
    except ValueError:
        pass
    time.sleep(1)
print(json.dumps(out))
'''


def clock(ts, now):
    moment, reference = (datetime.datetime.fromtimestamp(x, LONDON) for x in (ts, now))
    return moment.strftime("%H:%M") if moment.date() == reference.date() else moment.strftime("%a %H:%M")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", metavar="PATH", help="also write the snapshot to PATH")
    args = parser.parse_args()
    result = subprocess.run(SSH, input=REMOTE, capture_output=True, text=True, timeout=150)
    if result.returncode != 0 or not result.stdout.strip():
        print("STATUS CHECK FAILED:", result.stderr.strip()[-300:] or f"ssh exited with {result.returncode}")
        return 1
    d = json.loads(result.stdout.strip().splitlines()[-1])
    now, progress, completion = d["now"], d["progress"], d["completion"]
    done = progress.get("completed", 0)
    started = progress.get("started_unix")
    controller = "controller" in d["procs"]
    cells = [p for p in d["procs"] if p.startswith("cell")]

    points = []
    if os.path.exists(HISTORY):
        with open(HISTORY) as f:
            points = [json.loads(line) for line in f if line.strip()]
    recent = next((p for p in reversed(points) if now - p["now"] > 900), None)
    with open(HISTORY, "a") as f:
        f.write(json.dumps(dict(now=now, done=done)) + "\n")

    overall = done / (now - started) if started and now > started else None
    lately = (done - recent["done"]) / (now - recent["now"]) if recent and now > recent["now"] else None
    rate = lately or overall
    eta = now + (TOTAL - done) / rate if rate and done < TOTAL else None

    gpu = d["gpu"]
    memory = f"{gpu[-1][1] / 1024:.1f}/{gpu[-1][2] / 1024:.0f} GB" if gpu else "memory n/a"
    util = statistics.mean(g[0] for g in gpu) if gpu else float("nan")
    state = "complete" if completion else "running" if controller else "stopped"
    print(f"[{clock(now, now)} London] sorted-reduction ILG run: {done:,}/{TOTAL:,} cells "
          f"({100 * done / TOTAL:.1f}%) · {state} · {len(cells)} cells training · GPU {util:.0f}%, {memory}")

    groups = progress.get("groups", {})
    if groups:
        parts = [f"{key.replace('r1-seed', 's')} {value.get('passed', 0)}/{value.get('completed', 0)}"
                 + ("" if not value.get("reliability_failed") else f" ({value['reliability_failed']} unreliable)")
                 for key, value in sorted(groups.items())]
        print("   passed/run per group: " + " · ".join(parts))
    if cells:
        print("   training: " + ", ".join(sorted(cells)))
    if eta:
        hours = (eta - now) / 3600
        print(f"   ETA ~{clock(eta, now)} London ({hours:.1f} h left, ~¥{hours * RATE_CNY:.0f}) · "
              f"{3600 * rate:.0f} cells/h{' recently' if lately else ' overall'}")
    if completion:
        print(f"   COMPLETE: status {completion.get('status')} · {completion.get('completed')} cells · "
              f"{len(completion.get('failures', []) or [])} failures · {len(completion.get('missing', []) or [])} missing")
        if completion.get("shutdown_requested") and not d["blocked"]:
            print(f"   the instance powers off {completion.get('shutdown_grace_seconds', 600) // 60} minutes after "
                  "completion unless another training process is running")
    if d["shutdown"]:
        print(f"   SHUTDOWN REQUESTED at {clock(d['shutdown'].get('requested_unix', now), now)} London")
    if d["blocked"]:
        print(f"   shutdown blocked: {d['blocked'].get('reason')}")
    failures = [line for line in d["queue_log"] if '"exit_code": 0' not in line and "chunk_exit" in line]
    if failures:
        print("   non-zero chunk exits: " + " | ".join(failures[-2:]))
    if state == "stopped" and not completion:
        print("   the controller is not running and there is no completion file: " + " | ".join(d["queue_log"][-2:]))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(updated=now, done=done, total=TOTAL, state=state, groups=groups, eta=eta,
                           gpu=dict(util=util, memUsed=gpu[-1][1] / 1024 if gpu else None,
                                    memTotal=gpu[-1][2] / 1024 if gpu else None),
                           completion=completion, cells=cells), f, separators=(",", ":"))
        print(f"   snapshot written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
