#!/usr/bin/env python3
"""Progress, per-group separations and ETA for the revised-protocol ILG-3-GNN run on the AutoDL V100, London time.

The run is 401 cells per seed: ILG-3-GNN on L(G) for all 400 BREC pairs plus ILG^2-3-GNN on L^2(G) for pair 380.
Tasks run seed-major, so a finished seed is a complete result. Cell time grows as the carrier order squared, so
the ETA prices each remaining pair from this run's own seconds per squared order.
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")
SEEDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
PER_SEED, TOTAL, THRESHOLD, RATE_CNY = 401, 4010, 72.34, 1.88
GROUPS = [
    ("Basic", 1, range(0, 60), True),
    ("Regular", 1, range(60, 110), True),
    ("Extension", 1, range(160, 260), True),
    ("CFI 3-WL", 1, range(260, 320), True),
    ("SRG", 1, range(110, 160), True),
    ("4-vertex", 1, range(360, 380), True),
    ("DR", 1, range(381, 400), True),
    ("CFI r3", 1, range(320, 360), False),
    ("380 r1", 1, [380], False),
    ("380 r2", 2, [380], True),
]
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/ilg_autodl_20260908"), "-o", "IdentitiesOnly=yes", "-o",
       "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-p", "12357",
       "root@region-46.seetacloud.com", "/root/miniconda3/bin/python -"]
REMOTE = r'''
import glob, json, os, subprocess, time
R = "/root/autodl-tmp/brec-canonical/results"
OUT = f"{R}/canonical-ilg10-sin5x-fp64"
def lines(path):
    try:
        with open(path) as f:
            return f.read().splitlines()
    except OSError:
        return []
records = {}
for path in glob.glob(f"{OUT}/*/*.jsonl"):
    if path.endswith(".meta.jsonl"):
        continue
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            records[(r["seed"], r["depth"], r["pair"])] = [r["seed"], r["depth"], r["pair"], r["passed"],
                                                           r["reliable"], r["finite"], r.get("seconds"),
                                                           r.get("carrier_order"), r.get("epochs"),
                                                           r.get("t2_main")]
log = lines(f"{R}/ilg10-queue.log")
out = dict(now=time.time(), records=list(records.values()),
           failures=[l for l in log if "TASK-FAIL" in l], started=next((l for l in log if "queue start" in l), None),
           done=any("DONE: ilg10-sin5x-fp64" in l for l in log), log=log[-4:],
           orders=json.load(open(f"{R}/brec_line_orders.json")),
           queue_alive=subprocess.run(["pgrep", "-f", "run_ilg10_queue.py"], capture_output=True).returncode == 0)
try:
    with open(f"{R}/ilg10-queue-progress.json") as f:
        out["progress"] = json.load(f)
except OSError:
    out["progress"] = {}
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
        print("ILG10 STATUS FAILED:", result.stderr.strip()[-300:] or f"ssh exited with {result.returncode}")
        return 1
    d = json.loads(result.stdout.strip().splitlines()[-1])
    now, records, orders = d["now"], d["records"], d["orders"]
    size = lambda pair: float(orders.get(str(pair)) or 1)
    done = {(r[0], r[1], r[2]) for r in records}
    state = "done" if d["done"] else "running" if d["queue_alive"] else "stopped"
    seeds_done = [s for s in SEEDS if sum(1 for r in records if r[0] == s) >= PER_SEED]

    # Seconds per squared carrier order, measured on this run, prices the cells still to come.
    rates = [r[6] / size(r[2]) ** 2 for r in records if r[6] and r[7]]
    per_area = statistics.median(rates) if len(rates) >= 5 else 6.6e-5 * 12
    remaining = sum(size(pair) ** 2 for seed in SEEDS for key, depth, members, _ in GROUPS
                    for pair in members if (seed, depth, pair) not in done)
    jobs = max(1, len(d["progress"].get("running", []) or []))
    eta = now + remaining * per_area / jobs if remaining else None

    gpu = d["gpu"]
    memory = f"{gpu[-1][1] / 1024:.1f}/{gpu[-1][2] / 1024:.0f} GB" if gpu else "memory n/a"
    util = statistics.mean(g[0] for g in gpu) if gpu else float("nan")
    print(f"[{clock(now, now)} London] ILG-3-GNN, revised protocol: {len(done):,}/{TOTAL:,} cells "
          f"({100 * len(done) / TOTAL:.1f}%) · {state} · seeds complete {len(seeds_done)}/10 · "
          f"GPU {util:.0f}%, {memory}")
    parts = []
    for key, depth, members, expect in GROUPS:
        cells = [r for r in records if r[1] == depth and r[2] in members]
        if not cells:
            continue
        passed = sum(1 for r in cells if r[3])
        mark = "" if (passed == len(cells)) == expect and (passed == 0 or expect) else " ⚠"
        parts.append(f"{key} {passed}/{len(cells)}{mark}")
    print("   passed/run: " + " · ".join(parts))
    running = d["progress"].get("running", [])
    if running:
        print(f"   running: {', '.join(running)}")
    if eta:
        hours = (eta - now) / 3600
        print(f"   ETA all {TOTAL:,} cells ~{clock(eta, now)} London ({hours:.1f} h left, ~¥{hours * RATE_CNY:.0f}) "
              f"· {per_area * 945 ** 2 / 60:.1f} min per 945-vertex cell")
    if d["failures"]:
        print(f"   task failures {len(d['failures'])}: " + " | ".join(d["failures"][-2:]))
    if state == "stopped" and not d["done"]:
        print("   the queue is not running and its log has no DONE line: " + " | ".join(d["log"][-2:]))
    unreliable = [r for r in records if not r[4] or not r[5]]
    if unreliable:
        print(f"   reliability or finiteness failures: {len(unreliable)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(updated=now, cells=len(done), total=TOTAL, state=state, seedsDone=seeds_done,
                           groups=[dict(key=k, depth=dep, expect=e,
                                        passed=sum(1 for r in records if r[1] == dep and r[2] in m and r[3]),
                                        run=sum(1 for r in records if r[1] == dep and r[2] in m))
                                   for k, dep, m, e in GROUPS],
                           gpu=dict(util=util, memUsed=gpu[-1][1] / 1024 if gpu else None,
                                    memTotal=gpu[-1][2] / 1024 if gpu else None),
                           eta=eta, failures=d["failures"], running=running), f, separators=(",", ":"))
        print(f"   snapshot written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
