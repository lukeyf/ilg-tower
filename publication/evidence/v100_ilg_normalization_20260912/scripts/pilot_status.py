#!/usr/bin/env python3
"""Progress, GPU use and ETA for the 40-epoch ILG-3-GNN pilot on the AutoDL V100, in London time.

Each pilot cell prints a T^2 reading after epochs 1, 2, 5, 10 and 20 and writes its record after epoch 40. Epoch
progress between readings is extrapolated from the cell's own seconds per epoch (start to latest reading). ETAs
share GPU time equally among running cells and start queued cells as lanes free up, so they are estimates.
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")
PLAN = [(372, 100), (373, 100), (375, 100), (372, 200), (373, 200), (375, 200)]
EPOCHS, EVALS, LANES, THRESHOLD = 40, (1, 2, 5, 10, 20), 4, 72.34
EVAL_COST = 0.5  # one T^2 reading (128 forwards) in units of a training epoch (64 checkpointed forward/backward passes)
DEFAULT_EPOCH_S = 230.0  # seconds per epoch with four 945-vertex cells sharing the GPU, from the canonical run
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/ilg_autodl_20260908"), "-o", "IdentitiesOnly=yes", "-o",
       "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-p", "12357",
       "root@region-46.seetacloud.com", "/root/miniconda3/bin/python -"]
REMOTE = r'''
import glob, json, os, re, subprocess, time
R = "/root/autodl-tmp/brec-canonical/results"
D = f"{R}/pilot-ilg-40ep"
PLAN = [(372, 100), (373, 100), (375, 100), (372, 200), (373, 200), (375, 200)]
def lines(path):
    try:
        with open(path) as f:
            return f.read().splitlines()
    except OSError:
        return []
out = dict(now=time.time(), log=lines(f"{D}/pilot.log"), cells={}, canonical={})
for path in glob.glob(f"{D}/jointilg3/seed*-pair*.log"):
    seed, pair = map(int, re.search(r"seed(\d+)-pair(\d+)\.log$", path).groups())
    text = lines(path)
    curve = [json.loads(l[6:]) for l in text if l.startswith("curve ")]
    records = [json.loads(l) for l in lines(path[:-4] + ".jsonl") if l.strip()]
    meta = [json.loads(l) for l in lines(path[:-4] + ".jsonl.meta.jsonl") if l.strip()]
    rec = records[-1] if records else None
    out["cells"][f"{pair}/{seed}"] = dict(
        curve=[(c["epoch"], c["loss"], c["t2_main"], c["t2_reliability"]) for c in curve],
        mtime=os.path.getmtime(path),
        started=time.mktime(time.strptime(meta[-1]["started"], "%Y-%m-%dT%H:%M:%S")) if meta else None,
        record=None if rec is None else {k: rec[k] for k in ("epochs", "last_loss", "t2_main", "t2_reliability",
                                                            "passed", "reliable", "seconds")},
        tail=" ".join(text[-3:])[-300:] if rec is None and not curve else "")
for pair, seed in PLAN:
    for l in lines(f"{R}/canonical-ilg-sin5x-fp64/jointilg3/seed{seed}-r1-4vertex.jsonl"):
        r = json.loads(l) if l.strip() else None
        if r and r["pair"] == pair:
            out["canonical"][f"{pair}/{seed}"] = dict(epochs=r["epochs"], t2_main=r["t2_main"], passed=r["passed"])
procs = []
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode() for a in f.read().split(b"\0") if a]
    except OSError:
        continue
    if any(a.endswith("run_pilot_40ep.sh") for a in argv):
        procs.append("launcher")
    elif len(argv) > 1 and argv[1].endswith("brec_canonical_ilg.py") and "--out" in argv:
        procs.append(os.path.basename(argv[argv.index("--out") + 1]))
out["procs"] = procs
out["gpu"] = []
for _ in range(5):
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
    t, n = (datetime.datetime.fromtimestamp(x, LONDON) for x in (ts, now))
    return t.strftime("%H:%M") if t.date() == n.date() else t.strftime("%a %H:%M")


def t2(value):
    return f"{value:.3g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", metavar="PATH", help="also write the chart snapshot to PATH")
    args = parser.parse_args()
    result = subprocess.run(SSH, input=REMOTE, capture_output=True, text=True, timeout=120)
    if result.returncode != 0 or not result.stdout.strip():
        print("PILOT STATUS FAILED:", result.stderr.strip()[-300:] or f"ssh exited with {result.returncode}")
        return 1
    d = json.loads(result.stdout.strip().splitlines()[-1])
    now, cells = d["now"], d["cells"]
    outs = {p for p in d["procs"] if p != "launcher"}
    launcher = "launcher" in d["procs"]
    logged_done = any("DONE: pilot-ilg-40ep" in line for line in d["log"])
    failed = [line for line in d["log"] if " rc=" in line and not line.endswith(" rc=0")]

    state, progress, taus = {}, {}, []
    for pair, seed in PLAN:
        key, c = f"{pair}/{seed}", cells.get(f"{pair}/{seed}")
        if c and c["record"]:
            state[key] = "done"
        elif f"seed{seed}-pair{pair}.jsonl" in outs:
            state[key] = "running"
            if c and c["curve"] and c["started"]:
                last = c["curve"][-1][0]
                tau = (c["mtime"] - c["started"]) / (last + EVAL_COST * len(c["curve"]))
                taus.append(tau)
                progress[key] = (last, c["mtime"], tau)
            else:
                progress[key] = (0, (c or {}).get("started") or now, None)
        else:
            state[key] = "queued" if c is None and launcher else "stopped"

    running = max(1, sum(s == "running" for s in state.values()))
    tau_now = statistics.mean(taus) if taus else DEFAULT_EPOCH_S * running / LANES
    estimate, remaining = {}, {}
    for key, (last, t_last, tau) in progress.items():
        following = next((e for e in EVALS if e > last), EPOCHS)
        estimate[key] = min(following - 0.01, last + (now - t_last) / (tau or tau_now))
        remaining[key] = (EPOCHS - estimate[key]) + EVAL_COST * (sum(e > estimate[key] for e in EVALS) + 1)

    # Equal GPU shares: each running cell advances 1 / (solo * running) epochs per second.
    solo = tau_now / running
    jobs, finish, t = dict(remaining), {}, now
    queue = [f"{p}/{s}" for p, s in PLAN if state[f"{p}/{s}"] == "queued"]
    while queue and len(jobs) < LANES:
        jobs[queue.pop(0)] = EPOCHS + EVAL_COST * (len(EVALS) + 1)
    while jobs:
        rate = 1.0 / (solo * len(jobs))
        key = min(jobs, key=jobs.get)
        dt = max(0.0, jobs[key]) / rate
        t += dt
        jobs = {k: v - dt * rate for k, v in jobs.items() if k != key}
        finish[key] = t
        while queue and len(jobs) < LANES:
            jobs[queue.pop(0)] = EPOCHS + EVAL_COST * (len(EVALS) + 1)

    count = {s: sum(v == s for v in state.values()) for s in ("done", "running", "queued", "stopped")}
    gpu = d["gpu"]
    util = [g[0] for g in gpu] or [float("nan")]
    memory = f"{gpu[-1][1] / 1024:.1f}/{gpu[-1][2] / 1024:.1f} GB" if gpu else "memory n/a"
    print(f"[{clock(now, now)} London] 40-epoch pilot: {count['done']}/6 done · {count['running']} running · "
          f"{count['queued']} queued · GPU {statistics.mean(util):.0f}% (5 samples {min(util):.0f}–{max(util):.0f}), {memory}")
    parts = []
    for pair, seed in PLAN:
        key, c = f"{pair}/{seed}", cells.get(f"{pair}/{seed}") or {}
        if state[key] == "done":
            r = c["record"]
            parts.append(f"{key} done, T² {t2(r['t2_main'])} {'pass' if r['passed'] else 'fail'}")
        elif state[key] == "running":
            reading = f", T² after epoch {c['curve'][-1][0]}: {t2(c['curve'][-1][2])}" if c.get("curve") else ""
            parts.append(f"{key} epoch ~{estimate[key]:.0f}/40{reading}")
        else:
            parts.append(f"{key} {state[key]}")
    print("   " + " · ".join(parts))
    if finish:
        upcoming = sorted(finish.items(), key=lambda item: item[1])
        print(f"   ETA: next cell {upcoming[0][0]} ~{clock(upcoming[0][1], now)} · all six ~{clock(upcoming[-1][1], now)} London "
              f"(GPU share {tau_now:.0f} s/epoch with {running} running)")
    if failed:
        print("   FAILED:", " | ".join(failed[-3:]))
    for key, s in state.items():
        if s == "stopped":
            tail = (cells.get(key) or {}).get("tail")
            print(f"   {key} is not running and has no record" + (f"; log tail: {tail}" if tail else ""))
    if not launcher and not logged_done:
        print("   the launcher is not running and the pilot log has no DONE line")
    if logged_done or all(s == "done" for s in state.values()):
        print(f"   FINAL (T² after epochs {', '.join(map(str, EVALS))}, {EPOCHS}; threshold {THRESHOLD}; canonical = early-stopped run):")
        for pair, seed in PLAN:
            key = f"{pair}/{seed}"
            c, canon = cells.get(key) or {}, d["canonical"].get(key, {})
            if not c.get("record"):
                print(f"   {key}: no record")
                continue
            r = c["record"]
            readings = " → ".join([t2(x[2]) for x in c["curve"]] + [t2(r["t2_main"])])
            reliability = max([x[3] for x in c["curve"]] + [r["t2_reliability"]])
            print(f"   {key}: canonical T² {t2(canon['t2_main']) if canon else '?'} after {canon.get('epochs', '?')} epochs · "
                  f"pilot {readings} · loss {r['last_loss']:.3f} · max reliability T² {t2(reliability)} · "
                  f"{'PASS' if r['passed'] else 'fail'}")
    if args.json:
        chart = dict(updated=now, threshold=THRESHOLD, epochs=EPOCHS, evals=list(EVALS), counts=count,
                     gpu=dict(util=statistics.mean(util), memUsed=gpu[-1][1] / 1024 if gpu else None,
                              memTotal=gpu[-1][2] / 1024 if gpu else None),
                     eta=dict(next=min(finish.values()) if finish else None,
                              all=max(finish.values()) if finish else None),
                     cells=[])
        for pair, seed in PLAN:
            key, c = f"{pair}/{seed}", cells.get(f"{pair}/{seed}") or {}
            record, canon = c.get("record"), d["canonical"].get(key)
            points = [dict(epoch=e, loss=loss, t2=main_t2, t2Rel=rel) for e, loss, main_t2, rel in c.get("curve", [])]
            if record:
                points.append(dict(epoch=record["epochs"], loss=record["last_loss"], t2=record["t2_main"],
                                   t2Rel=record["t2_reliability"]))
            chart["cells"].append(dict(key=key, pair=pair, seed=seed, state=state[key], points=points,
                                       epochEstimate=estimate.get(key), passed=record["passed"] if record else None,
                                       canonical=None if not canon else dict(epochs=canon["epochs"], t2=canon["t2_main"],
                                                                             passed=canon["passed"])))
        with open(args.json, "w") as f:
            json.dump(chart, f, separators=(",", ":"))
        print(f"   chart snapshot written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
