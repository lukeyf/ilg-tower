#!/usr/bin/env python3
"""Status and ETA (London time) of the BREC experiments on the AutoDL V100.

Prints a short text report for the chat and, with --json PATH, writes the snapshot that the
BREC Run Sheet dashboard reads from its database document dashboard/latest.

Root-graph queue (run_canonical_queue.py): sin5x-fp64, then relu-fp32; PPGN, PPGN++, G2N2 x 10 seeds x 400 pairs.
Line-graph queue (run_lg_queue.py): sin(5x)/FP64 on L^r(G) with the line-graph-only adapter, 2,490 cells
(PPGN on 315-vertex line graphs with exact block checkpointing).
ILG queue (run_ilg_queue.py): joint-message ILG-3-GNN on L(G) for all 400 pairs and ILG^2-3-GNN on L^2(G)
for pair 380, sin(5x)/FP64, 4,010 cells; it shares the GPU in a small lane until the line-graph queue ends.
A local history of cell counts gives rates since the previous check and the dashboard's progress chart.
"""
import argparse
import datetime
import gzip
import json
import os
import statistics
import subprocess
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
HISTORY = os.path.join(HERE, "canonical_queue_history.jsonl")
OLD_HISTORY = os.path.join(HERE, "canonical_progress_history.jsonl")
LONDON = ZoneInfo("Europe/London")
CST = datetime.timezone(datetime.timedelta(hours=8))
E1_START = datetime.datetime(2026, 9, 10, 9, 45, 38, tzinfo=datetime.timezone.utc).timestamp()
ORDER = ["sin5x-fp64", "relu-fp32"]
LG_KEY = "lg-sin5x-fp64"
ILG_KEY = "ilg-sin5x-fp64"
TITLES = {"sin5x-fp64": "sin(5x)/FP64", "relu-fp32": "ReLU/FP32", LG_KEY: "line graphs sin(5x)/FP64",
          ILG_KEY: "ILG-3-GNN sin(5x)/FP64"}
NAMES = {"ppgn": "PPGN", "ppgnpp": "PPGN++", "g2n2": "G²N²"}
SEEDS = list(range(100, 1001, 100))
TOTAL, LG_TOTAL, ILG_TOTAL = 12000, 2490, 4010
LG_GROUPS = [
    dict(key="SRG r=1", label="Strongly regular", depth=1, pairs="110–159", carrier="48–315 vertices", members=set(range(110, 160))),
    dict(key="DR r=1", label="Distance regular", depth=1, pairs="381–399", carrier="96–253 vertices", members=set(range(381, 400))),
    dict(key="380 r=2", label="Pair 380", depth=2, pairs="380", carrier="945 vertices", members={380}),
    dict(key="4-vertex r=1", label="4-vertex condition", depth=1, pairs="360–379", carrier="945 vertices", members=set(range(360, 380))),
]
LG_EXPECTED = {
    "ppgn": {"SRG r=1": 50, "DR r=1": 19},
    "ppgnpp": {"SRG r=1": 50, "DR r=1": 19, "380 r=2": 1, "4-vertex r=1": 20},
    "g2n2": {"SRG r=1": 50, "DR r=1": 19, "380 r=2": 1, "4-vertex r=1": 20},
}
LG_OMITTED = ("PPGN is not run on pairs 360–379 or on pair 380 at r=2: even with exact block checkpointing one 32-graph "
              "batch of 945-vertex line graphs needs about 100 GiB, and its batch norm rules out smaller batches. "
              "The 15 strongly regular pairs with 315-vertex line graphs run with checkpointing (about 11 GiB instead of 34).")
# certified = minimum line depth r at which ILG^r-3-WL separates the group; expected to separate when certified <= depth.
ILG_GROUPS = [
    dict(key="Basic", label="Basic", depth=1, pairs="0–59", carrier="L(G) 13–38", certified=0, members=set(range(0, 60))),
    dict(key="Regular", label="Simple regular", depth=1, pairs="60–109", carrier="L(G) 12–35", certified=0, members=set(range(60, 110))),
    dict(key="Extension", label="Extension", depth=1, pairs="160–259", carrier="L(G) 11–36", certified=0, members=set(range(160, 260))),
    dict(key="CFI 3-WL", label="CFI, 3-WL", depth=1, pairs="260–319", carrier="L(G) 18–426", certified=0, members=set(range(260, 320))),
    dict(key="SRG", label="Strongly regular", depth=1, pairs="110–159", carrier="L(G) 48–315", certified=1, members=set(range(110, 160))),
    dict(key="4-vertex", label="4-vertex condition", depth=1, pairs="360–379", carrier="L(G) 945", certified=1, members=set(range(360, 380))),
    dict(key="DR", label="Distance regular", depth=1, pairs="381–399", carrier="L(G) 96–253", certified=1, members=set(range(381, 400))),
    dict(key="CFI r3", label="CFI, needs r ≥ 3", depth=1, pairs="320–359", carrier="L(G) 66–742", certified=3, members=set(range(320, 360))),
    dict(key="380 r1", label="Pair 380, needs r = 2", depth=1, pairs="380", carrier="L(G) 189", certified=2, members={380}),
    dict(key="380 r2", label="Pair 380, ILG²-3-GNN", depth=2, pairs="380", carrier="L²(G) 945", certified=2, members={380}),
]
# Per-cell seconds used for groups with fewer than three measured cells (about four jobs sharing the GPU).
ILG_ESTIMATE_S = {"Basic": 4, "Regular": 4, "Extension": 4, "CFI 3-WL": 20, "SRG": 30, "4-vertex": 1000, "DR": 25,
                  "CFI r3": 300, "380 r1": 120, "380 r2": 1000}
ILG_NOTE = ("Joint-message ILG-3-GNN (width 16, 5 layers, sin(5x), FP64) on L(G) for every pair, and ILG²-3-GNN on L²(G) "
            "for pair 380. The revised profile drops the LayerNorm after every layer, normalizes the graph embedding with "
            "a parameter-free LayerNorm instead, and sums in value order. At 945 vertices that took the drift between "
            "relabelings of one graph from 87% of the largest output coordinate to nothing. A group is expected to "
            "separate when its certified minimum line depth is at most the depth run: CFI 320–359 need r ≥ 3 and pair 380 "
            "needs r = 2, so at r = 1 they should stay unseparated.")
RATE_CNY = 1.88
COST_LABELS = {"sin5x-fp64": "Root graphs · sin(5x)", "relu-fp32": "Root graphs · ReLU", LG_KEY: "Line graphs",
               ILG_KEY: "ILG-3-GNN", "checks": "Checks and pilots", "other": "Idle and earlier runs"}
COST_NOTE = ("1.88 CNY per rental hour. A job's start comes from its harness meta log and its end from its last record; "
             "time shared by several experiments is split in proportion to their running jobs. Idle and earlier runs is "
             "rental time with no recorded harness job, including the exploratory runs before the canonical queue and the "
             "revised-profile ILG rerun, which another session drives through its own harness.")
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/ilg_autodl_20260908"), "-o", "IdentitiesOnly=yes", "-o",
       "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
       "-p", "12357", "root@region-46.seetacloud.com", "/root/miniconda3/bin/python - | gzip -c"]
REMOTE = r'''
import collections, glob, json, os, subprocess, time
R = "/root/autodl-tmp/brec-canonical/results"
DIRS = {"sin5x-fp64": f"{R}/canonical-sin5x-fp64", "relu-fp32": f"{R}/canonical-relu-fp32"}
alive = lambda pattern: subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
def read_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return {}
def read_lines(path):
    try:
        return open(path).read().splitlines()
    except Exception:
        return []
def failures(lines):
    found = []
    for i, l in enumerate(lines):
        if "TASK-FAIL" in l:
            label = l.split("TASK-FAIL ", 1)[1].split(" rc=")[0]
            done = any(f"ok {label} " in later for later in lines[i + 1:])
            found.append(l + (" · rerun completed" if done else ""))
    return found
out = dict(epoch=time.time(), experiments={}, alive=alive("run_canonical_queue.py"), progress=read_json(f"{R}/queue-progress.json"))
qlog = read_lines(f"{R}/queue.log")
out["failures"] = failures(qlog)
out["queue_done"] = any("QUEUE DONE" in l for l in qlog)
for e, d in DIRS.items():
    recs = collections.defaultdict(dict)
    for f in glob.glob(f"{d}/*/*.jsonl"):
        if f.endswith(".meta.jsonl"):
            continue
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                recs[(r["model"], r["seed"])][r["pair"]] = r
    exp = dict(cells=sum(len(v) for v in recs.values()), done=any(f"DONE: {e} " in l for l in qlog), counts={}, scores={})
    for (m, s), rs in recs.items():
        exp["counts"][f"{m}:{s}"] = len(rs)
        if len(rs) == 400:
            parts = collections.defaultdict(lambda: [0, 0, 0, 0])
            for r in rs.values():
                p = parts[r["part"]]
                p[0] += r["separated"]; p[1] += not r["reliable"]; p[2] += r["passed"]; p[3] += 1
            sep = sum(p[0] for p in parts.values()); fail = sum(p[1] for p in parts.values())
            exp["scores"][f"{m}:{s}"] = dict(brec=sep - fail, strict=sum(p[2] for p in parts.values()), fail=fail,
                                             nonfinite=sum(not r["finite"] for r in rs.values()), parts=dict(parts))
    out["experiments"][e] = exp
LG = f"{R}/canonical-lg-sin5x-fp64"
lglog = read_lines(f"{R}/lg-queue.log")
uniq, secs = {}, {}
for f in glob.glob(f"{LG}/*/*.jsonl"):
    if f.endswith(".meta.jsonl"):
        continue
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            key = (r["model"], r["seed"], r["depth"], r["pair"])
            uniq[key] = [r["model"], r["seed"], r["depth"], r["pair"], r["passed"], r["reliable"], r["finite"]]
            secs[key] = [r["model"], r["depth"], r["pair"], r.get("seconds")]
out["lg"] = dict(records=list(uniq.values()), seconds=list(secs.values()), done=any("DONE: lg-sin5x-fp64" in l for l in lglog),
                 failures=failures(lglog), progress=read_json(f"{R}/lg-queue-progress.json"),
                 created=read_json(f"{LG}/plan.json").get("created"), waiter_alive=alive("wait_then_lg_queue.sh"),
                 queue_alive=alive("run_lg_queue.py"))
ILG = f"{R}/canonical-ilg-sin5x-fp64"
ilglog = read_lines(f"{R}/ilg-queue.log")
iuniq = {}
for f in glob.glob(f"{ILG}/*/*.jsonl"):
    if f.endswith(".meta.jsonl"):
        continue
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            iuniq[(r["seed"], r["depth"], r["pair"])] = [r["seed"], r["depth"], r["pair"], r["passed"], r["reliable"], r["finite"], r.get("seconds")]
out["ilg"] = dict(records=list(iuniq.values()), done=any("DONE: ilg-sin5x-fp64" in l for l in ilglog),
                  failures=failures(ilglog), progress=read_json(f"{R}/ilg-queue-progress.json"),
                  created=read_json(f"{ILG}/plan.json").get("created"), queue_alive=alive("run_ilg_queue.py"),
                  orders=read_json(f"{R}/brec_line_orders.json"),
                  stopped=any("STOPPED: ilg-sin5x-fp64" in l for l in ilglog))
# The revised-profile rerun, driven by another session: one JSON record per cell in its chunk logs.
TC = "/root/autodl-tmp/ilg-three-change-20260912"
tuniq = {}
for f in sorted(glob.glob(f"{TC}/logs/*.log")):
    for line in open(f):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        # Chunk logs interleave per-epoch progress lines with the finished cell records.
        if r.get("probe") or not all(k in r for k in ("seed", "depth", "pair", "passed")):
            continue
        tuniq[(r["seed"], r["depth"], r["pair"])] = [r["seed"], r["depth"], r["pair"], bool(r.get("passed")),
                                                     bool(r.get("reliable")), bool(r.get("finite", True)),
                                                     r.get("seconds")]
jobs = 0
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            jobs += b"run_cell_chunk.py" in f.read()
    except OSError:
        continue
out["ilg2"] = dict(records=list(tuniq.values()), progress=read_json(f"{TC}/progress.json"), jobs=jobs,
                   completion=read_json(f"{TC}/completion.json"), alive=alive("run_queue.py"),
                   orders=read_json(f"{R}/brec_line_orders.json"))
now = time.time()
def instance_start():
    try:
        btime = int(next(l.split()[1] for l in open("/proc/stat") if l.startswith("btime")))
        ticks = int(open("/proc/1/stat").read().rsplit(")", 1)[1].split()[19])
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None
live = set()
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        argv = [a.decode() for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]
        if "--out" in argv:
            live.add(os.path.normpath(os.path.join(os.readlink(f"/proc/{pid}/cwd"), argv[argv.index("--out") + 1])))
    except (OSError, IndexError):
        continue
GPU_KEYS = [("sin5x-fp64", "canonical-sin5x-fp64/"), ("relu-fp32", "canonical-relu-fp32/"),
            ("lg-sin5x-fp64", "canonical-lg-sin5x-fp64/"), ("ilg-sin5x-fp64", "canonical-ilg-sin5x-fp64/")]
intervals = []
for meta in glob.glob(f"{R}/**/*.meta.jsonl", recursive=True):
    data = meta[:-len(".meta.jsonl")]
    rel = os.path.relpath(meta, R)
    key = next((k for k, p in GPU_KEYS if rel.startswith(p)), "checks")
    attempts = []
    for line in open(meta):
        try:
            m = json.loads(line)
            attempts.append((time.mktime(time.strptime(m["started"], "%Y-%m-%dT%H:%M:%S")), set(m.get("skipped", []))))
        except Exception:
            pass
    if not attempts:
        continue
    attempts.sort(key=lambda a: a[0])
    done_recs = {}
    if os.path.exists(data):
        for line in open(data):
            try:
                r = json.loads(line)
                done_recs[r["pair"]] = r
            except Exception:
                pass
    ends = [os.path.getmtime(q) for q in (data, data[:-6] + ".log") if os.path.exists(q)] or [os.path.getmtime(meta)]
    for i, (start, skipped) in enumerate(attempts):
        if i + 1 < len(attempts):
            new = attempts[i + 1][1] - skipped
            end = min(attempts[i + 1][0], start + 30 + sum(done_recs[q].get("seconds", 0) + done_recs[q].get("prep_seconds", 0)
                                                          for q in new if q in done_recs))
        else:
            end = now if os.path.normpath(data) in live else max(ends)
        if end > start:
            intervals.append((start, end, key))
events = sorted([(a, 1, k) for a, b, k in intervals] + [(b, -1, k) for a, b, k in intervals])
count, attributed, busy, last = collections.Counter(), collections.defaultdict(float), 0.0, None
for t, delta, k in events:
    if last is not None and t > last:
        n = sum(count.values())
        if n:
            busy += t - last
            for kk, c in count.items():
                if c:
                    attributed[kk] += (t - last) * c / n
    count[k] += delta
    last = t
out["gpu"] = dict(now=now, instance_start=instance_start(), busy=busy, seconds=dict(attributed),
                  first_job=min((a for a, b, k in intervals), default=None))
print(json.dumps(out))
'''


def london(ts):
    return datetime.datetime.fromtimestamp(ts, LONDON).strftime("%H:%M")


def london_day(ts, now):
    """HH:MM London, with the weekday when the time falls on a different London day than now."""
    t, n = datetime.datetime.fromtimestamp(ts, LONDON), datetime.datetime.fromtimestamp(now, LONDON)
    return t.strftime("%H:%M" if t.date() == n.date() else "%a %H:%M")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def history_points():
    points = [dict(epoch=h["epoch"], cells={ORDER[0]: h["cells"]}) for h in read_jsonl(OLD_HISTORY)]
    for h in read_jsonl(HISTORY):
        cells = dict(h["cells"])
        if "lg" in cells:
            cells[LG_KEY] = cells.pop("lg")
        points.append(dict(epoch=h["epoch"], cells=cells))
    return sorted(points, key=lambda p: p["epoch"])


def fmt(values):
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}" if len(values) > 1 else f"{values[0]}"


def rates(key, cells, total, now, start, previous):
    recent = overall = None
    if previous and now - previous["epoch"] > 30:
        recent = (cells - previous["cells"].get(key, 0)) / (now - previous["epoch"]) * 60
    if start and now - start > 60 and cells > 0:
        overall = cells / (now - start) * 60
    usable = [r for r in (recent, overall) if r is not None and r > 0]
    eta = None
    if usable and cells < total:
        etas = sorted(now + (total - cells) / r * 60 for r in usable)
        eta = [etas[0], etas[-1]]
    return recent, overall, eta


def lg_table(records):
    table = {}
    for model, seed, depth, pair, passed, reliable, _finite in records:
        for g in LG_GROUPS:
            if depth == g["depth"] and pair in g["members"]:
                cell = table.setdefault((model, seed), {}).setdefault(g["key"], [0, 0, 0])
                cell[0] += passed; cell[1] += 1; cell[2] += not reliable
    return table


def ilg_table(records):
    table = {}
    for seed, depth, pair, passed, reliable, _finite, _seconds in records:
        for g in ILG_GROUPS:
            if depth == g["depth"] and pair in g["members"]:
                cell = table.setdefault(seed, {}).setdefault(g["key"], [0, 0, 0])
                cell[0] += passed; cell[1] += 1; cell[2] += not reliable
    return table


def plan_epoch(created):
    if not created:
        return None
    return datetime.datetime.strptime(created, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=CST).timestamp()


def summarize(d, previous):
    now, prog, lg, exps = d["epoch"], d["progress"], d["lg"], d["experiments"]
    starts = {ORDER[0]: E1_START, ORDER[1]: prog.get("experiments", {}).get(ORDER[1], {}).get("first_start_epoch")}
    runs = []
    for e in ORDER:
        x = exps[e]
        state = "done" if x["done"] else ("stopped" if not d["alive"] else ("running" if starts[e] else "queued"))
        recent, overall, eta = rates(e, x["cells"], TOTAL, now, starts[e], previous) if state == "running" else (None, None, None)
        note = {"queued": "Starts when sin(5x)/FP64 frees the GPU.",
                "stopped": "The root-graph queue is not running; check the V100."}.get(state)
        runs.append(dict(key=e, cells=x["cells"], total=TOTAL, state=state, rateRecent=recent, rateOverall=overall, eta=eta,
                         seedsDone={m: sum(1 for s in SEEDS if f"{m}:{s}" in x["scores"]) for m in NAMES}, note=note))
    table = lg_table(lg["records"])
    lg_cells = len(lg["records"])
    lg_state = "done" if lg["done"] else "running" if lg["queue_alive"] else "waiting" if lg["waiter_alive"] else "not scheduled"
    lg_start = plan_epoch(lg.get("created"))
    recent, overall, eta = rates(LG_KEY, lg_cells, LG_TOTAL, now, lg_start, previous) if lg_state == "running" else (None, None, None)
    if lg_state == "running":
        eta = lg_eta(lg.get("seconds", []), table, lg["progress"].get("running", []), now) or eta
    lg_seeds = {m: sum(1 for s in SEEDS if all(table.get((m, s), {}).get(g, [0, 0, 0])[1] >= need
                                             for g, need in LG_EXPECTED[m].items())) for m in NAMES}
    note = {"waiting": "Starts automatically when the root-graph queue finishes.",
            "running": "ETA from measured cell times of the groups still to run, shared across the running jobs.",
            "not scheduled": "Neither the waiter nor the line-graph queue is running."}.get(lg_state)
    runs.append(dict(key=LG_KEY, cells=lg_cells, total=LG_TOTAL, state=lg_state, rateRecent=recent, rateOverall=overall,
                     eta=eta, seedsDone=lg_seeds, note=note))

    # The ILG lane follows the revised-profile rerun; the stopped LayerNorm run survives only in the note.
    ilg = d.get("ilg2") or {"records": [], "progress": {}, "completion": {}, "alive": False, "jobs": 0}
    stopped_run = d.get("ilg", {"records": []})
    itable = ilg_table(ilg["records"])
    ilg_cells = len(ilg["records"])
    ilg_state = "done" if ilg.get("completion") else "running" if ilg.get("alive") else "stopped"
    ilg_start = (ilg.get("progress") or {}).get("started_unix")
    recent, overall, eta = rates(ILG_KEY, ilg_cells, ILG_TOTAL, now, ilg_start, previous) if ilg_state == "running" else (None, None, None)
    if ilg_state == "running":
        eta = ilg_eta(ilg["records"], max(1, ilg.get("jobs") or 4), [now, now], ilg.get("orders") or {}) or eta
    ilg_seeds = {"jointilg3": sum(1 for s in SEEDS if all(itable.get(s, {}).get(g["key"], [0, 0, 0])[1] >= len(g["members"])
                                                         for g in ILG_GROUPS))}
    note = {"running": "ETA from each pair's measured cells; pairs not yet run scale with carrier order².",
            "done": "Finished under the revised profile.",
            "stopped": "The revised-profile queue is not running."}.get(ilg_state, "")
    if stopped_run.get("records"):
        note += (f" The earlier run, which kept a LayerNorm after every layer, was stopped at "
                 f"{len(stopped_run['records']):,} cells: it missed 20 four-vertex cells and 8 of 10 for pair 380 at r = 2.")
    runs.append(dict(key=ILG_KEY, cells=ilg_cells, total=ILG_TOTAL, state=ilg_state, rateRecent=recent, rateOverall=overall,
                     eta=eta, seedsDone=ilg_seeds, note=note))
    gpu_seconds = (d.get("gpu") or {}).get("seconds", {})
    for r in runs:
        r["gpuHours"] = gpu_seconds.get(r["key"], 0.0) / 3600
        r["costCNY"] = r["gpuHours"] * RATE_CNY
    return runs, table, lg_start, itable, ilg_start


def lg_eta(seconds, table, running, now):
    """ETA range for the line-graph queue from measured wall seconds per cell of the groups still to run.

    The cell rate misleads here: thousands of small SRG/DR cells finish first and the 945-vertex groups last.
    The V100 is saturated, so a measured cell time already includes the slowdown from the other running jobs;
    summing the remaining cells' times and dividing by the number of jobs gives the drain time. Median and
    upper-quartile cell times bound the range."""
    times = {}
    for model, depth, pair, sec in seconds:
        for g in LG_GROUPS:
            if sec and depth == g["depth"] and pair in g["members"]:
                times.setdefault((model, g["key"]), []).append(sec)
    low = high = 0.0
    for m, groups in LG_EXPECTED.items():
        for g, need in groups.items():
            remaining = sum(max(0, need - table.get((m, s), {}).get(g, [0, 0, 0])[1]) for s in SEEDS)
            if not remaining:
                continue
            sample = times.get((m, g)) or max((v for (_, key), v in times.items() if key == g), key=len, default=None)
            if not sample:
                return None
            quartiles = statistics.quantiles(sample, n=4) if len(sample) > 1 else [sample[0]] * 3
            low += remaining * quartiles[1]
            high += remaining * quartiles[2]
    jobs = max(1, len(running))
    return [now + low / jobs, now + high / jobs] if high else None


def ilg_eta(records, jobs, start, orders):
    """Drain-time ETA for the ILG queue, as for lg_eta, from a start range [lo, hi]. A cell whose pair already ran
    under another seed costs that pair's median (low) and slowest (high) cell. Other pairs scale their group's seconds
    per squared carrier order (20-epoch cells grow as order^2.0), with exponent 2.5 above the largest measured order
    for the upper bound; groups with fewer than three measured cells use ILG_ESTIMATE_S (upper bound 1.5x). While
    sharing the GPU the queue is assumed to run about four jobs once the line-graph queue has finished."""
    size = lambda pair: float(orders.get(str(pair)) or 1)
    done = {(seed, depth, pair) for seed, depth, pair, *_ in records}
    by_pair, by_group = {}, {}
    for _seed, depth, pair, _passed, _reliable, _finite, sec in records:
        if not sec:
            continue
        by_pair.setdefault((depth, pair), []).append(sec)
        for g in ILG_GROUPS:
            if depth == g["depth"] and pair in g["members"]:
                by_group.setdefault(g["key"], []).append((size(pair), sec))
    low = high = 0.0
    for g in ILG_GROUPS:
        todo = [p for s in SEEDS for p in g["members"] if (s, g["depth"], p) not in done]
        if not todo:
            continue
        # Tiny carriers are dominated by fixed overhead, so they would inflate seconds per squared order.
        sample = [(o, sec) for o, sec in by_group.get(g["key"], []) if o >= 150] or by_group.get(g["key"], [])
        if len(sample) >= 3:
            top = max(o for o, _ in sample)
            quartiles = statistics.quantiles([sec / o ** 2 for o, sec in sample], n=4)
        for p in todo:
            seen, o = by_pair.get((g["depth"], p)), size(p)
            if seen:
                low += statistics.median(seen)
                high += max(seen)
            elif len(sample) >= 3:
                low += quartiles[1] * o ** 2
                high += quartiles[2] * (o ** 2 if o <= top else top ** 2 * (o / top) ** 2.5)
            else:
                low += ILG_ESTIMATE_S[g["key"]]
                high += ILG_ESTIMATE_S[g["key"]] * 1.5
    jobs = max(1, jobs)
    return [start[0] + low / jobs, start[1] + high / jobs] if high else None


def cost_section(d):
    gpu = d.get("gpu") or {}
    if not gpu.get("instance_start"):
        return None
    total = max(0.0, gpu["now"] - gpu["instance_start"])
    seconds = gpu.get("seconds", {})
    parts = [dict(key=k, label=COST_LABELS[k], hours=seconds.get(k, 0.0) / 3600, cost=seconds.get(k, 0.0) / 3600 * RATE_CNY)
             for k in (*ORDER, LG_KEY, ILG_KEY, "checks")]
    other = max(0.0, total - gpu.get("busy", 0.0)) / 3600
    parts.append(dict(key="other", label=COST_LABELS["other"], hours=other, cost=other * RATE_CNY))
    return dict(rate=RATE_CNY, currency="CNY", instanceStart=gpu["instance_start"], firstJob=gpu.get("first_job"),
                instanceHours=total / 3600, instanceCost=total / 3600 * RATE_CNY, parts=parts, note=COST_NOTE)


def snapshot(d, runs, table, points, lg_start, itable, ilg_start):
    exps = d["experiments"]
    root = {}
    for e in ORDER:
        x = exps[e]
        root[e] = {}
        for m in NAMES:
            rows = []
            for s in SEEDS:
                row = dict(seed=s, pairs=x["counts"].get(f"{m}:{s}", 0))
                sc = x["scores"].get(f"{m}:{s}")
                if sc:
                    net = {k: v[0] - v[1] for k, v in sc["parts"].items()}
                    row.update(brec=sc["brec"], strict=sc["strict"], fail=sc["fail"], nonfinite=sc["nonfinite"],
                               basic=net.get("Basic", 0), extension=net.get("Extension", 0), cfi=net.get("CFI", 0),
                               regular=net.get("Regular", 0) + net.get("4-Vertex_Condition", 0) + net.get("Distance_Regular", 0))
                rows.append(row)
            root[e][m] = rows
    lg_models = {}
    for m in NAMES:
        lg_models[m] = []
        for s in SEEDS:
            groups = {}
            for g, need in LG_EXPECTED[m].items():
                c = table.get((m, s), {}).get(g, [0, 0, 0])
                groups[g] = dict(passed=c[0], run=c[1], need=need, unreliable=c[2])
            lg_models[m].append(dict(seed=s, groups=groups))
    ilg_rows = []
    for s in SEEDS:
        groups = {}
        for g in ILG_GROUPS:
            c = itable.get(s, {}).get(g["key"], [0, 0, 0])
            groups[g["key"]] = dict(passed=c[0], run=c[1], need=len(g["members"]), unreliable=c[2])
        ilg_rows.append(dict(seed=s, groups=groups))

    e2_start = d["progress"].get("experiments", {}).get(ORDER[1], {}).get("first_start_epoch")
    starts = {ORDER[0]: E1_START, ORDER[1]: e2_start, LG_KEY: lg_start, ILG_KEY: ilg_start}
    anchors = [dict(epoch=start, cells={key: 0}) for key, start in starts.items() if start and key not in (LG_KEY, ILG_KEY)]
    history = []
    for p in sorted(anchors + points, key=lambda q: q["epoch"]):
        row = {"t": round(p["epoch"], 1)}
        for key in (*ORDER, LG_KEY, ILG_KEY):
            value = p["cells"].get(key)
            if value is None:
                continue
            if key != ORDER[0] and value == 0 and (not starts[key] or p["epoch"] < starts[key] - 60):
                continue  # a run that has not started yet has no progress to plot
            row[key] = value
        if len(row) == 1:
            continue
        if history and row["t"] - history[-1]["t"] < 60:
            history[-1].update(row)
        else:
            history.append(row)

    lg = d["lg"]
    ilg = d.get("ilg", {"failures": [], "progress": {}, "queue_alive": False})
    queues = dict(
        root=dict(state="done" if d["queue_done"] else "running" if d["alive"] else "stopped",
                  running=d["progress"].get("running", []) if d["alive"] else [], failures=d["failures"][-6:]),
        lines=dict(state=runs[2]["state"], running=lg["progress"].get("running", []) if lg["queue_alive"] else [],
                   failures=lg["failures"][-6:]),
        ilg=dict(state=runs[3]["state"],
                 running=[f"{ilg.get('jobs')} cells training"] if ilg.get("alive") and ilg.get("jobs") else [],
                 failures=((ilg.get("completion") or {}).get("failures") or [])[-6:]),
    )
    return dict(schema=1, updated=d["epoch"], machine="AutoDL · Tesla V100 32 GB", runs=runs, root=root,
                lg=dict(groups=[{k: v for k, v in g.items() if k != "members"} for g in LG_GROUPS],
                        expected=LG_EXPECTED, models=lg_models, omitted=LG_OMITTED),
                ilg=dict(groups=[dict({k: v for k, v in g.items() if k != "members"},
                                      need=len(g["members"]), expect="separate" if g["certified"] <= g["depth"] else "none")
                                 for g in ILG_GROUPS], rows=ilg_rows, note=ILG_NOTE),
                queues=queues, history=history[-500:], costs=cost_section(d),
                references=dict(threeWL=dict(total=270, cfi=60), brecPPGN=dict(total=233, cfi=23), threshold=72.34))


def text_report(d, runs, table, itable):
    now = d["epoch"]
    state = "running" if d["alive"] else ("done" if d["queue_done"] else "NOT RUNNING")
    print(f"[{london(now)} London] root-graph queue {state} · task failures {len(d['failures'])}")
    for line in d["failures"][-3:]:
        print("   ", line)
    for r in runs:
        head = f"{TITLES[r['key']]}: {r['cells']:,}/{r['total']:,} ({100 * r['cells'] / r['total']:.1f}%) · {r['state']}"
        speeds = [f"{v:.0f}/min {n}" for n, v in (("since last check", r["rateRecent"]), ("overall", r["rateOverall"])) if v is not None]
        if speeds:
            head += " · " + ", ".join(speeds)
        if r["eta"]:
            lo, hi = r["eta"]
            head += f" → ETA ≈ {london_day(lo, now)}" + (f"–{london_day(hi, now)}" if hi - lo >= 120 else "") + " London"
        print(head)
        if r["key"] == ILG_KEY:
            ilg = d.get("ilg2") or {}
            fails = (ilg.get("completion") or {}).get("failures") or []
            print(f"   seeds complete: ILG-3-GNN {r['seedsDone']['jointilg3']}/10 · task failures {len(fails)}")
            parts = []
            for g in ILG_GROUPS:
                run = sum(itable.get(s, {}).get(g["key"], [0, 0, 0])[1] for s in SEEDS)
                if run:
                    passed = sum(itable.get(s, {}).get(g["key"], [0, 0, 0])[0] for s in SEEDS)
                    parts.append(f"{g['key']} {passed}/{run}")
            if parts:
                print("   passed/run: " + " · ".join(parts))
            continue
        print("   seeds complete: " + " · ".join(f"{NAMES[m]} {n}/10" for m, n in r["seedsDone"].items()))
        if r["key"] in d["experiments"]:
            x = d["experiments"][r["key"]]
            for m in NAMES:
                seeds = [s for s in SEEDS if f"{m}:{s}" in x["scores"]]
                if seeds:
                    items = []
                    for s in seeds:
                        sc = x["scores"][f"{m}:{s}"]
                        cfi = sc["parts"].get("CFI", [0, 0, 0, 0])
                        items.append(f"s{s} {sc['brec']} (CFI {cfi[0] - cfi[1]})")
                    print(f"   {NAMES[m]}: " + ", ".join(items))
            if x["done"]:
                totals = {m: [x["scores"][f"{m}:{s}"]["brec"] for s in SEEDS if f"{m}:{s}" in x["scores"]] for m in NAMES}
                print("   FINAL mean ± SD: " + " · ".join(f"{NAMES[m]} {fmt(v)}" for m, v in totals.items() if v)
                      + " (3-WL bound 270, BREC-published PPGN 233)")
        else:
            for m in NAMES:
                parts = []
                for s in SEEDS:
                    groups = table.get((m, s))
                    if groups:
                        parts.append(f"s{s} " + ", ".join(f"{g} {c[0]}/{c[1]}" for g, c in groups.items()))
                if parts:
                    print(f"   {NAMES[m]}: " + " | ".join(parts))
    costs = cost_section(d)
    if costs:
        since = datetime.datetime.fromtimestamp(costs["instanceStart"], LONDON).strftime("%a %H:%M")
        print(f"GPU cost at {RATE_CNY} CNY/h: " + " · ".join(f"{q['label']} ¥{q['cost']:.2f} ({q['hours']:.1f} h)" for q in costs["parts"])
              + f" · rental total ¥{costs['instanceCost']:.2f} over {costs['instanceHours']:.1f} h since {since} London")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", metavar="PATH", help="also write the dashboard snapshot to PATH")
    args = parser.parse_args()
    # The ~300 KB JSON stalls or resets the rental's ssh gateway when sent raw; gzip keeps it near 40 KB.
    error = None
    for attempt in range(3):
        try:
            result = subprocess.run(SSH, input=REMOTE.encode(), capture_output=True, timeout=150)
            payload = gzip.decompress(result.stdout).decode().strip() if result.returncode == 0 and result.stdout else ""
            if payload:
                d = json.loads(payload.splitlines()[-1])
                break
            error = (result.stderr.decode(errors="replace").strip()[-400:]
                     or "the remote collector produced no output; run it by hand to see its traceback")
            continue
            error = result.stderr.decode(errors="replace").strip()[-400:] or f"ssh exited with {result.returncode}"
        except (subprocess.TimeoutExpired, OSError, EOFError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
    else:
        print("STATUS CHECK FAILED:", error)
        return 1
    points = history_points()
    previous = points[-1] if points else None
    runs, table, lg_start, itable, ilg_start = summarize(d, previous)
    current = dict(epoch=d["epoch"], cells={r["key"]: r["cells"] for r in runs})
    with open(HISTORY, "a") as f:
        f.write(json.dumps(current) + "\n")
    text_report(d, runs, table, itable)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(snapshot(d, runs, table, points + [current], lg_start, itable, ilg_start), f,
                      ensure_ascii=False, separators=(",", ":"))
        print(f"snapshot written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
