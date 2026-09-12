"""Queue for the joint-message ILG^r-3-GNN BREC runs under the revised training protocol.

sin(5x), FP64, 10 seeds, 32 relabelings, BREC's early stop at mean loss < 0.2 with the epoch cap lowered from 20
to 10, and T^2 also recorded after epoch 5 when a cell trains that far. The encoder drops the hidden LayerNorm and normalizes the graph embedding with a parameter-free
LayerNorm instead, the placement the ilg-wl paper runs use: at 945 vertices that cut the drift between stored
relabelings of one graph from 87% of the largest output coordinate to 14%. Tasks run seed-major, so every
finished seed is a complete 401-cell result and the queue can be stopped after any seed.

Harness: brec_canonical_ilg.py (ilg_tower JointILG3Encoder, width 16, 5 layers, no hidden norm, on L^r(G) with the
line-graph-only adapter; exact batched sine factorization; layer checkpointing). ILG-3-GNN is depth 1 on all
400 pairs; ILG^2-3-GNN is depth 2 on pair 380. Chunks per seed, in priority order:
  r1-small      depth 1, Basic, Regular, Extension pairs 0-109 and 160-259 (L(G) orders 11-38)   micro-batch 32
  r1-dr         depth 1, pairs 380-399 (orders 96-253)                                          micro-batch 16
  r1-srg        depth 1, pairs 110-159 (orders 48-315)                                          micro-batch 16
  r2-380        depth 2, pair 380 (945-vertex carrier)                                          micro-batch 2
  r1-4vertex    depth 1, pairs 360-379 (945-vertex carriers)                                    micro-batch 2
  r1-cfi        depth 1, CFI pairs 260-359 with L(G) order <= 426                               micro-batch 8
  r1-cfi-large  depth 1, CFI pairs with L(G) order 510-742                                      micro-batch 4
Costs come from a measured 2.65 GiB per 945-vertex graph (checkpointed, FP64), scaling as N^2.
While harness processes from another experiment are still running, only EARLY_BUDGET_GB and EARLY_MAX_PROCS
are used, so this queue does not crowd them off the card; afterwards the full budget applies. First-fit packing in priority order; harness processes running at startup are adopted; a failed
chunk is requeued once; rerunning resumes.
"""
import json
import os
import subprocess
import time

W = "/root/autodl-tmp/brec-canonical"
PY = "/root/miniconda3/bin/python"
HARNESS = f"{W}/brec_canonical_ilg.py"
RESULTS = f"{W}/results"
OUT = f"{RESULTS}/canonical-ilg10-sin5x-fp64"
MODEL = "jointilg3"
ARGS = ["--frequency", "5", "--dtype", "float64", "--checkpoint-layers", "--hidden-norm", "none",
        "--output-layernorm", "--epochs", "10", "--eval-epochs", "5"]
SEEDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
BUDGET_GB, MAX_PROCS = 26, 6
EARLY_BUDGET_GB, EARLY_MAX_PROCS = 4, 2
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
with open(f"{RESULTS}/brec_line_orders.json") as _f:
    ORDERS = {int(k): v for k, v in json.load(_f).items()}
CFI = range(260, 360)
CHUNKS = {  # name: depth, pairs, micro-batch, GPU cost in GB
    "r1-small": (1, list(range(0, 110)) + list(range(160, 260)), 32, 2),
    "r1-dr": (1, list(range(380, 400)), 16, 4),
    "r1-srg": (1, list(range(110, 160)), 16, 6),
    "r2-380": (2, [380], 2, 7),
    "r1-4vertex": (1, list(range(360, 380)), 2, 7),
    "r1-cfi": (1, [p for p in CFI if ORDERS[p] <= 426], 8, 6),
    "r1-cfi-large": (1, [p for p in CFI if ORDERS[p] > 426], 4, 8),
}
TASKS = [(c, s) for s in SEEDS for c in CHUNKS]  # seed-major: a finished seed is a complete result
RANK = {t: i for i, t in enumerate(TASKS)}
TOTAL = sum(len(CHUNKS[c][1]) for c, s in TASKS)


def label(t):
    return f"ilg seed={t[1]} {t[0]}"


def log(message):
    for target in (f"{RESULTS}/ilg10-queue.log", f"{OUT}/run.log"):
        with open(target, "a") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")


def path(t):
    p = f"{OUT}/{MODEL}/seed{t[1]}-{t[0]}.jsonl"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def recorded(t):
    if not os.path.exists(path(t)):
        return 0
    with open(path(t)) as f:
        return len({json.loads(line)["pair"] for line in f if line.strip()})


def complete(t):
    return recorded(t) >= len(CHUNKS[t[0]][1])


def cost(t):
    return CHUNKS[t[0]][3]


def command(t):
    chunk, seed = t
    depth, pairs, micro_batch, _ = CHUNKS[chunk]
    return [PY, HARNESS, "--depth", str(depth), "--seed", str(seed), *ARGS, "--micro-batch", str(micro_batch),
            "--out", path(t), "--pairs", *map(str, pairs)]


def alive_pid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def processes():
    """(pid, argv) of live processes."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [a.decode() for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        if argv and alive_pid(int(pid)):
            yield int(pid), argv


def foreign_harness(by_path):
    """True while a harness process from another experiment holds GPU memory."""
    return any(len(argv) > 2 and argv[1].endswith("brec_canonical_ilg.py") and "--out" in argv
               and argv[argv.index("--out") + 1] not in by_path for _, argv in processes())


def main():
    os.makedirs(OUT, exist_ok=True)
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        with open(f"{OUT}/plan.json") as f:
            created = json.load(f).get("created", created)
    except (OSError, ValueError):
        pass
    with open(f"{OUT}/plan.json", "w") as f:
        json.dump(dict(model=MODEL, chunks={c: dict(depth=d, pairs=p, micro_batch=mb, cost_gb=g) for c, (d, p, mb, g) in CHUNKS.items()},
                       seeds=SEEDS, args=ARGS, harness=HARNESS, cells_total=TOTAL, created=created), f, indent=1)
    by_path = {path(t): t for t in TASKS}
    running = []
    for pid, argv in processes():
        if len(argv) > 2 and argv[1] == HARNESS and "--out" in argv and argv[argv.index("--out") + 1] in by_path:
            t = by_path[argv[argv.index("--out") + 1]]
            running.append(dict(task=t, proc=None, pid=pid, started=time.time(), handle=None))
            log(f"adopted {label(t)} pid={pid}")
    active = {r["task"] for r in running}
    pending = [t for t in TASKS if t not in active and not complete(t)]
    retries, failures, last, early_logged = {}, 0, 0.0, None
    log(f"ilg10 queue start: {len(pending)} chunks pending, {TOTAL} cells in total; budget {BUDGET_GB} GB, "
        f"{EARLY_BUDGET_GB} GB while another experiment runs")

    def launch(t):
        handle = open(path(t).replace(".jsonl", ".log"), "a")
        proc = subprocess.Popen(command(t), stdout=handle, stderr=subprocess.STDOUT, env=ENV)
        running.append(dict(task=t, proc=proc, pid=proc.pid, started=time.time(), handle=handle))
        pending.remove(t)
        log(f"start {label(t)} cost={cost(t)}GB")

    while pending or running:
        for r in list(running):
            if (r["proc"].poll() is None) if r["proc"] is not None else alive_pid(r["pid"]):
                continue
            running.remove(r)
            if r["handle"]:
                r["handle"].close()
            t, rc = r["task"], (r["proc"].returncode if r["proc"] is not None else None)
            if complete(t) and rc in (0, None):
                log(f"ok {label(t)} pairs={recorded(t)} dt={time.time() - r['started']:.0f}s")
            else:
                failures += 1
                log(f"TASK-FAIL {label(t)} rc={rc} recorded={recorded(t)}/{len(CHUNKS[t[0]][1])}")
                if retries.get(t, 0) < 1:
                    retries[t] = retries.get(t, 0) + 1
                    pending.append(t)
                    pending.sort(key=RANK.get)
                    log(f"requeued {label(t)}")
        early = foreign_harness(by_path)
        if early != early_logged:
            log("sharing the GPU with another experiment" if early else "other harness processes finished; full budget")
            early_logged = early
        budget, max_procs = (EARLY_BUDGET_GB, EARLY_MAX_PROCS) if early else (BUDGET_GB, MAX_PROCS)
        used = sum(cost(r["task"]) for r in running)
        for t in list(pending):
            if len(running) >= max_procs:
                break
            if used + cost(t) <= budget:
                launch(t)
                used += cost(t)
        if time.time() - last > 60:
            with open(f"{RESULTS}/ilg10-queue-progress.json", "w") as f:
                json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), epoch=time.time(), cells=sum(recorded(t) for t in TASKS),
                               cells_total=TOTAL, running=[label(r["task"]) for r in running], pending=len(pending),
                               failures=failures, sharing_gpu=early, budget_used_gb=used), f)
            last = time.time()
        time.sleep(5)
    log(f"DONE: ilg10-sin5x-fp64 {sum(recorded(t) for t in TASKS)}/{TOTAL} cells recorded, {failures} task failures")


if __name__ == "__main__":
    main()
