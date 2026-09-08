# Resumed RTX PRO 6000 probes — 8 September 2026

**Completed capacity and negative-control phase on the replacement instance.**
Both width-eight PPGN++ allocation attempts failed with CUDA OOM; the larger
joint-model probe reached its time guard. All three r2 negative controls
completed and remained unseparated, as expected. This addendum covers those
six probes. After the result archive was downloaded and its hash verified,
`/usr/bin/shutdown` returned successfully and subsequent SSH connections were
refused. The [shutdown receipt](../publication/evidence/pro6000_96gb_resume_v1/shutdown.json)
records those observations; no billing-dashboard state was inspected.
Further investigation of the previous sine setup continued locally on CPU.

The [previous-run report](PRO6000_PROBING_2026-09-08.md) remains a closed record
of the first machine's measurements and shutdown. The replacement instance
reports the same RTX PRO 6000 Blackwell Server Edition, PyTorch 2.12.1+cu130 and
101,974,081,536 total device bytes. The restored source manifest was verified
against `d4b18ff`; the allocator cap remained **96,000,000,000 bytes**.
GB means 10^9 bytes; GiB means 2^30 bytes and MiB means 2^20 bytes.

## Completed allocation attempts

Both pair-345 PPGN++ probes use r=3, width 8, four layers, FP32 model/state
storage, FP64 small-vector loss, layer checkpointing, pair gradient replay and
the Fourier executor with 4,194,304-entry transform tiles. They explicitly
override the conservative cost **estimate**, while retaining the actual 96 GB
allocator cap. Neither completed a full training step.

| Allocator setting | Outcome | Partial peak allocated / reserved GB | Failure-time allocation request |
| --- | --- | ---: | --- |
| Default native allocator | CUDA OOM | 89.03 / 94.11 | Another 8.99 GiB; 77.86 GiB allocated and 5.28 GiB reserved but unused |
| `expandable_segments:True` | CUDA OOM | 93.39 / 93.54 | Another 4.49 GiB; 86.98 GiB allocated and only 134.39 MiB reserved but unused |

The peaks describe work performed before failure; they are not successful
training peaks. Failure-time allocations can differ from earlier peaks. The
expandable-segment retry had much less unused reservation at its failure, but
still could not complete within the cap. Its reported live allocation plus
the requested block already exceeded the reported 89.41 GiB allowance. Thus
reducing unused reservation did not establish a fit for this execution.

PyTorch 2.12 labels `expandable_segments` **experimental**. It allows allocation
segments to grow and can reduce unusable fragments when requested sizes vary.
The setting is controlled through `PYTORCH_ALLOC_CONF`, with
`PYTORCH_CUDA_ALLOC_CONF` retained as a compatibility alias. These documented
mechanics explain the retry; they are not evidence of success on our workload.
[Official PyTorch 2.12 allocator documentation](https://docs.pytorch.org/docs/2.12/notes/cuda.html)

The prior width-five PPGN++ step on pair 345 remains a **boundary measurement**,
with 91.06 GB reserved under the 96 GB cap. It does not establish a common BREC
setting or learned-separation preservation. Conventional width eight has now
been tested under two allocator policies, and both attempts were unsuccessful.

## Joint-model timeout

Pair 343 with joint ILG^r-3-GNN, width 8 and target/replacement tiles
98,304/2,048 reached its time guard after **360.44 s**. Sampled device use
reached **43.42 GB**, but no complete-step timing or peak was produced.
This is a timeout, not a demonstrated full-step fit or an OOM. The larger tile
therefore does not resolve the earlier large-carrier throughput limitation.

## Completed r2 negative controls

Pair 333 has an exact minimum line depth of three. These r2 runs all use the
general adapter, dense execution, width 4, four neural layers, LayerNorm,
pair replay, layer checkpointing, seed 100, 32 relabellings, FP32 weights/states
and FP64 small-vector loss. Each completed 20 epochs and 40 Adam updates.

All three **failed raw BREC separation and passed reliability**, as expected
for negative controls. The threshold is 72.34. The FP64 gap is a relative
cross-graph mean gap using the saved trained weights and four fresh
permutations per graph; it is a numerical diagnostic, not a substitute score.

| Backbone | Raw main RPC | Reliability RPC | FP64 relative gap | Peak allocated / reserved GB | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPGN++ | 0.1850 | 0.2750 | 6.54e-17 | 0.0732 / 0.0755 | 47.48 |
| G²N² | 0.5996 | 0.7082 | 1.95e-16 | 0.0729 / 0.0755 | 44.00 |
| Joint ILG^r-3-GNN | 0.6604 | 0.3745 | 5.89e-17 | 0.2000 / 0.2747 | 59.01 |

Every audited cross-graph gap is below the corresponding maximum permutation
variation. The previous run's seven r3 training controls also failed
separation, including the wider FP32 baselines. Completing these negative
controls does not resolve that learning failure or show that reducing width
caused it.

The [full-400 capacity audit](R3_96GB_CAPACITY.md) remains applicable. Some
graphs exceed 96 GB for one channel of the current complete representation,
even under a two-byte storage assumption. Neither allocator tuning nor these
selected controls establish full fixed-r3 coverage or remove those exclusions.

## Receipts

Archive location:
[`publication/evidence/pro6000_96gb_resume_v1/`](../publication/evidence/pro6000_96gb_resume_v1/).
The checked complete local backup, including the three trained checkpoints,
is `results/pro96-resume1-final/ilg-tower-probe-v4/results/pro96-resume1/`.

The two OOM receipts are `p345-ppgnpp-h8-L4-capacity.json` and
`p345-ppgnpp-h8-L4-expandable.json`. The latter's environment option is retained
in `plan-allocator.json`. `jobs.json` records the pair-343 timeout and three
completed controls; `jobs-allocator.json` records the completed allocator queue.
Both queues report `finished`, which does not mean that every probe succeeded.
The three control receipts are `control-p333-r2-<backbone>-loss64.json`, with
`ppgnpp`, `g2n2` and `jointilg3` as the backbone names. Each retains its raw RPC,
reliability and saved-weight FP64 audit. `environment.json` contains the
verified source manifest and device budget.
