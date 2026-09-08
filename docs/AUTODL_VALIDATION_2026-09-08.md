# AutoDL validation and depth-three memory results

The CUDA implementation works on the rented A800, and a retained pilot confirms
an actual line-augmentation gain for both PPGN++ and G2N2. However, **all 400 BREC
pairs at exactly depth three cannot fit 80 GB with the current complete
pair-orbit representation at any positive feature width**. A shared training
configuration cannot resolve that storage obstruction.

## Machine and validation scope

The server has one NVIDIA A800 80 GB PCIe, driver 580.105.08, PyTorch 2.12.1+cu130,
Python 3.12.3 and Ubuntu 22.04. Its allocated host memory is 120 GiB and CPU quota
is 14 cores. The data disk is 50 GB. We preserved its working CUDA installation.
All GB values below use 10⁹ bytes; the physical device reports 81,920 MiB.

The final focused server suite passed **288 tests in 12.70 seconds**, with one
macOS-only MPS check skipped. All four CUDA parity checks executed on the A800.
The suite covers neural architectures, universal and line adapters,
dense/orbital/Fourier outputs and gradients, training/RPC, cost guards,
checkpoint auditing and retained evidence. The matching local suite gave
285 passes and four CUDA skips. These checks do not repair or reclassify the
older exact-experiment failures documented in the
[release validation report](RELEASE_VALIDATION_2026-09-08.md).

The initial training smoke exposed a real launch bug: PyTorch's allocator APIs
reject the unindexed device alias `cuda`. Both runners now resolve it to the
current integer device index, including cap restoration. Regression tests cover
bare and explicit device indices. A separate cost-only
`--measure-over-estimate` flag permits measuring beyond a conservative aggregate
estimate under an actual CUDA allocator cap; CPU limits and individual backend
guards remain active. None of the successful measurements below needed that
aggregate estimate override to apply.

## Measured depth-three memory

Each probe holds one graph pair, uses the general root-plus-top adapter, four
layers, float32, LayerNorm and layer checkpointing. It executes forward,
backward and Adam update. Learned weights are initialized identically within
matched executor comparisons. These are cost probes, not trained BREC results.

Pair 324 uses the exact Fourier executor and 57,734,610 pair classes per graph:

| Backbone | Width | Peak allocated | Peak reserved | Sampled total device maximum | Training step |
|---|---:|---:|---:|---:|---:|
| PPGN++ | 4 | 31.83 GB | 36.05 GB | 36.60 GB | 60.96 s |
| G2N2 | 4 | 32.35 GB | 36.75 GB | 37.29 GB | 70.83 s |
| PPGN++ | 8 | 54.93 GB | 63.76 GB | 64.31 GB | 61.34 s |
| G2N2 | 8 | 54.52 GB | 62.14 GB | 62.69 GB | 71.20 s |

Thus width 4 meets the preferred 40 GB target and width 8 meets the 80 GB limit
**on this pair and measured step**. Each large probe uses zero warmups and one
repetition, including first-step Adam state creation. CPU numerical-library
threads are set to one. Total device usage is sampled every five seconds, so that column is a
lower bound on the true device peak; allocated/reserved peaks are exact PyTorch
allocator counters for the measured process. No other GPU job runs concurrently.
This is not a guarantee for every relabeling, seed or later trained weight state.

The first pair 324 cost probe spent 212.05 s preparing its plans. Reusing the two
canonical plans took 29.88 s in the width 8 G2N2 probe. The plans occupy about
3.8 GiB on disk and 8.62 GB in the declared combined CPU representation. A canonical BREC cell
prepares 128 relabelled top-graph plans with the current runner, not just these two;
its preparation and disk costs have not been measured. Storing 128 comparably
sized plans would be roughly 240 GiB, exceeding this server's 50 GB data disk.
That is an extrapolation, not a measured full-cohort storage total.

The smaller pair 333 supports the usual width 32 setting. With one warmup and
two measured repetitions, PPGN++ reserved 0.558 GB dense or 0.075 GB orbital;
G2N2 reserved 0.522 GB dense or 0.073 GB orbital. Orbital steps took about 25 s,
versus 0.31 s/0.11 s dense on that probe. This comparison used the server's default
CPU thread count, not the single-threaded large-probe environment. It illustrates
a memory/time trade-off, not a portable speedup estimate. Exact executor choice
can vary by graph while keeping the architecture and learned features unchanged.

Original cost receipts, configurations, source hashes and sampled-device job
records are retained in
[autodl_cuda_cost_v1](../publication/evidence/autodl_cuda_cost_v1/README.md).

## Why a full fixed-depth-three configuration does not fit

The independent census covers 59 large-carrier pairs and computes exact root
automorphism group orders. If a depth-three carrier has N vertices and the
full group has order a, any representation retaining every ordered-pair orbit
has at least ceil(N²/a) states. A single float32 channel costs at least four
times that number, before other layers, gradients, metadata or the second graph.
The full line-graph groups equal the lifted root groups on these checked inputs.

Pair 360 requires at least 305.014 GB for one channel on one graph. Pairs 363 and 365
have a side requiring at least 1,220.055 GB. In the 59-pair census, 26 pairs exceed
80 GB at width 1, and 55 exceed it at width 32. A bound below 80 GB is not proof of
feasibility. These are limits of complete orbital-state storage, not arbitrary
exact algorithms. See the
[proof, complete bounds and regeneration command](AUTODL_R3_MEMORY_BOUNDARY.md).

Pair 324 is also not the largest CFI Fourier case. Existing class counts for 345
and 352 are 150.77 million and 127.08 million per side. Fitting pair 324 cannot
certify the 39-pair minimum-depth-three cohort either. The
[resource planning note](AUTODL_RESOURCE_PLANNING_2026-09-08.md) separates that
cohort from all 400 fixed-depth measurements.

## Trained expressivity pilot

The predeclared pilot started with the BREC schedule: 32 relabelings, up to 20
epochs, 32 graphs per optimizer step, Adam 1e-4 with weight decay 1e-4, seed 100,
width 32, four layers, and the general adapter with 16 outputs. It completed
11 cells across pairs 0, 110 and 333 before the user prioritized depth-three memory.
The current cell finished; the remaining queue was stopped. Missing cells have
not been treated as failures, successes or complete benchmark scores.

| Backbone on pair 110 | Depth 0 raw RPC | Depth 1 raw RPC | Depth 1 float64 relative gap |
|---|---|---|---:|
| PPGN++ | Fail | Pass | 0.000126335 |
| G2N2 | Fail | Pass | 0.0659045 |

The depth 1 passes include the independent same-graph reliability test. Replaying
the exact retained trained weights in float64 with four fresh permutations per
side confirms those gaps, with permutation variation at most 3.25e-16. All seven
completed below-minimum-depth controls show only rounding-scale differences.
Pair 0 supplies two additional positive controls. The separate ridge diagnostic
is never substituted for raw BREC RPC. These are one-seed observations on three
pairs, not a 400-pair benchmark score or held-out graph-learning accuracy.
The seven controls are pair 110 at depth 0 for both models, pair 333 at depths
0 and 1 for both, and PPGN++ on pair 333 at depth 2. No trained result is claimed
for pair 333 at depth 3.

All eleven training receipts and same-weight audits are retained in
[autodl_neural_pilot_v1](../publication/evidence/autodl_neural_pilot_v1/README.md).
Checkpoints remain in the local and remote `results/autodl/pilot-v2/canonical`
directories, bound by SHA-256 in those receipts.

## Initial runtime estimate and next implementation decision

Observed small depth 0 cells took 23–26 s end to end. If other root-level cells
cost the same, 400 pairs × two models would take about 5.1–5.8 h for one seed,
or 2.1–2.4 GPU days for ten seeds. This is an initial small-carrier extrapolation,
not a forecast validated across all root sizes. Pair 110 at depth 1 took 44–48 s.

Pair 324 is in a different regime. At width 8, multiplying only its measured
forward/backward work by the canonical 640 pair comparisons gives roughly
10.9 h for PPGN++ or 12.7 h for G2N2, before final evaluation, all-cohort preparation
and repeated cache access. Width 4 scarcely improves that measured runtime.
These are conditional compute projections, not completed training measurements.
Canonical Adam runs 40 updates rather than 640; optimizer time is kept separate.

The complete 400 × four depths × two models × ten seeds grid contains 32,000
cells. **No finite completion estimate on this 80 GB setup is justified for the
current full grid**, because some cells cannot be represented and the large
relabelled-plan storage also exceeds the current disk setup.

For a fixed-depth study, the next substantive work is a different exact
executor, not just tuning minibatch size. The
[finite-round execution proposal](FINITE_ROUND_NEURAL_EXECUTION.md) contracts
neural layers over the WL partitions and intersection counts needed at each
layer. It preserves the network equations, but constructing those counts without
an enormous intermediate tensor remains unresolved. An adaptive-depth benchmark
would be a different declared protocol and must not silently replace the user's
fixed-depth-three experiment.

## Reproduce a bounded large-pair probe

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m experiments.neural.benchmark_backbones \
  --output results/autodl/new-p324-h8.json \
  --cache-dir .cache/autodl-memory-324 \
  --pair-indices 324 --depths 3 --backbones ppgnpp g2n2 \
  --backends fourier --device cuda --hidden-dim 8 --layers 4 \
  --max-orbitals 60000000 --cpu-plan-gb 16 \
  --preferred-device-gb 40 --hard-device-gb 80 --warmup 0 --repeats 1
```

Use width 4 for the measured 40 GB candidate. The output path must be new; the
runner refuses to overwrite retained results. The pinned BREC artifact and
manifest-backed generator validation remain mandatory. A one-step cost result
does not satisfy the full BREC training protocol.
