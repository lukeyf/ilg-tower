# AutoDL resource planning — 8 September 2026

This note uses the tracked carrier-size census and frozen orbital preparation
reports. It describes representation and preparation coverage, not learned
separation. The [actual measurement report](AUTODL_VALIDATION_2026-09-08.md)
records the completed CUDA cost probes and training pilot separately. No completion
time is inferred here from size counts or tiny CUDA smoke cells.

## The declared experiment grid

Two backbones × 400 BREC pairs × four depths (0–3) × ten seeds gives
**32,000 fresh-model cells**. With 32 comparisons per epoch and at most 20
epochs, this is at most 20,480,000 training pair comparisons. The default
32-graph minibatch contains 16 comparisons, hence two optimizer steps per
epoch. Each cell also evaluates 128 relabelled graph inputs across its four
main/reliability cohorts. Early stopping changes training work, not the
required final evaluation or the declared denominator.

A one-repetition cost pilot performs an optimizer step after one pair loss;
canonical training accumulates 16 pair losses before a step. Forecasts must
therefore separate forward/backward, optimizer, preparation/cache access,
and evaluation costs. Multiplying a tiny smoke-cell time by 32,000 is not a
credible whole-grid estimate.

## Dense representation coverage

The census gives the following exact counts. Each threshold must hold for
**both graphs of the pair**. Passing an order threshold is not a training or
memory guarantee.

| Depth | Largest carrier | Both ≤1,024 | Both ≤2,048 | Both ≤4,096 |
|---:|---:|---:|---:|---:|
| 0 | 198 | 400 | 400 | 400 |
| 1 | 945 | 400 | 400 | 400 |
| 2 | 27,405 | 283 | 320 | 362 |
| 3 | 1,562,085 | 200 | 238 | 259 |
| 4 (diagnostic) | 176,515,605 | 28 | 47 | 86 |

The current dense-order cap is 4,096. Consequently **141/400 pairs fail that
size gate at depth three**, before a dense neural computation is attempted.
Raising the cap cannot remove the quadratic storage and cubic product work.
For width 32 and float32, just one dense pair-state matrix for each graph
contains `128 × (N_left² + N_right²)` bytes. At depth three this two-matrix
quantity is ≤40 GB for 290 pairs and ≤80 GB for 296 pairs. Thus **104 pairs
already exceed 80 GB for those two feature matrices alone**. These counts
exclude backward intermediates, other layers, root branches and allocator
storage. The maximum, on pair 360, is approximately 624.7 TB.

The depth-three size burden is strongly concentrated:

| Census stratum | Pairs | Both ≤4,096 | Two width-32 matrices ≤80 GB |
|---|---:|---:|---:|
| Basic, simple regular, and extension groups | 210 | 210 | 210 |
| CFI_1WL | 60 | 38 | 54 |
| CFI_3WL and CFI_4WL | 40 | 10 | 27 |
| Strongly regular | 50 | 1 | 1 |
| 4-vertex condition | 20 | 0 | 0 |
| Distance regular | 20 | 0 | 4 |
| **All pairs** | **400** | **259** | **296** |

These are the census's dataset labels, not newly assigned hardness classes.
Several oversized depth-three graphs are distinguishable at earlier depths.
That motivates reporting a depth sweep, but an earlier success cannot fill a
missing measurement for a fixed-depth-three model.

## What compressed preparation has demonstrated

The frozen CPU preflight attempted both sides of the 39 pairs first separated
by the exact test at depth three. Under its two-million-class cap, 8 GB CPU
plan limit and 30-second per-graph timeout:

- **20 pairs prepared** on both sides.
- **18 pairs hit resource limits** on both sides; every failure was a recorded
  `GraphResourceError`.
- **One pair, 345, timed out** on both sides.

This is 40 prepared graphs out of 78, not 20 learned successes. Prepared
carriers range from 364 to 35,280 vertices and from 5,206 to 1,754,512 pair
classes. The historical run took 342.9 seconds on an Apple M2 CPU; it supplies
no AutoDL timing or measured CUDA peak.

A separate six-graph report supplies useful depth-three pilot targets:

| Pair | Carrier order | Classes, left/right | Two width-32 class matrices |
|---:|---:|---:|---:|
| 356 | 35,280 | 32,374 / 32,374 | 8.29 MB |
| 354 | 19,926 | 282,746 / 282,746 | 72.38 MB |
| 359 | 24,960 | 274,260 / 274,257 | 70.21 MB |

All byte quantities are decimal. These are feature payloads, not training
peaks. Streamed products still visit `qN` replacement positions per channel;
small state storage does not ensure short runtimes. Pair 354 belongs to the
separate depth-six case, not the 39-pair depth-three cohort.

Pair 324 illustrates the next resource stratum: at depth three, each side
has 44,760 vertices and 57,734,610 classes under the available cycle action.
The optional Fourier backend reduces its product arithmetic but retains all
class features. Its four-layer checkpointed float32 activation proxy is
39.91 GB at width four and 71.31 GB at width eight; neither is a measured
peak. The two CPU plans are estimated at about 8.6 GB combined, requiring an
explicit increase to the 16 GB plan budget. See
[Fourier execution](FOURIER_NEURAL_EXECUTION.md) for the assumptions.

**324 is not the largest compressed case.** Retained exact cycle-action
artifacts give the following Fourier counts and four-layer checkpointed
float32 memory proxies. The widths are common architectural choices; these
numbers are not measured device peaks or evidence of successful learning.

| Pair | Fourier classes per side | Width 2 | Width 4 | Width 8 |
|---:|---:|---:|---:|---:|
| 345 | 150,770,480 | 63.28 GB | 104.85 GB | 186.87 GB |
| 352 | 127,075,098 | 53.23 GB | 88.16 GB | 157.30 GB |
| 341 | 71,516,542 | 29.96 GB | 49.63 GB | 88.54 GB |
| 332 | 60,905,758 | 25.46 GB | 42.16 GB | 75.29 GB |
| 324 | 57,734,610 | 24.11 GB | 39.91 GB | 71.31 GB |

These are counts for the available elementary-abelian subgroup, not universal
lower bounds on exact compression. Larger root automorphism groups give fewer
classes in some cases: pair 341 has 36,398,703 full-root orbitals. The full-root
preparation of pair 345 timed out in the frozen 30-second trial, leaving its
complete plan unmeasured. A width-two Fourier sweep with a 160-million-class
cap and 32 GB CPU-plan budget is a provisional memory probe, not a recommended
final architecture or a proof that all 39 cases fit. Prefer testing better
exact execution before reducing network capacity across every pair.

The two targets must stay separate: the **39-case minimum-depth-three cohort**
already includes these large CFI cases; **all 400 pairs at fixed depth three**
also includes the enormous strongly regular/4-vertex-condition carriers above.
Fitting the CFI cohort cannot establish full fixed-depth coverage. The
[independent orbital lower-bound audit](AUTODL_R3_MEMORY_BOUNDARY.md) already
certifies 26 pairs needing more than 80 GB for **one float32 channel on one
side**, using the full automorphism group. This rules out an all-400 fixed-r3
fit for the current pair-orbit representations at any positive width. It does
not rule out a future coarser exact representation. Measured
peaks must test one common width, layer count, precision and normalization;
mathematically equivalent executor choices may vary by graph.

## Pilot order and reporting boundary

Start with CUDA primitive/gradient checks, tiny actual training, and the
small pair-320 Fourier comparison. Then measure pair 356 at depth three,
followed by 354/359 and the larger Fourier case 324. Begin expensive cases
with one backbone, width four, one layer and one measured cost step; increase
capacity only after observing memory and elapsed time. The cost runner retains
two canonical graph plans, while full training prepares 128 relabelled plans.
Their preprocessing and disk demands are different.

The exact **399/400 through-depth-three** result states that distinctions
exist. It neither proves that fixed depth three is affordable on all pairs
nor that a finite trained network realizes them. Maintain separate counts for
planned, prepared, completed, numerically failed, resource-limited and
reliability-passing cells. Preserve fixed-depth and cumulative neural results
separately. Profile actual phase costs before implementing caching or kernel
optimizations; no LRU change is proposed from the current tiny pilot alone.

## Evidence receipt

The size and preparation tables use the following tracked JSON artifacts;
their embedded source hashes matched local sources when this note was prepared.

| Artifact under `experiments/neural/` | SHA-256 |
|---|---|
| `line_depth_size_census.json` | `411054b9b1dba9fded2037e303906da13f56e627f9f45b16900fc146fea5edc8` |
| `orbital_gnn_r3_preflight.json` | `fa0d931c53b778c6e88dd5dbbc9d0316a8054a9cea231b8f0bb81bc68117fc7e` |
| `orbital_gnn_r3_selected_preflight.json` | `bd0a3c94b1ea2763e8f88eab163f6bf4e0f32e7aefaf565962eca7dc09f2199c` |

The additional Fourier shortlist uses archived preflight fields (`Q_A`, point
orbits and largest character block) from these existing local experiment
receipts. They are planning evidence, not new CUDA measurements; these large
archived results are not part of the tracked publication evidence closure.

- Pair 345: `results/brec_cfi_cycle_wht_packed_vector_v2/pair345_run2/pairs/pair_000345.json`,
  SHA-256 `642b1c34604d26e6904e55a5e3fc272b15e37bcb4354d5c62ab7fe15656147cd`.
- Pair 352: `results/brec_cfi_cycle_wht_bitset_tiled/pair352/pairs/pair_000352.json`,
  SHA-256 `967bc186cb3d39816dd7750839337b87354a99ea941b8959f61bf41e30c99d2f`.
- Pair 341: `results/brec_cfi_cycle_wht_bitset_tiled/pair341/pairs/pair_000341.json`,
  SHA-256 `6e33e868bb0f86e1dc4ed9ad241d40a365c2ba65ef4dd7f9d02039c695c11963`.
- Pair 332: `results/brec_cfi_cycle_wht_staged_prime1_parallel_kernels/pair332/pairs/pair_000332.json`,
  SHA-256 `e7ab11c40bc5a7d08f1495710d492961c8498604b7609109f02c412dde4df676`.

No learned score is imputed for any size, memory or preparation stratum.
