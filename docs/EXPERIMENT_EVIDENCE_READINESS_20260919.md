# Experimental evidence before final manuscript editing

The manuscript's three-way refinement comparison and BREC results are recorded
and consistent with the retained evidence. No new experiment is required for
their current claims. All lower-depth scores, own-control results, source
versions and configurations are retained. On September 20 the author confirmed
that retaining every checkpoint is optional when the runners can regenerate
the experiment. These runs are untrained, so their initialized weights can be
regenerated from the recorded seed stream without a saved checkpoint. Full
checkpoint retrieval is not a prerequisite for the final paper edit.

## Three refinement families

Section 7, **Expressivity and Computational Cost**, compares increasing tuple
arity in k-FWL, replacement arity in (2,t)-FWL, and line depth in ILG-3-WL.
The appendix `sections/complexity-details.tex` contains:

- Opposing exact witnesses for one-step ILG-3-WL and (2,2)-FWL, their first
  sufficient settings, and the underlying arguments.
- Exact line-order formulas and their dependence on degree variance, adjacent
  high-degree vertices and depth; examples for paths, cycles, cubic graphs,
  stars and cliques; and the complementation argument.
- Persistent state counts, direct per-round work and worst-case literal graph
  growth, distinguished from compressed execution costs.
- Local CPU measurements of STS(13), its dense complement and BREC333. The
  latter two supply examples where root refinement is faster. The protocol
  includes three relabeling replicates, warmups, isomorphic controls, timing
  boundaries, peak process memory and exact-kernel differences.

The three retained artifacts are
[`feng22_incomparability_v1.json`](../publication/evidence/feng22_incomparability_v1.json),
[`sts_local_cost_v1.json`](../publication/evidence/sts_local_cost_v1.json), and
[`adverse_local_cost_v1.json`](../publication/evidence/adverse_local_cost_v1.json).
Their source manifests match the current comparison code. All 39 measured
runs, 13 warmups and 10 isomorphic controls completed with the intended outcomes;
medians and peak memory were checked against individual records.
The [experiment README](../experiments/complexity_tradeoff/README.md) gives
reproduction commands. The Feng t=3 parity result is a counting deduction,
not a measured execution of a general (2,t) implementation.

These cases support opposing tradeoffs, not a representative speed ranking.
Additional graph-family scaling sweeps would be needed for a broad speed claim;
that claim is outside the final section. The new comparisons are ordinary
mathematical proofs and exact computational checks, not additional Lean results.

## BREC scores and scope

| Cumulative depth | Exact | PPGN++ | G²N² | Native ILG | Seeds |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 270 | 270 | 270 | Not evaluated | 100,200,...,1000 |
| 1 | 359 | 359 | 359 | 359 | 100,200,...,1000 |
| 2 | 360 | 360 | 360 | 360 | 100,200,...,1000 |
| 3 | 399 | 399 | 384 | 399 | 100 only |
| 6 | 400 | Not evaluated | Not evaluated | Not evaluated | Exact certificate only |

The denominator is 400 graph pairs. PPGN++ and G²N² each have a complete
400-pair root control; native ILG has a complete 400-pair depth-one control.
Later cohorts follow the first sufficient exact depth: 89 external depth-one
pairs, DR380 at depth two and 39 CFI pairs at depth three. No neural pass is
imputed from the exact oracle. This is cumulative assigned-depth coverage,
not every pair evaluated at every depth or a test that neural separations
persist at later depths.

There are 13,810 lower-depth cells across 80 model/depth/seed groups, plus
117 depth-three cells: **13,927 evaluations**. Every cell has a valid own
control. G²N²'s 15 depth-three nonseparations remain in the results.

## Configuration and reproduction

All headline runs are **untrained**: width 16, five layers, 16 output
coordinates, FP64, sin(5x), 32 main comparisons and 32 own-control comparisons.
Each cell independently evaluates 128 graph inputs. They use the official
stored BREC cohorts and decision convention, not the canonical training recipe.
The statistic is meanᵀ pinv(sample covariance) mean, without a sample-count
factor. A pass requires finite main and control statistics, main > 72.34,
own < 72.34 and failure of the isclose test (atol 1e-6, rtol 1e-5).
Singular covariance has no replacement rule or added ridge.

| Setting | Native ILG | PPGN++ / G²N² |
| --- | --- | --- |
| Hidden normalization | None | LayerNorm |
| Output normalization | Parameter-free LayerNorm, epsilon 1e-5 | None |
| Initialization through depth 2 | Reference order 1024 | Unscaled |
| Initialization at depth 3 | Unscaled | Unscaled |
| Graph input | Selected final graph only | Selected graph only |
| Lower-depth executor | Sine-factorized dense products, ordinary sums | Dense model forward |
| Depth-three executor | Exact Fourier compression, sine factorization | Exact Fourier compression |

Lower-depth runs used V100 32 GiB / PyTorch 2.5.1+cu124. Depth-three external
models used A800 80 GB / PyTorch 2.12.1+cu130; native used V100 for 37 pairs
and A800 for 345 and 352. NumPy is 2.4.6 and NetworkX is 3.6.1. These runtimes
and reduction orders need not agree bitwise. Each run preserves its own
source/configuration binding; later code commits do not update old evidence.

Configuration development used BREC. In particular, the final unscaled
native depth-three result is a complete 39-pair rerun after the scaled profile
separated 37 pairs; it is not a replacement of two individual records. The
cumulative native score includes depth-specific initialization. No seeds are
selected or mixed within a reported depth-specific configuration.

Reproduction instructions:

- [Lower-depth runner and fixed cohorts](UNTRAINED_LOWER_DEPTH_20260912.md).
- [Final native depth-three configuration and command](NATIVE_UNSCALED_R3_FINAL_20260914.md).
- [External depth-three evidence and complete bindings](../publication/evidence/completed_r3_backbones_20260914/README.md).
- [CPU score audit](../experiments/neural/audit_completed_evidence.py): run
  `python -m experiments.neural.audit_completed_evidence` from the code root.
  It checks all 13,810 lower-depth decisions and 80 groups and independently recomputes all
  117 depth-three decisions from their retained FP64 embeddings. The
  [audit receipt](../publication/evidence/completed_brec_audit_v1.json) hashes
  its inputs. Original CUDA scores remain the reported experimental results.

## Retention and optional checkpoints

All 117 depth-three main/control embedding pairs, complete configurations,
runtime/source/data bindings and original artifact hashes are retained in Git.
Original depth-three checkpoints and receipts are also archived locally.

For lower depths, the original Git record was an aggregate supervisor summary.
The final supervisor logs retain 13,802 per-cell main/control scores; eight
pilot cells are available in the verified local raw archive. Together they
recover all 13,810 cells. The 4,014 overlapping log/raw entries match exactly,
and all 80 groups match the final summary. The recovered
[per-cell evidence](../publication/evidence/completed_r3_backbones_20260914/lower_depth_all_cells.json)
retains source hashes, configurations, scores and the evidence type of each cell.

The local raw archive covers 4,022 lower-depth cells, with all result hashes
and 12,066 associated artifact hashes verified. Raw embeddings/checkpoints/cohort receipts for the remaining 9,788
cells have not been located locally. The final shutdown receipt identifies a
complete persistent AutoDL backup with manifest SHA-256
`a512a1fe38cba4352a2c29dfc4d3d13388ef11490a2d034dbd9528e70f87db95`.
The backup was accessible again on September 20, and its manifest checksum
matched exactly: 69,298 listed files, about 3.54 GB including the manifest.
The download was stopped after the author confirmed that checkpoint retention
is optional. No existing local or remote checkpoints were deleted.

All runtime Python source files in the recorded lower-depth and depth-three
manifests match the working Git source; the only absent entry is a macOS
AppleDouble metadata sidecar, not imported Python code. Fifteen existing runner
tests pass, including full-run/shard seed identity, resumed-cell behavior,
all 128 independent forwards, and own-control assignment. Reproduction should
use the recorded data hashes, seed-stream policy, configuration and software
versions; changing the runtime or device need not preserve floating-point
values bitwise. This source/runner check is not a fresh full GPU rerun.

Score-level evidence is complete. Rescoring every lower-depth embedding without
rerunning inference would still require the optional raw archive; we do not
claim those 9,788 raw cells are already included in the local release. The
September 19 JSON export retains its historical archive-status fields.

The manuscript locations are Section 6/Table 1 and
`sections/neural-protocol.tex`, `sections/brec-category-protocol.tex`, and
`sections/brec-results-detailed.tex`. The files in `publication/tables/` are
explicitly labeled historical pilot exports and must not replace the manuscript
tables.
