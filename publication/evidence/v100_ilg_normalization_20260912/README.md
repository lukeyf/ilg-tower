# V100 ILG-3-GNN normalization and reduction study, 2026-09-12

Why the joint-message ILG-3-GNN missed BREC pairs it should separate, what fixed it, and the runners and trial
records behind that conclusion. Everything here was produced on the AutoDL Tesla V100 32 GB instance
(`region-46.seetacloud.com:12357`) against the canonical BREC protocol replica in `brec-canonical/` on that host.

## The finding

The misses were a numerical artefact of the execution path, not a lack of expressive power. On a 945-vertex
carrier, two stored relabelings of the *same* graph produced embeddings that differed by 87% of the largest
output coordinate, so the genuine difference between the two graphs drowned in relabeling noise and Hotelling's
T² stayed under the 72.34 threshold.

Untrained, pair 373, 945-vertex carrier, FP64, identical weights, forward only:

| Reduction path | Drift between copies of one graph | Same-graph cosine | Seconds per graph |
|---|---:|---:|---:|
| Sine-factorized matrix products (all canonical runs) | 1.042 = 87% of the largest coordinate | 0.879162 | 0.27 |
| Tiled recurrence, ordinary sums | 0.076 = 8.1% | 0.999963 | 11.61 |
| Tiled recurrence, value-sorted sums | **0.0, bit-identical** | 1.000000 | 39.12 |

The cross-graph gap was 1.27, so on the matrix-product path the same-graph noise was 82% of the real signal.

Hidden normalization turned out to be the amplifier. Drift on the same carrier, by configuration:

| Configuration | Matrix-product path | Tiled path |
|---|---:|---:|
| Hidden LayerNorm, no output LayerNorm (original) | 87% | 8.1% |
| **No hidden LayerNorm** | **14%** | **0.47%** |
| Output LayerNorm only | 79% | 8.5% |
| No hidden LayerNorm + output LayerNorm | 13% | 0.44% |

## Trained confirmation

Three four-vertex pairs that separated on **no** seed under the original profile, retrained for 10 epochs with
early stopping off, seed 100, threshold 72.34 (`results/norm-arms-10ep/`):

| Arm | Pair | Epoch 1 | Epoch 2 | Epoch 5 | Epoch 10 | Original run, epoch 10 | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| no hidden LN + output LN | 372 | 696 | 2,428 | 3,725 | **6,213** | 21.6 | pass |
| no hidden LN + output LN | 373 | 5,558 | 14,222 | 45,862 | **89,400** | 135 | pass |
| no hidden LN + output LN | 375 | 183 | 3,195 | 28,810 | **2,032** | 3.18 | pass |
| no hidden LN only | 372 | 19,140 | 2,710 | 3,706 | **1,679** | 21.6 | pass |

Reliability T² stayed at or below 1.42 throughout. The `output-ln` arm (hidden LayerNorm kept) was cancelled
before starting, so that axis is not isolated experimentally; the drift table above is the evidence for it.

`results/pilot-ilg-40ep/` holds the matching baseline: the same pairs under the original profile, trained to 40
epochs with early stopping off, whose T² wandered without trend (pair 373 went 118 → 35 → 23 → 135 over epochs
1, 2, 5, 10) and never settled above the threshold. That run was paused at epoch ~15 once the arms answered the
question.

## Cost of exactness

Value-sorted sums remove the drift completely but forbid the identity the fast path depends on:

    sum_g sin(w(u_g + a_gj + b_ig)) = [sin(wP) @ cos(wA) + cos(wP) @ sin(wA)]_ij

Sorting needs the individual summands, so the N³ messages must be materialized and sorted instead of collapsing
into two matrix products. Measured above: giving up the matrix products costs 43×, and the sort adds 3.4× more.
Removing the hidden LayerNorm recovers most of the invariance on the fast path at 1/145 of the cost.

## A statistic degeneracy worth knowing

With exactly invariant execution, a cell whose 32 relabeled difference vectors are bit-identical has an exactly
zero covariance, and BREC's `T² = mean(D)ᵀ pinv(cov(D)) mean(D)` returns **0** rather than diverging, recording a
clean separation as a failure. Observed on pair 32, seed 600 of the sorted-reduction run: mean difference norm
4.85, covariance 0, T² 0, marked not separated, while seeds 500 and 700 had covariances of 4.8e-31 and 1.0e-30
and T² of 7.2e28 and 9.3e26. The documented remedy is BREC's covariance ridge (`S + 1e-7·I`, which the ilg-wl
protocol enables) or an explicit rule that zero covariance with a nonzero mean difference counts as separated.

## What is here

- `scripts/` — the cell harness (`brec_canonical_ilg.py`, with `--epochs`, `--no-early-stop`, `--eval-epochs`,
  `--hidden-norm` and `--output-layernorm`), its exact batched executor (`jointilg3_batched.py`), the queue
  runners (`run_ilg_queue.py` original profile, `run_ilg10_queue.py` revised profile, staged but never launched),
  the two trial launchers (`run_pilot_40ep.sh`, `run_norm_arms.sh`), the reduction probe
  (`stable_sum_probe.py`), and the status readers used for reporting.
- `results/norm-arms-10ep/` — the four completed arm cells: per-cell records and logs with the T² readings.
- `results/pilot-ilg-40ep/` — the paused 40-epoch baseline cells, readings through epoch 10.
- `results/validate-ilg/norm-arms/` — smoke checks showing the new switches leave the canonical defaults
  bit-identical to the pre-existing pair-0 seed-100 record.
- `results/ilg-queue.log` — the original-profile queue log, ending in its STOPPED marker at 3,270 of 4,010 cells.
- `pages/` — the live run-sheet and T²-curve pages with their last pushed data.

## Provenance and what is not here

The original-profile run reached 3,270 of 4,010 cells before being stopped: four-vertex 58/78, pair 380 at r = 2
2/10, no reliability failures. Its full per-cell records stay on the V100 under
`results/canonical-ilg-sin5x-fp64/`.

A separate session's rerun (`/root/autodl-tmp/ilg-three-change-20260912`, sorted reductions, same revised
normalization) was still in flight at the time of writing, at 2,143 of 4,010 cells with no reliability failures,
and none of its records are included here. Its measured cost curve ran from 3.6 s per epoch at carrier order 11
to 949 s at order 225, with each cell's two T² evaluations adding about half an epoch, and a probe at 945
vertices measuring 846 s per epoch. 99.8% of its cells stopped early, median 1 epoch; only provably
inseparable pairs reached the 20-epoch cap.

No credentials are included. The scripts expect an SSH key at `~/.ssh/ilg_autodl_20260908` and the harness paths
under `/root/autodl-tmp/brec-canonical` on the rental.
