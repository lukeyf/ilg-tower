# Paper results

| Cumulative line depth | Exact 3-WL | PPGN++ | G²N² | Native ILG |
|---:|---:|---:|---:|---:|
| 0 | 270 | 270 | 270 | — |
| 1 | 359 | 359 | 359 | 359 |
| 2 | 360 | 360 | 360 | 360 |
| 3 | 399 | 399 | 384 | 399 |
| 6 | 400 | — | — | — |

Counts use 400 BREC pairs. Neural experiments use ten seeds through depth two and
seed 100 at depth three. Every recorded cell has a valid own control. Later
cohorts use the first sufficient exact depth; no untested neural pass is imputed.

- `completed_r3_backbones_20260914/`: all lower-depth scores and the two external
  backbones' complete depth-three scores/embeddings.
- `native_ilg_unscaled_r3_20260914/results.json`: complete native depth-three
  results and embeddings under unscaled initialization.
- `native_ilg_scaled_r3_20260913/summary.json`: the superseded native depth-three
  run with reference-order scaling, which separates 37 of the 39 pairs (not 337
  or 340). It is retained to disclose that configuration choice and is not part
  of the reported counts. Through depth two every native carrier has at most 945
  vertices, below the reference order 1024, so scaling leaves those initial
  weights unchanged.
- `root_numerical_ablation_v1/`: trained root controls comparing activation
  and precision, including the PPGN reproduction and five-pair factorial study.
- `brec_min_depth_schedule_v1.json`: the 400-pair exact-depth assignment. It and
  `results/brec_min_depth_ledger.json` record each pair's bounds and the content
  hashes of the per-pair exact records; `python -m experiments.brec.run_certificates`
  regenerates those records, which are not included here.
- `brec_pair354_*.json`: the depth-five/six certificate and its inputs. Their
  source lists also hash proof notes and a sanitizing script that are not
  distributed; the proofs appear in the paper appendix, and no validator reads
  those paths.
- `brec_cfi_backbone_manifest_v2.json`: BREC-to-CFI coordinate maps.
- `brec_growth_v1.json`: BREC graph sizes and resource counts.
- `cfi_k4_depth_two_v1.json`: the 28-vertex CFI construction, exact nonseparation
  through depth one, separation at depth two, and root 4-WL separation.
- `synthetic_cost_v1.json`: measured elapsed time on CPU and peak process memory across
  24 settings, five graph seeds, four methods and five repetitions, with all
  2,400 runs completed. Raw repetitions and host-load diagnostics are retained.
  Both FWL dimensions use the same batched sorted-multiset implementation.
  No per-process memory cap or time limit is imposed.

The neural records include configurations, original runtime versions and data
identity. All 117 depth-three embedding pairs are retained. Lower-depth records
contain every score but not every embedding; rerunning the seed-based models
regenerates them. Checkpoints are not required for these untrained experiments.
Floating-point scores can vary across hardware and library versions. At depth
three, G²N² embeddings of relabeled copies of one graph lie up to 3.0 from their
mean (embedding norm about 1.7), compared with below 1e-4 for PPGN++ and native
ILG. Every G²N² nonseparation shows this spread.

[Reproduction commands](../../experiments/README.md) cover evaluation, CPU result
checks, category summaries and cost measurements.
