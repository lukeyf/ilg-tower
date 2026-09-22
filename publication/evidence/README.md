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
- `root_numerical_ablation_v1/`: trained root controls comparing activation
  and precision, including the PPGN reproduction and five-pair factorial study.
- `brec_min_depth_schedule_v1.json`: the 400-pair exact-depth assignment.
- `brec_pair354_*.json`: the depth-five/six certificate and its inputs.
- `brec_cfi_backbone_manifest_v2.json`: BREC-to-CFI coordinate maps.
- `brec_growth_v1.json`, `complexity_tradeoff_v1.json`: structural size/resource counts.
- `synthetic_growth_v1.json`: 70 controlled settings with 20 graph seeds each,
  including root graph6 records, exact counts through line depth three, and complements.
- `synthetic_cost_v1.json`: measured elapsed time on CPU and peak process memory across
  24 settings, five graph seeds, four methods and five repetitions, with all
  2,400 runs completed. Raw repetitions and host-load diagnostics are retained.
  Both FWL dimensions use the same batched sorted-multiset implementation.
  No per-process memory cap or time limit is imposed.
- `sts_local_cost_v1.json`, `adverse_local_cost_v1.json`: CPU timings and memory.

The neural records include configurations, original runtime versions and data
identity. All 117 depth-three embedding pairs are retained. Lower-depth records
contain every score but not every embedding; rerunning the seed-based models
regenerates them. Checkpoints are not required for these untrained experiments.
Floating-point scores can vary across hardware and library versions.

[Reproduction commands](../../experiments/README.md) cover evaluation, CPU result
checks, category summaries and cost measurements.
