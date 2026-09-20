# BREC neural records

`lower_depth_all_cells.json` contains 13,810 cells across 80 model/depth/seed groups.
`lower_depth_10seeds_summary.json` gives their group totals. Both PPGN++ and G²N²
reach 270 → 359 → 360; native ILG reaches 359 → 360. All ten seeds give those counts.

`ppgnpp.json` and `g2n2.json` contain the complete 39-pair depth-three cohort at seed
100, including both main/control embedding arrays. PPGN++ separates 39/39;
G²N² separates 24/39. All own controls pass. Native's 39/39 results are in
[`../native_ilg_unscaled_r3_20260914/results.json`](../native_ilg_unscaled_r3_20260914/results.json).

Every model has width 16, five layers, 16 outputs, FP64 and sin(5x). These are
untrained final-graph evaluations. Native initialization is scaled through depth
two and unscaled at depth three; external initialization is unscaled throughout.
Complete numerical configurations and runtimes are recorded in `bindings`.

The [experiment README](../../../experiments/README.md) provides execution,
resume, evaluation criteria and CPU verification commands.
