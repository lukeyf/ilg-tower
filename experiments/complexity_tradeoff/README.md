# Expressivity and computational cost

Compare increasing root WL dimension with increasing line depth using:

```sh
python -m experiments.complexity_tradeoff.synthetic_growth
python -m experiments.complexity_tradeoff.plot_synthetic_growth
```

The fixed grid contains 70 settings and 20 seeds each. It varies graph order,
mean degree and degree variance using random regular graphs, uniform fixed-edge
graphs, and graphs with two prescribed degree classes. All 1,400 records and
their complements are retained in `publication/evidence/synthetic_growth_v1.json`.
The figure in `publication/figures/synthetic_growth.pdf` shows exact stored-color
and replacement-tuple counts, not measured runtime or separation. The root
comparison implements the paper's k-WL convention as (k-1)-FWL.

The plot defaults to order 128 and mean degree eight for the variance panel.
Use `--reference-order 64` or `256`, and `--mean-degree 4` or `8`, to display
the other saved settings. Bands show the 10th–90th percentiles over graph seeds.

Reproduce the appendix's CPU timings and whole-process memory measurements with:

```sh
python -m experiments.complexity_tradeoff.benchmark_sts_cost --cpu 'YOUR CPU' --ram-bytes YOUR_RAM_BYTES
python -m experiments.complexity_tradeoff.benchmark_adverse_cost --cpu 'YOUR CPU' --ram-bytes YOUR_RAM_BYTES
```

Each timing uses a fresh child process, one numerical-library thread, one warmup
and three relabeling replicates. All methods receive the same relabelings.
Isomorphic controls run separately. Timed work includes indexing, initialization,
refinement, decisions and line construction; imports and witness generation are
excluded. Peak RSS includes the interpreter and transient workspace.

Different implementations use different exact kernels. These cases demonstrate
tradeoffs, not a universal speed ranking. Persistent color-table size, transient
workspace and process memory are distinct quantities.

Saved timings are in `publication/evidence/{sts_local_cost,adverse_local_cost}_v1.json`.
The adverse-cost runner requires `.cache/brec/brec_nonGNN.npy` for BREC333.
