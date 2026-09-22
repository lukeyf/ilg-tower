# Expressivity and computational cost

Measure elapsed time and peak process memory for root WL and line refinement:

```sh
python -m experiments.complexity_tradeoff.benchmark_synthetic_cost --cpu-model 'YOUR CPU' --output runs/cost/synthetic_cost.json
python -m experiments.complexity_tradeoff.plot_synthetic_cost --input runs/cost/synthetic_cost.json
```

The measurement grid has 24 settings and five graph seeds, comparing root
3-WL/4-WL and line depths 1–2. Each graph/method has five independent
fresh-process repetitions (`--repetitions 5`), giving 2,400 measurements.
Each fresh process performs indexing, line
construction, initialization and one exact refinement round on a graph and a
relabelled copy. The runner records seconds, whole-process peak RSS, construction
and refinement time. It resumes its saved output. The published run uses no
memory cap or time limit. Ranges were selected in preliminary feasibility pilots,
then fixed for the full experiment; every setting includes all four methods and five seeds.
The three experiments vary order 16–64 at mean degree four, mean degree 2–6 at
order 24, and degree variance 0, 1, 4, 9 at order 32 and mean degree four.
Root 3-WL and ILG use 2-FWL; root 4-WL uses 3-FWL. Both dimensions share
batched atomic initialization, sorted-multiset refinement and the same workspace
policy (`refinement_backend="shared-multiset"`). The separate production pair
counting optimization is not used for these comparisons.
Graph order is shuffled between repetitions and method order is rotated.
All raw repetitions, worker CPU/wall time, page faults, context switches, and
host CPU, memory and swapping diagnostics are saved. Plotting takes the median
within each graph before reporting medians and percentile bands across graph seeds.

Recorded measurements are in `publication/evidence/synthetic_cost_v1.json` and
the paper figure is `publication/figures/synthetic_cost.pdf`. These are measured
refinement costs for the included implementations, not full separation searches.
The appendix's separate pair comparisons run until separation, including a
Steiner incidence pair and its complement, showing how added edges affect cost
at fixed root order.

Reproduce the larger structural study in the appendix with:

```sh
python -m experiments.complexity_tradeoff.synthetic_growth
python -m experiments.complexity_tradeoff.plot_synthetic_growth --input runs/cost/synthetic_growth.json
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

All timings use the same refinement implementation across FWL dimensions. These
cases demonstrate tradeoffs, not a universal speed ranking. Persistent color-table size, transient
workspace and process memory are distinct quantities.

Saved timings are in `publication/evidence/{sts_local_cost,adverse_local_cost}_v1.json`.

Reproduce the appendix's exact small witnesses and BREC size census with:

```sh
python -m experiments.complexity_tradeoff.run_census
```

This requires `.cache/brec/brec_nonGNN.npy`. Its published counts and exact decisions
are in `publication/evidence/complexity_tradeoff_v1.json`.
Runners write new results under `runs/cost/`; `publication/` contains the paper's
recorded results and figures.
