# Expressivity and computational cost

```sh
python -m experiments.complexity_tradeoff.run_all --cpu 'YOUR CPU' --ram-bytes YOUR_RAM_BYTES
```

The run writes `runs/cost/` and compares three ways of increasing expressivity:
root tuple arity (k-FWL), replacement arity ((2,t)-FWL), and line depth with 2-FWL
(the paper's 3-WL convention). It includes:

- Opposing exact witnesses for one-step ILG and (2,2)-FWL: STS(13) incidence
  graphs and parity graphs over K5. The latter's (2,3) result is a five-clique
  counting argument, not a general (2,3)-FWL execution.
- Stored-state and direct per-round operation counts for small witnesses and
  graph families, plus an analytic BREC size census.
- Measured CPU time and whole-process peak memory on STS(13), its dense
  complement, and BREC333. These include examples favoring either approach.

Each timing uses a fresh child process, one numerical-library thread, one warmup
and three relabeling replicates. All methods receive the same relabelings.
Isomorphic controls run separately. Timed work includes indexing, initialization,
refinement, decisions and line construction; imports and witness generation are
excluded. Peak RSS includes the interpreter and transient workspace.

Different implementations use different exact kernels. These cases demonstrate
tradeoffs, not a universal speed ranking. Persistent color-table size, transient
workspace and process memory are distinct quantities.

Individual entrypoints are `run_feng22_witnesses`, `run_census`,
`benchmark_sts_cost`, and `benchmark_adverse_cost`. The recorded paper results are
in `publication/evidence/{feng22_incomparability,complexity_tradeoff,sts_local_cost,adverse_local_cost}_v1.json`.
BREC333 and the census require `.cache/brec/brec_nonGNN.npy`.

Render the line-depth versus WL-dimension figure from saved evidence with:

```sh
python -m experiments.complexity_tradeoff.plot_line_depth_tradeoffs
```

The figure uses BREC graphs with fixed vertex and edge counts to show degree
variation and representation growth, and the measured Steiner/complement
timings to show costs at successful separating depths. It writes PDF and PNG
files to `publication/figures/`. The count panels do not represent measured
runtime or equal expressive power at equally numbered parameter steps.
