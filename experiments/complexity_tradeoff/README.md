# Computational cost

Reproduce the paper's CPU time and peak process memory comparison:

```sh
python -m experiments.complexity_tradeoff.benchmark_synthetic_cost --cpu-model 'YOUR CPU' --output runs/cost/synthetic_cost.json
python -m experiments.complexity_tradeoff.plot_synthetic_cost --input runs/cost/synthetic_cost.json
```

The fixed grid has 24 settings and five graph seeds. Each graph is evaluated by
root 3-WL, root 4-WL, and ILG at depths one and two, with five independent
process repetitions per method. All 2,400 runs are retained.

| Property varied | Settings | Graph families |
| --- | --- | --- |
| Vertex count | 16, 24, 32, 48, 64; mean degree 4 | Random regular, uniform fixed-edge |
| Mean degree | 2, 3, 4, 5, 6; 24 vertices | Random regular, uniform fixed-edge |
| Degree variance | 0, 1, 4, 9; 32 vertices, mean degree 4 | Two equal degree classes |

Two-degree graphs use Havel–Hakimi followed by degree-preserving swaps.
Disconnected graphs are retained. The ranges are fixed for the complete study.

Each measurement includes indexing, line construction, initialization, and one
exact refinement round on a graph and a relabelled copy. Graph generation,
imports, and relabelling are excluded from elapsed time. Peak RSS includes the
whole process. Root 3-WL and ILG use 2-FWL; root 4-WL uses 3-FWL. Both dimensions
share batched initialization, sorted-multiset refinement, and the same workspace
policy. Runs are sequential with one numerical-library thread; graph order is
shuffled and method order rotated between repetitions. No memory or time cap is
imposed. Repeat a command to resume completed measurements.

The plot takes the median of the five repetitions for each graph, then shows
medians and percentile bands across graph seeds. Raw repetitions and host-load
diagnostics are saved in `publication/evidence/synthetic_cost_v1.json`; Figure 4
is `publication/figures/synthetic_cost.pdf`. These are costs of one refinement
round, including preparation, rather than complete separation searches.

The graph theory appendix's depth-two CFI witness is reproduced separately:

```sh
python -m experiments.complexity_tradeoff.reproduce_depth_two_witness
```

This checks root 4-WL separation, stable 3-WL nonseparation at depths zero and
one, and 3-WL separation at depth two by two exact pair-refinement routes.
The graph edges and decisions are in `publication/evidence/cfi_k4_depth_two_v1.json`.
