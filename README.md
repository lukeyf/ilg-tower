# 3-WL in Depth

Code for **Universal Graph Identification via Iterated Line Graph Transformation**.
The package provides reusable graph encoders and a line graph adapter, exact
Weisfeiler–Leman tests, the paper's BREC and cost experiments, and Lean proofs.

| Directory | Contents |
| --- | --- |
| `src/ilg_tower/` | Exact graph algorithms and reusable Python package |
| `src/ilg_tower/neural/` | Native ILG, PPGN++, G²N², line graph adapter and execution backends |
| `src/ilg_tower/symmetry/` | Symmetry-based preparation for compressed execution |
| `experiments/` | BREC evaluation, exact certificates and computational-cost comparisons |
| `publication/evidence/` | Reported configurations, scores and measurements |
| `lean/` | Formal proofs and their statement-to-paper map |
| `tests/` | Correctness, numerical equivalence and experiment-protocol tests |

## Install

Use Python 3.11 or later; Python 3.12 is recommended. Installation requires
NumPy 2.0 or later, including the population-count operation used by Fourier
preparation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs the package in editable mode with the experiment dependencies.
For CUDA experiments, install the PyTorch build appropriate for the server's
CUDA driver before installing these requirements. Exact tests and small model
examples run on CPU. The largest reported depth-three evaluations used an
80 GB A800; the runners expose memory limits and block sizes.

For only the graph algorithms, use `pip install .`; for neural models, use
`pip install '.[neural]'`. Neural execution requires PyTorch 2.4 or later.

## Use the adapter

```python
from ilg_tower import index_graph
from ilg_tower.neural import PPGNPlusPlusEncoder, UniversalLineAdapter, build_line_backend

graph = index_graph([(0, 1), (1, 2), (2, 0)], nodes=range(3))
root = build_line_backend(graph, depth=0, kind="dense")
top = build_line_backend(graph, depth=2, kind="dense")
model = UniversalLineAdapter(PPGNPlusPlusEncoder(), depth=2, mode="general")
embedding = model(graph, top, root_backend=root)
embedding.square().sum().backward()
```

The same adapter accepts `G2N2Encoder` or `JointILG3Encoder`, or another
encoder returning a graph vector from a prepared backend. General mode
concatenates root and final-graph outputs. Connected mode uses the final output
and the original vertex count. Dense execution supports arbitrary finite simple
graphs; compressed execution requires an appropriate verified symmetry action.
The expressivity guarantee concerns the model family, not every parameter setting.

The encoder defaults are generic (width 32, four layers, ReLU). The paper's
configuration (width 16, five layers, 16 outputs, FP64, sin(5x); hidden LayerNorm
for PPGN++ and G²N²; output LayerNorm without hidden normalization for native ILG)
is built by `construct_encoder` and `predict` in
`experiments/neural/run_canonical_fourier.py`. The orbital backend needs the
`orbital` extra (`pip install '.[orbital]'`), which provides pynauty.

## Reproduce the paper

[Experiment instructions](experiments/README.md) give dataset setup, complete
commands, resumable runs and per-model settings. All reported neural evaluations
are untrained, with width 16, five layers, FP64 and sin(5x). Every pair is checked
against its own isomorphic control using the BREC decision rule.
These experiments encode the final graph alone. Native ILG uses reference-order
initialization scaling through depth two, where it leaves the weights unchanged,
and unscaled initialization for the reported depth-three result. The separate
scaled depth-three run separates 37 of the 39 additional pairs. PPGN++ and
G²N² use unscaled initialization at every depth.

| Cumulative line depth | Exact 3-WL | PPGN++ | G²N² | Native ILG |
| --- | ---: | ---: | ---: | ---: |
| 0 | 270 | 270 | 270 | — |
| 1 | 359 | 359 | 359 | 359 |
| 2 | 360 | 360 | 360 | 360 |
| 3 | 399 | 399 | 384 | 399 |

Counts are out of 400 pairs. Lower depths use ten seeds, 100 through 1000 in
steps of 100; depth three uses seed 100. Later rounds evaluate the additional
pairs assigned to that depth, rather than repeating all pairs. The remaining
pair has an exact depth-six certificate; no neural depth-six result is reported.

The cost comparison measures elapsed time on CPU and peak process memory across
controlled graph families. Its 2,400 runs compare root 3-WL and 4-WL with line
depths one and two, using the same refinement kernels. See
[the cost commands](experiments/complexity_tradeoff/README.md).

## Verify

```sh
python -m pip install -e '.[dev]'
python -m pytest
cd lean
lake exe cache get
lake build --wfail
```

[Lean documentation](lean/README.md) maps the checked theory and complexity
results to the paper. Published background results are explicit hypotheses;
line-history coding, hard-prefix construction, strictness, and the cost
consequences are checked deductions. Endpoint sufficiency and high-degree
identification have no external graph-theoretic premises. The formalization
does not verify floating-point execution or the success of an individual model.
