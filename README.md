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
| `configs/` | Exact-test settings and the per-pair BREC evaluation depths |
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
commands, resumable runs and per-model settings. The repository contains the
runners only; every result is regenerated into `runs/`.

- **Exact 3-WL depths.** `experiments.brec.run_certificates` computes the first
  separating line depth of each BREC pair and the pair-354 depth-five and depth-six
  certificates.
- **Neural BREC evaluation.** `experiments.neural.run_paper` evaluates untrained
  PPGN++, G²N² and native ILG (width 16, five layers, FP64, sin(5x)) at the depths
  in `configs/brec_min_depth_schedule.json`, using ten seeds through depth two and
  seed 100 at depth three. Every pair is checked against its own isomorphic
  control using the BREC decision rule. These runs encode the final graph alone.
- **Root numerical ablation.** The trained root-graph controls use the harnesses in
  `experiments/root_ablation/`.
- **Cost comparison.** `experiments.complexity_tradeoff` measures CPU time and peak
  process memory for root 3-WL and 4-WL and line depths one and two on controlled
  graph families. See [the cost commands](experiments/complexity_tradeoff/README.md).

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
