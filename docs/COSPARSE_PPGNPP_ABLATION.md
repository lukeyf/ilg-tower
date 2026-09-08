# CoSp-PPGN++ with the paper neighborhoods

`cospppgnpp` is a controlled ablation of this repository's PPGN++, labeled
**CoSp-PPGN++ (paper neighborhoods)**. It implements the contraction and
component readout described in
[Co-Sparsify, version 1](https://arxiv.org/html/2511.12838v1), Sections 4.3–4.4.
It is not an official BREC implementation or a reproduction of unpublished
Co-Sparsify scores. The existing `ppgnpp` and `g2n2` defaults are unchanged.

For each connected component of the **current carrier** (the root at depth
zero, or the selected iterated line graph), off-diagonal targets initially
receive both endpoint pivots, `A_uu B_uv + A_uv B_vv`. Each biconnected block
of size at least three replaces its off-diagonal entries by the ordinary
block product. Diagonal targets sum `A_ut B_tu` over the entire component,
including vertices outside the target's biconnected blocks. This equals the
paper neighborhood sum; bridges do not add block interiors. No cubic triple
array is built. The topology census and independent NumPy reference are in
`experiments/neural/cosparsify_topology_audit.py`.

Each component uses the same PPGN++ layers and learned head; their output
vectors are summed. Thus the chosen outer component map is the identity.
Layer count, width, normalization, all-layer readout and parameter keys match
the existing PPGN++ configuration. This finite readout is not asserted to
attain every distinction of the paper's expressive family. An isolate uses
the shared singleton encoder. The empty carrier returns the empty sum: a
zero embedding with zero parameter derivatives. No pair between different
components is supplied to a neural layer.

A connected biconnected carrier delegates to the original dense product,
including its operation order and memory guard. With identical parameters,
its outputs and parameter gradients are identical to PPGN++'s. All other
carriers use quadratic endpoint work and block matrix products. The code
currently supports **dense backends only** and explicitly rejects orbital
or Fourier execution for this ablation. Component and block preprocessing
is included in runner preparation/access times. CPU metadata and product
workspace guards remain active; estimates are not measured process-wide
allocation bounds. CUDA runs retain the configured allocator cap.

Example controlled BREC command (not run as part of implementation):

```sh
PYTHONPATH=src python -m experiments.neural.train_brec \
  --backbones ppgnpp cospppgnpp --backend dense \
  --depths 0 1 --seeds 100 --hidden-dim 32 --layers 4 \
  --device cuda:0 --dtype float32 \
  --output-dir results/cosparse-controlled
```

Example same-pair cost probe:

```sh
PYTHONPATH=src python -m experiments.neural.benchmark_backbones \
  --backbones ppgnpp cospppgnpp --backends dense \
  --pair-indices 17 110 220 --depths 0 1 \
  --hidden-dim 32 --layers 4 --device cuda:0 --dtype float32 \
  --output results/cosparse-controlled-cost.json
```

These commands use matched model seeds and identical parameter shapes.
Reporting must retain the ablation name and its own observed outcomes;
mathematical equality is not a copied timing or benchmark score. The retained
BREC topology census predicts no within-component sparsification benefit
from depth two onward: the active components are already biconnected.

Training, cost and checkpoint manifests bind `cosparsify.py` for this variant.
The float64 saved-weight auditor additionally requires this source to match.
The auditor continues to require the original runner hash, so checkpoints
from before backbone registration must be replayed from their pinned source
checkout; this change does not relax historical identity checks.

Validation uses independent literal neighborhoods, asymmetric random
operands and gradients, shared per-component readouts, trees, multiple
blocks, disconnected graphs, isolates, empty graphs, random topology checks,
single-block equality through line depths zero to three, and tiny synthetic
training/cost/checkpoint replay. These tests are not BREC measurements.
