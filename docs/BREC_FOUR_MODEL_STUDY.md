# Four-model BREC depth study

The main experimental question is whether applying the same line adapter
improves the realized BREC expressivity of several representative higher-order
GNNs. Use fixed depths **0, 1, 2, 3 for every declared pair**, and preserve
the 400 original pair identities. Do not replace fixed depth by a pair's
certified minimum depth.

| Main label | Runner name | What it represents | Supported execution |
|---|---|---|---|
| ILG-PPGN++ | `ppgnpp` | Matrix-product pair network | Dense, orbital, Fourier |
| ILG-G²N² | `g2n2` | Matrix/vertex grammar network | Dense, orbital, Fourier |
| ILG-CoSp-PPGN++ | `cospppgnpp` | Co-Sparsify paper neighborhoods in PPGN++ | Dense, component/block contractions |
| ILG^r-3-GNN | `jointilg3` | Iterated companion joint-message architecture, k=3 | Dense, bounded joint-message tiles |

Co-Sparsify explicitly proposes full 2-FWL expressivity, corresponding to
the paper's 3-WL convention. It belongs in the representative comparison.
Our instantiation is labeled **CoSp-PPGN++ (paper neighborhoods)** because
the inspected release has no functional BREC runner and its neighborhood
transform differs from the paper. See the [source and topology audit](CO_SPARSIFY_AUDIT_2026-09-08.md)
and [implementation protocol](COSPARSE_PPGNPP_ABLATION.md).

For the companion extension, distinguish the carrier encoder `J_k` from
the original whole-graph ILG-k-GNN: the previous model's top branch is
`J_k(L(G))`, while the new top branch is `J_k(L^r(G))`. Calling the old
whole-graph transformation again would accidentally shift depth to `r+1`.
The main study uses k=3. Generic k notation does not assert an additional
endpoint-compression theorem beyond the proved k=3 case.

The primary comparison is **within each model across line depths**. Use
common width, layer count, output dimension, atomic input information,
normalization, optimizer budget, paired seeds and RPC protocol. Keep all
these choices fixed across a model's depths. Equal width is not equal
parameter count across different architectures; retain parameter and cost
measurements and label any parameter-matched follow-up separately.

The new joint-message row is a trained BREC instantiation. Its default
ReLU, four layers and all-layer readout are not the old untrained five-layer
sine experiment. The historical 359 result must not be copied into this
row. Neither the stable exact reference nor an unmeasured theoretical
capacity is a learned score. Four layers already impose additional
[finite-round obstructions](DEPTH1_FOUR_LAYER_CEILING.md) for the current
PPGN++ and G²N² models; layer sweeps are separate configurations.

The [joint-message implementation](JOINT_ILG3_IMPLEMENTATION.md) documents
the exact factorization, checkpointed tiles, parameter count and tests.
For a bounded first smoke test with all four models, use:

```sh
PYTHONPATH=src python -m experiments.neural.train_brec \
  --backbones ppgnpp g2n2 cospppgnpp jointilg3 --backend dense \
  --pair-indices 0 17 110 220 --depths 0 1 --seeds 100 \
  --hidden-dim 32 --layers 4 --dtype float32 --device cuda:0 \
  --output-dir results/brec-four-model-smoke
```

This retains the canonical per-cell training schedule, but its selected
pairs and single seed cannot produce a full category or benchmark mean.
For the declared complete grid omit the pair/seed restrictions and use
`--depths 0 1 2 3`; retain every resource refusal. Matrix backbones may use
their exact compressed executor in separately identified runs, with
executor parity and identical model parameters checked on feasible cases.

The main results table uses Basic; Regular's Simple/SR/4VC/DR subgroups;
Extension; CFI's 1-WL/3-WL/4-WL subgroups; Total; and adjacent-depth
gained/lost pairs. The appendix expands all twelve subcategories. See
[category reporting](BREC_CATEGORY_REPORTING.md) for source-checked table
generation, complete-cohort score requirements, and explicit handling of
resource limits and reliability failures.

Co-Sparsify's topology census permits interaction savings on 27 root pairs
and seven first-line pairs. From depth two onward all active components
are biconnected, so its within-component contraction is the ordinary product.
This predicts exact matched-weight parity on the connected deep carriers,
not a measured speedup or a copied BREC score. Separately record observed
outcomes and preparation/runtime/memory costs.

The current implementation **does not make all 400 pairs at exactly depth
three feasible within 80 GB**. The [complete-orbital storage census](AUTODL_R3_MEMORY_BOUNDARY.md)
already proves a width-one obstruction on 26 pairs; the dense-only models
have stricter practical coverage. Use measured coverage and explicit resource
cells until a different exact executor is established. Co-Sparsify does not
remove the connected deep-carrier storage boundary. No full BREC score or
completion-time forecast is justified for that unresolved grid.
