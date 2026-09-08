# Fixed-depth-three capacity audit at 96 GB

No choice of the currently implemented width, layer count or floating-point
precision makes all 400 BREC pairs fit into 96 GB using a complete dense or
orbital pair-state representation. A necessary storage condition already fails
for some graphs when only one channel of one activation is counted. This is a
representation-specific result; it is not an impossibility result for other
exact algorithms or for out-of-core execution.

The reproducible audit is
[`probe_r3_capacity.py`](../experiments/neural/probe_r3_capacity.py), with its
retained [JSON receipt](../publication/evidence/r3_capacity_96gb_v1.json).
It covers all 400 pairs using exact carrier sizes, imports the 118 completed
full-root-group computations, verifies the content digests of the input
certificates, and cross-checks their graph sizes and lifting conditions.
It allocates no graph tensors and makes no measured-training-fit claims.

## Necessary exclusions

GB in this table means 10^9 bytes. Counts are pairs with at least one graph side
whose **single width-h pair activation** exceeds 96,000,000,000 bytes. Gradients,
additional activations, metadata, workspace and CUDA overhead are not counted.
The orbital column is a certified lower bound on the number of excluded pairs;
the dense column uses the exact number of tensor positions.

| Hidden width | FP32: dense excluded | FP32: orbital excluded at least | BF16: dense excluded | BF16: orbital excluded at least |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 35 | 26 | 20 | 16 |
| 2 | 35 | 32 | 35 | 26 |
| 4 | 38 | 34 | 35 | 32 |
| 8 | 59 | 50 | 38 | 34 |
| 16 | 80 | 55 | 59 | 50 |
| 32 | 88 | 55 | 80 | 55 |

The bound is q >= ceil(N^2 / |Aut(G)|), where N = |V(L^3(G))| and q is the number
of pair orbits. Multiplying q by width and element size gives the stored-state
lower bound. The verified line-automorphism lifting conditions permit use of
the full root group. See the derivation and trust boundary in the
[original memory analysis](AUTODL_R3_MEMORY_BOUNDARY.md).

For pair 363, one graph alone requires at least 1,220,054,773,616 bytes for one
FP32 channel, or 610,027,386,808 bytes for one BF16 channel. Halving precision
cannot bring this representation close to the available budget. Checkpointing
and sequential branch replay do not remove that one graph's full hidden state.
Fourier execution retains the same scalar degrees of freedom as its orbital
algebra and does not remove this storage obstruction either.

An orbital lower bound below the budget is **not** a fit certificate. For
example, FP32 width 8 excludes at least 50 pairs; another 9 pairs have a lower
bound below the budget and a dense upper bound above it. The remaining 341 have
a dense single-activation upper bound within budget, but their full training
peaks remain unknown. The JSON records these three disjoint classes explicitly.

GPU capacities may be reported in binary units. For 96 GiB = 103,079,215,104
bytes, FP32 width 2 excludes at least 31 orbital pairs instead of 32; FP32
width 16 excludes 78 dense pairs instead of 80. The width-one exclusions and
the impossibility of the complete fixed-r=3 grid are unchanged. Use actual
available bytes with a margin when running the script; do not infer free
capacity from the marketing model name.

## What sacrifices mean for separation

- **Width one with LayerNorm is degenerate.** Normalization over a single
  feature maps every finite input to the learned bias, so normalized interaction
  states lose their structural signal. Initialization readouts can still carry
  atomic size/edge counts. This is not a sound separation-preserving fallback;
  disabling LayerNorm changes the numerical problem and still leaves the
  storage exclusions above.
- **Smaller widths require empirical validation.** There is no evidence here
  that width 2, 4 or 8 preserves a particular trained BREC score. The theorem
  about sufficient expressivity does not guarantee success at a fixed small
  hidden width or after optimization.
- **Fewer neural layers may remove distinctions.** Existing exact certificates
  show four interaction layers of the present PPGN++/G2N2 encoders have a
  depth-one ceiling of at most 355 pairs, while stable refinement covers 359.
  The witness pairs are 275, 280, 282 and 298. These are depth-one obstructions,
  not a depth-three score forecast. Layer reductions also cannot repair the
  single-activation storage obstruction.
- **BF16 is a numerical experiment.** The table only assumes two bytes per
  feature in one tensor. It asserts neither BF16 support in every backend nor
  preserved BREC distinctions. Compare saved-weight embeddings and reliability
  decisions against FP32/FP64 before using mixed-precision scores.
- **Exact recomputation and class compression target the implementation.**
  Branch replay can reduce concurrent activations; finite-round class
  compression could avoid the complete orbital state while preserving model
  equations. Neither is demonstrated here to make every pair fit. In
  particular, constructing transitions on the largest carriers without
  enumerating their pair spaces remains an open engineering problem.

## Reproduce

No Torch, NetworkX or dataset download is needed for the receipt-based census:

```sh
python -m experiments.neural.probe_r3_capacity --budget-bytes 96000000000
```

To account for available device memory, substitute the byte budget after
reserving a margin and choose a different output path so the retained 96 GB
receipt remains intact. The script validates the input content digests and
records source and input hashes in each output. It finishes in under one second
on the development machine.

The targeted tests cover integer-boundary behavior, precision byte sizes,
full 400-pair coverage, missing lifting conditions, inconsistent certificates,
the distinction between exclusions and unknown peaks, and the width-one
LayerNorm output/gradient collapse. All eight tests passed locally with Torch
2.12.1; no GPU experiment is claimed by this report.
