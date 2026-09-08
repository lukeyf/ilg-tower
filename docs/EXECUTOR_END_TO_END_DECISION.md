# End-to-end executor decision

9 September 2026. This is the current decision; earlier executor documents
retain derivations and implementation evidence.

**Do not implement the recursive tile executor.** Its memory advantage is
real, but its complete forward computation is already impractical on the hard
regular BREC carriers. The existing early compression and final reduction are
useful components, not a demonstrated solution for the complete experiment.

## Fixed problem

Execute every pair at line depth r=3 with the selected, unchanged model:
PPGN++, G²N² or joint ILG-3-GNN. The main workload is width 32 and four neural
updates, the current training default; earlier five-update profiles are a
separate workload. Preserve the chosen activation, normalization, readout,
loss, relabelings and optimizer boundaries. Account for forward, backward,
preparation, host storage and all repetitions. The target device budget is
96 GB; reducing device storage alone does not establish practical training.

## One complete candidate, before implementation

Let N be the number of vertices of L³(G), w the feature width, B a spatial
tile width and Q=ceil(N/B). Use a depth-first evaluator:

1. Keep the exact first-layer class features and structural data. For regular
   roots there are at most eight first-layer classes.
2. Produce any requested second-layer pair tile from the analytic structural
   histogram and those first-layer features. The regular-root query is
   implemented. For other roots, literal replacement enumeration supplies a
   finite exact fallback, with a worse cost; it is not a proposed production
   implementation.
3. Produce a third-layer tile by visiting all Q replacement blocks. For each
   block, generate the two required second-layer tiles, apply the unchanged
   pointwise maps, accumulate their matrix product, then release them.
4. Produce a fourth-layer tile the same way, recursively generating the
   third-layer operands. Complete the full update and normalization before
   applying the original readout. Pool the result immediately. Earlier-layer
   readouts likewise contribute their original summaries.
5. Differentiate the pooled graph head and loss. Replay the final tiles with
   their summary cotangents. Within each tile, first reconstruct the complete
   preactivation to obtain its update cotangent; then revisit the replacement
   blocks, form the two operand cotangents, and propagate them recursively.
   Accumulate parameter gradients and release each child computation.

Transpose and diagonal queries use the same evaluator. G²N² node updates use
the **previous** pair and node states; complete per-layer node arrays can be
retained in O(L N w) space. Their cotangents accumulate during pair replay,
and their updates are differentiated in reverse layer order. They do not
remove the pair-product cost below. Native joint sine messages require two
products via the addition formula. Changing the order of reductions preserves
the real-valued function, not bitwise floating-point agreement.

This schedule visits every specified replacement contribution and follows
the chain rule. Its intended pair working storage is O(L B² w), in addition
to structural data, node arrays, summaries, parameters and local workspaces.
It requires explicit replay: ordinary autograd retaining all child tapes
would invalidate that storage claim. This is an algorithmic space bound,
not a measured CUDA peak or an implementation claim.

## End-to-end cost rejects this candidate

Give the regular-root second-layer structural oracle its favorable O(B²)
query cost. An optimistic product-only recurrence for producing one tile is

    T3(B) = 2 Q T2(B) + O(Q B³ w),
    T4(B) = 2 Q T3(B) + O(Q B³ w).

The literal evaluators also request predecessor tiles, PPGN++ transpose
tiles, channel maps and node routes. Their cost increases this baseline.

There are Q² final tiles. With no reuse between their child computations,
the complete pass therefore costs O(N⁴ w/B) conventional contraction work,
plus O(N⁴/B²) second-layer pair queries. This is the cost of this particular
schedule, not a lower bound on every exact algorithm.

The largest retained carrier has N=1,562,085. One width-32 FP32 dense state
would be 312.3 TB. Even with all inputs already available, one conventional
channelwise product takes about 2 N³ w = 2.439×10²⁰ scalar operations.
At an **illustrative sustained 1 PFLOP/s**, that is 67.8 hours. This throughput
is an arithmetic yardstick, not a hardware specification or measured ETA.

For the padded, uncached product-only schedule, the third-layer products
recomputed while producing the final layer alone require 4 Q⁴ B³ w operations:

| Tile width B | One FP32 width-32 tile | Those operations | Time at illustrative 1 PFLOP/s |
|---:|---:|---:|---:|
| 256 | 8.39 MB | 2.977×10²⁴ | 34,459 days |
| 1,024 | 134.22 MB | 7.453×10²³ | 8,626 days |
| 4,096 | 2.15 GB | 1.873×10²³ | 2,168 days |

These are single-graph forward arithmetic calculations. They exclude
backward, the other graph, root branches, relabelings, training steps,
preparation and oracle overhead. The tile column is not total peak memory.
No GPU probe is needed to reject this schedule for the desired experiment.

## The one missing property

We need a representation that supports **complete later-layer contractions
and readout with bounded storage and substantially less work**. Cheap access
to one pair, a small first-layer state, or fitting the third-layer features
alone is insufficient: product computation and lookup metadata must also fit
the time and storage budget.

A compact penultimate representation with a fast exact product is a possible
way to supply this property; no such representation is currently established
for all hard cases. Complete orbital storage fails the retained capacity
bounds. Exact refinement classes can also proliferate; in one audited graph
the fourth-round pair partition is discrete. These facts reject particular
representations, not every possible executor or every learned feature state.

## Work sequence from here

1. **Synthesize:** specify a complete algorithm and cost for the missing
   bulk operation, including preprocessing and its reverse pass. Reject a
   direction on its full cost before extending local kernels or compilers.
2. **Review:** obtain one independent review of the equations, dependencies
   and resource ledger. An unresolved interior layer is a failed feasibility
   gate, not an implementation detail to defer.
3. **Implement and test:** only after that gate passes, implement the smallest
   shared primitive. Use a focused end-to-end reference test for all three
   models, their parameter gradients and sin(5x) numerical behavior, followed
   by the hardest relevant GPU workload when the user rents a machine.

Do not build speculative caching systems or run more local parity suites to
substitute for the missing algorithm. Existing tested components remain
available. No training setting has been changed. No GPU was contacted.

The previous “50%” described component completion; it was not a defensible
estimate of progress toward practical full-benchmark execution. Report design,
implementation and measured feasibility separately going forward.

Independent review agreed with the rejection and identified the omitted
transpose/predecessor work and the need for explicit two-pass tile VJPs.
Both are reflected above. No further implementation or tests were needed
for this cost-based decision.

Sources: [current formulation](SPACE_EFFICIENT_EXECUTOR_DESIGN.md),
[CPU evidence](../publication/evidence/streamed_final_cpu_v1/README.md),
[class-growth certificates](../publication/evidence/diagonal_growth_v1/README.md),
and [training default](../experiments/neural/train_brec.py).
