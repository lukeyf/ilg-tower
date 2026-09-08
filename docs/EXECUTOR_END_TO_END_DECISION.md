# End-to-end executor decision

9 September 2026. This is the current decision; earlier executor documents
retain derivations and implementation evidence.

**Do not implement the recursive tile executor.** Its memory advantage is
real, but its complete forward computation is already impractical on the hard
regular BREC carriers. The existing early compression and final reduction are
useful components, not a demonstrated solution for the complete experiment.
The subsequent review below also rejects a fixed local motif algebra as the
missing fast-product representation. Neither decision is an impossibility
claim for every exact executor.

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

## Review of the structural bulk-product route

For a fixed unlabelled regular root G, a vertex x of L³(G) consists of three
selected root edges, with one distinguished edge and two unordered arms.
Their union is a star, path or triangle, on at most four root vertices.
Let tau(x,y) be the marked induced root graph on the union of the two
supports, hence at most eight root vertices. The
[second-round formulas](REGULAR_SECOND_ROUND_QUERY.md) imply that tau
determines the second-round pair color: adjacency and codegrees in L(G)
depend only on these marked root incidences, induced edges and root degree.
Consequently second-layer features admit H2(x,y)=v[tau(x,y)]. This can
overrefine the exact second-round partition, which does not affect validity.

Pointwise MLPs, sine and channelwise LayerNorm preserve this representation:
equal feature vectors receive equal outputs. The product is the obstacle.
With E_s(x,y)=1[tau(x,y)=s], its exact formula is

    (H2_left H2_right)(x,y)
      = sum_(s,t) p_st(x,y) v_left[s] v_right[t],
    p_st(x,y) = (E_s E_t)(x,y)
      = #{z : tau(x,z)=s and tau(z,y)=t}.

These are extension counts involving up to twelve root vertices, including
vertices outside the target support. A fixed type table supplies a closed
product only if every p_st is constant on each target type.

**The existing certificates disprove that closure on the hard cases.**
A diagonal target has at most 13 marked induced root types. For a star,
the two optional edges from the distinguished leaf to the other leaves have
three possibilities up to arm swap; their mutual optional edge has two,
giving six types. A path has the same six possibilities under reversal.
A triangle has one type. Nevertheless the certified third-round diagonal
class counts on pairs 146, 360 and 363, in side order, are
2,713; 4,537; 183; 379; 607; 162. A partition closed under these products
and containing the second-round colors would contain the third-round
colors, contradicting its 13 diagonal types. This rejects the proposed
structural partition; it does not prove that a particular width-32 network
realizes every certified distinction.

### A small fixed matrix algebra cannot repair this universally

There is a stronger obstruction to replacing the motif table with another
small, fixed linear basis. Suppose a real matrix space V contains I, J and
the adjacency A of the top graph, and is closed under ordinary and Hadamard
products. Then V contains every joint-refinement color mask.

Proof: the atomic masks I, A and J-I-A are in V. If E_a are the current
color masks, each product P_ab=E_a E_b is in V and gives the corresponding
replacement count. For every value m occurring in P_ab, finite Lagrange
interpolation using Hadamard powers and J constructs the matrix
1[P_ab=m] inside V. The Hadamard product of the required count indicators
and the predecessor mask is exactly a next-round color mask. Induction
proves the claim. Transpose closure is natural for these models but is not
needed for this argument.

For pair 146 side 1 the retained certificate shows that round 4 is discrete.
Thus V contains every elementary matrix and has dimension
176,715² = 31,228,191,225. An explicit array with one FP32 coefficient per
basis element needs 124.91 GB for one channel, or 3,997.21 GB at width 32.
Changing to another complete linear basis cannot reduce that dimension.
This is the standard coherent-algebra connection to refinement, specialized
here to the retained carrier; it is not claimed as a new general theorem.
See the primary account of [coherent algebras](https://deepblue.lib.umich.edu/items/c473b15b-cf42-4375-83ad-f4d13b7105e6).

**Scope matters:** a full-dimensional algebra can have a short list of
generators, and a particular matrix can have a compact symbolic expression.
The dimension argument excludes a small complete basis/coefficient scheme,
not short circuits, implicit evaluation, parameter-dependent factorizations,
or a storage lower bound for every fixed-width network. It does not justify
changing the selected architectures. The polynomial/tensor-contraction
framework of [Puny et al.](https://proceedings.mlr.press/v202/puny23a.html)
provides useful representations of graph polynomials; applying sine or
LayerNorm to extension counts does not by itself yield an exact bounded-degree
polynomial representation. Finite interpolation remains possible, with no
small degree or economical evaluation established here.

Two independent theoretical reviews support these scope-limited conclusions.
The retained certificate source digests were rechecked against the worktree;
no new benchmark run or implementation was needed. A next candidate must
exploit the particular finite computation beyond a complete fixed algebra,
and still provide an affordable product, readout and reverse pass. No such
complete candidate has passed the feasibility gate yet.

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
