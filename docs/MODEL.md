# Model architecture

## Universal graph-learning adapters

The current paper instantiates `UniversalLineAdapter` with `PPGNPlusPlusEncoder`
and `G2N2Encoder`. General mode concatenates a shared encoder on the root and
final line graph. Connected mode appends exact root order to the final graph
embedding. The latter covers disappearing paths and the Whitney exception.

Both backbones use `DensePairBackend` or `OrbitalPairBackend`. Weighted class
products, transposes, diagonal/vertex operations and readouts preserve the dense
neural function for every parameter setting. The orbital custom backward
recomputes bounded replacement chunks; this addresses the activation-retention
limitation of the earlier exploratory factored layer documented below.

See [paper-equation implementations](BACKBONE_IMPLEMENTATIONS.md) and
[BREC/CUDA instructions](BREC_NEURAL_RUNBOOK.md). The family-level theorem is
conditional on a 3-WL-equivalent encoder family; finite trained instances need
empirical evaluation. Exact BREC results are not neural measurements.


## Exact invariant

The primary finite-depth algorithm implements the endpoint theorem for stable
paper-3 WL.  At requested depth $R>0$ it first scans each root for

$$
D_R(G)=(\#K_{1,3}\text{ components},\#P_1,\ldots,\#P_R).
$$

Unequal ledgers certify a distinction immediately.  For equal ledgers, the
algorithm constructs explicit levels only through $R-1$, treats the rows of
$E(L^{R-1}(G))$ as the vertices of the top carrier, derives adjacency by
shared endpoints, and runs joint stable paper-3 refinement exactly once at
depth $R$.  The top edge table is not materialized.  At $R=0$ the ledger is
empty and the algorithm simply runs stable paper-3 WL on the root.

The result records zero or one WL invocations and the conceptual statistics
of every constructed or implicitly represented carrier.  It computes the
same distinguishing partition as the cumulative stable prefix, but cannot
recover the first separating depth.  A resource-guard exception is an
unresolved abort, never an equivalence decision.

The general exact implementation remains available for a selected depth and
paper dimension $k\geq3$.  It runs joint folklore refinement on tuples of
arity $k-1$. Pair comparison always uses one shared color namespace. Round
signatures are exact byte keys; hash collisions cannot merge unequal
signatures.

For paper 3, the adaptive kernel may instead serialize the full coherent
count table (stored in the transpose axis convention to the neural helper).
It is exactly bijective with the joint replacement multiset; route selection
therefore changes cost, not the partition.  The generic higher-arity
implementation remains the exact sorted-multiset path.

The cumulative-history comparison runs WL at every depth from zero through
$r$ and stops on the first distinction when requested.  It is retained for
audits, per-depth diagnostics, and validation of the endpoint reduction.

## Endpoint-native tower

At positive depth $j$, every vertex of $L^j(G)$ is an edge of
$L^{j-1}(G)$. It is represented by one row of two parent indices. Incidence
buckets produce the next edge table.  This representation:

- preserves the full simple line graph;
- avoids a dense adjacency in construction;
- supplies neural same/incident/disjoint codes directly;
- supports exact pre-allocation size checks.

It does not remove the intrinsic growth in the number of line histories.

## Factored joint-message layer

The faithful neural backend starts from the unrestricted message

$$
m_{ijg}
=\operatorname{MLP}
\bigl(x_g,r_{gi},r_{gj},h_{gj},h_{ig}\bigr).
$$

For a two-affine-layer MLP, its first affine map splits into three routes:

$$
z_{ijg}=u_g+\ell_{gj}+q_{ig}.
$$

The implementation projects each route once, forms only a bounded
`[pair_chunk,N,message_dim]` activation tile, sums over $g$, and applies the
second affine map once per target pair.  Tests compare both output and input
gradients against the literal unfactored recurrence in float64.

Chunking bounds the largest *forward* activation tile, but ordinary autograd
retains every chunk needed by backward. Current training activation storage
therefore still has $O(N^3h)$ scaling. A fused custom backward or gradient
checkpointing is required before claiming a bounded-memory training layer.

## Bilinear matrix-product layer

The alternative backend computes

$$
M_{ij}=\sum_g\phi(h_{ig})\odot\psi(h_{gj})
$$

by one batched matrix multiplication per channel.  It follows the PPGN/2-FGNN
mechanism.  It is a different parameterization, not a drop-in evaluator for
weights trained by the unrestricted MLP.

## Protected coherent-count layer

`CoherentCountLayer(C)` accepts pair channels `X[N,N,C]` and emits the old
channels together with all `C^2` products

$$
M_{ijba}=\sum_g X_{igb}X_{gja}.
$$

On validated integer one-hot input, the uncompressed features are an exact
one-round 2-FWL signature before canonical relabeling.  Floating soft channels
give a differentiable neural feature.  A learned compression may collide, so
the exact interpretation does not transfer to arbitrary weights.  An exact
bounded-order model needs sufficient rounds plus an injective top-signature
readout and a separately protected root loss ledger; the existing cumulative
readout is only an exploratory baseline.  Pair comparison also needs aligned input
channels and shared next-color canonicalization across both graphs.  A
deployed system should compare the integer certificate directly alongside
learned residual features; merely feeding it to an unconstrained learned head
does not protect its distinctions.

## Exploratory cumulative neural readout

The generic neural adapter is not the primary endpoint algorithm.  Each line
depth has a separate readout position.  Missing deeper levels are
zero padded, then all positions are concatenated for the graph head.  This is
useful for budget-adaptive prefixes, but only a complete prefix through depth
`r` has the full finite-depth `ILG^r` interpretation.  Every supplied prefix
retains root-level isolate information and earlier distinctions.

The present model shares pair-backbone weights across line depths.  Unshared
weights and learned line-feature propagation are future ablations.

## Optional future architecture work

The following would belong to a separately evaluated architecture paper, not
to the present theory-first claim.  They remain engineering directions rather
than measured deep-tower results:

1. **Invariant growth routing.** Forecast the prescribed top order and pair
   budget before construction, and record resource-limit aborts as unresolved.
2. **Endpoint-native construction.** Carry only parent endpoint tables into
   the final neural level; do not build an unused final adjacency.
3. **Connectivity sparsification.** Apply the AAAI 2026 Co-Sparsify
   connected/biconnected decomposition at each line level. This preserves
   2-FWL expressive power under the paper's assumptions and is especially
   useful for disconnected or articulation-rich inputs.
4. **Symmetry quotient.** Reuse the persistent exact-color quotient from the
   prior implementation on highly regular levels. This attacks the regime in
   which connectivity sparsification helps least.
5. **Backend routing.** Use the factored joint MLP for faithful reproduction
   and the bilinear GEMM layer as a separately trained PPGN-family model.
6. **Compiled backward.** Fuse or checkpoint the factored activation/reduction
   so chunking also reduces training memory, not only forward peak tiles.
7. **Size-aware batching.** Bucket by transformed order and block profile;
   avoid padding a small BREC graph to the largest graph in its batch.
8. **Mixed numerical policy.** Train exploratory backbones in float32 or
   bfloat16 where stable, but retain the BREC loss and statistical decision in
   float64. The legacy manifest remains entirely float64.

This suggests a hybrid executor: Co-Sparsify for cut-rich carriers,
quotient-first execution for highly symmetric carriers, and dense GEMM only
for residual blocks. The graph-growth audit should choose among them before
allocation.

## Deliberate boundaries

- Neural code is optimized for paper $k=3$; exact code supports all
  $k\ge3$.
- Current uncolored input construction assigns one constant feature to every
  object.  Attribute propagation needs a declared symmetric line-feature
  encoder.
- The exact-color quotient from prior work is represented in the experiment
  contract but has not yet been fully ported into the package.
- Adaptive/local routes must not be described as exact ILG refinement unless
  their equivalence is separately proved.

## Exploratory BREC executor

`experiments.neural.run_brec` is the runnable evaluation path for the current
factored and bilinear models. It builds the pair-specific longest feasible
cumulative prefix, caches each relabelled tower once, trains a fresh model for
every `(pair, seed)` cell, and records a release-style paired statistic and
same-graph reliability gate. The seed-2022 control selects one side of the
current main pair; it never treats artifact row `400 + i` as an aligned
control. The executor deliberately enables its configured covariance ridge;
the public BREC evaluator leaves that optional line disabled. This keeps the
invariant-model statistic defined but precludes a byte-identical protocol
claim.

The optimized configuration is exploratory. Its schema does not yet pin a
cross-seed aggregation rule, so the executor emits per-seed outcomes and an
explicitly scoreless aggregate. It neither reproduces nor inherits the legacy
359/400 exact-MLP result.
