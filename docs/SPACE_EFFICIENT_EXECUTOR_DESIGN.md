# Exact execution of line-graph GNNs under a memory budget

**Current decision (9 September):** the
[end-to-end cost review](EXECUTOR_END_TO_END_DECISION.md) rejects uncached
recursive tiling for the complete experiment. Further implementation requires
a viable algorithm for complete later-layer contractions and readout.

The candidate design combines **early-round state compression, algebraic
rewriting of the native sine message, and a streamed reverse-mode schedule**.
These address different sources of memory growth and can be used together.
Changing the hidden width or dropping replacement messages is unnecessary for
these transformations. No current evidence establishes that the full fixed-r=3
BREC experiment fits in 96 GB. A new lower-bound diagnostic rules out retaining
the complete later-round pair-class states on the hard cases; later layers
need an on-demand representation whose recomputation cost remains unresolved.

The most useful new algebraic result is that the native joint ILG-3-GNN with
its configured single hidden sine layer can execute its message sum as **two
channelwise matrix products**. This brings the joint model into the matrix
execution framework already used by PPGN++ and G²N². A second structural result
is that the first pair-refinement round on a line graph of a regular graph has
at most eight classes, regardless of its order. Early neural layers therefore
need not start with the complete dense or orbital tensor.

This is the formulation and research decision document retained with the
initial algebra audits. The subsequent
[CPU implementation](FINITE_ROUND_CPU_EXECUTION.md) adds finite-round execution,
first-layer compilers covering all BREC roots, exact regular second-round
tile queries, and a shared final-layer reduction with replay gradients.
Efficient complete later-round access and the fully fused GPU schedule remain
unimplemented. The two previously used rental
machines remain shut down. Supporting derivations are in
[the scheduling analysis](EXECUTOR_SCHEDULING_ANALYSIS.md),
[the finite-round formulation](FINITE_ROUND_EXECUTOR_FORMULATION.md), and
[the implicit-plan analysis](IMPLICIT_LINE_PLAN_ANALYSIS.md).

The [irregular first-round analysis](IRREGULAR_LINE_PREFIX_ANALYSIS.md)
derives degree-conditioned counts for the remaining BREC roots. The
[regular second-round query](REGULAR_SECOND_ROUND_QUERY.md) now eliminates
replacement-carrier enumeration for a fixed target pair, with a retained
literal audit. Counting every second-round target class efficiently remains
open; a cheap individual query does not establish a cheap complete plan.

The [compact second-round formula](SECOND_ROUND_SIMPLIFICATION.md) reduces
disjoint targets to two endpoint keys and ten cross fields, with both
directions of the equivalence checked. However, later class growth cannot
be addressed solely by making the compiler more efficient. The
[diagonal-growth diagnostic](../publication/evidence/diagonal_growth_v1/README.md)
certifies that pair 146 side 1 has a completely discrete pair partition after
four updates: one width-32 FP32 state would occupy 3.997 TB. All six sampled
hard graphs require more than 96 GB for one complete fifth-round class state.
These are lower bounds for that representation, not for every exact algorithm
or every parameter setting. The next decision is whether recomputing later
tiles from the compact prefix has tolerable arithmetic cost, before building
more global class machinery or renting another GPU.

## 1. What is being optimized

Fix the graph, line depth, encoder parameters, widths, interaction layers,
activation, normalization, readouts and optimizer. The executor must compute
the same real-valued graph function and parameter gradients. It may change
storage layout, contraction order and recomputation. The practical target is a
memory/runtime Pareto frontier, rather than an unsupported claim of global
space optimality over all algorithms.

For a candidate execution plan E, record

\[
\mathcal R(E)=
(M_{\rm GPU},M_{\rm host},D_{\rm disk},T_{\rm prepare},T_{\rm step},
T_{\rm relabel}).
\]

Minimize peak device memory subject to acceptable preparation, host storage,
disk traffic and complete-run time. A tiny GPU allocation obtained by moving
terabytes of tensors to the host is a different point on this frontier, not
evidence that the graph problem has become small. A recursive evaluator can
also trade almost all stored intermediate states for repeated computation; its
potentially prohibitive time must remain visible.

There are three distinct meanings of exactness:

| Contract | Requirement |
| --- | --- |
| Structural | Exact integer multiplicities; no omitted classes or replacement objects |
| Mathematical | Same real-valued function; same gradients where differentiable and matching derivative conventions at ReLU kinks |
| Numerical | Measured agreement under the declared precision and reduction policy |

The first two do not imply bitwise agreement. In particular, sine addition,
matrix multiplication, weighted class sums and the historical globally sorted
replacement sums need not round identically. The previous small FP64 loss
option only promotes graph embeddings inside the loss; it does not promote
hidden-state computation.

The primary comparison should hold a conventional width fixed, including width
32, while varying the executor. Widths 8 and 16 are additional fixed workloads,
not implicit substitutes for width 32. Compare the original ReLU models and
the deliberately selected sine variants separately. The native joint encoder
already accepts sine; PPGN++ and G²N² presently construct ReLU modules, so a
sine version of those models must be explicitly named in the configuration.

## 2. The measured bottleneck and its limits

Pair 345 at r=3 has N=109,156 vertices and q=150,770,480 stored orbital
positions. One width-eight FP32 state occupies 4.825 GB. Concatenations of two
and four such states occupy 9.649 and 19.299 GB. The retained failed
allocations of 4.49 and 8.99 GiB match these sizes, although the receipts have
no allocation stacks that identify their precise source operation.

The expandable-allocator retry failed with 86.98 GiB already allocated and
only 134 MiB of unused reservation. The next 4.49 GiB exceeded the enforced
89.41 GiB allowance. This demonstrates a live-storage problem in that run;
allocator fragmentation alone did not explain it.

The code retains full transformed operands, product gradients, derivative
buffers, concatenations and readout intermediates. It also evaluates both
diagonal and off-diagonal MLPs over the whole domain. Model weights are tiny
by comparison. These are credible optimization targets, but sums of their
individual sizes are not additive peak-memory savings: their lifetimes can
overlap differently.

There is a separate representation barrier. The full-400 audit proves that
some complete orbital states exceed the budget before backward or workspaces
are counted. For one side of pair 363, even one FP32 channel needs at least
1,220 GB in that representation. Fourier execution retains the same number
of scalar degrees of freedom. Consequently, better scheduling can rescue
some large cases, but cannot make that complete representation fit every
pair. This bound does not apply to every possible exact executor.

Sources: [resumed measurements](PRO6000_RESUMED_PROBES_2026-09-08.md),
[full census and certificate boundary](R3_96GB_CAPACITY.md), and the exact
code references in the supporting scheduling analysis. GB denotes 10^9 bytes.

## 3. A sine message is two matrix products

When configured with sine, the native joint message has one hidden
affine–sine–affine MLP. For
target pair (i,j), replacement g and hidden channel c, its first preactivation
has the form

\[
R_{igc}+u_{gc}+L_{gjc}.
\]

Here R contains the first relation route and second pair-state route, L the
second relation route and first pair-state route, and u the replacement
object feature and first-affine bias. This decomposition is already present
in `FactoredJointPairLayer._routes`; the proposed change concerns the sine
and replacement reduction that follow it.

Set T_gjc=u_gc+L_gjc. For each channel, the sine addition identity gives

\[
\begin{aligned}
S_{ijc}
&=\sum_g\sin\!\left(\omega(R_{igc}+T_{gjc})\right)\\
&=\left[\sin(\omega R_c)\cos(\omega T_c)
       +\cos(\omega R_c)\sin(\omega T_c)\right]_{ij}.
\end{aligned}
\]

Products inside the brackets are ordinary matrix products; sine and cosine
are elementwise. Apply the existing second affine weight to S, add **N times
its bias**, and then execute the existing update MLP, residual option,
normalization and readout. The identity holds for omega=5, arbitrary weights,
asymmetric hidden matrices and nonconstant replacement features. It does not
assume that graph adjacency or learned pair matrices are low rank. The
addition formula itself is classical, not a novelty claim.[^1]

The derivation is smooth, so reverse-mode differentiation of the two products
gives the same mathematical input and parameter gradients. For example, with
G the cotangent of S and U=sin(omega R), V=cos(omega R),
C=cos(omega T), D=sin(omega T),

\[
\bar R=\omega\{V\odot(GC^\top)-U\odot(GD^\top)\},\qquad
\bar T=\omega\{-D\odot(U^\top G)+C\odot(V^\top G)\}.
\]

The cotangent of u is the rowwise sum of the cotangent of T; the cotangent of
L is the cotangent of T. Channel mixing in the surrounding affine maps is
handled by their ordinary adjoints. The two products can be scheduled one at
a time; all four trigonometric operand tensors need not coexist at full
width.

The benefit is removal of the explicit nonlinear triple-message evaluation
and access to optimized dense, orbital, finite-class or Fourier products.
Ordinary dense matrix multiplication still costs O(N^3 m) for message width
m. The identity does not prove a subcubic dense algorithm or eliminate the
stored pair states. A message MLP with another nonlinear hidden layer before
the replacement sum would require a different derivation.

The principle extends to an activation with an exact finite separable
expansion sigma(a+b)=sum_t f_t(a)g_t(b): use one matrix product per term.
Sine needs two terms. ReLU has no analogous fixed global two-term identity;
an approximation by trigonometric or low-rank features would change the
model and is outside this exact executor proposal.

### Local verification

The [retained audit](../publication/evidence/executor_formulation_v1/)
compares a literal un-factored message MLP, the existing affine-factored
implementation, and the two-product formula. It covers 24 cases: FP32/FP64,
orders 1/3/7, widths 4/8/32, distinct message widths, nonconstant objects,
asymmetric relation codes and states, frequencies 1/5 and both residual
settings. Every input and parameter gradient is compared under a common
output cotangent.

The table reports the two-product formula versus the literal reference.

| Precision | Maximum absolute output discrepancy | Maximum absolute gradient discrepancy | Maximum relative gradient L2 discrepancy |
| --- | ---: | ---: | ---: |
| FP64 | 5.18e-15 | 8.11e-13 | 2.99e-15 |
| FP32 | 2.21e-6 | 3.47e-4 | 1.36e-6 |

All declared checks passed. The larger absolute FP32 gradient discrepancy
illustrates why the rewrite needs a numerical audit. These are single-layer
CPU checks, not full-encoder equivalence, independent relabeling tests, GPU
memory measurements or BREC results.

## 4. Store states by the distinctions the finite computation needs

Let c_l(i,j) be the exact ordered-pair refinement color after l rounds on the
supplied carrier. The repository calls this 2-FWL, using the paper's 3-WL
convention. Let C_l be its number of occurring classes and K_l the number of
nonzero transition coefficients

\[
M_l(c;a,b)=\#\{g:c_{l-1}(i,g)=a,\ c_{l-1}(g,j)=b\},
\quad c_l(i,j)=c.
\]

The class program stores one learned vector per occurring class, not one per
pair or automorphism orbit. It preserves predecessor, transpose, endpoint,
diagonal and class-multiplicity maps. A bilinear message becomes

\[
P_l(c)=\sum_{a,b}M_l(c;a,b)U(a)\odot V(b).
\]

The native joint message also uses these coefficients: a determines the
state at (i,g), b that at (g,j), their endpoint maps locate g, and their
atomic ancestors determine the two relations. For arbitrary activations,
evaluate the original nonlinear message once per weighted transition token.
For sine, the two-product rewrite is an additional execution option.

Readout multiplicities count represented pairs or vertices. In reverse mode,
a class cotangent is the **sum** of the cotangents of its represented dense
positions. Do not multiply by the class size again at every layer. The
supporting formulation derives all three encoders and their adjoints,
including G²N²'s use of old node and pair memories.

With all layer states retained, feature storage is O(h sum_l C_l), transition
storage is O(sum_l K_l), and streamed learned contraction work is roughly
O(sum_l(C_l h^2+K_l h)) for comparable widths. Integer-index byte sizes and
nonlinear hidden widths must be counted explicitly. Checkpointing reduces
retained learned states; it does not automatically reduce the transition
plan. Class counts alone are therefore an insufficient capacity metric.

This is a sufficient structural partition, not a proof of the smallest
possible representation for these finite-width parameter settings. Learned
vectors that happen to be close are not safe merge candidates: current-value
coincidence need not preserve their parameter derivatives or the next update.

Exact GNN compression already has prior literature,[^2] and the previous
`ilg-wl` work already contains a joint color-quotient executor. The research
opportunity is the higher-order, line-specific compilation and execution of
these fixed models at previously inaccessible sizes. The existing quotient
builder's dense N-by-N color matrices cannot serve as the large-carrier
compiler.

### An exact small prefix on regular line graphs

Let H be d-regular and X=L(H). Every vertex of X has degree 2d-2. For adjacent
edges e={u,v}, f={u,w} of H, the number of common neighbors in X is

\[
d-2+\mathbf1_{\{v,w\}\in E(H)}.
\]

For disjoint e={u,v}, f={x,y}, it is the number of H-edges between their two
endpoint sets, an integer from zero to four. The first refinement signature
is determined by equality/adjacency, the two degrees and the common-neighbor
count. Hence **C_1 is at most 1+2+5=8** on one such carrier. This applies at
every positive line depth of a regular root, including the regular BREC
cases. Empty carriers are handled separately.

The implication is substantial: a representation with millions or billions
of orbital positions can initially contain at most eight different hidden
vectors. The network can execute this prefix directly as a tiny class
program and expand only when later operations require more distinctions.
The [implicit-plan analysis](IMPLICIT_LINE_PLAN_ANALYSIS.md) derives class
multiplicities from small subgraph counts in an earlier line level, avoiding
enumeration of all pairs merely to discover these first eight classes.

This bound stops after one round. The existing pair-360 depth-one trace grows
from 8 classes at round one to 23,716 joint classes at round two. No constant
class bound for subsequent rounds or a complete r=3 plan follows from the
prefix lemma.

Independent small checks cover 265 graphlet-lift identities across 53 graphs
and every one of 1,734 replacement histograms across the line carriers of 26
regular atlas roots. They validate the local counting formulas against
literal enumeration; they do not measure large-carrier compilation cost.

## 5. Stream the remaining large computation

Compression and scheduling should be independent components. A dense,
orbital, Fourier or finite-class representation exposes exact products,
transpose gathers, diagonal operations and weighted reductions. The encoder
supplies its unchanged channel maps. A whole-layer schedule controls which
feature buffers exist at each point.

The principal schedule accumulates the first affine map of the update without
forming concatenated branch tensors. For example,

\[
A=W_Z Z+W_P P+b
\]

can accumulate one channel stripe of the product P at a time. Produce that
stripe, transform it, contract it, inverse-transform it, add its contribution
to A and release its workspace. G²N²'s Hadamard and diagonal contributions
can likewise be accumulated into A instead of materializing the four-branch
concatenation. LayerNorm still sees all feature channels of a state together;
normalizing each stripe independently would be wrong.

For a fixed representation of q positions and comparable widths h, a custom
whole-layer implementation targets two full q-by-h buffers in forward and
three in reverse, plus channel-stripe workspace O(qc), row tiles, metadata,
node states and selected checkpoints. This is a **designed liveness target**,
not a measured PyTorch peak or a bound for the existing implementation. Widths
that differ between states, messages and update hidden layers require the
full ledger, rather than replacing every dimension by h.

On pair 345, three width-32 FP32 states alone total 57.90 GB; one further
checkpoint adds 19.30 GB. That calculation makes width 32 a plausible target
for a different schedule on this pair, but leaves unknown scratch, metadata,
kernel and allocator peaks. It is not a fit prediction. On pair 363 the
complete orbital representation remains excluded even before this schedule
is considered.

Full FP64 changes that calculation: three width-32 pair-345 states alone
occupy **115.79 GB**. The proposed three-buffer schedule therefore cannot fit
that precision and width into 96 GB on the complete orbital representation.
It would need additional state compression, external storage or a different
recomputation strategy. This matters if sine5 ultimately requires full FP64
for reliable numerical separation; FP64 small-vector loss is not equivalent.

The intended implementation must include a custom reverse pass. Changing a
chunk-size option is insufficient because ordinary autograd can retain the
states and intermediates of all chunks. Likewise, releasing a Python local
does not release a tensor still owned by the autograd graph.

Use sequential graph/branch replay to avoid coexisting left/right and
root/top tapes. Store the small graph embeddings and obtain their loss
cotangents first; then recompute one branch and accumulate its parameter
gradient. Keep the same optimizer update boundaries and relabeling samples.
The current pair replay only separates left and right graphs, so root/top
replay is an additional opportunity.

For all-layer readout, store summaries rather than full readout tapes and
recompute their local derivatives. The final layer can pool each completed
output tile after its nonlinear update and normalization. This avoids keeping
a separate final state tensor. With channel streaming, a full hidden
preactivation accumulator may still be necessary; removing that accumulator
requires additional recomputation or external storage.

Tiling, fused reductions and recomputation have established precedents in
KeOps, FlashAttention and activation checkpointing.[^3][^4][^5] Those works
motivate the execution strategy; their memory bounds do not transfer directly
to an iterative pair GNN, whose pair state is itself input to the next layer.

## 6. The remaining question is the cost of on-demand execution

The line carrier should be an incidence-based object, with endpoints and
indexed edge generation, rather than a dense adjacency tensor. This keeps
atomic relation queries small. But it does not make the evolving learned
pair state sparse: nonadjacent pairs also participate in the model.

The new growth certificates make a larger general-purpose class compiler the
wrong immediate investment. Keep the next formulation small:

1. Retain the analytic first-layer states. On regular roots there are at most
   eight; all-root first-layer preparation is already implemented.
2. For regular roots, generate requested second-layer pair features directly
   from the exact second-round histogram and at most 64 shared message-bank
   entries. No complete second-round pair table is needed for a query. The
   compact disjoint formula and existing overlap query supply those counts.
3. Retain a later layer only if its actual state *and* lookup/transition data
   fit. Otherwise request bounded tiles from the preceding layer.
4. Feed completed final-layer tiles through their original nonlinear readout
   and accumulate the pooled result immediately. Replay these tiles with the
   pooled cotangent in backward. Nonlinearity stays before pooling.

Steps 2 and 4 now have bounded CPU implementations and output/gradient audits.
The regular two-update integration retains only the first-round plan and
generates final batches on demand. It still enumerates N² targets; the generic
final reduction does not supply the missing third/later-round access. The
existing training runner defaults to four updates, while earlier exploratory
profiles used five; both schedules are covered by small final-replay audits.
No training configuration is changed by these executor options.

This distinguishes two problems that a class-count bound alone can obscure.
A huge **final** partition need never be stored; final readout can consume it
incrementally. A huge **interior** layer must supply values to the next layer,
so avoiding storage creates repeated work. For the five-update configuration,
the certified discrete fourth-round partition is an interior-layer problem.
For a four-update configuration, it would instead be the final layer. Neither
interpretation supplies an upper bound or a compiler for the third round.

A simple recursive tile schedule exposes the cost. Let B be the tile width,
Q=ceil(N/B), and T_t(B) the work to generate one B-by-B tile at layer t from
scratch. With no reuse of child tiles, a conventional matrix-product update
has the schematic recurrence

    T_t(B) = 2 Q T_(t-1)(B) + O(Q B³ w + B² w²),

where w stands for comparable channel widths; additional node/diagonal routes
and the sine model's two products contribute further terms. This describes
that deliberately simple schedule, not a lower bound on every algorithm.
At N=1,562,085 and B=256, Q=6,102. Recursing through several layers without
reuse would repeat child computations on a prohibitive scale. Bounded row or
column reuse is worth analyzing; an elaborate cache is not yet justified.

Even if every input tile were already available, a conventional complete
width-32 channelwise product uses approximately 2 N³ * 32 scalar operations:
3.532e17 at N=176,715 and 2.439e20 at N=1,562,085. These are arithmetic counts
for the conventional product, not measured times or universal complexity
lower bounds. Tiling changes memory traffic and live storage; it does not
remove those contractions. The next CPU analysis must identify actual reused
or aggregated work before this becomes a plausible complete training plan.

The [incidence operator](../publication/evidence/incidence_color_matvec_v1/README.md)
shows one useful exact aggregation: all eight first-color matrix actions on
an arbitrary vector need only 19 scatter/gather routes on the wedge carrier,
using O(N+|K|²) work and storage. Its audited integer implementation enabled
the later diagonal-growth certificates. It is not an implementation of
arbitrary later learned pair products.

Several attractive shortcuts have clear limitations:

| Candidate | Valid use | Limitation |
| --- | --- | --- |
| Line incidence factorization | Generate adjacency and structural queries | Arbitrary learned pair matrices are not adjacency matrices |
| Sparse edge messages | Models whose specified aggregation is over edges | Dropping nonedge replacement terms changes these models |
| Low-rank pair factors | A certified exact factorization for the current operation | Nonlinear updates can produce full-rank matrices |
| Full orbital Fourier algebra | Exact fast products on a verified action | Retains q scalar positions per feature channel |
| Finite-round classes | Share states with a structural equality proof | Later class/transition counts and compiler work can explode |
| Host/NVMe streaming | Bound device workspace | Host capacity, traffic and runtime remain costs |
| Recursive recomputation | Avoid retaining intermediate states | Repeated subproblems can make training impractical |

The low-rank obstruction is explicit. Let
X_ij=ij*pi/[omega(N+1)] for i,j from 1 to N. X has rank one, but
sin(omega X) is a full-rank discrete sine matrix. One proof writes
sin(j theta)=sin(theta) U_{j-1}(cos(theta)); the distinct cosines give an
invertible polynomial evaluation matrix. Thus the sine message's two-product
identity does not imply a fixed-rank representation through arbitrary layers.

## 7. Preparation reuse and the BREC protocol

A structural plan depends on graph structure, line depth and the required
rounds, not learned weights. Reuse it across epochs, models and seeds where
those requirements agree. For relabelings, transport the plan using the known
permutation and a verified mapping, rather than independently rebuilding or
serializing identical structures under different indices.

The current pair-345 lower-bound cache calculation is roughly 548 GB for 128
distinct relabeled top-plan payloads in one seed. Removing this replication
could matter as much as device tiling. A checksum-verified permutation view
and shared immutable plan are the intended interface; transport validation
must be included in the correctness tests.

Do not replace independent relabeled numerical executions by copying one
graph embedding into the benchmark observations. That would change the
numerical reliability test. A mathematically invariant compressed executor
can legitimately produce exactly identical outputs, but the existing raw
RPC degeneracy and covariance handling must remain explicit.

Preparing exact refinement rounds can already perform the corresponding
isomorphism discrimination. It is legitimate execution metadata, but its time
and storage must be included in the experiment. Report preparation and
training separately and together, with amortization over the actual reuse
count. A quick neural phase after expensive exact preprocessing is not by
itself an end-to-end speedup over exact refinement.

## 8. Implementation and rental gates

The proposed implementation order makes each advance independently reviewable.

| Stage | Concrete deliverable | Evidence required before proceeding |
| --- | --- | --- |
| Algebra | The three encoders and adjoints expressed over a common exact operation interface | Derivations, bias/orientation/empty-carrier rules; the sine single-layer audit is complete |
| CPU correctness | Compact per-round plans and reference execution on small carriers | Same weights, layer states, outputs and all parameter gradients; ReLU and sine5; all/last readouts; both normalization choices |
| Preparation | Implicit first-round compiler and bounded later-round census | Exact counts cross-checked against enumeration; complete class and transition metrics; no concealed quadratic intermediate |
| Scheduling | Channel/row streaming, custom reverse, branch replay and plan transport | Symbolic liveness ledger, CPU numerical parity, checkpoint and transport tests |
| GPU probe | A finite queue with allocation snapshots and time/resource guards | All preceding checks passed for the code/configuration being rented for |
| Full BREC | The unchanged fixed-r3, per-pair training protocol | Successful full-step probes for every relevant resource class, plus numerical/reliability controls |

Before renting for the complete experiment, obtain a CPU resource census for
all 400 pairs at r=3 and every required layer. Report compilation failures as
failures or unresolved cases. If the later-round compiler remains blocked,
an explicitly narrower GPU engineering probe can still test the streaming
schedule, but it must not be presented as readiness for the whole benchmark.

The first eventual GPU queue should compare the old and new executors on
the same model weights/configurations, then stress both large known Fourier
cases (345/352), the joint throughput case (343), and whichever carriers have
the largest **new** state and transition programs. Pairs 360/363 are necessary
preparation stress cases; a success on 345 cannot stand in for them. Sweep
stripe sizes before model widths, and record forward, reverse, optimizer,
host preparation, reload traffic and full-step peaks separately.

Use the largest allocated/reserved/device-observed peak across warm and cold
steps, with explicit margin inside the actual device capacity. Test sine5
against the literal CPU reference, fresh relabelings and below-depth controls
before treating a changed BREC decision as learning progress. GPU verification
must establish both memory and numerical behavior; neither is inferred from
the other.

The early algebra and CPU execution are verified. The next step is to quantify
reuse in the on-demand later-layer calculation and its reverse pass; merely
shrinking tile sizes would conceal a potentially prohibitive runtime. Complete
memory/runtime feasibility remains open. No new rental is needed for this
analysis.

## Sources

[^1]: NIST Digital Library of Mathematical Functions, [§4.21, addition formulas](https://dlmf.nist.gov/4.21.E2). Classical sine identity used in the new execution derivation.
[^2]: Bollen, Steegmans, Van den Bussche and Vansummeren (2023), [Learning Graph Neural Networks using Exact Compression](https://arxiv.org/abs/2304.14793). Prior exact GNN learning compression; it does not supply the proposed large iterated-line-graph compiler.
[^3]: Charlier et al. (2021), [Kernel Operations on the GPU, with Autodiff, without Memory Overflows](https://jmlr.csail.mit.edu/papers/volume22/20-275/20-275.pdf). Symbolic reductions and reverse-mode execution without materializing their interaction arrays.
[^4]: Dao et al. (2022), [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). Tiling and IO-aware execution; its attention-specific bounds are not asserted here for GNNs.
[^5]: Chen et al. (2016), [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174). Checkpoint/recomputation tradeoffs across layers.

Repository sources are pinned to the pre-analysis production state `c372f5f`:
`src/ilg_tower/neural/backbones.py`, `layers.py`, `joint_ilg3.py`,
`matrix_backend.py`, `fourier_backend.py`, `gradient_replay.py`,
`experiments/neural/train_brec.py`, and the measurement reports linked above.
The earlier `ilg-wl/experiments/neural_expressivity/exact_color_quotient.py`
is the prior local implementation reference. Supporting memos give the
operation-level sources and additional primary research references.
