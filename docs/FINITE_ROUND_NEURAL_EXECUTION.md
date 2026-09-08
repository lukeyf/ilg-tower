# Finite-round WL compression for unchanged pair GNNs

Exact, round-dependent 2-FWL partitions can compress the prescribed finite-layer
PPGN++ and G²N² computations without changing their features, parameters or
equations. Stable coherent closure is not required. This is a proposed execution
backend, not an implemented solution to the large-carrier preparation problem or
a claim that all BREC depth-three runs fit within 80 GB.

## Transition data

Fix one uncolored simple graph carrier, such as `L^r(G)`. Let `c_0(x,y)` encode
equality, adjacency and distinct nonadjacency, and let

\[
c_i(x,y)=\operatorname{enc}\left(c_{i-1}(x,y),
  \{\!\{(c_{i-1}(x,z),c_{i-1}(z,y)):z\in V\}\!\}\right)
\]

use an injective encoding of complete signatures. The repository calls this
ordered-pair 2-FWL, corresponding to the paper's 3-WL convention. Let `C_i` be
the occurring classes and `D_i` the classes of diagonal pairs. For each round
retain the following exact integer metadata:

- The predecessor map `p_i: C_i -> C_{i-1}`.
- The transpose map `t_i(c_i(x,y)) = c_i(y,x)`.
- The diagonal flag and endpoint maps
  `s_i(c_i(x,y)) = c_i(x,x)` and `u_i(c_i(x,y)) = c_i(y,y)`.
- Per-graph class multiplicities `w_i(c) = |{(x,y): c_i(x,y)=c}|`.
- Sparse transition coefficients

\[
M_i(c;a,b)=
  |\{z:c_{i-1}(x,z)=a,\ c_{i-1}(z,y)=b\}|,
  \qquad c_i(x,y)=c.
\]

The coefficients are independent of the representative `(x,y)` by the
definition of `c_i`. Keep every nonzero coefficient with exact multiplicity;
class counts alone are insufficient. Each coefficient row sums to `|V|`.

The maps are well-defined. Transposition exchanges the signature entries
`(a,b)` with `(t_{i-1}(b),t_{i-1}(a))`. For the source endpoint, the first
marginal of the signature gives the multiset of `c_{i-1}(x,z)`. Together with
`t_{i-1}`, it reconstructs the diagonal signature at `(x,x)`; its old diagonal
color follows from `s_{i-1}(p_i(c))`. The second marginal similarly determines
the target endpoint. At round zero both endpoint maps select the sole diagonal
class, giving the induction base. The empty carrier has no occurring classes
and uses empty states and zero sums, retaining the configured readout biases.

## Why both backbones can use these data

Inductively, let each old pair state have the form `Z(x,y)=z(c_{i-1}(x,y))`.
Pointwise affine maps, MLPs, Hadamard products, diagonal selection and per-state
LayerNorm preserve equality within these classes. Transposition uses `t_{i-1}`.
For any two transformed old pair states `U,V`, their channel-matched matrix
product is exactly

\[
(UV)(x,y)=\sum_{a,b}M_i(c_i(x,y);a,b)\,U(a)\odot V(b).
\]

The result has one state per **next-round** class. Old skip states are lifted
through `p_i`. This directly implements the PPGN++ layer, including its separate
diagonal/off-diagonal MLPs and transposed input. Arbitrary asymmetric class
states are allowed; symmetry of learned pair tensors is not assumed.

For G²N², additionally write the old node state as
`H(x)=h(c_{i-1}(x,x))`. Diagonal embedding uses the diagonal flag and old source
map. For a next-round diagonal class `d`, define

\[
R_i(d;a)=\sum_b M_i(d;a,b).
\]

The matrix-vector branch becomes

\[
\sum_z U(c_{i-1}(x,z))\odot V(c_{i-1}(z,z))
 =\sum_a R_i(d;a)\,U(a)\odot V(u_{i-1}(a)),
 \qquad d=c_i(x,x).
\]

Its old-node skip uses `p_i(d)`, which is an old diagonal class. Thus both new
memories depend only on their respective round-`i` classes, and both branches
still use **old** memories as required by the published equations.

Diagonal/off-diagonal pair readouts use `w_i`; node readout uses `w_i(d)` for
`d in D_i`, since a diagonal pair represents exactly one vertex. Keep these
weights at every readout layer, including initialization. This preserves the
existing all-layer sum readout and shared root/top adapter. It establishes
equality of the real-valued computations for every parameter setting; floating
summation orders and therefore numerical outputs/gradients can differ.

The present encoders use a fixed backend throughout a forward pass. A new
executor must explicitly advance the partition at layer boundaries and lift
old states through the predecessor maps. Substituting smaller arrays into the
current fixed-orbital backend without these transitions would be incorrect.

## A strict finite-layer ceiling for the current models

**Proposition.** Fix any parameters of either encoder in
`src/ilg_tower/neural/backbones.py`, with `L` pair-interaction layers, atomic
uncolored initialization and its declared sum readout. If two graph carriers
have equal joint 2-FWL color histograms after round `L`, their encoder outputs
are equal in real arithmetic. This holds at every hidden/output width, with
or without per-state LayerNorm, and with either last-layer or all-layer
readout. MLP depth within a pointwise map does not change the interaction-layer
count.

To prove this, fix the parameters and use one common color namespace for both
carriers. Inductively there are common functions

\[
Z_t(x,y)=F_t(c_t(x,y)),\qquad
H_t(x)=h_t(c_t(x,x))\quad\text{for G²N²}.
\]

The base case follows from the atomic inputs and constant initial node state.
The transition and endpoint-map identities above prove the induction for
PPGN++. For G²N² they also show that its node matrix-vector operation consumes
only the **old** pair/node memories and is determined by the **next diagonal**
color. It therefore adds no extra refinement round. The pair product,
Hadamard branch and diagonal embedding obey the same induction. LayerNorm is
pointwise across feature channels, so it preserves the implication that equal
colors give equal states.

Color refinement retains the predecessor, so equal round-`L` histograms imply
equal histograms at every earlier round. A color determines whether its pairs
are diagonal; hence the diagonal, off-diagonal and node sums agree separately
at every readout layer. Their concatenations and final MLP outputs agree.
This proves the proposition without assuming injective learned maps or
successful optimization.

For the general adapter at prescribed line depth `r`, apply the proposition
separately to `G` and `L^r(G)`. If the two roots and the two top carriers each
agree through `L` rounds, concatenating root and top embeddings cannot
distinguish them. Sharing encoder weights does not weaken this conclusion;
it also holds with separate root/top encoders, provided each branch has `L`
layers and uses the same parameters for both graphs.

For the pinned BREC dataset, pairs **275, 280, 282 and 298** agree through round
four and first separate at round five on both the root and its first line
graph. These are delayed-round `CFI_1WL` positives, with minimum line depth
zero; they are not examples requiring a line transformation for stable 3-WL
separation. See `docs/DEPTH1_FOUR_LAYER_CEILING.md` and the independently
recomputed collision-free trace in
`publication/evidence/brec_depth1_four_layer_obstructions_v1.json`.

Consequently, the current four-layer PPGN++ and G²N² general adapters at `r=1`
cannot realize all 359 stable depth-one positives. Together with the 41 pairs
outside that stable depth-one positive set, these four obstructions give a
**true-separation upper bound of 355/400**. This is an upper bound, not an
achievable score: additional finite-parameter failures may lower it. More
width, training epochs or pointwise normalization cannot remove the four-layer
obstruction. At least five interaction layers are necessary on these four
pairs, and five layers alone do not guarantee success.

Floating-point reductions can violate exact equalities. A numerical RPC pass
on an obstructed pair would require a numerical/protocol investigation, not a
claim that training exceeded the proven finite-layer expressivity bound.

## Execution metadata and evaluation

Initialize only the current atomic indicators: three channels for PPGN++;
`C=(I,A), H=1` for G²N². Refined class IDs, class counts, intersection tables,
automorphism data and known separation answers must not become additional
learned input coordinates. They only index and weight the exact computation
above. Plans may be built independently per graph. A shared class namespace is
also valid if no pair-specific decision changes the graph's executed function.

Preparing `L` exact refinement rounds can itself perform the expressivity task
being benchmarked. Dense-equivalent neural execution is still a meaningful
engineering result, but preprocessing time, peak host/device memory, storage,
cache reuse and break-even training steps must all be reported. A small neural
phase alone is not an efficient end-to-end isomorphism algorithm or evidence
of learned generalization. Exact invariance can also give zero covariance in
raw BREC RPC; preserve the existing degeneracy reporting.

## Existing code and the unresolved preparation barrier

`src/ilg_tower/neural/quotient_endpoint.py` already contains
`QuotientTransition`, `build_endpoint_quotient` and exhaustive plan validation
for a simpler bilinear pair model. Its learned execution uses weighted
replacement tokens, but its planner retains quadratic color matrices and runs
exact refinement. `experiments/neural/quotient_endpoint_pilot.py` checks small
examples and explicitly disclaims a solution to line-carrier growth.

`src/ilg_tower/coherent.py` offers exact count/multiset refinement, still over
dense color matrices. `experiments/brec/audit_streamed_orbital_depth.py` removes
the full orbital-by-vertex relation table, but retains a color per automorphism
orbital. Neither currently constructs the proposed transitions without first
representing the large dense or orbital domain.

For BREC pair360 the retained evidence is:

| Carrier depth | Vertices | Recorded joint class counts by WL round |
|---|---:|---|
| 0 | 63 | 3 at round0; 3 at round1, stable |
| 1 | 945 | 3, 8, 23,716 at rounds0,1,2 |
| 2 | 27,405 | No retained class-count trace located |
| 3 | 1,562,085 | No retained class-count trace located |

The depth-one record stops when round two separates the pair; its two
per-graph class counts are 13,462 and 10,831. It does **not** supply later
rounds or stable closure. Sources are
`results/depth_probe_r0_stable_tail/pairs/pair_000360.json` and
`results/depth_probe_r1_stable_tail/pairs/pair_000360.json`. These are retained
local experiment records, not necessarily shipped release artifacts.

The verified automorphism bound in
`publication/evidence/autodl_r3_orbital_lower_bounds_v1.json` gives, for the
obstructing depth-three carrier,
at least `1,562,085^2 / 32 = 76,253,423,350.78125` orbital positions, hence at
least 76,253,423,351 integer positions: more than 305 GB for one float32 channel.
This rules out the current explicit orbital-state execution within 80 GB. It
is **not** a lower bound on the number of finite-round WL classes, or on every
possible exact executor. The new route could evade that particular bound if
its classes and sparse transition tables remain small and can be constructed
without enumerating the orbitals. The rapid depth-one class growth means that
neither condition is established for depth three.

## Bounded next steps

1. Implement small-carrier transition plans for both current backbones, reusing
   the exact signatures and adding certified transpose/endpoint maps and
   per-layer readout weights.
2. Compare unchanged weights, all-layer outputs and parameter gradients against
   dense execution for multiple layers, both normalization choices, asymmetric
   intermediate class states, relabelings and empty/disappearing carriers.
   Audit every transition on small graphs, including node matvec coefficients.
3. Measure class counts **and nonzero transition counts** on feasible BREC
   carriers with preparation caps. Report a resource failure when compilation
   exceeds a cap; do not reuse early-stopped traces as complete layer plans.
4. Only then investigate an implicit, line-incidence-based transition compiler
   for the large carriers. Existing code does not provide one. Feasibility at
   four neural layers and depth three remains an open engineering/research
   question, with no present all-400 or 80-GB guarantee.
