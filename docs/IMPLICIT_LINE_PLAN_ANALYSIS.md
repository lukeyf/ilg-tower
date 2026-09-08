# An implicit finite-round executor for iterated line graphs

This is a formulation and feasibility analysis, not an implemented compiler or
a claim that all 400 depth-three BREC cells fit on one GPU. The most concrete
new result is an exact compiler for the **first neural interaction layer on
line graphs of regular graphs**. A decision-diagram formulation gives a
non-circular route for extending the compiler, but its intermediate size is
uncontrolled. Later rounds are the central research problem.

The aim is to keep the prescribed graph encoder, its features, parameters and
message multiplicities. We should change where repeated computations are
stored and evaluated, rather than change the graph by pruning edges or change
the model by reducing its width.

## 1. What is already possible, and what remains missing

The [previous exact-color executor](../../ilg-wl/experiments/neural_expressivity/exact_color_quotient.py)
already computes one learned vector per finite-round refinement class, with
exact weighted replacement messages. Its preparation still constructs dense
relation matrices, keeps one uint32 pair-color matrix per graph per round,
and examines every replacement for every target pair. Its certified mode
checks full signatures rather than trusting hash collisions, but this changes
the trust boundary, not the size of the domain it visits.

For pair 345 at r=3, N=109,156. One uint32 pair-color matrix is 47.66 GB;
two graphs and initialization plus four rounds occupy 476.60 GB before other
metadata. The old compiler's default four-row uint64 certification buffer
alone is 381.28 GB. At the largest carrier order 1,562,085, one uint32 matrix
is 9.76 TB. Moving those matrices to host memory does not solve the problem.

The current tower [endpoint quotient prototype](../src/ilg_tower/neural/quotient_endpoint.py)
has the same preparation boundary, and targets a bilinear prototype rather
than all production backbones. The production orbital/Fourier backends store
one vector for every orbit of ordered pairs. Finite-round WL classes may merge
many such orbits; the full-orbital lower bounds in
[the retained capacity analysis](R3_96GB_CAPACITY.md) therefore do not rule out
an efficient finite-round executor.

Three quantities must be kept separate:

1. The number of carrier vertices N.
2. The number of occurring round-t pair classes C_t.
3. The size of the weighted transitions, either their nonzero count T_t or
   the size of an exact factorized representation.

Small C_t alone is insufficient: transitions may be large, and discovering
them may require much more work than storing them. Compilation must avoid
the large pair space from the outset.

## 2. A compact grammar for the depth-three carrier

Let K=L(G). Its vertices are the edges of G. A vertex of L^3(G)=L^2(K) has
the unique form

\[
 x=\bigl\{\{a,b\},\{a,c\}\bigr\},\qquad
 b,c\in N_K(a),\quad b\ne c .
\]

The center a is unique because it is the intersection of the two distinct
edges of K. Thus a vertex can be represented by a center root-edge and an
unordered pair of its neighboring root-edges. This yields the exact size

\[
 |V(L^3G)|=\sum_{a\in V(K)}\binom{d_K(a)}2.
\]

There is no need to construct the edges or adjacency matrix of L^3(G) to
test equality or adjacency of these objects. For two histories x and y,
equality means equality of their two-element sets of K-edges; distinct
histories are adjacent exactly when those sets intersect. These predicates
are finite combinations of edge-identity tests.

For symbolic compilation it can be preferable to keep ordered triples
(a,b,c), excluding b=c, rather than introduce a label-dependent b<c test.
Each true carrier vertex then has exactly two encodings, exchanged by
(a,b,c) -> (a,c,b). Provided every predicate respects that exchange:

- a sum over replacement encodings is divided by 2;
- a count of ordered target-pair encodings is divided by 4;
- all these divisions must be checked to be exact integers.

Treating the two encodings as different carrier vertices would be wrong.
There are no fixed points of the exchange because b and c are distinct.
At r=0 and r=1 the natural vertex/root-edge domains need no such duplication;
r=2 uses unordered adjacent pairs of root-edges.

**Support lemma.** A vertex of L^r(G) uses at most r+1 root vertices; adjacent
vertices have root-support differences of size at most one in either
direction. This does not mean the support alone identifies the history.
For r=0 the statement is immediate. If adjacent depth-r histories are
{a,b} and {a,c}, then b is adjacent to a at depth r-1. Their support
difference is contained in supp(b) \ supp(a), which has size at most one by
induction. A single new history joins two adjacent previous histories, so
its support increases by at most one. Their union remains connected.
In particular, a depth-three vertex uses at most four root vertices, a pair
at most eight, and a replacement triple at most twelve.

These bounds justify finite endpoint-variable grammars. They do not imply
that all assignments of those variables can be enumerated affordably, or
that later colors depend only on the induced graph on their root support.

The pinned [all-pair growth receipt](../publication/evidence/brec_growth_v1.json)
has 400 pairs and verifies max |V(G)|=198 and max |V(LG)|=945 over all
800 sides. A dense integer matrix on K=L(G) can therefore be practical even
when one on L^3(G) cannot be stored.

## 3. Exact first-round compression for regular roots

Let H be a finite simple d-regular graph, X=L(H), N=|V(X)|=|E(H)| and
k=2d-2. Empty carriers are handled separately. Write mu(x,y) for the number
of common neighbors in X. If x={u,v} and y={u,w} are adjacent vertices of X,

\[
 \mu(x,y)=d-2+\mathbf1_{\{v,w\}\in E(H)}.
\]

Their common neighbors are the other d-2 edges at u, together with the
possible edge {v,w}. If x={u,v} and y={s,t} are disjoint H-edges, then

\[
 \mu(x,y)=\#\{\text{H-edges between }\{u,v\}\text{ and }\{s,t\}\}
 \in\{0,1,2,3,4\}.
\]

The first ordered-pair refinement signature is determined by diagonal versus
adjacent versus disjoint and by mu. With atomic colors 0=diagonal,
1=adjacent and 2=distinct nonadjacent, its nonzero replacement counts are:

| Target type | Replacement-color pair | Count |
| --- | --- | ---: |
| diagonal | (0,0), (1,1), (2,2) | 1, k, N-k-1 |
| adjacent | (0,1), (1,0) | 1 each |
| adjacent | (1,1), (1,2), (2,1), (2,2) | mu, k-1-mu, k-1-mu, N-2k+mu |
| disjoint | (0,2), (2,0) | 1 each |
| disjoint | (1,1), (1,2), (2,1), (2,2) | mu, k-mu, k-mu, N-2-2k+mu |

Each row of the resulting transition matrix sums to N. Only occurring
classes are kept. There are at most one diagonal, two adjacent and five
disjoint classes: **at most eight first-round classes**.

The same bound applies after any positive line depth when G is regular and
the carrier is nonempty, because regularity is preserved. If G has degree
d_0, the degree at depth j is 2^j(d_0-2)+2 while that carrier is nonempty.
For the largest BREC roots, d_0=30, H=L^2G has degree 114 and X=L^3G has
degree 226. The asymmetric degree-18 roots responsible for some full-orbital
failures also satisfy the lemma. The moderate large carriers 345 and 352
have irregular roots, so this eight-class statement is not asserted for them.

This is a bound on structural classes, hence on distinct first-layer vectors
of each current encoder with atomic initialization, for every choice of
parameters. Pointwise MLPs and LayerNorm cannot break equality inside one
class. The node state in the first G2N2 layer is also constant on regular X.
Two graphs with different N or d may use different signatures; the assertion
is per graph, or jointly for graphs with the same N and d.

### First-round multiplicities without target-pair enumeration

Let T(H) count triangles. The ordered adjacent-pair class with
mu=d-1 has multiplicity 6T(H); the other has multiplicity Nk-6T(H).
The diagonal class has multiplicity N.

For disjoint edges, let D_t count ordered pairs with mu=t. An unordered
four-vertex set S and a perfect matching in H[S] give two ordered
disjoint-edge pairs. The four possible cross edges are exactly the edges of
H[S] other than that matching. Therefore

\[
 D_t=2\sum_{\substack{|S|=4\\|E(H[S])|=t+2}}
       \operatorname{pm}(H[S]).
\]

In terms of induced four-vertex graphlet counts in H,

\[
\begin{aligned}
 D_0&=2\,\#(2K_2),\\
 D_1&=2\,\#P_4,\\
 D_2&=2\,\#\text{paw}+4\,\#C_4,\\
 D_3&=4\,\#\text{diamond},\\
 D_4&=6\,\#K_4.
\end{aligned}
\]

The paw is a triangle with one pendant edge; the diamond is K4 minus one
edge. D_0 can be obtained by subtracting D_1,...,D_4 from
N(N-1)-Nk, avoiding a disconnected graphlet enumeration.

For r=3 set K=L(G) and H=L(K). These induced graphlets in H correspond
exactly to the following **chosen four-edge subgraphs of K**:

| Induced graphlet in H=L(K) | Chosen four-edge pattern in K |
| --- | --- |
| P4 | P5, a path of four edges |
| paw | a three-star with one arm extended by one edge |
| C4 | C4 |
| diamond | a triangle with one pendant edge |
| K4 | K1,4 |

The selected edge sets need not induce those graphs in K. Unselected chords
do not change adjacency between the four selected vertices of L(K).
Each connected pattern has the stated line graph, and the inverse incidence
patterns can be checked directly. There is no triangle/claw ambiguity for
these connected four-edge roots.

Triangle counts also descend one level:

\[
 T(L(K))=\sum_{v\in V(K)}\binom{d_K(v)}3+T(K).
\]

The four-edge pattern counts can be computed using injective homomorphism
counts, without enumerating four-subsets of H or pairs of X. An explicit
finite recipe for a pattern F is

\[
 \operatorname{inj}(F,K)=
 \sum_{\pi\in\Pi(V(F))}
 \left[\prod_{B\in\pi}(-1)^{|B|-1}(|B|-1)!\right]
 \operatorname{hom}(F/\pi,K).
\]

Looped quotient patterns contribute zero; repeated edges can be removed
for a simple host. Divide by |Aut(F)| to count chosen edge-subgraphs. The
automorphism orders for P5, extended three-star, C4, paw and K1,4 are
2, 2, 8, 2 and 24. This identity follows by Möbius inversion over equality
partitions of a homomorphism's vertices.

All relevant quotient patterns have at most four edges. Their connected
components are trees, triangles with possible attachments, or four-cycles,
so these counts reduce to degree, neighbor-intersection and short-walk
integer calculations on K. A direct variable-elimination implementation
needs tables on at most three K-vertices, never on X-pairs. Counts may
require larger-than-64-bit intermediates under a general input contract;
use exact integers or checked bounds, not floating GEMM as an exact oracle.
This is a concrete finite counting recipe, not an implemented optimized
routine or a measured timing claim.

Consequently, the first-layer transition, class weights and nonlinear
readout can be evaluated with at most eight learned pair vectors, using
structural counts computed on K, for these regular depth-three carriers.
No motif count is supplied as an additional input feature: the counts are
the exact multiplicities of the original GNN computation.

### Why this does not finish later layers

The first partition is not asserted to be coherent or stable. Counts of
length-two paths through its classes can vary within a first-round class.
Selecting one representative from each of the eight classes and assuming
its counts work everywhere would be circular and can change the model.
To proceed, keep the class-membership predicates, not just the eight
vectors and their global multiplicities.

There is nevertheless a useful second-round query. For X=L(H), fix target
H-edges x and y, and let S contain their at most four endpoints in H.
Classify every H-vertex outside S by its adjacency mask to S, at most
16 masks; treat vertices of S separately to preserve equality. Counts of
edges between these types determine the complete second-round signature
of (x,y), because a replacement is an H-edge and each first-round color
is determined by the endpoint adjacency pattern.

When H=L(K), these types classify K-edges. If d_a(v) counts incident K-edges
of type a at K-vertex v, the number of H-edges between distinct types a,b
is sum_v d_a(v)d_b(v), and within one type it is sum_v binom(d_a(v),2).
Every adjacent pair of distinct K-edges has a unique shared endpoint.
This provides an exact representative-signature query using K-incidence,
without looping over all X-replacements. It still does not partition all
X-pairs without visiting them. Symbolically grouping that query's equal
outputs is the next compiler problem.

## 4. A non-circular symbolic compiler formulation

Use reduced ordered algebraic/multi-terminal decision diagrams over the
history grammar, with exact integer terminals. Equality, adjacency and
validity are compiled from the small K-incidence relation. The data
structure shares equal subfunctions; it does not merge histories merely
because their unlabelled supports look alike.

Decision diagrams provide canonical representations for a fixed variable
ordering, but can have exponential size. This is an established tradeoff,
not a promise of compression on BREC:
[Bryant, 1986](https://www.cs.cmu.edu/~bryant/pubdir/ieeetc86.pdf).
Integer-valued terminal functions and matrix operations are the setting of
[Bahar et al., 1997](https://iris.polito.it/handle/11583/2501497).

Let T be the ordered history domain above, with two encodings per vertex.
Let P_t(x,y) be the round-t color function on valid histories, respecting
both endpoint exchanges. Its exact next histogram is the integer function

\[
 F_t(x,y,a,b)=\frac12
 \sum_{z\in T}
   \mathbf1[P_t(x,z)=a]\,
   \mathbf1[P_t(z,y)=b].
\]

The next color is the injective encoding of P_t(x,y) and the **entire
function** F_t(x,y,.,.). A concrete canonical construction is:

1. Form the two class-indicator diagrams, sharing history subexpressions.
2. Multiply and eliminate the replacement-history variables by exact
   summation, enforcing grammar validity.
3. Divide the resulting integer counts by two and check divisibility.
4. Use a fixed diagram order in which target-history variables precede
   the old-color variables a,b. For a fixed target, the residual subdiagram
   is then a canonical representation of its complete histogram.
5. Intern the pair consisting of predecessor color and residual histogram
   subdiagram. Replace each reachable residual by the resulting next-color
   label to obtain P_{t+1}, without enumerating target assignments.
6. Count target assignments to obtain class multiplicities, dividing by four.
   Recover transpose, diagonal, endpoint and predecessor maps required by
   the current backbones, verifying their constancy on each class.

A synchronized traversal with the predecessor-color diagram handles step 5
when a histogram residual is shared by targets with different old colors.
Invalid bit encodings and invalid histories are masked out, and skipped
diagram variables contribute their exact number of valid assignments.
All colors are indexing metadata; learned initialization uses only the
original atomic relations.

This is an actual inductive specification from P_0, not “assume the final
WL quotient is available.” It still may fail through diagram growth during
composition, elimination or reordering. Storing an unevaluated expression
and comparing only expression hashes is not an exact histogram comparison.
A canonical residual diagram or complete exact coefficient comparison is
needed; structural over-refinement must not be mislabeled the minimal WL
partition.

Variable elimination on these sum-product expressions should be optimized
using the scopes and sparsity of incidence factors. The framework of
[Abo Khamis, Ngo and Rudra, FAQ](https://arxiv.org/abs/1504.04044)
is directly relevant to that planning problem. Efficient execution depends
on the induced intermediate scopes and representation sizes, not only the
number of root vertices.

## 5. Retain factorized transitions and choose the neural contraction

The histogram residual for a next class c is already an exact representation
of M_t(c;a,b). Do not automatically expand it into a dense C-by-C-by-C tensor
or even a sparse table if a shared diagram is smaller.

For PPGN++ and G2N2, the pair-product branch is

\[
 \sum_{a,b}M_t(c;a,b)\,U(a)\odot V(b).
\]

A factorized sum-product contraction can exploit separability of the two
feature maps. The node branch uses the endpoint maps described in
[the existing finite-round design](FINITE_ROUND_NEURAL_EXECUTION.md).
The actual contraction cost must include the interaction between the
transition representation and the learned class-feature tables; it is not
automatically linear in the transition diagram's node count.

For unrestricted joint ReLU messages, exact weighted token chunks remain
available, but a compact M does not imply a low-rank nonlinear message
matrix. Entrywise nonlinearity generally destroys ordinary low-rank matrix
representations. Arbitrary numeric low-rank truncation therefore changes
the model.

The sine joint encoder has an additional exact identity. Per hidden channel,
if the factored preactivation is R_ig + u_g + L_gj,

\[
\begin{aligned}
 \sum_g\sin(\omega(R_{ig}+u_g+L_{gj}))
 &= [\sin(\omega R)\cos(\omega(U+L))]_{ij}\\
 &\quad+[\cos(\omega R)\sin(\omega(U+L))]_{ij},
\end{aligned}
\]

where (U+L)_gj=u_g+L_gj and the products are ordinary matrix products.
The second message affine map is applied after this sum, including N times
its bias. This is a rank-two separation of the additive sine kernel, not
a truncation of the graph-state matrices. It can use dense, orbital/Fourier
or finite-class weighted contractions while preserving the sine model.
It accelerates execution on manageable orbital algebras but does not by
itself eliminate their large number of stored states.

General homomorphism-count characterizations of WL motivate using exact
pattern contractions, but do not supply a bounded-size list of sufficient
patterns for every finite-depth, finite-width neural computation:
[Dell, Grohe and Rattan](https://arxiv.org/abs/1802.08876).
The [homomorphism-tensor framework](https://arxiv.org/abs/2111.11313)
is relevant to organizing labelled pattern contractions, not a proof that
their bases stay small for these inputs.

## 6. Recommended research sequence and stopping criteria

**First milestone: complete exact one-layer regular-root execution.**
Implement the finite graphlet-count recipe on K=L(G), the eight-class
transition, and all-layer-prefix readout. Compare against explicit
refinement and unchanged neural modules on small regular graphs. Then
compute these prefix plans for regular BREC roots, including the
asymmetric and largest-carrier cases. This milestone is concrete and
does not depend on a successful general decision-diagram compiler.

**Second milestone: certify a second-round partition symbolically.**
Implement the incidence-based representative query and a bounded diagram
representation of the full signature function. Start with regular roots
and the exact first partition. Measure diagram nodes, residual histogram
nodes, class counts, transition sizes, largest elimination intermediate,
integer bit lengths, CPU peak and compilation time. Record a resource
refusal rather than substitute a sampled partition when a cap is reached.

**Third milestone: extend the same contract to the prescribed layer count.**
Only after exact later-round transitions exist should the project claim a
complete executor for four or five layers. Use adaptive storage selection
between explicit small class tables and shared diagrams, while keeping
the layer count and model equations fixed. Generalize the first partition
to irregular roots using endpoint degrees and their exact signatures.

**Fourth milestone: amortize plans across training.**
Plans are independent of learned weights and can be reused across widths,
optimizer steps and compatible backbones. Relabel transport should avoid
replicating large plans, with provenance and independent numerical checks.
Do not simply copy one embedding 32 times and call that an independently
executed BREC reliability test. The previous optional quotient protocol's
collapsed observations and ridge statistic differ from the current runner.

Reject the following shortcuts:

- Treating automorphism orbits as the smallest required neural states.
- Inferring later-round closure from the eight first-round classes.
- Using only class counts, degrees, moments or sampled replacement tokens
  where the original model needs the complete weighted transition.
- Replacing history objects by their root-support sets or support isomorphism
  types; different histories can have the same support.
- Asserting that an incidence factorization of adjacency stays low-rank
  after arbitrary learned entrywise nonlinearities.
- Replacing all-pair enumeration by an equally large enumeration of endpoint
  assignments and calling the compiler implicit.
- Treating a small final plan as evidence of a small preparation peak.
- Treating a compiler resource failure as a nonseparation result.

The most promising outcome is a hybrid: an analytic first prefix, exact
incidence-based symbolic refinement for later classes, factorized transition
contractions, and the sine-specific product identity where that model is
selected. Whether it completes all hard BREC depth-three cells remains
unanswered until the later-round compiler sizes are measured.

## 7. Bounded checks performed for this analysis

No GPU jobs or large graph constructions were run. Independent NetworkX
checks verified the five graphlet-lift identities on all 53 atlas graphs
with at most five vertices, enumerating chosen four-edge subgraphs and
induced four-vertex line-graph subgraphs separately. The common-neighbor
formulas and eight-class bound were checked on all 26 regular nonempty
atlas graphs with at most seven vertices. The adjacent and disjoint
first-class multiplicity formulas were independently checked on the same
26 regular roots. All 1,734 ordered-pair replacement histograms were also
enumerated literally and compared with the complete transition table above.
All checks passed. Some regular roots have empty line
carriers; the retained receipt reports that count separately.

The [bounded audit script](../publication/evidence/executor_formulation_v1/audit_line_prefix.py)
and [CPU receipt](../publication/evidence/executor_formulation_v1/line_prefix_cpu.json)
retain the per-graph checks, NetworkX version and script/content hashes.
Reproduce with Python and NetworkX:

    python publication/evidence/executor_formulation_v1/audit_line_prefix.py

The pinned growth receipt was read to verify the 400-pair coverage and
max |LG|=945. Direct root-degree inspection confirmed regularity for
representative obstruction pairs 146, 360 and 363 and irregularity for
333, 343, 345 and 352. These are bounded consistency checks and derivations,
not implementation or full-benchmark validation of the proposed compiler.
