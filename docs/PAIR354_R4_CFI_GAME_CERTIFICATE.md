# BREC pair 354 at line depth four: a complete CFI game certificate

## Result and convention bridge

Let \(X_0,X_1\) be the left and right graphs of BREC pair 354.  The
source-bound backbone audit identifies them, by explicit adjacency-verified
bijections, with the even and odd standard CFI graphs on the seven-vertex base
\(B\) below.  Then

\[
L^4(X_0)\equiv_{\mathrm C^3}L^4(X_1).
\]

Equivalently, Duplicator wins the bijective three-pebble game on these two
fourth line graphs.  The paper's stable joint ordered-pair refinement
(folklore \(2\)-WL, or ordered-pair \(2\)-FWL) is exactly the
three-variable-counting-logic process:

\[
G\equiv_{\mathrm C^3}H
\quad\Longleftrightarrow\quad
G\equiv_{\text{paper-}3\text{-WL}}H.
\]

The graph-level arity shift also identifies this joint pair process with the
GNN literature's separate-coordinate triple-state \(3\)-WL presentation.  It
does not introduce a fourth logic variable: the standard shift is
\((k-1)\)-FWL \(\equiv k\)-WL \(\equiv\mathrm C^k\).  In this repository the
literal pair/triple equivalence is checked by
`ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent`
in `lean/ILGProof/PairRefinement/ArityShift.lean`.
The external convention is stated explicitly in Remark 2 of Huang and Villar,
[*A Short Tutorial on the Weisfeiler-Lehman Test and Its
Variants*](https://arxiv.org/abs/2201.07083).

Consequently BREC pair 354 is **not separated at line depth four** by the
paper's reference test.  This is an unbounded-game proof, not evidence from a
bounded refinement screen.

The executable certificate is
`experiments/brec/audit_pair354_r4_cfi_game.py`.  It reconstructs both CFI
mates, checks every one of the 400,110 line-depth-four histories on each side,
checks the seven one-defect partial lifts, and verifies the complete finite
support/defect strategy.

## 1. The pinned base and its CFI mates

Put

\[
A=\{1,2,3\},\qquad R=\{4,5,6\}.
\]

The base \(B\) has vertex set \(\{0,1,\ldots,6\}\) and edge set

\[
E(B)=\{0a:a\in A\}\cup\{ar:a\in A,r\in R\}
      \cup\binom R2.
\]

Thus \(A\) is independent, \(R\) is a triangle, every vertex of \(A\) is
joined to every vertex of \(R\), and \(0\) is joined precisely to \(A\).
Its graph6 string is `Fs\zw`.

For \(\epsilon\in\mathbb F_2^{E(B)}\), write
\(\operatorname{CFI}(B,\epsilon)\) for the following standard CFI graph.
For every base incidence \(v\in e\) and \(b\in\mathbb F_2\), it has a port
\(p(v,e,b)\).  For every even set \(S\subseteq\delta_B(v)\), it has a middle
vertex \(m(v,S)\).  Its internal and cross edges are

\[
m(v,S)\sim p(v,e,\mathbf 1_{e\in S}),
\]

\[
p(u,e,b)\sim p(v,e,b+\epsilon_e)
\qquad(e=uv).
\]

The even mate has \(\epsilon=0\).  The odd mate has
\(\epsilon'_{\{5,6\}}=1\) and all other coordinates zero.  The pinned
backbone manifest certifies that these are respectively the left and right
graphs of BREC pair 354, including the exact coordinate bijections and
canonical graph certificates.

## 2. Line histories and their base support

A vertex of \(L^r(G)\) has its canonical recursive history: at the first
level it is an edge of \(G\), and at every later level it is an unordered pair
of adjacent histories from the preceding level.  Let \(E_0(x)\subseteq E(G)\)
be the union of the root edges occurring in the history of \(x\).

### Lemma 2.1 (root-edge support at depth four)

For every \(x\in V(L^4(G))\), the root graph induced by \(E_0(x)\) is
connected and

\[
3\leq |E_0(x)|\leq4.
\]

#### Proof

At level one a history is one root edge.  At level two it is two distinct root
edges sharing a root vertex.  A level-three history is an edge between two
level-two histories which share one level-one history; hence its root support
is connected and has three root edges.  A level-four history joins two
level-three histories which share one level-two history.  Each can add at most
one root edge to the common two-edge support, so their union is connected and
has at most four root edges.  The two level-three endpoints are distinct, so
the union cannot have fewer than three root edges. \(\square\)

For a CFI root, define the *middle support* of a line history \(x\) by

\[
M(x)=\{v\in V(B):E_0(x)\text{ contains an internal CFI edge at gadget }v\}.
\]

Equivalently, \(v\in M(x)\) exactly when some root middle vertex over \(v\)
occurs in the recursively expanded history.

### Lemma 2.2 (complete depth-four support lemma)

For every \(x\in V(L^4(\operatorname{CFI}(B,\epsilon)))\):

1. \(M(x)\) is nonempty;
2. \(M(x)\) is either a singleton or the two endpoints of an edge of \(B\);
3. every root port \(p(v,e,b)\) occurring in the history has
   \(e\in\delta_B(M(x))\), where \(\delta_B(M)\) denotes all base edges with
   at least one endpoint in \(M\).

#### Proof

Cross CFI edges form a matching: each port has exactly one cross neighbor.
Since the root-edge support in Lemma 2.1 is connected and has at least three
edges, it cannot consist only of cross edges.  Hence \(M(x)\neq\varnothing\).

Suppose internal root edges occur in \(k\) distinct base gadgets.  Connecting
those gadgets inside a root-CFI subgraph needs at least \(k-1\) cross edges in
addition to at least one internal edge per gadget.  Indeed, a passage from one
cross edge to another inside a base gadget necessarily uses an internal edge:
distinct ports are never adjacent, while a port's only non-middle neighbor is
its unique cross mate.  Thus the support has at least \(2k-1\) root edges.
Lemma 2.1 gives \(2k-1\leq4\), so \(k\leq2\).  The same passage observation
shows that the base gadgets carrying internal edges form a connected base
subgraph.  Therefore, when \(k=2\), the two vertices are adjacent in \(B\).

Finally take an occurring port \(p(v,e,b)\).  If one of its incident support
edges is internal, then \(v\in M(x)\).  Otherwise its support edge is its
unique cross edge over \(e=vw\).  This edge is not an isolated component of
the connected root support, so the port at its other endpoint must continue
through an internal edge at \(w\).  Hence \(w\in M(x)\).  In either case
\(e\in\delta_B(M(x))\). \(\square\)

For each admissible support \(M\), put

\[
\mathcal H_M^\epsilon
 =\{x\in V(L^4(\operatorname{CFI}(B,\epsilon))):M(x)=M\}.
\]

These sets are a disjoint, exhaustive partition.  The verifier independently
expands every actual history and checks that the occurring support classes are
exactly the seven singletons and fifteen base edges.  It also checks the exact
class cardinalities on both mates.

### Lemma 2.3 (what a stationary history fixes)

Let two CFI gauge maps send the same history \(x\) to the same target by
agreeing on every gauge coordinate over the base edges
\(\delta_B(M(x))\).  Then the two induced maps agree on every root vertex and
every recursive node occurring in \(x\).

#### Proof

The image of a middle vertex over \(v\in M(x)\) depends on the complete vector
of gauge coordinates on \(\delta_B(v)\), which is contained in
\(\delta_B(M(x))\).  By Lemma 2.2, every occurring port also lies over a base
edge in \(\delta_B(M(x))\).  The maps therefore agree on all root vertices in
the history and hence, recursively, on the history itself. \(\square\)

The verifier checks the sharper literal statement for all 400,110 histories:
the set of base-edge variables fixed by a history is exactly
\(\delta_B(M(x))\).  The proof above needs only containment for ports and the
fact that each occurring middle fixes its full star.

## 3. One-defect gauges

Let \(\epsilon,\epsilon'\) be the even and odd twist vectors.  A gauge is an
incidence assignment

\[
a=(a_{v,e}:v\in e)\in\mathbb F_2^{2E(B)}
\]

satisfying, for every \(e=uv\),

\[
a_{u,e}+a_{v,e}=\epsilon_e+\epsilon'_e. \tag{3.1}
\]

Its local parity is

\[
\partial a(v)=\sum_{e\ni v}a_{v,e}.
\]

Because the two twist vectors have opposite total parity, the number of
vertices with \(\partial a(v)=1\) is odd.  We use gauges with exactly one such
vertex \(w\), called the defect.

### Lemma 3.1 (one-defect partial isomorphism)

If \(a\) satisfies (3.1) and \(\partial a=\mathbf 1_w\), then

\[
\phi_a:p(v,e,b)\longmapsto p(v,e,b+a_{v,e}),
\]

\[
\phi_a:m(v,S)\longmapsto
 m\bigl(v,S\mathbin\triangle\{e:a_{v,e}=1\}\bigr)
 \qquad(v\neq w)
\]

is an induced graph isomorphism

\[
\operatorname{CFI}(B,\epsilon)-\{m(w,S):|S|\text{ even}\}
\ \cong\
\operatorname{CFI}(B,\epsilon')-\{m(w,S):|S|\text{ even}\}.
\]

#### Proof

For \(v\neq w\), the translating incidence set has even cardinality, so it
bijects even subsets with even subsets.  Port maps are bit translations and
are bijective.  Internal adjacency is preserved by the same incidence-bit
translation.  Equation (3.1) is exactly the condition that every cross edge
is carried to a cross edge with the target twist.  Applying the same
translations in reverse proves reflection of adjacency as well. \(\square\)

Because line graphs are functorial under induced isomorphisms, \(\phi_a\)
lifts through four line steps.  In particular, if \(w\notin M\), it gives a
bijection

\[
\Phi_{a,M}:\mathcal H_M^\epsilon\longrightarrow
            \mathcal H_M^{\epsilon'}. \tag{3.2}
\]

Surjectivity in (3.2) is important: the inverse one-defect partial
isomorphism is defined on every target history in the same class, since those
histories also avoid middles over \(w\).  The base tags are unchanged, so the
support class is preserved.  The verifier constructs all seven gauges and
checks, at every line level, that the partial lift's domain and image are
*exactly* the histories avoiding the defect.

### Lemma 3.2 (moving the defect while fixing histories)

Let \(a\) have sole defect \(w\).  For a base path \(P\) from \(w\) to
\(w'\), add \(1\) to both incidence coordinates of every edge of \(P\).
The resulting gauge \(a^P\) still satisfies (3.1) and has sole defect \(w'\).
If \(P\) lies in \(B-U\), then \(a^P=a\) on every incidence over
\(\delta_B(U)\).

#### Proof

Adding the same bit at both ends of a base edge preserves (3.1).  The path's
mod-two degree vector is \(\mathbf 1_w+\mathbf 1_{w'}\), so it moves the sole
local-parity defect from \(w\) to \(w'\).  Every edge of \(B-U\) has both
endpoints outside \(U\), hence no path edge belongs to \(\delta_B(U)\).
\(\square\)

## 4. The residual connectivity property of this base

Let \(\mathcal S\) consist of the singletons of \(V(B)\) and the endpoint
sets of the edges of \(B\).  These are all possible depth-four supports.

### Lemma 4.1 (two-support residual connectivity)

For any \(M_1,M_2\in\mathcal S\), the induced graph

\[
B-(M_1\cup M_2)
\]

is connected and has at least three vertices.  The statement remains true if
either support is empty (an unoccupied pebble).

#### Proof

Each member of \(\mathcal S\) contains at most two vertices, so at least three
base vertices remain.  Moreover, because \(A=\{1,2,3\}\) is independent,
each singleton or base edge contains at most one vertex of \(A\).  Hence at
least one vertex of \(A\) remains after deleting two supports.

If a vertex of \(R\) remains, every remaining vertex of \(A\) is adjacent to
every remaining vertex of \(R\), the remaining vertices of \(R\) form a
clique, and vertex \(0\), if present, attaches to the remaining vertex of
\(A\).  The residual is connected.

If no vertex of \(R\) remains, two supports cover all three vertices of
\(R\).  One support must contain an edge inside the triangle \(R\), and the
other contains the third vertex of \(R\).  Neither deletion can also contain
\(0\), since \(0\) has no neighbor in \(R\).  Thus \(0\) remains, as do at
least two vertices of \(A\), and the residual is a connected star on at least
three vertices. \(\square\)

The verifier checks all 529 ordered pairs of supports, including the empty
support, rather than relying only on this case proof.

## 5. Duplicator's complete strategy

Use the standard bijective three-pebble game for \(\mathrm C^3\).  The
following is Duplicator's invariant after every completed move, also allowing
some pebbles to be unoccupied:

> There is a gauge \(a\) with sole defect \(w\), outside the middle supports
> of all currently pebbled histories, such that all current pebble
> correspondences are induced by the one common fourth line lift of
> \(\phi_a\).

The invariant is initially true: choose any one-defect gauge.  Such a gauge
exists explicitly by putting the odd twist at one endpoint of \(\{5,6\}\);
Lemma 3.2 moves that defect to any desired base vertex.

Suppose Spoiler lifts one pebble.  Let \(x_1,x_2\) be the two surviving
histories (with empty support for an unoccupied pebble), put

\[
U=M(x_1)\cup M(x_2),
\]

and let \(a\) and \(w\) witness the invariant.  Duplicator must announce one
global bijection before Spoiler chooses the incoming history.  She constructs
it as follows.

An actually selected incoming carrier vertex always has nonempty support by
Lemma 2.2.  The empty support is only bookkeeping for a pebble that has not yet
been placed, so the same argument covers the initial one- and two-pebble
positions.  Under a convention that allows a lifted pebble to remain
unoccupied, use the empty incoming support, keep \(w_\varnothing=w\), and make
no carrier-class assignment on that vacuous branch.

For every \(M\in\mathcal S\), Lemma 4.1 says that \(B-U\) is connected and
has at least three vertices.  Since \(|M|\leq2\), choose

\[
w_M\in V(B)\setminus(U\cup M).
\]

Choose a path \(P_M\) from \(w\) to \(w_M\) inside \(B-U\), and let
\(a_M=a^{P_M}\).  Lemma 3.2 and Lemma 2.3 show that \(a_M\) induces exactly
the already fixed images of \(x_1,x_2\).  Its defect avoids
\(M(x_1)\cup M(x_2)\cup M\).  By (3.2), it supplies a bijection on the entire
incoming support class.  Define

\[
f\big|_{\mathcal H_M^\epsilon}=\Phi_{a_M,M}
\qquad(M\in\mathcal S). \tag{5.1}
\]

Equation (5.1) is a bijection announced before Spoiler's choice.  Indeed, the
sets \(\mathcal H_M^\epsilon\) are a disjoint exhaustive partition of the
source, the corresponding target classes are also disjoint and exhaustive,
and each restriction is a bijection onto the target class with the same
\(M\).  If Spoiler plays from the target side, Duplicator uses the inverse of
the same global bijection.

After Spoiler chooses \(x\in\mathcal H_M^\epsilon\), Duplicator answers with
\(f(x)\).  The single gauge \(a_M\) now induces all three pebble
correspondences, and its defect lies outside all three middle supports, so the
invariant is restored.  All pebbled histories lie in the fourth iterated line
graph of the root with the defect's middle fibre deleted.  Lemma 3.1 and four
functorial line lifts therefore preserve and reflect equality and adjacency
among the three pebbles.  The current pebble map is a partial isomorphism.

This handles every replacement move forever.  Duplicator wins the bijective
three-pebble game, which proves \(\mathrm C^3\)-equivalence and hence
paper-\(3\)-WL equivalence.

## 6. Executable finite certificate

Run from the `ilg-tower` repository root:

```text
PYTHONPATH=src python -m experiments.brec.audit_pair354_r4_cfi_game
```

The output certificate contains:

- the content-addressed binding to the exact BREC pair;
- both complete 400,110-history support arrays and their hashes;
- the exact singleton/edge support histogram on both mates;
- all seven one-defect root partial isomorphisms lifted through four line
  carriers, with domain/image and map hashes at every level;
- all 39,094 valid ordered three-support/defect states;
- a complete deterministic response kernel indexed by survivor-support union,
  current defect, and incoming support;
- verification of all 2,580,204 pebble-replacement obligations; and
- SHA-256 hashes of the proof, source set, state table, residual table, and
  strategy kernel.

The response kernel chooses the least allowed new defect and the
lexicographically first shortest residual path.  This deterministic choice is
only for reproducibility; the proof uses any allowed defect and path.

## Scope

The result is pair-specific and depth-specific.  It does not assert that CFI
equivalence, quantum isomorphism, or paper-\(3\)-WL equivalence is preserved by
line graphs in general.  The strategy succeeds here because depth-four
histories have singleton/edge middle support and this particular base remains
connected on at least three vertices after deleting any two such supports.
