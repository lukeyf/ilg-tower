# BREC pair 354 has exact minimum line depth six

## Result and convention

Let \(X_0,X_1\) be BREC pair 354 in dataset order.  The pinned CFI
backbone certificate identifies them with the even and odd standard CFI
graphs over the seven-vertex base used in the depth-four and depth-five
certificates.  Then

\[
L^5(X_0)\equiv_{\mathrm C^3}L^5(X_1),
\qquad
L^6(X_0)\not\equiv_{\mathrm C^3}L^6(X_1).
\]

Consequently the **exact first separating line depth is six**.  Here
\(\mathrm C^3\) is the bijective three-pebble invariant, equivalently the
paper's joint ordered-pair \(2\)-FWL process (paper-\(3\)-WL).  The local
arity-shift theorem
`ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent`
in `lean/ILGProof/PairRefinement/ArityShift.lean` binds this convention to
the paper's separate-coordinate triple-state presentation.

The lower bound is the unbounded-game certificate in
`PAIR354_R5_CFI_GAME_CERTIFICATE.md`.  This document proves the upper bound
by interpreting a much smaller graph inside each sixth line carrier.  The
interpretation uses only the companion one-step reflection of ordinary stable
algebras and its unsigned-incidence compression identity, iterated six times.
The two interpreted graphs have 20,544 vertices.  A deterministic
exact-positive refinement separates them at round three.  No part of the
argument materializes either 1,301,929,854-vertex sixth line graph.

## 1. Middle vertices and the macro graph

Write \(M\subseteq V(X_\epsilon)\) for the CFI middle vertices.  Ordinary
joint vertex refinement stabilizes after one proper refinement with eight
colors.  Three pure color classes, of sizes \(4,24,48\), have union exactly
\(M\); the other five classes contain only ports.  The color table is
literal and identical on the two mates.  Hence the diagonal selector
\(Z_M\) is a canonical coherent matrix and is transported by every
adjacency-preserving weak isomorphism of the stable root algebras.

Define \(J_\epsilon\) on the 76 middle vertices.  Two middles are adjacent
when they are joined in the root CFI graph by a path

\[
  m-p-p'-m'
\]

consisting of one internal edge, one cross edge, and one internal edge.
Equivalently, they are at root distance three.  The path is unique.  Each
\(J_\epsilon\) has exactly 1,008 edges.

At a middle \(m\), the incident edges of \(J_\epsilon\) are partitioned by
the base incidence (equivalently, the root port) used at \(m\).  Let
\(P_\epsilon\) be the graph whose vertices are the 1,008 edges of
\(J_\epsilon\), with two vertices adjacent precisely when their two macro
edges share a middle and use **different** base incidences there.  Thus

\[
 |E(P_\epsilon)|=20,544.
\]

A vertex of

\[
 Q_\epsilon:=L(P_\epsilon)
\]

is a nonbacktracking macro wedge \(a-m-c\).  Concatenating the two macro
paths gives a simple six-edge root path

\[
 a-p-p'-m-q-q'-c. \tag{1}
\]

Conversely every path of the form (1) gives one such wedge.  The graph
\(Q_\epsilon\) has 20,544 vertices and 819,264 edges.

The different-incidence condition is essential.  There are a further 5,664
same-incidence wedges in \(L^2(J_\epsilon)\).  Their two macro paths
backtrack through the same root port and produce a fourth-line, rather than a
sixth-line, history.  They are deliberately absent from \(P_\epsilon\).

## 2. Stable-prefix transport and the coherent selector

Put \(X_{\epsilon,i}=L^i(X_\epsilon)\).  For \(0\le i<6\), let
\(B_{\epsilon,i}\) be unsigned incidence from \(X_{\epsilon,i}\) to
\(X_{\epsilon,i+1}\).  For \(0\le a\le b\le6\), put

\[
 C^{(\epsilon)}_{a,b}
 =B_{\epsilon,a}B_{\epsilon,a+1}\cdots B_{\epsilon,b-1},
 \qquad C^{(\epsilon)}_{a,a}=I_{V(X_{\epsilon,a})}.
\]

The hypotheses of ordinary one-step reflection hold at every descent used
below.  Indeed, the pinned pair-354 CFI roots are connected graphs with 136
vertices, 378 edges, and minimum degree three.  A line graph of a connected
graph with an edge is connected, and
\(\delta(L(G))\ge2\delta(G)-2\).  Hence every \(X_{\epsilon,i}\) remains
connected with minimum degree at least three.  Moreover,
\(|V(L(G))|=|E(G)|\ge3|V(G)|/2\) whenever \(\delta(G)\ge3\), so every level
has more than four vertices.  No level is therefore \(K_3\), \(K_{1,3}\),
\(K_1\), \(K_2\), the paw, or the diamond.  In particular, each root
\(X_{\epsilon,i}\), \(0\le i<6\), is in the companion's
Whitney-general domain and outside its four separately treated small roots.
Both depth-six prefixes are therefore absolute-reflection admissible in the
paper's terminology.

### Lemma 2.1 (stable finite-prefix naturality)

Suppose

\[
 \Phi_6:\mathcal A(X_{0,6})\longrightarrow\mathcal A(X_{1,6})
\]

is an adjacency-preserving weak isomorphism of the top stable algebras.
Then ordinary one-step reflection, applied successively from level six to
level zero, gives adjacency-preserving weak isomorphisms

\[
 \Phi_i:\mathcal A(X_{0,i})\longrightarrow\mathcal A(X_{1,i})
 \qquad(0\le i\le6)
\]

such that, for every \(0\le i<6\) and
\(M\in\mathcal A(X_{0,i})\),

\[
 B_{0,i}^{\mathsf T}MB_{0,i}\in\mathcal A(X_{0,i+1}),
 \qquad
 \Phi_{i+1}\!\left(B_{0,i}^{\mathsf T}MB_{0,i}\right)
 =B_{1,i}^{\mathsf T}\Phi_i(M)B_{1,i}. \tag{2}
\]

#### Proof

At descent \(i\), apply the companion reconstruction interface with root
\(X_{\epsilon,i}\), line graph \(X_{\epsilon,i+1}\), and line-side map
\(\Phi_{i+1}\).  Its coherent root space contains
\(\mathcal A(X_{\epsilon,i})\), and its transported map restricts to an
adjacency-preserving weak isomorphism \(\Phi_i\) of those stable root
algebras.  Clause (P.4) of that interface, with \(U=V=B_{\epsilon,i}\) and
\(Z=M\), is exactly (2).  Downward induction constructs the whole chain.

The maps in the chain are compatible restrictions, not six independent
choices.  Indeed,
\(\mathcal A(X)=\operatorname{CC}\langle I,J,A_X\rangle\), and weak
isomorphisms preserve every operation used in coherent closure.  Two
adjacency-preserving restrictions must therefore agree on the whole stable
algebra.  No finer reflected algebra, relative-reflection theorem, or
pointwise-automorphism-invariance recursion is used. \(\square\)

### Corollary 2.2 (iterated ancestry-Gram naturality)

For every \(M\in\mathcal A(X_{0,0})\) and \(1\le j\le6\), the iterated
compression belongs to \(\mathcal A(X_{0,j})\) and

\[
 \Phi_j\!\left((C^{(0)}_{0,j})^{\mathsf T}MC^{(0)}_{0,j}\right)
 =(C^{(1)}_{0,j})^{\mathsf T}\Phi_0(M)C^{(1)}_{0,j}. \tag{3}
\]

#### Proof

The case \(j=1\) is (2) with \(i=0\).  If the identity holds at \(j-1\),
write

\[
 (C^{(0)}_{0,j})^{\mathsf T}MC^{(0)}_{0,j}
 =B_{0,j-1}^{\mathsf T}
   \left((C^{(0)}_{0,j-1})^{\mathsf T}MC^{(0)}_{0,j-1}\right)B_{0,j-1}
\]

and apply (2) with \(i=j-1\). \(\square\)

At the sixth line level define the two ancestry Grams, separately on each
mate, by

\[
 K_{\epsilon,{\rm all}}
 =(C^{(\epsilon)}_{0,6})^{\mathsf T}C^{(\epsilon)}_{0,6},
 \qquad
 K_{\epsilon,M}
 =(C^{(\epsilon)}_{0,6})^{\mathsf T}Z_{\epsilon,M}C^{(\epsilon)}_{0,6}.
 \tag{4}
\]

These are coherent matrices.  The root map transports \(I\) and, by the
shared stable middle-color definition, transports \(Z_{0,M}\) to
\(Z_{1,M}\).  Corollary 2.2 therefore transports both matrices under any
top-level weak isomorphism.

### Lemma 2.3 (universal depth-six ancestry energy)

For every vertex \(h\) of a sixth iterated line graph,

\[
 K_{\epsilon,{\rm all}}(h,h)\ge 924.
\]

Equality holds exactly when the root support of \(h\) is a simple path
\(P_7\) and \(h\) is its unique sixth-line history.  Along the seven path
vertices the ancestry weights are

\[
 1,6,15,20,15,6,1. \tag{5}
\]

#### Finite proof

A depth-six history has connected root support with at most six edges.
There are 52 connected unlabeled simple support graphs with one through six
edges.  Exhaustively constructing their genuine line towers gives 405,693
local sixth-line histories.  Exact integer ancestry propagation finds
minimum squared energy 924, attained once: on \(P_7\), with (5).  The next
value is 926.  Isomorphism invariance makes this finite catalogue universal:
every actual history factors through one of the enumerated support graphs.
The separately executable history-energy audit records the complete table.
Its table SHA-256 is
f596aeaffc856e0dd5e4db781a6d07485d7dede3e43ec71a02c2e50daecebc78,
and the macro certificate validates and content-binds that result.  No
sampled or probabilistic test is used.

### Lemma 2.4 (exact CFI macro domain)

For a matrix \(R\), write \(\Delta(R)=I\circ R\) for diagonal extraction,
where \(\circ\) is Hadamard product.  The diagonal selector

\[
 Z_{\epsilon,D}
 =\Delta([K_{\epsilon,{\rm all}}=924])
  \circ\Delta([K_{\epsilon,M}=402]) \tag{6}
\]

selects exactly the 20,544 histories (1).

#### Proof

By Lemma 2.3, the first diagonal value selector forces a simple \(P_7\) with
weights (5).  The squared weights are

\[
 1,36,225,400,225,36,1.
\]

The only subset summing to 402 is the center weight 400 together with the
two endpoint weights 1.  Indeed 402 cannot be formed without 400: one 225
plus all weights at most 36 contributes at most 299, while two 225s already
exceed 402.  After choosing 400, the remaining value two forces both
endpoints.  Thus \(K_{\epsilon,M}(h,h)=402\) says exactly that the root
vertices in positions \(0,3,6\) are middles and the four other vertices are
ports.

In a CFI graph, a three-edge middle-to-middle path must be
internal--cross--internal, so the two halves are edges of \(J_\epsilon\).
Simplicity of \(P_7\) forces the two internal edges at the center to use
different ports, hence different base incidences.  This is precisely a
vertex of \(Q_\epsilon\).  The converse follows directly from (1).  The
verifier constructs all wedges and checks the exact 20,544-element support
histogram on both mates. \(\square\)

## 3. Recovering macro adjacency from one ancestry Gram

For a selected history corresponding to the wedge \(a-m-c\), the restriction
of its root ancestry column to middle vertices is

\[
 e_a+20e_m+e_c. \tag{7}
\]

Let two distinct selected histories have middle vectors as above.  If they
have the same center, their \(K_{\epsilon,M}\) inner product is 401 exactly
when they share one outer middle; that is exactly when the wedges share a
macro edge.
If their centers differ, the value is 40 exactly when the centers occur as
mutual outer vertices.  It is 41 when, in addition, their third middle is
also common (the macro-triangle case).  Both cases again say exactly that the
wedges share the macro edge joining the two centers.  All other intersection
patterns give a different value.  Therefore

\[
 A_{Q_\epsilon}
 =Z_{\epsilon,D}\,[K_{\epsilon,M}\in\{40,41,401\}]\,Z_{\epsilon,D}.
 \tag{8}
\]

The verifier checks (8) on all 819,264 interpreted edges.  It also checks the
converse by the two exact counting identities: value 401 counts pairs with
one fixed center and one fixed outer; values 40 and 41 count the two
oriented wedge families incident with each fixed edge of \(J_\epsilon\).
Thus neither direction relies on a finite-radius screen.

## 4. The exact-positive separator

The verifier computes the full automorphism group of each predecessor
\(P_\epsilon\) and runs joint ordered-pair refinement on
\(Q_\epsilon=L(P_\epsilon)\) through exact weighted orbitals.  The initial
colors are only diagonal, edge, and nonedge; orbitals are a computational
quotient, never extra colors.  Each mate has automorphism-group order 18,432,
nine point orbits, and 28,753 ordered-pair orbitals.

The bounded-memory positive scan uses fixed modular moment tuples as a
deterministic **coarsening** of each literal replacement multiset.  Equal
literal signatures always have equal tuples.  Collisions can merge colors
but cannot create a difference.  Hence any weighted histogram mismatch is a
one-sided exact certificate for literal joint pair refinement.

The two histograms agree in rounds zero, one, and two.  At round three they
differ.  In particular, the round-two joint histogram has SHA-256

```text
2bb0830361fbd3ef3fb118aac7ff3f5a283460e646edded1daee199ea4b6ac36
```

on both mates, while the round-three hashes are

```text
even: 1d5045a119e477b8a56a100ecc9af8fdef355a5b8c67b98deb26391bfc5c4cfb
odd:  acbe9992fc5986ba085ca5354b8a6a97fccb0d1e1a1a1d976c4b31c2bd9c3302
```

(The executable JSON is authoritative for these hashes.)  Thus
\(Q_0\not\equiv_{\mathrm C^3}Q_1\).

## 5. Why separation transfers to the actual sixth line graphs

Assume for contradiction that
\(L^6(X_0)\equiv_{\mathrm C^3}L^6(X_1)\).  These connected CFI prefixes are
admissible for ordinary one-step reflection by the explicit check in
Section 2.  Lemma 2.1 supplies the compatible stable maps
\(\Phi_0,\ldots,\Phi_6\), and Corollary 2.2 transports both ancestry Grams.
The root map transports \(Z_{0,M}\) to \(Z_{1,M}\).  Since weak
isomorphisms preserve Hadamard products and finite level-set interpolation,
(6) transports \(Z_{0,D}\) to \(Z_{1,D}\), and (8) transports
\(A_{Q_0}\) to \(A_{Q_1}\).

For completeness, take the coherent corners

\[
 \mathcal B_\epsilon
 =Z_{\epsilon,D}\mathcal A(X_{\epsilon,6})Z_{\epsilon,D}.
\]

Each \(Z_{\epsilon,D}\) is a sum of diagonal basis relations, so the corner
is closed under all coherent-algebra operations.  It has identity
\(I_{D_\epsilon}=Z_{\epsilon,D}\) and all-ones matrix
\(J_{D_\epsilon}=Z_{\epsilon,D}JZ_{\epsilon,D}\).  Because \(\Phi_6\)
transports the diagonal projectors, it restricts to a weak isomorphism
\(\mathcal B_0\to\mathcal B_1\) carrying

\[
 (I_{D_0},J_{D_0},A_{Q_0})
 \quad\text{to}\quad
 (I_{D_1},J_{D_1},A_{Q_1}).
\]

Restricting once more to the coherent subalgebras generated by these three
matrices gives

\[
 \operatorname{CC}_{D_0}\langle I_{D_0},J_{D_0},A_{Q_0}\rangle
 \;\cong\;
 \operatorname{CC}_{D_1}\langle I_{D_1},J_{D_1},A_{Q_1}\rangle. \tag{9}
\]

These are exactly the stable graph algebras
\(\mathcal A(Q_0)\) and \(\mathcal A(Q_1)\).  Thus (9) would make the
interpreted graphs joint-pair equivalent, contradicting the exact-positive
round-three certificate.  Therefore

\[
 L^6(X_0)\not\equiv_{\mathrm C^3}L^6(X_1).
\]

Together with the depth-five Duplicator certificate, this proves that six is
the exact minimum.

## 6. Reproduction

From the `ilg-tower` repository root run

```text
PYTHONPATH=src python -m experiments.brec.audit_pair354_r6_history_energy
PYTHONPATH=src python -m experiments.brec.audit_pair354_r6_macro_separator
```

The JSON output binds the CFI coordinates, the depth-five lower-bound
certificate, the middle-color selector, both 20,544-vertex macro carriers,
the complete ancestry-value relation counts, all orbital weights, every
refinement-round histogram, the formal proof, and the full source manifest by
SHA-256.

## Scope

This is a pair-specific exact-minimum result.  It does not assert that line
graphs preserve or destroy CFI equivalence at a uniform depth.  The transfer
uses only iterated ordinary stable reflection, the companion one-step
compression identity (P.4), and the special six-step ancestry geometry of
this concrete CFI pair.  It does not invoke relative reflection, a PAI
recursion, or transport through any coherent algebra finer than an ordinary
stable graph algebra.
