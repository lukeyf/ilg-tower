# BREC pair 354 at line depth five: a complete CFI game certificate

## Result

Let \(X_0,X_1\) be BREC pair 354 in dataset order. The pinned backbone
certificate identifies these graphs with the even and odd standard CFI mates
over the seven-vertex base \(B\) used in the depth-four certificate. Then

\[
L^5(X_0)\equiv_{\mathrm C^3}L^5(X_1).
\]

Thus pair 354 is **not separated at line depth five** by the paper's joint
ordered-pair \(2\)-FWL process (called paper-\(3\)-WL). The convention is the
same as in PAIR354_R4_CFI_GAME_CERTIFICATE.md: joint pair \(2\)-FWL is the
\(\mathrm C^3\) process characterized by the bijective three-pebble game. Its
graph-level equivalence with the separate-coordinate triple-state \(3\)-WL
presentation is the \((k-1)\)-FWL \(\equiv k\)-WL \(\equiv\mathrm C^k\)
arity shift, locally bound by
ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent
in lean/ILGProof/PairRefinement/ArityShift.lean.

This is an unbounded-game proof. The only new issue at depth five is whether a
fifth-line history can expose a third base gadget. It cannot. The proof below
establishes that fact structurally, while the executable certificate
independently streams every one of the \(16{,}107{,}534\) fifth-line histories
on each mate.

## 1. Recalled notation

The base has

\[
A=\{1,2,3\},\qquad R=\{4,5,6\},
\]

with edges \(0A\), all of \(A\times R\), and the triangle on \(R\). For a
line history \(x\), let \(E_0(x)\) be the set of root CFI edges occurring in
its recursive expansion, and let

\[
M(x)=\{v\in V(B):E_0(x)\text{ contains an internal edge in gadget }v\}.
\]

The depth-four certificate proves the following facts and checks them on all
depth-four histories:

1. Every depth-four support is a singleton or the endpoints of one base edge.
2. The base-edge gauge variables fixed by \(x\) are exactly
   \(\operatorname{st}_B(M(x))\), where
   \(\operatorname{st}_B(M)\) denotes the set of all base edges incident
   with at least one vertex of \(M\) (the incident star, not the cut boundary).
3. A one-defect CFI gauge with defect \(w\notin M(x)\) lifts to \(x\).
4. Deleting the union of any two possible supports leaves a connected base
   graph on at least three vertices.

We prove that Items 1 and 2 remain true at depth five. Items 3 and 4 then give
the same complete three-pebble strategy after one additional functorial line
lift.

## 2. Depth-five histories cannot meet three gadgets

### Lemma 2.1 (five root edges suffice)

For every graph \(G\) and every \(x\in V(L^5(G))\), the root support \(E_0(x)\)
is connected and has at most five edges.

#### Proof

A depth-three history contains exactly three distinct root edges. A
depth-four history consists of two adjacent depth-three histories sharing a
depth-two history. The shared depth-two history contains two root edges, and
each depth-three endpoint adds exactly one, so a depth-four history has at
most four root edges.

Now write a depth-five history as the edge between two depth-four histories
\(h_1,h_2\) sharing a depth-three history \(q\). Since \(E_0(q)\) has three
edges and each \(E_0(h_i)\) is \(E_0(q)\) plus at most one root edge, their
union contains at most

\[
3+1+1=5
\]

root edges. Every recursive union is taken across adjacent histories with a
common predecessor, so connectedness follows inductively. \(\square\)

### Lemma 2.2 (cost of joining CFI gadgets)

Let \(F\) be a connected root-edge subgraph of a standard CFI graph, and let
\(k\geq2\) be the number of base gadgets in which \(F\) contains an internal
middle--port edge. Then

\[
|E(F)|\geq 3(k-1).
\]

#### Proof

Retain a minimal connected subgraph joining the \(k\) visited gadgets. Its
base projection contains a tree and hence at least \(k-1\) cross-gadget CFI
edges. Each endpoint of each such cross edge is a port. To connect that port
to the rest of \(F\) inside its gadget, \(F\) must also contain an internal
middle--port edge incident to that port: distinct ports have no port--port
edge, and a port's only non-middle neighbor is its unique cross mate. These
\(2(k-1)\) internal edges are distinct because the cross-edge endpoints are
distinct ports. Together with the \(k-1\) cross edges this gives
\(3(k-1)\) edges. \(\square\)

The argument also covers a projected route which passes through an
intermediate gadget: changing from one cross edge to another there already
uses a middle vertex and two distinct internal edges, so that gadget belongs
to the counted support.

### Lemma 2.3 (complete depth-five support lemma)

For every \(x\in V(L^5(\operatorname{CFI}(B,\epsilon)))\):

1. \(M(x)\) is nonempty.
2. \(M(x)\) is a singleton or the endpoints of one edge of \(B\).
3. The fixed base-edge gauge variables are exactly
   \(\operatorname{st}_B(M(x))\).

#### Proof

Cross CFI edges form a matching. Since a depth-five root support is connected
and contains at least three root edges, it cannot consist only of cross
edges, so \(M(x)\neq\varnothing\).

If three gadgets occurred, Lemma 2.2 would require at least six root edges,
contradicting Lemma 2.1. Thus at most two gadgets occur. The passage argument
in Lemma 2.2 shows that two occurring gadgets must be adjacent in the base.

Every depth-five history is the union of two depth-four histories. At depth
four the fixed base edges are exactly the stars of their middle supports. For
arbitrary vertex sets \(M_1,M_2\),

\[
\operatorname{st}_B(M_1)\cup\operatorname{st}_B(M_2)
=\operatorname{st}_B(M_1\cup M_2).
\]

Since \(M(x)\) is the union of the two endpoint supports, the fixed variables
at depth five are exactly \(\operatorname{st}_B(M(x))\). \(\square\)

The executable audit checks a sharper local form before streaming the fifth
carrier. Around each of the \(19{,}926\) depth-three histories \(q\), take all
depth-four histories incident with \(q\). The union of all their middle
supports is itself a singleton or one base edge. Therefore every pair in
that star, which is precisely a depth-five history, has an admissible support.

The exact support histogram on **each** mate is:

| support type | classes | histories per class |
|---|---:|---:|
| \(\{0\}\) | 1 | 2,718 |
| \(\{a\}\), \(a\in A\) | 3 | 149,472 |
| \(\{r\}\), \(r\in R\) | 3 | 4,564,120 |
| \(\{0,a\}\), \(a\in A\) | 3 | 5,496 |
| \(\{a,r\}\), \(a\in A,r\in R\) | 9 | 100,384 |
| \(\{r,s\}\subset R\) | 3 | 348,032 |

These 22 classes total \(16{,}107{,}534\) histories.

## 3. Complete Duplicator strategy

Use the one-defect gauges and notation of the depth-four certificate. The
invariant after every completed move is:

> One gauge \(a\), with sole defect \(w\) outside the middle supports of all
> currently pebbled fifth-line histories, induces every current pebble
> correspondence through its fifth functorial line lift.

Suppose one pebble is lifted and the surviving histories have supports
\(M_1,M_2\). Put \(U=M_1\cup M_2\). These supports are drawn from the same
singleton/base-edge catalogue as at depth four. The base-specific residual
lemma therefore says that \(B-U\) is connected and has at least three
vertices.

For every possible incoming support \(M\), choose

\[
w_M\in V(B)\setminus(U\cup M)
\]

and move the current defect to \(w_M\) along a path in \(B-U\). This changes
no gauge coordinate in \(\operatorname{st}_B(U)\), so it fixes the two surviving
histories. The resulting gauge \(a_M\) has defect outside all three supports.
Its induced partial root isomorphism lifts through **five** line steps and
restricts to a bijection

\[
\mathcal H_M^{\epsilon,5}\longrightarrow
\mathcal H_M^{\epsilon',5}.
\]

Define the announced global bijection piecewise by these restrictions over
the 22 support classes. The classes partition both carriers, each restriction
is a bijection onto its identically tagged target class, and the definition is
made before Spoiler chooses a history. The inverse handles play from the
other side. After the choice, one common fifth-line partial isomorphism
induces all three pebble correspondences, so equality and adjacency are
preserved and reflected. The invariant is restored after every replacement
move, forever.

Duplicator therefore wins the bijective three-pebble game on the two fifth
line graphs, proving \(\mathrm C^3\)-equivalence and paper-\(3\)-WL
equivalence.

## 4. Executable certificate

Run from the repository root:

    PYTHONPATH=src python -m experiments.brec.audit_pair354_r5_cfi_game

The certificate:

- binds the generated even/odd CFI graphs to BREC pair 354;
- rechecks all 400,110 depth-four histories and their exact fixed stars;
- checks every depth-three-centred local support envelope on both mates;
- streams all 16,107,534 depth-five histories on both mates;
- verifies the identical 22-class histogram above;
- checks all seven one-defect partial root isomorphisms and their first four
  literal lifts, then certifies the induced fifth lift on every
  defect-avoiding support class; and
- rechecks the complete finite support/defect strategy: 39,094 valid states,
  8,360 deterministic response-kernel entries, and 2,580,204 replacement
  obligations with zero eliminated states.

## Scope

This proves nonseparation only through depth five. At depth six the support
catalogue expands to connected three-vertex subsets of the base, so the
residual argument above cannot simply be reused. Failure of this particular
one-defect invariant at depth six is not, by itself, a separation proof.
