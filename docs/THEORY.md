# Theory and scope

This page fixes the conventions and quantifiers used by the software. It is a
summary of the manuscript theorem, not a claim that the current Lean tree has
already closed its unrestricted target proposition.

## Convention

Write

$$
G\equiv_{C^3}H
$$

when stable ordered-pair folklore refinement gives the same color histogram
on $G$ and $H$. In this repository that is **paper-3-WL**. It has the same
graph-distinguishing power as the ordinary 3-WL convention used in the PPGN
literature.

For $r\geq 0$, define

$$
E_r(G,H)
\quad\Longleftrightarrow\quad
L^r(G)\equiv_{C^3}L^r(H).
$$

The cumulative signature through depth $R$ records $E_0,\ldots,E_R$, not
only $E_R$.

## Line-WL Tower Theorem

For all finite simple graphs, including disconnected graphs and isolated
vertices,

$$
\bigl(\forall r\geq 0,\ E_r(G,H)\bigr)
\quad\Longrightarrow\quad
G\cong H.
$$

Equivalently, every fixed non-isomorphic pair is separated at some finite,
pair-dependent line depth. This does **not** provide a single universal depth
that works for all graph orders, nor an explicit practical bound on the first
separating depth.

The top exact-depth signature alone is unsafe on the full simple-graph class;
some root-side loss information is essential.  The literal cumulative tuple
is not essential, because the endpoint theorem later compresses it to the top
signature plus a root ledger.  For example,

$$
G=K_3\sqcup K_1,
\qquad
H=K_{1,3}
$$

are distinguished at the root by their degree multisets, while
$L(G)\cong L(H)\cong K_3$. Thus a distinction can disappear at a later exact
depth even though the cumulative signature retains it.

## Exact one-step backward scope

Suppose

$$
L(G)\equiv_{C^3}L(H).
$$

Then the following conditions are equivalent:

1. $G\equiv_{C^3}H$;
2. $G$ and $H$ have the same number of isolated vertices and the same
   number of $K_{1,3}$ components;
3. they have the same number of isolated vertices and the same number of
   $K_3$ components;
4. their degree multisets are equal.

This identifies the complete obstruction to one-step backward containment:
the line operation erases isolates and merges the componentwise Whitney choice
$K_3\leftrightarrow K_{1,3}$. In particular, backward containment holds on
either of these clean domains:

- graphs with no isolated vertices and no $K_{1,3}$ components;
- graphs with no isolated vertices and no $K_3$ components.

Excluding only the two whole exceptional graphs is insufficient, because the
same ambiguity can occur inside a disconnected union.

## Proof architecture

At a high level, the all-simple-graph result combines five graph-theoretic
ingredients:

1. stable pair refinement transports the component parabolic, so connected
   components match with multiplicity up to $C^3$-equivalence;
2. paths, cycles, claws, and isolates are already controlled at depth zero;
3. every prolific connected component eventually reaches a common
   minimum-degree-five line level;
4. at high degree, shared endpoint relations and normalized partial
   coordinate domains retain one prescribed source enumeration; a diagonal
   equality/adjacency selector then gives an isomorphism directly;
5. Whitney descent recovers the original components, while nested perfect
   matchings synchronize the disconnected case.

The complete high-degree construction and the all-graph endpoint criterion
are checked in Lean. The final all-graph completeness export retains the
cited eventual-growth and Whitney theorems as explicit inputs; the
counting-logic/CFI lower-bound argument is outside that completed formal layer.
See [the declaration index](../lean/TOWER_THEOREM_INDEX.md).

The primary stable paper-3 implementation uses the theorem's sharper endpoint
consequence: the root loss ledger plus the requested top signature induces the
same unrestricted-graph partition as the cumulative prefix.  The cumulative
executor remains available for proof audits and per-depth diagnostics.  Neither
API assumes a practical depth bound.
