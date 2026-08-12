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

The cumulative qualifier is essential on the full simple-graph class. For
example,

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
4. at high degree, line-history center blocks, endpoint covers, common
   anchors, and normalized tuple frames compile an arbitrary finite
   extension inside one sufficiently deep unmarked pair algebra;
5. geometricity at that level and Whitney descent recover the original
   components, while a descending-perfect-matching argument synchronizes the
   disconnected case.

The implementation uses only the theorem's observable consequence: cumulative
signatures are the safe unrestricted-graph API. It does not assume a practical
depth bound.
