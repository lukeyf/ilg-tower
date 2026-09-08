# Exact incidence action of the first-color matrices

Let K be a finite simple d-regular graph and X=L²(K). A vertex of X is a
K-wedge x=(a,{b,c}), where b,c are distinct neighbors of a. Store each real
wedge once, with b<c. For an arbitrary weight vector w indexed by these
wedges, the operator computes all eight first-round color-matrix actions
A_c w exactly, without an X-by-X matrix.

The implementation accepts signed integer weights and checks an explicit
int64 bound. The identity itself holds for real weights; this evidence does
not implement a floating-point/autograd or full pair-refinement backend.

## The 34-match identity

Fix one ordering x=(a,b,c) of a target wedge. Write a replacement wedge as
z=(u,v,t), retaining both orders of its arms. Every real replacement wedge
then has exactly two encodings with the same weight.

The equalities between the three distinct coordinates of x and the three
distinct coordinates of z form a partial bijection π. There are

\[
\sum_{m=0}^3 \binom{3}{m}^2 m! = 34
\]

such patterns. Let F_σ(x) be the sum of weights of all valid ordered
replacement wedges satisfying the equalities σ, allowing further equalities.
Let E_π(x) count those whose exact equality pattern is π. Then

\[
F_σ=\sum_{π\supseteq σ}E_π,
\qquad
E_π=\sum_{σ\supseteq π}(-1)^{|σ|-|π|}F_σ.
\]

The second identity is ordinary Boolean inclusion–exclusion on each interval
of the partial-bijection order. It does not assume that every pattern is
realizable in K: unrealizable patterns simply have zero exact mass.

Two X vertices are edges of L(K). Their first-round color is determined by
the equality pattern of their endpoint K edges. Its indices are diagonal;
adjacent with zero or one closure; and nonadjacent with 0,1,2,3,4 crossing
incidences. More conventionally, these correspond to

\[
(\rho,\mu)=(0,4d-6),\quad(1,2d-4),(1,2d-3),\quad(2,0),\ldots,(2,4).
\]

For the symbolic first color f(π), define the fixed integer coefficients

\[
\beta_{c,σ}=\sum_{π\subseteq σ}
(-1)^{|σ|-|π|}\mathbf1\{f(π)=c\}.
\]

Expanding exact-pattern masses gives

\[
\boxed{(A_cw)(x)=\frac12\sum_σ\beta_{c,σ}F_σ(x).}
\]

The factor 1/2 removes the two arm orderings of each replacement wedge.
It does not remove target orientations or unordered target-pair counts.

## Only small marginal tables are needed

The 34 F-values require the following data, obtained by exact integer scatter
from the input weights:

- The total 2Σw.
- A center marginal, twice the total weight centered at each K vertex.
- An arm marginal, summing each real wedge once for each occurrence of a
  named arm. Specifying one ordered arm leaves exactly one arm ordering.
- A center–arm table M_ab=Σ_{c∈N(a)\{b}} w(a,{b,c}).
- A symmetric arm–arm table P_bc=Σ_{a∈N(b)∩N(c)} w(a,{b,c}) for b≠c.
- An exact wedge lookup when all three coordinates are specified.

Arm symmetry reduces the 34 matching terms to 19 distinct lookup routes:
one total, three centers, three arms, six ordered center–arm entries,
three unordered arm–arm entries, and three possible wedge centers. The code
generates their coefficients by inclusion–exclusion rather than hard-coding
derived formulas. The largest coefficient-row L1 norm is 34.

Wedge lookup uses each K vertex's sorted neighbor positions and the rank of
an unordered pair i<j among d positions:

\[
\operatorname{rank}(i,j)=i(2d-i-1)/2+j-i-1.
\]

This avoids a Python dictionary per wedge. Missing rotated wedges have zero
weight. Construction and application use O(N+|K|²) storage; each application
uses O(N+|K|²) arithmetic with a constant number of scatter/gather passes.
Here N=|X|. There is no enumeration of X pairs. The default guards allow at
most two million wedges, 2,048 K vertices, and a conservative 512 MB of
explicit NumPy payload. These are representation limits, not measured RSS.

For weights with maximum absolute value B, every F-value has magnitude at
most 2NB. Checking 2NB·34 ≤ 2⁶³−1 bounds every signed intermediate, including
partial sums before cancellation. The result is checked for even parity
one output row at a time, then divided exactly by two.

## Interface, audit and scope

```python
from publication.evidence.incidence_color_matvec_v1.incidence_color_matvec import (
    prepare_incidence_color_operator,
)

operator = prepare_incidence_color_operator(integer_adjacency_of_regular_K)
values = operator.apply(integer_weights)  # shape (8, operator.order)
```

`operator.wedges` is an (N,3) array ordered by center and then lexicographic
arm pairs. `operator.first_color_labels` identifies the eight rows; colors
that do not occur have zero outputs. `.degree` is the degree of K.

The independent tests construct L²(K) literally with NetworkX, derive its
atomic/common-neighbor color matrices, and compare every output exactly.
They cover signed weights on every regular graph with at most six vertices,
all basis vectors on K4/C5/K6, larger random regular hosts, wedge lookup,
and resource/integer-overflow guards. Run:

```sh
PYTHONPATH=src:. python -m pytest publication/evidence/incidence_color_matvec_v1/test_incidence_color_matvec.py -q
```

All first-color matrices are symmetric, so their real-linear adjoints are
the same matrix actions. That algebraic observation does not make this
integer research code an autograd implementation. In particular, applying
these fixed matrices to vectors is not a complete compiler for arbitrary
later-round pair states or joint replacement histograms. The intended next
use is a separately audited diagonal-class growth screen.
