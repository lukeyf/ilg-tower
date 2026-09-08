# Exact second-round queries from regular line-graph incidence

Status: derived exact query, independently checked on bounded literal graphs;
implemented by the bounded
[two-round compiler](../src/ilg_tower/neural/regular_second_plan.py).
Efficient largest-carrier preparation and full-model feasibility remain open.

The repository already contains an exact second-signature reconstruction via
radius-two anchor deviations in
[line_pair_second_round.py](../src/ilg_tower/line_pair_second_round.py).
Its modular moment screens establish separation on a mismatch and leave
equality inconclusive. The query here specializes regular double-line
incidence to a constant number of counting categories; it is not a claim
that exact second-round queries were previously unavailable.

Let \(K\) be a finite simple \(d\)-regular graph on \(n\) vertices and let

\[
H=L(K),\qquad X=L(H)=L^2(K),\qquad N=|V(X)|=n\binom d2.
\]

A vertex of \(X\) is a wedge of \(K\):

\[
x=(a,\{b,c\}),\qquad b,c\in N_K(a),\quad b\ne c.
\]

The wedge represents the edge \(\{\{a,b\},\{a,c\}\}\) of \(H\).
Its center is unique; its arms are unordered. For tower depth three, take
\(K=L(G)\) when the root \(G\) is regular.

**Result.** Given two target wedges \(x,y\), their complete second joint
pair-refinement signature can be computed from only

\[
n,\quad d,\quad A_K[S,S],\quad (A_K^2)[S,S],
\]

where \(S\) is the set of their at most six coordinates in \(K\). The query
does not enumerate replacement vertices of \(X\), nor pairs of \(H\) or \(X\).
It uses at most 118 disjoint combinatorial categories and returns at most 64
nonzero histogram entries. This does not, by itself, count the multiplicity of
every distinct second-round target class without inspecting all target pairs.

## 1. The first color is determined by coordinate equality

For a wedge \(x\), write

\[
E_x=\{\{a,b\},\{a,c\}\}\subseteq E(K).
\]

The atomic relation of \(x,z\) in \(X\) is equality if \(E_x=E_z\), adjacency
if \(|E_x\cap E_z|=1\), and distinct nonadjacency otherwise. Because \(H\) is
\((2d-2)\)-regular, \(X\) is \((4d-6)\)-regular whenever it is nonempty.
Its first-round color is exactly represented by

\[
c_1(x,z)=(\operatorname{atp}_X(x,z),\mu_X(x,z)),
\]

where the diagonal uses \(\mu_X(x,x)=4d-6\). The common-neighbor formulas are

\[
\mu_X(x,z)=
\begin{cases}
  2d-4+\mathbf 1[e\cap f\ne\varnothing],
   & E_x\cap E_z\ne\varnothing,\ x\ne z,\\
  \displaystyle\sum_{e\in E_x}\sum_{f\in E_z}
    \mathbf 1[e\cap f\ne\varnothing],
   & E_x\cap E_z=\varnothing,
\end{cases}
\]

with \(e,f\) the nonshared edges in the adjacent case. These are the regular
line-graph common-neighbor formulas applied to \(H\); adjacency in \(H=L(K)\)
is intersection of two edges of \(K\). Thus the formula uses equality of wedge
coordinates, not additional adjacency tests in \(K\).

The initial atomic replacement histogram on a regular graph is determined by
atomic relation and common-neighbor count, and conversely includes that count.
Therefore the displayed color represents the exact first refinement, rather
than a weaker statistic. There are at most one diagonal, two adjacent and five
distinct-nonadjacent first-round colors. Absent colors need not be stored.
The first-round formulation and implementation are in
[IMPLICIT_LINE_PLAN_ANALYSIS.md](IMPLICIT_LINE_PLAN_ANALYSIS.md) and
[regular_line_prefix.py](../src/ilg_tower/neural/regular_line_prefix.py).

## 2. Count replacement wedges by their named coordinates

Fix targets \(x,y\), and let \(S=\{s_1,\ldots,s_s\}\) be their distinct
coordinates, with \(3\le s\le6\). A replacement wedge is
\(z=(u,\{v,w\})\). Its three coordinates are distinct. Classify each coordinate
as one particular vertex of \(S\) or as outside \(S\).

Within each resulting category, both \(c_1(x,z)\) and \(c_1(z,y)\) are constant:
they depend only on these equality patterns. Different unspecified coordinates
must be represented by **different fresh symbols**, even though all are outside
\(S\). Treating the outside class as a single actual vertex would introduce
false equalities and invalidate the query.

Use local matrices

\[
A=A_K[S,S],\qquad C=(A_K^2)[S,S],\qquad
t_i=d-\sum_{j=1}^s A_{ij},\qquad
D=C-A^\mathsf{T}A.
\]

Then

\[
D_{ij}=\sum_{u\notin S}A_K(u,s_i)A_K(u,s_j),\qquad D_{ii}=t_i.
\]

Thus \(D\) counts common neighbors outside \(S\), including the diagonal
case, and \(t_i\) counts outside neighbors of \(s_i\).

Define two further quantities:

\[
P_i=d\,t_i-\sum_{j=1}^sD_{ij}
    =(d-1)t_i-\sum_{j\ne i}D_{ij},
\]

\[
Q=(n-s)d(d-1)-2(d-1)\sum_{i=1}^s t_i
       +\sum_{i\ne j}D_{ij}.
\]

Every category's exact multiplicity is now explicit. The named arms below are
distinct, and a named center is distinct from each named arm.

| Center | Unordered arms | Number of replacement wedges |
|---|---|---:|
| \(s_i\) | \(\{s_j,s_k\}\), \(j<k\) | \(A_{ij}A_{ik}\) |
| \(s_i\) | \(\{s_j,\star\}\) | \(A_{ij}t_i\) |
| \(s_i\) | \(\{\star_1,\star_2\}\) | \(\binom{t_i}{2}\) |
| \(\star\) | \(\{s_j,s_k\}\), \(j<k\) | \(D_{jk}\) |
| \(\star_0\) | \(\{s_j,\star_1\}\) | \(P_j\) |
| \(\star_0\) | \(\{\star_1,\star_2\}\) | \(Q/2\) |

All stars in a row are pairwise distinct vertices outside \(S\). Zero-count
categories are skipped. Named categories use each unordered arm pair once, so
there is no global factor of two to repair afterward. Only the last row needs
the explicitly displayed division by two; named-center outside-arm pairs use
the binomial coefficient for the same reason.

### Why the two outside-center formulas are exact

For \(u\notin S\), let

\[
q(u)=|N_K(u)\cap S|,\qquad b(u)=d-q(u).
\]

Fixing a named arm \(s_j\), the other arm has exactly \(b(u)\) choices outside
\(S\). Therefore

\[
\sum_{u\notin S} A_K(u,s_j)b(u)
=d t_j-\sum_{i=1}^sD_{ji}=P_j.
\]

There is no extra subtraction of one: the already named arm lies in \(S\)
and is already excluded from \(b(u)\). Self-loops are absent, so the center is
not counted as its own outside neighbor.

For two outside arms, count ordered arms temporarily:

\[
\begin{aligned}
\sum_{u\notin S}b(u)(b(u)-1)
&=(n-s)d(d-1)-(2d-1)\sum_{u\notin S}q(u)
                  +\sum_{u\notin S}q(u)^2\\
&=(n-s)d(d-1)-(2d-1)\sum_i t_i+\sum_{i,j}D_{ij}\\
&=Q.
\end{aligned}
\]

Every unordered pair of distinct outside arms has two orientations. Hence
\(Q\) is nonnegative and even, and its contribution is \(Q/2\).

The six rows form a partition of all replacement wedges. Their weights sum to
\(N=n\binom d2\). The formulas remain valid when \(S=V(K)\), when outside
categories vanish, and for disconnected regular \(K\). If \(d<2\), then
\(X\) is empty and there are no valid target queries.

## 3. Assemble the exact second-round signature

For each positive-count category, instantiate its named coordinates and fresh
distinct outside symbols, compute the two equality-pattern colors, and add its
multiplicity to

\[
M_{x,y}(\alpha,\beta)
=\#\{z\in V(X):c_1(x,z)=\alpha,\ c_1(z,y)=\beta\}.
\]

The complete refinement signature is

\[
c_2(x,y)=\bigl(c_1(x,y),M_{x,y}\bigr).
\]

Retain the predecessor color as well as the entire integer histogram. Scalar
moments, unordered color-pair histograms, or probabilistic hashes do not replace
this signature. A dictionary can use hashing for lookup only when collisions
are resolved by exact equality of the stored tuples.

There are

\[
s\left[\binom{s-1}{2}+(s-1)+1\right]
  +\binom s2+s+1=\frac{s^3+3s+2}{2}\le118
\]

categories. Forming \(D\) takes \(O(s^3)\) integer arithmetic operations;
everything else is bounded by these categories. The output has at most
\(8^2=64\) entries. These are fixed-arity arithmetic bounds; integer bit
complexity still depends on the graph size.

Precomputing \(A_K\) and \(A_K^2\) uses \(O(n^2)\) integer payload and a
conventional \(O(n^3)\) multiplication, or common-neighbor queries can instead
use intersections of adjacency lists. For example, two int64 matrices at
\(n=945\) occupy 14,288,400 bytes, excluding temporary vectors, graph input and
process overhead. None of these quantities is a GPU training-memory estimate.

## 4. What this provides for a complete second-round plan

A straightforward exact compiler can now **stream** the \(N^2\) target pairs.
For each pair it runs the constant-arity query, interns the complete signature,
and increments that class's integer weight. This removes the replacement
\(N\)-loop and avoids allocating a full \(N\times N\) color matrix.

The resulting second-round transition is exactly the histogram above, indexed
by the first-round classes. The initial and first-round partitions and weights
are available from the existing analytic prefix. Second-round diagonal queries
on the \(N\) individual wedges give the node-class map. Transposition swaps the
two histogram indices and preserves the first color. Source, target and atomic
maps can be checked on every streamed pair, as in
[finite_round_plan.py](../src/ilg_tower/neural/finite_round_plan.py).

This is a concrete way to prepare a complete **two-round** plan with no
preallocated quadratic pair-color matrix. It is not a uniform subquadratic
memory theorem: the number of distinct classes, their metadata and the
signature dictionary can themselves grow. It also leaves \(\Theta(N^2)\)
target queries. At \(N\) around one million, that is around one trillion
queries, so literal streaming is not an adequate largest-BREC preparation
strategy despite the smaller workspace.

### Avoiding the target-pair enumeration remains a counting problem

Two targets give up to six distinct vertices of \(K\), their equality pattern,
and the local adjacency and codegree matrices. Identical such descriptors
necessarily give identical second-round signatures. A stronger compiler could
therefore count these descriptors directly, with the two wedges marked and
their arm symmetries handled exactly.

Equivalently, consider the complete graph on \(V(K)\) whose edge labels are
\((A_K(u,v),(A_K^2)(u,v))\). Descriptor multiplicities are counts of marked
configurations on up to six vertices in this colored host. The two wedge
constraints are sparse, but specifying the full descriptor relates every pair
of selected vertices. General variable elimination can create large
intermediates; a compact expression is not evidence of cheap evaluation.

For the tower specialization \(K=L(G)\) with regular \(G\), the entries of
\(A_K\) and \(A_K^2\) between selected root edges are determined by endpoint
equality and adjacency among their endpoints in \(G\), together with the root
degree. Each target wedge is supported on at most four vertices of \(G\), so
a target pair is supported on at most eight. This gives another exact route:
count marked induced root configurations on at most eight vertices. It still
needs a proven, efficient counting algorithm; enumerating all root 8-tuples
would merely replace one large preparation loop with another.

Global degree counts, the distribution of codegrees, or pairwise intersection
numbers alone do not supply these joint marked-configuration counts. They omit
correlations among the coordinates selected by the two targets. This memo does
not assert that those correlations admit a fixed small counting formula.

## 5. The boundary at the next round

The outside categories are sufficient here because the *first* color depends
only on equality of wedge coordinates. At the third refinement, the queried
colors are second-round colors. They can depend on adjacency and codegrees
between outside coordinates and named coordinates, and among outside
coordinates. Equalities alone no longer make a category uniform.

A later-round compiler must refine those outside categories and count the
resulting colored wedge configurations exactly. Reusing the six-row table
without that refinement would silently merge replacement types. Neither the
eight-class first-round bound nor this second-round query establishes closure
for four or five interaction layers.

## 6. Retained independent audit

The research script
[audit_regular_second_query.py](../publication/evidence/regular_second_query_v1/audit_regular_second_query.py)
constructs literal \(L^2(K)\) with NetworkX for comparison. For every regular
NetworkX atlas graph through seven vertices, including the empty graph, it:

1. Compares equality-pattern first colors against adjacency and common-neighbor
   counts in the literal transformed graph for every ordered pair.
2. Compares each query's complete second-round histogram with literal
   replacement enumeration, including predecessor colors and ordered token
   indices.
3. Checks nonnegativity, integrality, the outside-arm division by two, and the
   total replacement multiplicity for every query.

The retained [CPU receipt](../publication/evidence/regular_second_query_v1/cpu_receipt.json)
records graph6 inputs, per-graph counts, package versions, the script hash and
a canonical receipt-content hash. All 21,361 target queries passed across 27
regular atlas graphs, covering 1,610,183 literal replacement visits in 4.05
seconds on the recorded environment. Reproduce from the repository root with:

```sh
python publication/evidence/regular_second_query_v1/audit_regular_second_query.py
```

The audit also gives a concrete warning against assuming first-round closure:
atlas graph 1170 (graph6 `FzM]W`, order 7, degree 4) has 42 vertices in \(X\)
and grows from 8 first-round classes to 128 second-round classes. The query is
small even when the number of distinct query results increases substantially.

These bounded checks support the derivation and do not establish large-carrier
compiler speed, later-round closure, neural separation, or GPU feasibility.
