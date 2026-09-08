# Exact first-round compilation for irregular line-graph carriers

Analysis dated 8 September 2026. The formulas below are now implemented in
[`irregular_line_prefix.py`](../src/ilg_tower/neural/irregular_line_prefix.py),
with independent oracle tests and a retained all-pair CPU census described in
[the execution report](FINITE_ROUND_CPU_EXECUTION.md). The original derivation
and planning bounds below are retained with their initial scope.

This note derives a practical extension of
the regular-root prefix compiler to the 512 irregular graph sides in the
main BREC cohort. It does not implement that extension, report a runtime for
it, or supply any later refinement round. Only degree/incidence statistics
and bounds on the proposed counting work were evaluated for this note.

The proposed algorithm counts degree-conditioned four-edge patterns on
K=L(G). It uses neighbor-degree and degree-colored common-neighbor histograms
to aggregate endpoint choices before visiting them. It never needs a pair
matrix on X=L³(G), or even all pairs of H=L²(G). The frequent case of two
neighbor-degree types per K vertex makes this especially promising for
CFI pairs 345 and 352.

## 1. Verified input sizes and degree palettes

The census used `experiments.brec.common.load_brec_artifact` and
`to_indexed_graph`, including the artifact hash check. It inspected rows
0–399 and both graph sides: 800 graphs, excluding the separately stored
reliability rows. The pinned dataset SHA-256 is
`f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208`.
A root is classified as irregular when its vertex degrees, including
isolates, take more than one value.

Exactly 512 sides are irregular. Their maxima are:

| Quantity | Maximum among irregular sides |
| --- | ---: |
| Vertices of K=L(G) | 742 |
| Maximum vertex degree in K | 32 |
| Distinct vertex degrees in K | 12 |
| Distinct degrees among one K vertex's neighbors | 8 |
| Vertices of H=L(K) | 6,310 |
| Maximum vertex degree in H | 51 |
| Distinct vertex degrees in H | 16 |
| Vertices of X=L(H) | 109,156 |
| Maximum vertex degree in X | 100 |
| Distinct vertex degrees in X | 34 |

The sum of |V(X)| across these 512 sides is 2,812,650. Maxima in different
rows need not occur on the same graph. The largest global K-degree palette
occurs at pair 341; the largest carrier occurs at pair 345.

| Pair, side 0 | K order | K degree palette | Maximum local neighbor-degree palette | H order | X order | X degree palette |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 333 | 66 | 3 | 2 | 126 | 364 | 5 |
| 343 | 180 | 2 | 2 | 640 | 3,920 | 3 |
| 345 | 742 | 7 | 2 | 6,310 | 109,156 | 15 |
| 352 | 604 | 10 | 2 | 5,158 | 93,478 | 29 |

The two sides have the same displayed order/degree summaries in these four
pairs. This is not a statement about equality of their full first-round
plans, which were not computed by this analysis.

Pair 345's K-degree histogram is
`{2:4, 12:320, 16:12, 17:4, 21:384, 24:16, 32:2}`.
Pair 352's is
`{4:12, 6:2, 7:96, 8:2, 12:86, 18:4, 20:12, 21:384, 24:4, 32:2}`.
These are broad global palettes, but each individual K vertex sees only two
neighbor-degree types at most. The compiler should use the local palettes.

## 2. Exact first-round signatures

Write d_a=deg_K(a). A vertex of X is a two-edge wedge in K:

\[
x=(a,\{b,c\}),\qquad b,c\in N_K(a),\quad b\ne c.
\]

Its degree is

\[
\deg_X(x)=2d_a+d_b+d_c-6.
\]

To see this, a vertex p={a,b} of H has degree
h_p=d_a+d_b-2. An X vertex is an H edge {p,q}, so its degree is
h_p+h_q-2. The representation remains valid for irregular, disconnected
graphs; low-degree components may disappear or produce isolated X vertices.

For fixed carrier order N=|V(X)|, a complete first 2-FWL signature is

\[
(\rho,\alpha,\beta,\mu),\qquad
\alpha=\deg_X(x),\quad\beta=\deg_X(y),\quad
\mu=|N_X(x)\cap N_X(y)|,
\]

where rho is 0 for equality, 1 for adjacency, and 2 otherwise. A common
namespace across carriers of different orders must also distinguish their
complete signatures, including N. Do not sort alpha and beta: the model
uses ordered pairs, and transpose swaps them.

The replacement table is exact:

| Target | Replacement-color pair | Multiplicity |
| --- | --- | ---: |
| diagonal, alpha=beta | (0,0), (1,1), (2,2) | 1, alpha, N-alpha-1 |
| adjacent | (0,1), (1,0) | 1 each |
| adjacent | (1,1), (1,2), (2,1), (2,2) | mu, alpha-1-mu, beta-1-mu, N-alpha-beta+mu |
| nonadjacent and distinct | (0,2), (2,0) | 1 each |
| nonadjacent and distinct | (1,1), (1,2), (2,1), (2,2) | mu, alpha-mu, beta-mu, N-2-alpha-beta+mu |

All unlisted entries are zero. Every occurring row has nonnegative entries
and sums to N. Its predecessor is rho. Its source diagonal class has degree
alpha and its target diagonal class has degree beta. Unlike the regular
prefix, there can be several diagonal classes.

The remaining problem is the **multiplicity of every occurring signature**.
Degrees and moments alone do not replace these weights.

## 3. Small reusable incidence histograms

For a K vertex a and degree value t, define

\[
n_a(t)=|\{v\in N_K(a):d_v=t\}|,
\qquad
C_{ab}(t)=|\{v\in N_K(a)\cap N_K(b):d_v=t\}|.
\]

The first table comes directly from K incidence. The second is needed only
for distinct a,b. Build it by visiting a K vertex v and each unordered pair
of its neighbors, incrementing C_ab(d_v). The number of such increments is

\[
\sum_v\binom{d_v}{2}=|V(X)|.
\]

Thus this preparation visits at most 109,156 wedges for one irregular BREC
side. It does not enumerate paths of four edges or X pairs. Store a sparse
map keyed by (a,b,t), or a checked compact integer array on K pairs and
degree types. Each count is at most the maximum K degree. A dense uint16
layout is safe for the measured degree bound 32, subject to an explicit
guard; its simple worst-case envelope is
`2 * 742² * 12 = 13,213,536` bytes. Sparse dictionary overhead must be
measured separately and can exceed the compact-array payload.

Let Q(alpha) be the number of X vertices of degree alpha. For each center a,
choose an unordered pair of neighbor-degree types b<=c. Its multiplicity is
binom(n_a(b),2) if b=c, and n_a(b)n_a(c) otherwise. Add it to
Q(2d_a+b+c-6). This gives the diagonal class weights without listing X.

Below, `emit_t(alpha,beta,w)` means add w to both D_t(alpha,beta) and
D_t(beta,alpha). If alpha=beta, add **2w** to that one entry. D_t counts
ordered disjoint H-edge pairs with t cross edges. Explicitly fixing this
emission convention avoids losing or doubling the orientation factor.

## 4. Adjacent-pair multiplicities without X-pair enumeration

Let p={u,v} be a K edge, hence an H vertex, and let h=d_u+d_v-2. Its H
neighbors fall into two disjoint groups: K edges incident to u except p,
and K edges incident to v except p. Build degree histograms L_p and R_p for
these groups. For example, an edge {u,w} contributes to
L_p(d_u+d_w-2). Write B_p=L_p+R_p.

The number of ordered distinct H-neighbor pairs of degrees s,t is

\[
T_p(s,t)=B_p(s)B_p(t)-\mathbf1_{s=t}B_p(s).
\]

The number that are adjacent to each other in H is

\[
\begin{aligned}
J_p(s,t)={}&L_p(s)L_p(t)-\mathbf1_{s=t}L_p(s)\\
 &+R_p(s)R_p(t)-\mathbf1_{s=t}R_p(s)\\
 &+\sum_z C_{uv}(z)\bigl[
 \mathbf1_{(s,t)=(d_u+z-2,d_v+z-2)}
 +\mathbf1_{(s,t)=(d_v+z-2,d_u+z-2)}\bigr].
\end{aligned}
\]

The first two lines count pairs sharing u or v. A cross-group pair can
intersect only at a common K neighbor w of u,v, counted by the last line.

The corresponding ordered adjacent X vertices have degrees
alpha=h+s-2 and beta=h+t-2. Add J_p(s,t) to signature
(1,alpha,beta,h-1), and T_p(s,t)-J_p(s,t) to
(1,alpha,beta,h-2), retaining only positive weights. Their shared H vertex
p is unique, so summing over K edges counts each ordered adjacent X pair
once. This formula already counts both orientations; do not apply `emit`
again. Multiple p values can produce the same signature and must be merged.

## 5. Nonadjacent multiplicities from degree-conditioned edge patterns

For distinct disjoint H edges, their X common-neighbor count is the number
of H edges crossing between their endpoint sets, hence t in {0,1,2,3,4}.
The four involved H vertices correspond to four selected K edges. Their
induced H graphlets and selected K-edge patterns are:

| t | Induced H graphlet | Selected K-edge pattern | Allowed target matchings |
| ---: | --- | --- | ---: |
| 1 | P4 | P5 | 1 |
| 2 | paw | extended three-star | 1 |
| 2 | C4 | C4 | 2 |
| 3 | diamond | triangle with pendant edge | 2 |
| 4 | K4 | four-star | 3 |

The selected patterns need not be induced in K. Unselected K chords do not
alter incidence among the four selected K edges. However, their **full K
degrees** must be used when computing the target X degrees.

### 5.1 P5: the t=1 contribution

Choose an unordered pair of distinct K vertices a<b and a common center of
degree c, counted by C_ab(c). The path is x-a-v-b-y, where d_v=c. For the
two outer endpoint degree values s,t, set

\[
\begin{aligned}
A_s&=n_a(s)-\mathbf1_{s=c}-A_{ab}\mathbf1_{s=d_b},\\
B_t&=n_b(t)-\mathbf1_{t=c}-A_{ab}\mathbf1_{t=d_a}.
\end{aligned}
\]

Here A_ab is K adjacency. Excluding v and the opposite arm gives A_s and
B_t. The remaining illegal case is x=y. Its degree-conditioned count is
delta_{s=t}(C_ab(s)-delta_{s=c}). Therefore the exact number of paths with
these degree roles is

\[
w=C_{ab}(c)\left[A_sB_t-
 \mathbf1_{s=t}(C_{ab}(s)-\mathbf1_{s=c})\right].
\]

For each nonzero w, use

\[
\operatorname{emit}_1(2d_a+s+c-6,\;2d_b+t+c-6,\;w).
\]

The middle vertex and unordered two arms are unique for a selected path.
The emission contributes its two ordered target matchings. This grouped
formula accounts for all vertex collisions explicitly, with no endpoint
enumeration and no assumption that path neighborhoods are tree-like.

### 5.2 Extended three-star: one t=2 contribution

Choose the directed center-to-long-arm edge a-b. The other two leaves at a
are u,v, and the extension at b is x; all five vertices are distinct. Let

\[
m(t)=n_a(t)-\mathbf1_{t=d_b},\qquad
B(s)=n_b(s)-\mathbf1_{s=d_a}.
\]

Let L(z) count unordered pairs of distinct vertices in N_K(a)\{b} whose
degrees sum to z; compute it from m with the same product/binomial rule as
Q. For an extension of degree s and a leaf-degree sum z, the count is

\[
w=B(s)L(z)-C_{ab}(s)
 \left[m(z-s)-\mathbf1_{z=2s}\right].
\]

The subtraction removes leaf pairs containing x. The center and its long
arm are distinguished by their roles, so no automorphism division remains.
Use

\[
\operatorname{emit}_2(d_a+2d_b+s-6,\;2d_a+z-6,\;w).
\]

### 5.3 Four-cycle: the other t=2 contribution

Choose an unordered opposite K-vertex pair a<b. From C_ab, choose an
unordered pair of distinct common neighbors of degrees s<=t, with weight
w=binom(C_ab(s),2) for s=t, or C_ab(s)C_ab(t) otherwise. Use

\[
\operatorname{emit}_2(d_a+d_b+2s-6,\;d_a+d_b+2t-6,\;w).
\]

Each selected K four-cycle is visited through both opposite pairs. Those
visits represent its **two different target matchings**, so do not divide
this contribution by two. Each emission supplies the two orientations of
one matching. Summing without degree conditioning recovers four ordered
target pairs per selected cycle.

### 5.4 Triangle with pendant edge: the t=3 contribution

Enumerate each K triangle {a,b,c} once, and choose its attachment vertex a
in three ways. For pendant degree s, the number of eligible pendant vertices
is n_a(s)-delta_{s=d_b}-delta_{s=d_c}. This is a histogram operation; the
pendant vertices themselves need not be enumerated.

The selected K edges are p=ab, q=ac, r=bc, t=ax. Their H induced graph is a
diamond with missing edge rt. Its two target matchings are
{p,r}|{q,t} and {p,t}|{q,r}. For each matching, obtain the two X degrees by
adding the H degrees of its paired K edges and subtracting two; call
`emit_3` with the eligible-pendant count. For example, the first uses

\[
\alpha=d_a+2d_b+d_c-6,\qquad
\beta=2d_a+d_c+s-6.
\]

The selected triangle and attachment vertex are unique, so this counts four
ordered targets per selected paw in K, with no duplicate elimination based
on induced K edges.

### 5.5 Four-star: the t=4 contribution

For each K center a, choose a multiset of four neighbor degrees from the
nonzero entries of n_a. Its multiplicity is

\[
w=\prod_s\binom{n_a(s)}{m_s},\qquad\sum_s m_s=4.
\]

For each of the three perfect matchings of the four leaf positions, let
(s,t) and (u,v) be the two degree pairs. Use

\[
\operatorname{emit}_4(2d_a+s+t-6,\;2d_a+u+v-6,\;w).
\]

Repeated degree values do not remove the three matchings: distinct leaf
vertices still give distinct target choices. They can map to the same
degree pair, in which case their counts must add.

### 5.6 The t=0 complement

Let J(alpha,beta) be the sum of all adjacent-pair signature weights with
those degrees. The remaining disjoint class is exactly

\[
D_0(\alpha,\beta)=Q(\alpha)Q(\beta)
 -\mathbf1_{\alpha=\beta}Q(\alpha)
 -J(\alpha,\beta)-\sum_{t=1}^4D_t(\alpha,\beta).
\]

This removes the overwhelmingly numerous far-apart pairs by integer
subtraction. It never visits them individually. Check every resulting count
for nonnegativity and retain only positive classes.

## 6. Preparation work and plan-size bounds

Let p be the global K-degree palette size, p_a the neighbor-degree palette
at a, W the number of nonzero (a,b,t) bins in C, and Delta=max d_K. Then
W<=|V(X)|. Conservative counting-work bounds include:

- P5: W p² histogram products, or the tighter
  sum_{C_ab(c)>0} p_a p_b before exclusions.
- Extended three-star: at most
  2|E(K)| p min(p(p+1)/2,2Delta-1) degree-bin combinations.
- Four-cycle: at most (p+1)W/2 common-neighbor degree-pair bins.
- Four-star: at most sum_a binom(p_a+3,4) degree multisets.
- Paw: triangle enumeration followed by at most three local-palette scans
  per triangle. Triangle enumeration on K can use sorted neighbor
  intersections or enumerate wedges with a K adjacency check.
- Adjacent signatures: at most |E(K)|(2p)² histogram combinations, and
  substantially fewer when local palettes are small.

These are operation-count bounds for grouped arithmetic, not wall-clock
predictions. They do not hide an O(|K|^5) injective-assignment enumeration.
Triangle and colored-common-neighbor preparation are bounded by sparse
K incidence and its wedges.

The two most demanding measured CFI cases have particularly small grouped
path work:

| Pair, side 0 | Nonzero C_ab(t) bins | Tighter P5 degree-bin bound | K triangles |
| ---: | ---: | ---: | ---: |
| 333 | 364 | 516 | 40 |
| 343 | 2,880 | 10,240 | 560 |
| 345 | 46,020 | 181,392 | 21,600 |
| 352 | 37,590 | 144,064 | 18,946 |

The P5 column is sum p_a p_b over the observed nonzero C bins, not a count
of actual positive path signatures or a benchmark runtime. For comparison,
the final ordered-pair spaces of 345 and 352 contain approximately 11.92
billion and 8.74 billion positions.

Using the coarse global-palette formulas across the complete irregular
cohort, the largest per-side bounds are 9,347,800 P5 bins, 5,673,800
extended-star bins, 2,209,536 adjacent bins, and 696,150 four-star degree
multisets. The sum of the P5 bound over all 512 sides is 156,543,504. These
already look practical for CPU batching; the local-palette bounds can be
much smaller. Actual allocation, integer arithmetic and dictionary/sparse
aggregation costs still require measurement.

There is also a useful bound on the resulting first-round state count. If
D is the number of X degrees and P the number of H degrees, then

\[
|C_1|\le D+(2P+5)D^2.
\]

There are D diagonal classes. An adjacent common-neighbor count belongs to
{h-2,h-1:h is an H degree}, at most 2P values, and a nonadjacent count has
five possibilities. Not all combinations can occur, so this is conservative.
The measured irregular-cohort bounds D<=34 and P<=16 give **42,806** classes
at most per side, and at most nine nonzero replacement coefficients per
class. A single width-32 state at that class-count bound occupies about
5.48 MB in FP32 or 10.96 MB in FP64. These are tensor-size bounds for the
first round, not measured GPU peaks or claims about later layers.

Counts such as Q(alpha)Q(beta) exceed 32-bit integers on the large carriers.
Use checked 64-bit or Python integers for multiplicities and final
subtraction. Compact uint16 storage is appropriate only for the bounded C
entries themselves; do not multiply or accumulate final counts in that type.
Converting exact integer weights to FP32 during neural execution remains a
separate numerical-policy choice.

## 7. Proposed next implementation and correctness boundary

This extension can reuse the current regular prefix's compact result format,
but classes must include ordered endpoint degrees and have multiple possible
diagonal classes. Implement the incidence histograms and the five weighted
counting recipes as independently testable components. Keep the sparse
signature accumulator separate from the learned executor.

Before retaining production results, compare each degree-conditioned pattern
table against exhaustive selected-four-edge enumeration on small K graphs,
and compare the complete first-round plan with literal refinement on small
irregular roots. Include chords, repeated degree types, isolated vertices,
low-degree disappearing components, unequal endpoint degrees, and relabeling.
Check the cycle orientation convention and the path/extended-star collision
subtractions explicitly. Those new oracle checks have **not** been run by
this analysis.

For every compiled graph verify: row sums equal N; transpose swaps endpoint
degrees and preserves weights; source/target maps select the correct
diagonal colors; class weights sum to N²; diagonal weights sum to N;
adjacent weights sum to sum_alpha alpha Q(alpha); and all complements are
nonnegative. These invariants supplement rather than replace the independent
enumeration oracle.

Primitive learned initialization remains the existing atomic relation tensor
and constant object/node inputs. Degree classes and graphlet counts are used
only to index and weight exactly the same first-layer computation. Supplying
them as new input coordinates would change the model.

The formulas determine global first-round multiplicities and transitions;
they do not classify or represent every later-round pair. The exact first
class membership predicate remains (rho,alpha,beta,mu), available through
incidence queries. Extending it to a complete second-round partition remains
a separate compiler problem. Neither the small first-round state bound nor
the manageable colored motif counts imply that four- or five-layer training
on all 400 fixed-r3 pairs is ready.

Background derivations and prior-work qualifications are in
[the implicit-plan analysis](IMPLICIT_LINE_PLAN_ANALYSIS.md) and
[the finite-round executor formulation](FINITE_ROUND_EXECUTOR_FORMULATION.md).
The implemented regular-only baseline is
[`regular_line_prefix.py`](../src/ilg_tower/neural/regular_line_prefix.py).
This note adds no production implementation, GPU job, or experimental
separation result.

## 8. Reproduce the census and operation-count bounds

The numerical summaries above are retained in this document rather than a
separate JSON receipt. The following command, run from the `ilg-tower`
repository with NumPy and NetworkX available, regenerates them from the
hash-verified dataset. It constructs K neighbor sets and degree histograms;
it does not implement the proposed irregular signature compiler.

```sh
PYTHONPATH=src:. python - <<'PY'
import json
from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import comb
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph,
)

data = load_brec_artifact()
rows = []
for pair in range(400):
    for side in (0, 1):
        graph = to_indexed_graph(data[pair, side])
        root_degree = list(map(int, graph.degrees))
        if len(set(root_degree)) <= 1:
            continue
        edges = list(graph.iter_edges())
        incident = [set() for _ in range(graph.order)]
        for edge_id, (u, v) in enumerate(edges):
            incident[u].add(edge_id)
            incident[v].add(edge_id)
        neighbors = [(incident[u] | incident[v]) - {i}
                     for i, (u, v) in enumerate(edges)]
        degree = list(map(len, neighbors))
        hist = [Counter(degree[v] for v in nb) for nb in neighbors]
        nk, palette, delta = len(degree), len(set(degree)), max(degree, default=0)
        q = Counter()
        for a, counts in enumerate(hist):
            for s, t in combinations_with_replacement(sorted(counts), 2):
                weight = comb(counts[s], 2) if s == t else counts[s] * counts[t]
                if weight:
                    q[2 * degree[a] + s + t - 6] += weight
        hdegrees = [degree[u] + degree[v] - 2
                    for u in range(nk) for v in neighbors[u] if u < v]
        row = {
            "pair": pair, "side": side, "K_order": nk,
            "K_max_degree": delta, "K_degree_palette": palette,
            "K_degree_hist": dict(sorted(Counter(degree).items())),
            "root_degree_hist": dict(sorted(Counter(root_degree).items())),
            "local_palette_max": max(map(len, hist), default=0),
            "H_order": len(hdegrees), "H_max_degree": max(hdegrees, default=0),
            "H_degree_palette": len(set(hdegrees)), "X_order": sum(q.values()),
            "X_max_degree": max(q, default=0), "X_degree_palette": len(q),
            "P5_bins": sum(q.values()) * palette**2,
            "extended_star_bins": 2 * len(hdegrees) * palette * min(
                palette * (palette + 1) // 2, max(0, 2 * delta - 1)),
            "adjacent_bins": len(hdegrees) * (2 * palette)**2,
            "star4_bins": nk * comb(palette + 3, 4),
        }
        if side == 0 and pair in (333, 343, 345, 352):
            colored = Counter()
            for center, nb in enumerate(neighbors):
                for a, b in combinations(sorted(nb), 2):
                    colored[a, b, degree[center]] += 1
            row["common_nonzero_bins"] = len(colored)
            row["P5_local_bins"] = sum(len(hist[a]) * len(hist[b])
                                       for a, b, _ in colored)
            row["K_triangles"] = sum(len(neighbors[a] & neighbors[b])
                for a in range(nk) for b in neighbors[a] if a < b) // 3
        rows.append(row)
keys = ("K_order", "K_max_degree", "K_degree_palette", "local_palette_max",
        "H_order", "H_max_degree", "H_degree_palette", "X_order",
        "X_max_degree", "X_degree_palette", "P5_bins", "extended_star_bins",
        "adjacent_bins", "star4_bins")
print(json.dumps({
    "dataset_sha256": BREC_ARTIFACT_SHA256, "irregular_sides": len(rows),
    "maxima": {key: max(row[key] for row in rows) for key in keys},
    "sum_X_orders": sum(row["X_order"] for row in rows),
    "sum_P5_bins": sum(row["P5_bins"] for row in rows),
    "selected": [row for row in rows if "P5_local_bins" in row],
}, indent=2))
PY
```
