# A compact exact second-round signature

Status: an algebraic simplification, checked against literal refinement on
32 small regular graphs. No production executor changes or large-graph
feasibility claim accompany this note.

The [regular second-round query](REGULAR_SECOND_ROUND_QUERY.md) uses at most
118 counting categories. For targets with disjoint coordinate triples, its
entire integer histogram has a much simpler description: two endpoint node
keys and ten cross statistics. Both directions are exact: these data determine
the histogram, and the histogram recovers these data. This is useful for
batched fixed-row queries; it does not solve global class counting.

## Setting and first colors

Let \(K\) be a finite simple \(d\)-regular graph with \(n\) vertices, and put
\(X=L^2(K)\), \(N=n\binom d2\), \(A=A_K\), and \(C=A^2\).
Assume \(d\ge2\); for \(d<2\), \(X\) is empty. A vertex of \(X\) is a
wedge \(x=(a,\{b,c\})\) of \(K\), with unordered arms.
For the third line graph of a regular root \(G\), use \(K=L(G)\).

Name the eight possible first-round colors as follows:

| Color | Relation in \(X\) | Common neighbors |
|---|---|---|
| \(D\) | Equality | \(4d-6\) |
| \(E_-\) | Adjacency | \(2d-4\) |
| \(E_+\) | Adjacency | \(2d-3\) |
| \(M_j\), \(0\le j\le4\) | Distinct nonadjacency | \(j\) |

These are exact first joint-refinement colors at fixed \(n,d\); absent colors
have zero multiplicity. In particular,

\[
c_1(x,y)=M_0
\quad\Longleftrightarrow\quad
\{a,b,c\}\cap\{p,q,r\}=\varnothing,
\qquad y=(p,\{q,r\}).
\]

Indeed, nonadjacent wedges have a common neighbor precisely when one of their
selected \(K\)-edges meets one of the other wedge's selected edges. Every
coordinate belongs to a selected edge. Thus coordinate disjointness is exactly
the case \(M_0\), not an additional subdivision of that color.

Write

\[
H_{\alpha\beta}(x,y)
=|\{z\in V(X):c_1(x,z)=\alpha,\ c_1(z,y)=\beta\}|.
\]

The second-round color is the old color together with this complete histogram.
All formulas below concern exact integers, rather than moments or hashes.

## Endpoint marginals need only three integers

For \(x=(a,\{b,c\})\), define

\[
\tau_x=A_{bc},\qquad U_x=C_{ab}+C_{ac},\qquad V_x=C_{bc}.
\]

Let \(m_x(\alpha)=|\{z:c_1(x,z)=\alpha\}|\). Counting wedges according to
their intersection with \(\{a,b,c\}\) gives

\[
\begin{aligned}
m_x(D)&=1,\\
m_x(E_-)&=2(d-1-\tau_x),&
m_x(E_+)&=2(d-2+\tau_x),\\
m_x(M_4)&=\binom{d-2}{2},\\
m_x(M_3)&=U_x+2\tau_x(d-3),\\
m_x(M_2)&=2(d-1)(d-2)-m_x(M_3)+V_x-1,\\
m_x(M_1)&=2(d-1)^2+2-U_x-2V_x-2\tau_x(d-2),\\
m_x(M_0)&=N-\sum_{\alpha\ne M_0}m_x(\alpha).
\end{aligned}
\]

These marginals recover \(\tau_x,U_x,V_x\): use the \(E_+\) entry, then
the \(M_3\) entry, then the sum of the \(M_2,M_3\) entries. Since \(c_1\)
is symmetric, \(H(x,x)=\operatorname{diag}(m_x)\). Consequently
\((\tau_x,U_x,V_x)\) is an **exact second-round diagonal-class key** at
fixed \(n,d\), not a stronger auxiliary classification.

When \(K=L(G)\) for a \(d_G\)-regular root, the usual line-graph
common-neighbor formula gives

\[
U_x\in 2d_G-4+\{0,1,2\},\qquad
V_x\in
\begin{cases}
d_G-2+\{0,1\},&\tau_x=1,\\
\{1,2,3,4\},&\tau_x=0.
\end{cases}
\]

In the second case the arms correspond to disjoint root edges; their shared
neighbor \(a\) in \(K\) ensures \(V_x\ge1\). There are therefore at most
\(3(2+4)=18\) second-round diagonal classes at fixed root degree. Some of
these combinations can be impossible. This bound concerns diagonal classes,
not all pair classes or later rounds.

## The disjoint histogram

For disjoint \(x=(a,\{b,c\})\) and \(y=(p,\{q,r\})\), take the cross
matrices with centers first:

\[
B=A[\,(a,b,c),(p,q,r)\,],\qquad
F=C[\,(a,b,c),(p,q,r)\,].
\]

Use indices \(0,1,2\). The required adjacency statistics are

\[
\begin{aligned}
b_0&=B_{00},&
\rho&=B_{01}+B_{02},&
\sigma&=B_{10}+B_{20},&
t&=\sum_{i,j=1}^2B_{ij},\\
P_x&=\sum_{i=1}^2B_{i0}(B_{i1}+B_{i2}),&
P_y&=\sum_{j=1}^2B_{0j}(B_{1j}+B_{2j}),\\
Q_x&=B_{11}B_{12}+B_{21}B_{22},&
Q_y&=B_{11}B_{21}+B_{12}B_{22}.
\end{aligned}
\]

Only four aggregates of \(F\) occur. It is convenient to subtract common
neighbors inside the six target coordinates immediately:

\[
\begin{aligned}
W_{00}&=F_{00}-\rho-\sigma,\\
W_{01}&=F_{01}+F_{02}-2b_0-t-\tau_y\rho,\\
W_{10}&=F_{10}+F_{20}-2b_0-t-\tau_x\sigma,\\
W_{11}&=\sum_{i,j=1}^2F_{ij}-2\rho-2\sigma-(\tau_x+\tau_y)t.
\end{aligned}
\]

Thus each \(W\) is an aggregate count of common neighbors outside those
six coordinates. Put

\[
\alpha_x=d-2-\tau_x,\quad\alpha_y=d-2-\tau_y,\qquad
h_x=d-2-b_0-\rho,\quad h_y=d-2-b_0-\sigma.
\]

Let \(J\) be the restriction of \(H\) to rows and columns other than
\(M_0\). Its \((M_1,M_2,M_3,M_4)\) block is

\[
\begin{pmatrix}
W_{11} & W_{10}+\alpha_y t-P_y-2Q_y & \tau_y t & \sigma h_y\\
W_{01}+\alpha_x t-P_x-2Q_x
 & W_{00}+\alpha_x\sigma+\alpha_y\rho-P_x-P_y+Q_x+Q_y
 & P_x+\tau_y\rho & b_0h_y+\binom\sigma2\\
\tau_x t & P_y+\tau_x\sigma & 0 & b_0\sigma\\
\rho h_x & b_0h_x+\binom\rho2 & b_0\rho & 0
\end{pmatrix}.
\]

The only further potentially nonzero entries of \(J\) are

\[
\begin{array}{c|rrrr}
(\alpha,\beta)&(E_-,M_1)&(E_-,M_2)&(E_+,M_1)&(E_+,M_2)\\
J_{\alpha\beta}&t&\sigma&2\rho&2b_0\\\hline
(\alpha,\beta)&(M_1,E_-)&(M_2,E_-)&(M_1,E_+)&(M_2,E_+)\\
J_{\alpha\beta}&t&\rho&2\sigma&2b_0
\end{array}.
\]

All entries involving \(D\) in \(J\) vanish. The missing row and column
follow from the marginals:

\[
\begin{aligned}
H_{\alpha M_0}&=m_x(\alpha)-\sum_{\beta\ne M_0}J_{\alpha\beta}
&& (\alpha\ne M_0),\\
H_{M_0\beta}&=m_y(\beta)-\sum_{\alpha\ne M_0}J_{\alpha\beta}
&& (\beta\ne M_0),\\
H_{M_0M_0}&=N-\sum_{\alpha\ne M_0}m_x(\alpha)
-\sum_{\beta\ne M_0}m_y(\beta)
+\sum_{\alpha,\beta\ne M_0}J_{\alpha\beta}.
\end{aligned}
\]

There are at most 22 nonzero mixed entries and at most 37 nonzero entries
in the complete histogram. The formulas are unchanged by either arm swap.

**Why the expansion is complete.** A replacement wedge that contributes to
\(J\) must touch both target triples. Its three coordinates either meet each
triple once and have one outside coordinate, or meet one triple twice and the
other once. For the first case, an outside center contributes the \(W\)
terms; a named center contributes its cross adjacency times its number of
outside neighbors. In the second case, a center in one triple and two arms
in the other contribute the \(P,Q\) and binomial terms. The remaining
choice, a center and arm in the same triple, gives the adjacent-color entries
or a triangle term. These disjoint cases exhaust the possibilities. Counting
arm sets as unordered accounts for the binomial terms; no additional division
by two is needed.

## An exact canonical key, rather than overrefinement

Retaining all eight adjacency statistics and four codegree aggregates is
unnecessary. More strongly, that twelve-statistic descriptor can split equal
second-round colors: the independent audit retains an explicit witness.
The following ten cross fields avoid this problem:

\[
\boxed{
\kappa(x,y)=
\bigl(b_0,\rho,\sigma,t,
J_{M_1M_1},J_{M_1M_2},J_{M_2M_1},J_{M_2M_2},
J_{M_2M_3},J_{M_3M_2}\bigr).
}
\]

Given the endpoint keys and these ten fields, all remaining mixed entries
are explicit in the displayed block: none needs a separate \(P,Q,W\) value.
Marginal completion then recovers every integer of \(H\). Conversely, row
and column sums of \(H\) recover the endpoint keys, and

\[
b_0=H_{E_+M_2}/2,\qquad
\rho=H_{M_2E_-},\qquad
\sigma=H_{E_-M_2},\qquad
t=H_{E_-M_1}.
\]

The remaining six cross fields are entries of \(H\) itself. Hence, at fixed
\(n,d\),

\[
c_2(x,y)\quad\longleftrightarrow\quad
\bigl((\tau_x,U_x,V_x),(\tau_y,U_y,V_y),\kappa(x,y)\bigr)
\]

is an exact equivalence on disjoint targets. The predecessor is always
\(M_0\). This uses sixteen scalar integers, or twelve columns if the two
endpoint triples have already been interned in a shared exact namespace.
No information-theoretic minimality is claimed. Across graphs, the global
\(n,d\) context and first-color identities must also agree.

## Overlap, fixed rows, and global counting

For \(x=y\), use the marginal diagonal histogram directly. For other
overlapping triples, the existing exact category query remains a clean
fallback: at most 71 categories for five named coordinates, 39 for four,
and 19 for three. There is little benefit in replacing this small exceptional
case with a long list of separate formulas.

A specified vertex of \(K\) belongs to
\(\binom d2+d(d-1)=3\binom d2\) wedges. Consequently, for a fixed target
\(x\), at most \(9\binom d2\) targets overlap its triple, a fraction at
most \(9/n\) of all \(N\) targets. The exact exception count is
\(N-m_x(M_0)\). For example, \(n=945,d=58\) gives at most 14,877
exceptions among 1,562,085 targets, below 1%.

This suggests a direct next experiment: compute exact \(c_2\) keys for
fixed rows in batches using adjacency/codegree gathers and the displayed
integer formulas, with the existing query for overlaps. For selected target
pairs, combining two such rows gives an exact third-round replacement
histogram in \(O(N)\) query work after preparing \(A,C\). It still needs
the selected pair's old color, consistent canonical keys across rows, and
exact histogram equality. It neither establishes a small third-round state
count nor prepares every target class or its multiplicity.

For regular roots, each target wedge uses at most four root vertices. The
joint second-round key and its endpoint keys therefore depend only on the
induced root graph on at most eight vertices, the marked line histories, and
the root order and degree. In principle, global second-round multiplicities
can be expressed as linear combinations of induced root-graphlet counts
through order eight with fixed marked-history weights. This removes the
carrier's \(N^2\) target enumeration from the formulation, but graphlet
counting itself can be expensive; no template bank or counting algorithm is
implemented here. At the third round, rooted extension profiles enter, so
this unrooted reduction does not automatically continue.

## Retained independent audit

The [audit script](../publication/evidence/second_round_simplification_v1/audit_disjoint_formula.py)
constructs \(X\) explicitly with NetworkX and calculates its first colors
from literal adjacency and common-neighbor matrices. It compares the closed
form and compact-key reconstruction with all literal replacement vertices;
it imports neither production second-round query implementation.
The [receipt](../publication/evidence/second_round_simplification_v1/cpu_receipt.json)
records graph6 inputs and source/content hashes.

- 32 regular graphs: all 27 regular atlas graphs through seven vertices,
  including empty carriers, and five seeded regular graphs on 10–14 vertices.
- 17,478 disjoint ordered target queries and 745 endpoint/diagonal queries.
- 1,962,475 literal replacement visits; every histogram and reconstruction
  agreed exactly.
- A retained witness from two order-12, degree-4 graphs has the same exact
  second-round color and different twelve-statistic descriptors.

The audit takes about one second on the recorded local CPU runtime. It is a
bounded check supporting the formulas, not a large-BREC capacity measurement.

```sh
python publication/evidence/second_round_simplification_v1/audit_disjoint_formula.py
```
