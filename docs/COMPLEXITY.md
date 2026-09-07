# Line depth versus WL dimension

Status: research and implementation memo, 2026-08-09.

## Executive answer

Increasing line depth $r$ is often easier than increasing root WL dimension
$k$ in the shallow, bounded-degree regime. It is not easier in the uniform
worst case.

Let $G_r=L^r(G)$ and $n_r=|V(G_r)|$. Paper-3-WL on $G_r$ uses
$n_r^2$ explicit pair states and a dense neural pass examines $n_r^3$
joint replacements. Root paper-$k$-WL uses $n^{k-1}$ states and
$n^k$ replacements. Hence shallow depth wins whenever transformed order
grows slowly enough, but every prolific graph eventually has

$$
n_r=2^{r^2/2+O_G(r)}.
$$

The correct ICLR claim is therefore an **adaptive expressivity--efficiency
axis**, not universal superiority of $r$ over $k$.

## Convention

This project follows the manuscript convention:

- paper-$k$-WL is folklore WL on ordered tuples of arity $k-1$;
- paper-3-WL is pair 2-FWL and has the graph-separating power called ordinary
  3-WL in the PPGN literature;
- a root paper-$k$ implementation has $n^{k-1}$ persistent tuple states.

The indexing shift must be stated in every comparison with standard WL
literature.

For each fixed $k$, the optimized classical algorithm gives the
stable-time upper envelope

$$
O(n^k\log n),
$$

after translating the arity in
[Immerman--Sengupta](https://arxiv.org/abs/1907.09582). The hidden constant
depends on $k$, so this fixed-dimension result should not be read as a
uniform-in-$k$ runtime theorem. This is an upper bound, not a lower bound on
every implementation. An explicit tuple-color table uses
$\Theta(n^{k-1})$ storage; symbolic quotients can be smaller.

## Exact line-growth laws

Let $m_r=|E(G_r)|$, let $a_r$ be mean degree, and let
$\sigma_r^2$ be degree variance. Then

$$
n_{r+1}=m_r=\frac12\sum_vd_r(v),
\qquad
m_{r+1}=\sum_v\binom{d_r(v)}2,
$$

and a line vertex corresponding to $uv$ has degree

$$
d_{r+1}(uv)=d_r(u)+d_r(v)-2.
$$

Whenever $m_r>0$,

$$
a_{r+1}
=2a_r-2+\frac{2\sigma_r^2}{a_r}.
$$

The variance term is why a sparse star becomes a dense clique after one line
step.  Edge count or mean degree alone is not a safe resource forecast.

For a $d$-regular graph with $d\ge2$,

$$
d_r=2^r(d-2)+2,
$$

$$
n_r=n\prod_{i=0}^{r-1}\left(1+2^{i-1}(d-2)\right).
$$

For fixed $d>2$,

$$
\log_2 n_r
=\frac{r^2}{2}
+\left(\log_2(d-2)-\frac32\right)r+O_d(1).
$$

The general regimes at fixed $r$ are:

| root family | transformed order $n_r$ | pair state | dense pair pass |
|---|---:|---:|---:|
| maximum degree bounded | $O_{D,r}(n)$ | $O_{D,r}(n^2)$ | $O_{D,r}(n^3)$ |
| sparse but unbounded degree, worst case | $\Theta_r(n^r)$ | $\Theta_r(n^{2r})$ | $\Theta_r(n^{3r})$ |
| dense, worst case | $\Theta_r(n^{r+1})$ | $\Theta_r(n^{2r+2})$ | $\Theta_r(n^{3r+3})$ |

The sparse exponents are realized by a star, whose first line graph is a
clique.  The dense exponents are realized by complete graphs.

For every fixed connected prolific graph--neither a path, cycle, nor
$K_{1,3}$--eventual degree recurrences imply

$$
n_r=2^{r^2/2+O_G(r)}.
$$

Primary sources are
[van Rooij--Wilf](https://doi.org/10.1007/BF01904834),
[Hartke--Higgins on maximum degree](https://doi.org/10.37236/1460),
[Hartke--Higgins on minimum degree](https://combinatorialpress.com/ars-articles/volume-069-ars-articles/minimum-degree-growth-of-the-iterated-line-graph/),
and the modern synthesis by
[Caro--Lauri--Zarb](https://doi.org/10.1016/j.disc.2022.112920).

## What one 2-FWL layer costs

2-FWL does not itself add graph vertices. It lifts an $N$-vertex carrier
to $N^2$ ordered pairs and considers $N$ joint replacements per pair:

$$
\text{state}=\Theta(hN^2),
\qquad
\text{replacement interactions}=\Theta(N^3).
$$

One more line step multiplies those quantities by

$$
\left(\frac{a_r}{2}\right)^2
\quad\text{and}\quad
\left(\frac{a_r}{2}\right)^3.
$$

For a cubic root,

$$
n_r=n,\ 1.5n,\ 3n,\ 9n,\ 45n,\ 405n,\ 6885n,\ldots
$$

For $n=100$:

| $r$ | $n_r$ | $n_r^2$ | $n_r^3$ |
|---:|---:|---:|---:|
| 0 | 100 | 10,000 | 1,000,000 |
| 1 | 150 | 22,500 | 3,375,000 |
| 2 | 300 | 90,000 | 27,000,000 |
| 3 | 900 | 810,000 | 729,000,000 |
| 4 | 4,500 | 20,250,000 | 91,125,000,000 |
| 5 | 40,500 | 1,640,250,000 | 66,430,125,000,000 |

This is why $r=1,2$ are compelling and a fixed large $r$ is not.

## Comparison with root paper-4-WL

Explicit root paper-4-WL uses $n^3$ states and a dense $n^4$ pass.
Depth $r$ paper-3-WL has a smaller explicit state envelope if

$$
n_r<n^{3/2},
$$

and a smaller dense-pass envelope if approximately

$$
n_r<n^{4/3}.
$$

For cubic depth 2, $n_r=3n$, so state is lower for $n>9$ and the dense
pass count is lower for $n>27$. For cubic depth 3, the thresholds become
$n>81$ and $n>729$.

These are cost comparisons only. There is no expressivity equivalence. The
repository exact oracle reproduces the following result on pinned BREC pair
333, whose line orders are $46,66,126$:

| method | tuple states | replacement interactions | separates? |
|---|---:|---:|:---:|
| root paper-3 | 2,116 | 97,336 | no |
| root paper-4 | 97,336 | 4,477,456 | yes |
| $\operatorname{ILG}^1$-paper-3 | 4,356 | 287,496 | no |
| $\operatorname{ILG}^2$-paper-3 | 15,876 | 2,000,376 | no |

Here two line steps are cheaper than root paper-4 under both structural
proxies, yet remain strictly weaker on the witness. Cost and distinguishing
power therefore need separate Pareto axes.

The safe logical envelope proved by compact histories is

$$
G\equiv_{C^{3(r+1)}}H
\Longrightarrow
L^r(G)\equiv_{C^3}L^r(H).
$$

Consequently, if depth $r$ separates a pair then root paper-$3(r+1)$-WL
also separates it.  The converse is false; this is not a dimension simulation
theorem.

## How high must $k$ become?

The worst-case WL dimension of $n$-vertex graphs is linear. The best
current published constants are

$$
0.0105027n-o(n)
\le D(n)\le
0.15n+o(n),
$$

from
[Schneider--Schweitzer, ICALP 2025](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICALP.2025.129).
The additive paper-convention shift does not affect the asymptotic conclusion:
arbitrary graphs require $k=\Theta(n)$ in the worst case. An explicit
worst-case-complete root tensor therefore has

$$
n^{\Theta(n)}=2^{\Theta(n\log n)}
$$

states.

Systems work can move the practical boundary without changing this exponent.
[ScaWL (TACO 2025)](https://doi.org/10.1145/3715124) reports an
orders-of-magnitude lower-storage shared/distributed implementation of
standard $k$-WL while maintaining the baseline's reported accuracy. It is an
important high-$k$ systems comparator, but it does not make the explicit
$n^{k-1}$ tuple universe disappear in the worst case.

CFI constructions provide the linear lower bound; the original source is
[Cai--Fürer--Immerman](https://people.cs.umass.edu/~immerman/pub/opt.pdf).
For uncolored simple-graph use, the color-removal details must be retained;
they are not automatic from the colored statement.

## Worst-case comparison with line depth

The compact-history theorem combined with cubic uncolored CFI pairs produces
an infinite family whose tower-hard prefix has length $\Omega(n)$. Cubic
line growth at $r=\Omega(n)$ gives

$$
n_r=2^{\Omega(n^2)}.
$$

Thus a literal universally complete line-depth strategy can be asymptotically
worse than raising root dimension:

$$
2^{\Omega(n^2)}
\quad\text{versus}\quad
2^{\Theta(n\log n)}.
$$

This rules out the broad claim “increasing (r) is always easier than
increasing (k).”  It does not diminish the favorable shallow-depth regime.

## Measured BREC growth

The official 400-pair artifact, pinned by SHA-256 in the experiment configs,
contains 800 main graphs.  Without materializing the line graphs, the first
orders can be computed exactly as

$$
n_1=|E|,
\quad
n_2=\sum_v\binom{d(v)}2,
\quad
n_3=\sum_{uv\in E}\binom{d(u)+d(v)-2}{2}.
$$

The table and proxy counts in this section are retained in the
content-addressed
[`brec_growth_v1.json`](../publication/evidence/brec_growth_v1.json) report,
which records the dataset, configuration, source manifest, and runtime.

| order | median | p90 | p95 | maximum |
|---|---:|---:|---:|---:|
| $n_0$ | 10 | 84 | 106 | 198 |
| $n_1$ | 30 | 315 | 742 | 945 |
| $n_2$ | 140 | 2,978 | 6,310 | 27,405 |
| $n_3$ | 1,024 | 65,975 | 176,715 | 1,562,085 |

The median averages the two middle observations; p90 and p95 use the
nearest-rank convention.

The largest 4-vertex-condition graphs grow

$$
63\to945\to27{,}405\to1{,}562{,}085.
$$

At depth 2 this already means 751,034,025 explicit pair states and about
$2.06\times10^{13}$ replacement triples per layer. A single padded dense
backend is therefore the wrong design.  The implementation preflights each
graph and supports explicit execution or a shallower cumulative prefix. The
quotient-first and separately labelled approximate routes remain proposed
research backends rather than implemented alternatives.

Using root paper-4-WL as the explicit cost comparator gives a sharper
dataset-level picture:

| ILG depth | cheaper pair-state proxy | cheaper dense-work proxy |
|---:|---:|---:|
| $r=1$ | 652/800 (81.5%) | 402/800 (50.25%) |
| $r=2$ | 142/800 (17.75%) | 58/800 (7.25%) |

Here “cheaper” means $n_r^2<n_0^3$ for persistent state or
$n_r^3<n_0^4$ for dense replacement work. These are exact structural
proxies from the pinned artifact, not neural wall-time measurements. They
support adaptive $r$: one line step is often attractive, whereas two steps
are already more expensive than the root paper-4 envelope on most BREC
graphs.

## Efficient 3-WL-level GNN research

| method | guarantee | state / dense work | efficiency mechanism | caveat |
|---|---|---:|---|---|
| PPGN / idealized 2-FGNN | at least 3-WL; architecture-class characterizations give exactly 2-FWL separation power | $O(n^2h)$ / $O(n^3h)$ | channelwise matrix multiplication | finite trained instances may realize less |
| $G^2N^2$ | exactly ordinary 3-WL at architecture-family level | $O(n^2)$ state; dense matrix operations remain cubic | reduced MATLANG grammar | improves constants, not dense exponent |
| order-2 GNN-b | at least 2-FWL/3-WL | $O(n^2)$ state with fused cubic contractions | seven reduced-basis operations at order 2 | cited theorem is a lower expressivity bound, not exact equality |
| SpeqNets | exactly its $(k,s)$-local hierarchy | near-linear for fixed bounded degree and small $s$ | retain sparse connected tuples | not a drop-in full 2-FWL implementation |
| local/neighborhood FWL | local refinement variants | graph-dependent sparse work | restrict replacements | changes the invariant |
| Co-Sparsify | published equivalence to 2-FWL under injective aggregation and consistent initialization | graph-dependent sparse work | connected-component pair states and biconnected-block triple interactions | gains shrink when one giant biconnected block dominates |

Primary sources:

- [PPGN, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/bb04af0f7ecaee4aae62035497da1387-Abstract.html)
- [Azizian--Lelarge, ICLR 2021](https://openreview.net/forum?id=lxHgXYN4bwl)
- [(G^2N^2), ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ece25974724edad00c8d0bcc8a235e8-Abstract-Conference.html)
- [He--Cheng reduced bases, JMLR 2025](https://www.jmlr.org/papers/v26/23-0178.html)
- [SpeqNets, ICML 2022](https://proceedings.mlr.press/v162/morris22a.html)
- [BREC, ICML 2024](https://proceedings.mlr.press/v235/wang24cl.html)
- [Co-Sparsify, AAAI 2026](https://doi.org/10.1609/aaai.v40i24.39110)
- [ScaWL, TACO 2025](https://doi.org/10.1145/3715124)

## Optimization priorities

1. **Connectivity-guided exact sparsification.** Decompose each line level in
   $O(n_r+m_r)$ time and restrict pair/triple work as in Co-Sparsify. The
   AAAI 2026 paper proves preservation of 2-FWL expressive power under its
   stated aggregation/initialization assumptions and reports 13--60% runtime
   and 12--52% memory reductions. This is complementary to line depth, but
   offers little asymptotic relief on a single giant biconnected block.
2. **Exact affine factorization.** For a `Linear--activation--Linear`
   message MLP, write the first preactivation as
   $u_g+\ell_{gj}+r_{ig}$. Project states and relations once per pair,
   reduce activated messages, then apply the second linear map once per
   target.  This preserves the current recurrence and changes the leading
   width factor from $O(n_r^3h^2)$ to
   $O(n_r^2h^2+n_r^3h)$.
3. **PPGN/GEMM backend.** Use
   $M_{ij}=\sum_g\phi(H_{ig})\odot\psi(H_{gj})$. This keeps the joint
   replacement pairing; separately summing left/right colors would be weaker.
4. **Endpoint-native levels.** The previous level's edge table is already
   the final `[n_r,2]` parent table.  Do not construct a final line adjacency
   that pair initialization does not need.
5. **Exact growth preflight.** Reject or reroute before allocating a level,
   using exact degree counts and $n_r^2/n_r^3$ budgets.
6. **Compiled exact refinement.** Replace Python per-cell byte signatures
   and tiny sorts by low-color intersection counts, packed/radix kernels, and
   eventually a work-list coherent refinement.  The low-color count/GEMM
   route and vectorized exact multiset fallback are now implemented and
   validated under adversarial schedule switching. A reproducible
   host-calibration grid and numeric workspace preflight are also implemented;
   a calibrated Python-object-overhead bound remains open.
7. **Persistent exact quotient.** Cache structural class/token plans across
   seeds.  The research target is quotient-first line lifting that never
   expands highly symmetric $n_r^2$ carriers.
8. **Endpoint execution.** For stable paper-3 distinguishing partitions on
   unrestricted simple graphs, retain the linear root loss ledger and refine
   only the prescribed top carrier.  Retain all depths only in the history
   executor when validating endpoint parity or locating the first separating
   depth.  This compression does not identify literal intermediate learned
   features and is not asserted for arbitrary paper $k$.
9. **Component factorization.** It is exact for stable uncolored graph
   comparison; finite neural cross-component recurrence needs a separate
   proof or quotient treatment.

## Publication claim and evaluation

The defensible claim is:

> Fixed pair arity plus adaptive line depth provides a distinct
> expressivity--efficiency axis.  The stable paper-3 endpoint invariant is
> pair-dependently complete, and its ledger-plus-top implementation eliminates
> redundant intermediate WL runs.  At measured shallow depth on bounded-degree
> graphs it can be cheaper than increasing dimension; literal line growth is
> an explicit failure mode rather than a general scalability guarantee.

Report BREC separated pairs against wall time and peak memory, and always
include transformed order, degree profile, predicted pair/triple work,
quotient class count, and preprocessing amortization.  Evaluate cycles,
cubic/CFI graphs, stars, cliques, disconnected unions, and every BREC category.

The user-verified 359/400 result from the prior repository is the
realized-expressivity anchor, not a result reproduced by this repository and
not a complexity theorem. The optimized backend must reproduce or improve it
under its own fixed protocol.
