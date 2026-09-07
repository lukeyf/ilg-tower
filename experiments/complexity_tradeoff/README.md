# Exact resource comparison

This experiment separates persistent color-table slots, direct replacement
work, and analytic carrier-size bounds. It is not a timing contest and does
not identify a line depth with a root WL dimension or Feng aggregation arity.

From the repository root:

```sh
PYTHONPATH=src:. python experiments/complexity_tradeoff/run_census.py
python experiments/complexity_tradeoff/plot_resources.py
```

The first command requires the project's NumPy and NetworkX dependencies. The
plot additionally requires Matplotlib. The output is
`publication/evidence/complexity_tradeoff_v1.json`; plots are saved beside
these scripts as `resource_tradeoff.pdf` and `resource_tradeoff.png`.

## What is reproduced

- Exact pair-refinement decisions at every level up to first separation for
  rook/Shrikhande and the 28-vertex shared-wire CFI pair over K4. The latter
  differs from the repository's 40-vertex standard cubic CFI construction.
- Exact root 4-WL decisions using the existing arity-three folklore engine,
  so the root baseline already benefits from the usual arity shift.
- Agreement between the existing adaptive pair kernel and its exact sorted
  multiset route, including color-count trajectories and separating rounds.
- Independent size checks for all 800 main BREC graphs from the pinned root
  dataset: `n1=m`, `n2=sum_v binom(d(v),2)`, and
  `n3=sum_uv_in_E binom(d(u)+d(v)-2,2)`. These agree with the retained
  content-addressed growth artifact, without constructing any line graph.
  Structural advantages do not imply separation at those depths.
- Maximum-degree upper bounds from the line-degree recurrence. The selected
  regular families attain them, but the deep curves are not WL runs.

Every resource count is for one graph and, when applicable, one synchronous
update. An implementation compares two graphs. Old/new color arrays, exact
keys, sorting, construction, and workspace can require additional memory.
The artifact stores source digests and input digests, plus the generated root
edge lists. No timestamps, absolute machine paths, host names, or timings enter
the record. Rerunning identical code/inputs and library versions is therefore
deterministic.

## Findings

The two exact separating line runs use 43.75% and 34.40% fewer color slots
than root 4-WL, while using 1.6875 and 2.8113 times as many direct replacement
messages per update. Both methods separate each of these pairs; no such
matched-expressivity assumption is made for the BREC census.

At depths 1, 2, and 3, respectively, 326, 71, and 18 of the 400 BREC pairs
satisfy `N^2 < n^3` on both graph sides. Only 201, 29, and 3 satisfy
`N^3 < n^4`. These counts demonstrate why stored-state savings and direct
aggregation savings should be reported separately.

## Literature convention and exact storage

[Immerman--Sengupta](https://arxiv.org/abs/1907.09582) give an optimized stable
refinement upper bound `O(n^(q+1) log n)` for fixed folklore tuple arity `q`.
Thus graph-learning root k-WL has the available bound `O(n^k log n)` using
arity `k-1`, and the top pair invariant has `O(N^3 log N)` plus construction.
These optimized bounds are not costs observed in this reference implementation.

[Feng et al.](https://papers.nips.cc/paper_files/paper/2023/file/1cac8326ce3fbe79171db9754211530c-Paper-Conference.pdf),
equation (6), Definition A.2 and Appendix B.2 (printed page 22), describe
fixed stored arity with growing hierarchical aggregation. The tuple contains
`sum_j binom(k,j) binom(t,j) = binom(k+t,k)` color entries. The resource table
counts those literal entries, including the old state inside each leaf; some
can be factored out. The group count separately preserves the hierarchical
multiset semantics. The reported persistent representation bound is not a
claim that every collision-free implementation stores all transient signatures
in that space. No Feng implementation or learned N2-GNN result is claimed.

The insertion draft is `docs/COMPLEXITY_SECTION_DRAFT.tex`. It deliberately
distinguishes the existing BREC-354 certified positive macro separator from
full stable pair refinement or a general practical deep-line executor.
