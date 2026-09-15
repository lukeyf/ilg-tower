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
in that space. The census does not execute Feng refinement or a learned
N2-GNN. A separate bounded exact `(2,2)` verifier is described below.

## Opposing witnesses for ILG-3-WL and (2,2)-FWL

```sh
python experiments/complexity_tradeoff/run_feng22_witnesses.py
```

This small correctness check writes
`publication/evidence/feng22_incomparability_v1.json`. It requires NumPy,
NetworkX and this repository's source tree, but no other repository.
The two graph pairs were constructed in Yang (2026)'s ILG-3-WL/4-WL
comparison. Their constructors and the prior source digest are included.

| Pair | Vertices / edges | ILG-3-WL at depth 1 | (2,2)-FWL |
|---|---:|---|---|
| Cyclic and Pasch-traded STS(13) incidence graphs | 39 / 78 | Stable, not separated | Separated in round 2 |
| Compressed even/odd parity graphs over K5 | 40 / 320 | Separated in round 2 | Stable, not separated |

The Feng verifier uses all six pair colors in each leaf. It aggregates
first over `w1` for each fixed `w2`, then over `w2`. It never flattens the
two nested multisets. Leaves are encoded by checked injective integer
packing; complete rows determine color equality. Colors are shared between
graphs, and retaining the old color makes an unchanged total number of
colors a valid stability test. It rejects unsupported inputs and arithmetic
overflow. Independent literal implementations check both `(2,2)` and the
`t=1` ordinary 2-FWL case, including asymmetric color tables, isomorphic
relabelings and graphs with fewer than three atomic colors.

The script also reruns depth-one ILG using the repository's exact engine.
On the STS pair, depth two separates in round 2 on 273 vertices. For the
parity pair, `(2,3)` separates in one round because its ten atomic pair
colors recognize five-cliques, whose counts are 64 and 0. The latter is a
structural deduction supported by enumerated clique counts, **not** an
executed `(2,3)` run. The artifact separately checks the STS block-graph
four-clique counts, 468 and 463.

At settings where both methods separate, the per-graph direct counts are:

| Pair | Settings | ILG stored colors / Feng stored colors | ILG literal entries / Feng literal entries per update |
|---|---|---:|---:|
| STS(13) | `r=2`, `t=2` | 74,529 / 1,521 | 40,692,834 / 13,880,646 |
| K5 parity | `r=1`, `t=3` | 102,400 / 1,600 | 65,536,000 / 1,024,000,000 |

These are analytic operation and state counts, not measured speed or peak
memory. ILG counts cover only the final graph. The general adapter's root
state, graph construction, intermediate levels, old/new arrays, sorting,
exact signatures and workspace require separate accounting. The literal
Feng leaf includes the old color; factoring it out reduces `6n^4` to
`5n^4+O(n^2)` at `t=2`. Different required refinement rounds also matter.
The incomparability claim is for fixed `r=1` against fixed `t=2`, not for
the unions over all depths or all aggregation arities.

The insertion draft is `docs/COMPLEXITY_SECTION_DRAFT.tex`. It deliberately
distinguishes the existing BREC-354 certified positive macro separator from
full stable pair refinement or a general practical deep-line executor.
