# Endpoint reduction for the Line-WL tower

## Result

Let `T_j(G)` denote the stable paper-3-WL signature of `L^j(G)`, and write
`E_j(G,H)` for equality of the two signatures.  For every finite depth `r`,
the manuscript's exact all-graph one-step criterion implies

```text
(E_0 and E_1 and ... and E_r)  iff  (E_0 and E_r).
```

Thus, if “first layer” means the root signature `T_0`, the conjectured
root-plus-top reduction is correct.  More generally, `T_a` and `T_r`
determine the equality pattern throughout the interval `a,...,r`.

If “first layer” means the first line-graph signature `T_1`, then `T_1` and
`T_r` recover exactly the positive prefix `T_1,...,T_r`, but not `T_0`.
The same-order counterexample is

```text
K_3 disjoint-union K_1    versus    K_{1,3}.
```

Their roots have different stable paper-3-WL signatures, while both line
graphs are `K_3`, so every positive-depth signature agrees.

## Proof

The one-step inverse criterion has only two losses: isolated components
disappear under the line transform, and a triangle and a claw have the same
line graph.  At every positive depth the carrier is itself a line graph and
therefore claw-free, so only isolated components remain.

An isolated vertex of `L^j(G)` comes from exactly a root component isomorphic
to the path `P_{j+1}`.  No other connected component becomes a single vertex
at that depth.  Stable root paper-3-WL preserves, with multiplicity, every
nonempty path component and every claw component.  Consequently `E_0`
supplies every loss equality needed to descend successively from `E_r` to
`E_{r-1},...,E_0`.

The identical argument with `L(G)` and `L(H)` as the roots proves the
`T_1,...,T_r` version.  It cannot cross back to depth zero because the
triangle/claw ambiguity has already been erased.

## Stronger computational compression

For fixed `r`, define the root loss ledger

```text
D_r(G) = (number of claw components,
          number of P_1 components, ...,
          number of P_r components).
```

The same descent gives the sharper equivalence

```text
full prefix T_0,...,T_r
    has the same distinguishing partition as
top signature T_r plus D_r.
```

The ledger is obtained by one connected-component scan: identify claw
components and histogram path-component orders.  Therefore an
expressiveness-only implementation needs at most one top-level paper-3-WL run
rather than `r+1` separate stable refinements.  A ledger mismatch returns with
no line construction or WL call.  Matching ledgers require exactly one stable
run at the requested top and no intermediate refinement.  The executor also
need not retain intermediate pair-color tensors.

On any input class with no claw components and no path components of orders
at most `r`, the ledger is constant and `T_r` alone has the full-prefix
distinguishing power.  In particular, this applies to connected non-path
line-graph inputs.

This reduction concerns equality partitions and distinguishing power.  It
does not reconstruct the literal numerical values of intermediate learned
features, and it does not remove the cost of constructing or representing
the top carrier `L^r(G)`.  Architectures that concatenate every learned
readout may therefore change parametrization or optimization behavior even
when their theoretical distinguishing partition is preserved.

## Implemented endpoint executor

`ilg_tower.compare_ilg_endpoint` implements this decision procedure for the
proved scope: stable paper-3 WL only.  It has no finite-round mode and rejects
other paper dimensions.  At depth zero it uses an empty ledger and evaluates
the root signature directly.

For matching ledgers and positive depth `r`, it materializes ordinary graph
levels only through `r-1`.  The edge rows of `L^(r-1)(G)` are already the
vertices of `L^r(G)`, so their shared-endpoint relation initializes the top
pair colors directly.  Exact top vertex, edge, and degree statistics are
reported, but the top edge table is not allocated.  The result's
`wl_invocations` field is therefore either empty after a ledger short circuit
or contains the single requested top depth.  Resource-limit exceptions are
unresolved computations, not negative/equivalence results.

`compare_ilg_tower` remains the history executor.  It evaluates every level
and is used in tests to confirm that the endpoint verdict induces the same
partition on feasible cases; it is also the appropriate API when the first
separating depth is required.

## Computational audit

The exact census executable checked all 13,599 unlabeled simple graphs of
orders zero through eight.  It found 13,599 root classes and 12,335 first-line
classes; every class needed by the endpoint certificates was isomorphism-pure.
It also checked the identity

```text
isolates(L^d(G)) = number of P_{d+1} components of G
```

40,797 times through depth two, with no failure.  Ten adversarial exact-WL
pairs, including compressed parity-CFI pairs and the rook/Shrikhande pair,
showed no endpoint reconvergence through depth two.  `P_3` versus `P_4` at
depth four confirms that the top signature alone is insufficient in general:
both top graphs are empty although earlier levels differ.

The reproducible executables are
`experiments/tower_endpoints/audit_endpoint_signatures.py` and
`experiments/tower_endpoints/audit_cfi_endpoint_search.py`.

## Lean verification

The all-graph endpoint equivalences are unconditional Lean theorems in
`ILGTower/Theorem/EndpointSignatureCriterion.lean`. The proof constructs the
isolate/claw one-step criterion in `AllGraphBackwardTransfer.lean`, the exact
path-component extinction in `Graph/PathLineExtinction.lean`, and claw-freeness
of positive line levels in `Graph/LineGraphClawFree.lean`. No assumed descent
property remains in the final equivalences. The public strict build and
axiom guards pass with only Lean's standard foundational axioms.

The separate completeness construction and its classical input boundary are
recorded in `lean/TOWER_THEOREM_INDEX.md`.
