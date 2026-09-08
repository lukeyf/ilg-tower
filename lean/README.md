# Lean verification for the Line-WL Tower project

This is a self-contained Lean 4 + mathlib project for the new line-depth
work.  The tower-specific public import is `ILGTower.lean`; its declaration
map and exact proof boundary are in
[`TOWER_THEOREM_INDEX.md`](TOWER_THEOREM_INDEX.md), with the live dependency
chain in [`TOWER_VERIFICATION_DAG.md`](TOWER_VERIFICATION_DAG.md).

The September 7 revision closes the actual finite coordinate construction.
`HighDegreePartialIdentification` proves connected minimum-degree-five
all-depth equivalence implies isomorphism, with no assumed frame or
successor. `PartialFrameFinalAssembly` proves the all-graph statement from
only the cited growth and Whitney theorems. The all-graph endpoint criterion
is unconditional. Run `lake build --wfail` to check the public imports and
guarded axiom audits. The declaration index above records the exact scope.

The following inventory includes historical modules as well as the current
construction:

- a finite-simple-graph package whose carrier can change at each line step;
- the literal iterated mathlib line graph at every finite depth;
- stable paper-3-WL, exact-depth, cumulative, and all-depth predicates;
- equivalence between all-depth and every finite cumulative signature;
- the exact-depth pullback identity, the line-closed plateau lemma, and the
  derivation of a strict cumulative step from explicit finite-depth survivor
  and all-depth rigidity premises;
- an adapter to the fully checked one-step 3-WL backward-transfer theorem;
- finite iteration of that backward step while all earlier roots are
  connected and Whitney-general;
- exact line-degree growth, line/root component correspondence, finite
  nested-matching compactness, and full-width tuple completeness;
- preservation by stable paper-3-WL of the full vertex-degree multiset and of
  the exact number of isolated vertices and isolated connected components;
- closed connected degree-five tails after an explicit eventual
  degree-three input, plus conditional component matching and
  Whitney-exception-free inverse-line descent;
- an exact equivalence between nonvacuous prolific minimum-degree divergence
  and that eventual degree-three input for connected roots, explicitly
  retaining a vertex witness so an empty line iterate cannot satisfy the
  bound vacuously;
- normalized nonuniform block quotients, exact centre-fibre sizes, and
  concrete centre-block inflation with reciprocal fibre normalizers;
- normalized two-sided rectangular quotient composition, including exact
  quotient Gram and sandwich identities;
- recursively nested centre blocks on every even line depth, including exact
  normalized multiplication and injectivity back to the root matrix algebra;
- exact one-line forward incidence, four-endpoint path counts, and explicit
  relabeling naturality with the missing provenance hypothesis left visible;
- the dependent ancestry product on the literal carrier of every `L^r(G)`,
  including its `2^r` column mass and exact iterated forward-Gram recurrence;
- finite coherent terms for reachable exact-distance layers, plus a square
  two-line compiler whose iteration is exactly the genuine even-depth
  ancestry sandwich `C_(2m)^T M C_(2m)` and transports structurally;
- existential, noncomputable realization of every graph-generated stable
  coherent matrix by a finite coherent term, including any explicitly proved
  stabilization round; no effective term-size bound is claimed;
- recovered residual-context compression by one shared square coherent term,
  yielding the two unsigned forward lifts `B_G^T M B_G` and
  `B_H^T Omega(M) B_H` without assuming rectangular-incidence naturality;
- the explicit odd carrier and raw factorization
  `C_(2m+1)^G = B_G C_(2m)^(L(G))`, plus exact odd ancestry-sandwich semantics
  from a supplied square first-forward-lift term under the line-rooted strict
  degree-five prefix;
- in every residual backward-transfer context, one shared coherent term for
  the two exact-root-distance forward lifts, with connectedness used exactly
  to convert natural distance to reachable exact distance;
- a supplied-term odd saturation selector whose diagonal is exactly the
  shortest-path histories at depth `2m+1`; the general semantics requires the
  line-rooted strict degree-five prefix, while the depth-one selector is
  identity and its unnormalized score correctly remains two;
- exact saturated odd-parent alignment: the two literal depth-`2m` parents
  are the consecutive windows `[0,2m]` and `[1,2m+1]` of one shortest root
  path, up to swapping their chosen order, uniformly including `m=0`;
- the degree-free integer and real cancellation identity saying that the two
  shifted even alternating rows sum to precisely the two outer endpoint
  indicators, with repeated-vertex multiplicity preserved;
- an explicit packaged cast from the recursive odd carrier to the line graph
  of the current even carrier, together with the exact square factorization
  `Bᵀ(A D Aᵀ)B` and recovered current-level transport that never maps a
  rectangular incidence matrix;
- the normalized odd endpoint Gram `Bᵀ(V D Vᵀ)B`: on saturated odd
  histories it counts common outer endpoints, and value two is equality of
  their unordered endpoint pairs uniformly from depth one onward;
- a supplied-term completed odd endpoint equivalence
  `valueSelector 2 (S qGram S) + (I-S)`, plus a conditional shared-term
  theorem for two graphs from explicit root/current residual contexts and
  four finite prefixes; the recovered current-level alternating-Gram element
  and its `Omega` equation are constructed from the fixed coherent syntax;
- under the even-root degree-five prefix, the actual finite quotient by the
  completed odd endpoint equivalence and its unique descended
  endpoint-class/root-vertex incidence: saturated rows are the two outer
  endpoint indicators and nonsaturated singleton rows are zero; under the
  existing supplied-term hypotheses, the odd parabolic matrix is exactly the
  identity inflated from this quotient;
- construction, at every fixed `m`, of the current-even residual context from
  a root residual context, the two line-rooted degree-five prefixes, and
  paper-3-WL equivalence at odd depth `2m+1`; composing this with the recovered
  compiler removes the explicit current-context input from the shared odd
  endpoint-parabolic theorem, without asserting a quotient or tuple frame;
- compact root supports for literal line histories: connected induced support,
  size at most `r+1`, and exact saturation by a root shortest path whenever
  two support vertices are at distance `r`;
- the converse carrier construction: every simple root path of length `r`
  occurs as the exact support of a genuine vertex of `L^r(G)`, with an exact
  recursive-even carrier corollary at length `2m`;
- exact ancestry-sandwich selector semantics: its nonnegative diagonal is
  positive precisely when a history contains a prescribed root-relation pair,
  and a distance-`r` relation therefore selects shortest-path histories;
- an explicit adapter between the recursive even carriers and literal
  `L^(2m)(G)` histories, with exact source-centre-target support unions across
  every two-line window;
- saturated consecutive-window alignment: the centre is the middle geodesic
  window and the two outer histories are the side windows, up to reversal and
  source/target swap, including a separate checked depth-zero argument;
- an exact real path-stencil evaluator, its `1,2,1` and alternating
  recurrences, and even-length reversal invariance;
- the canonical centre fibres of `L²(G)`, their exact Kneser relation, and
  degree-five recovery by `I ∪ D ∪ D²`;
- the exact `E A E` quotient whose masked positive support recovers root
  adjacency between those centre fibres;
- a structural coherent-term compiler for nonuniform centre-block inflation,
  with exact matrix semantics under the minimum-degree-five centre-recovery
  hypothesis and reciprocal normalization at every ordinary matrix product;
- the exact two-arm transfer for high-degree irregular roots and the
  transported two-state
  endpoint/alternating recurrence, including its pointwise equations on the
  literal dependent carriers at every fixed even depth;
- simultaneous geodesic semantics: on every saturated even history the
  endpoint row is exactly the sum of its two root-endpoint indicators and the
  alternating row is the signed path row, with multiplicity two at depth zero;
- support containment for arbitrary endpoint and alternating rows: a nonzero
  coefficient can only lie above the history's actual root ancestry support;
- the coherent normalized endpoint-row Gram, whose restricted positive-depth
  semantics is the number of common endpoints and whose value two identifies
  equal unordered endpoint pairs; the separate depth-zero value is `4I`;
- a globally valid coherent saturation mask and completed endpoint parabolic:
  saturated histories are grouped by their unordered geodesic endpoints,
  nonsaturated histories are singleton classes, and depth zero is identity;
- under the strict degree-five prefix, a square saturated-endpoint/root-centre
  incidence term constant on the checked row and column equivalences, whose
  normalized same-root-class incidence mass is exactly two on saturated rows
  and zero otherwise; at depth zero this is multiplicity two on one class,
  together with the actual quotient carrier of completed endpoint classes,
  the unique descended endpoint-class by root-vertex incidence matrix, and
  its exact two-endpoint row semantics; the even endpoint parabolic is exactly
  the identity inflated from this quotient;
- a coherent even typed carrier score and score-one selector with exact
  quotient semantics and structural bridge transport; this selects a carrier
  class but does not order its two endpoints and its disjoint typed premises
  are inconsistent at depth zero, while the odd analogue is checked only as
  semantic quotient data and deliberately has no bridge claim;
- the abstract finite tuple-block identities behind paper equations
  (37)--(42): coordinate cylinders, Hadamard tensor lifts, constant-tuple
  selection at positive arity, normalized quotient multiplication, and
  faithful inflation; the arity-zero/empty-graph route remains a separate
  base branch;
- adapters from transported coherent predicate matrices to literal predicate
  transport, coherent-element and raw-matrix packages for all full-width
  cylinders, and a representative-independent graph-isomorphism extraction
  theorem, including empty graphs;
- the exact fourth-line physical tag carrier, its surjective
  `(root vertex, bit)` class map, the `4/2/2/1` tag Gram, and normalized
  ordered tag blocks; restricting the tag parabolic is literally identity
  inflation along that class map;
- two actual tag rounds on eighth-line vertices, with a surjective
  `(root vertex, bit, bit)` class map, injective forgetful embedding, exact
  twice-lifted root values, and literal four-word class parabolic; the range
  subtype gives a canonical surjective fine tag-grid cover and discharges the
  product normalizer's abstract cover premise in that specialization;
- one shared coherent four-line lift of an arbitrary root coherent term, and
  a finite jointly aligned family of such lifts on the same canonical tag
  carrier, with exact values on all four ordered tag rectangles;
- the finite-matrix kernel of the binary carrier product on a literal subtype
  of one later line-graph carrier: ordered colour fusion includes same-colour
  blocks, fine-fibre normalization gives the exact product multiplicity,
  coordinate incidences have their advertised values, and repeated product
  classes are nonempty under an explicit surjective fine-cover input;
- a physical selected carrier for every connected disjointly typed
  fixed-distance relation, with a surjective ordered endpoint-pair map, and a
  genuine same-parity padding equivalence from depth `r` to `r + 2n` under
  the explicit degree-five prefix; the value-four padded selector also gives
  a surjective physical root carrier in `L³` and hence an opposite-parity
  range equivalence from depth `r` to `r + 3`;
- stable-3-WL component parabolic matching, component/line naturality, and
  exact traces for both fixed and partially surviving component families;
  finite nested matching now produces one all-depth equivalence on the
  prolific roots and reattaches the canonical complement with multiplicity;
- exact triangle- and claw-component multiplicities under stable paper-3-WL,
  including repeated isomorphic components, together with the corresponding
  `isolates + triangles` and `isolates + claws` forward conditions;
- exact multiplicities of every nonempty path component under stable
  paper-3-WL, including repeated components;
- endpoint-only cumulative-signature bookkeeping: root plus top, or top plus
  the finite claw/path loss ledger, recovers the full prefix under the
  explicitly supplied all-graph loss-resolved one-step descent premise; the
  premise itself is not hidden or claimed as Lean-checked here;
- the stable direct sum of two pair partitions, including both oriented
  cross-component fiber colors, all four token-multiset cases,
  equality/adjacency compatibility, and refinement of every exact round;
- kernel-checked rigidity of every canonical nonprolific connected family
  (`K₁`, `K₂`, paths, cycles, and the claw), including their exhaustive
  canonical-path/cycle certificates;
- an unconditional inverse-line reconstruction for minimum-degree-five
  roots, and a reduced exact final-assembly theorem deriving
  `LineWLTowerStatement` from explicit classical inputs; the new direct
  assembly supplies high-degree identification internally;
- coherent nested root-block inflation and the reciprocal normalizer for the
  composite, nonuniform root-centre fibres; and
- an axiom-footprint audit for the new headline declarations, with exhaustive
  guards for the current-even residual-context API.

`ILGTower.LineWLTowerStatement` is presently the exact **definition of the
target proposition**.  The odd orientation term, one-round physical tags,
arbitrary finite jointly aligned tag lifts, stable-WL component parabolics,
nonprolific rigidity, mixed prolific/nonprolific component persistence,
finite-top extraction, and the complete conditional final assembly are now
checked.
The September revision uses a shorter partial-coordinate proof. The actual
source tuple only has to survive each extension; there is no requirement to
represent every tuple. One positive distance relation selects the next
partial product, and one jointly transported binary copy separates the new
tuple domain from a common root domain. The older full-cover/fusion route is
retained as mathematical infrastructure, not as the current proof obligation.

The physical source-enumeration extraction, selected partial-product matrix
identities, globally masked even selector, and common-root coordinate
inheritance are checked. The endpoint equivalences are also now closed:
`EndpointSignatureCriterion` constructs its descent property from the
all-graph isolate/claw criterion and the exact extinction of path components.
No assumed descent property remains in those final endpoint declarations.

The full finite composition is now checked in
`HighDegreePartialIdentification`. Its actual base, endpoint construction,
partial-coordinate successor, and binary copy retain the prescribed source
enumeration; ordinary coherent equality and adjacency terms give the root
isomorphism. The final theorem has only connectedness, minimum degree five,
and all-depth equivalence as hypotheses. Strict builds and guarded axiom
audits pass with `propext`, `Classical.choice`, and `Quot.sound` only.

The new `PartialFrameFinalAssembly` supplies that theorem internally and
retains only the cited Hartke--Higgins eventual-growth theorem and connected
Whitney reconstruction as explicit inputs. The hard-prefix counting-logic
pullback and CFI bound are also outside the completed formal layer. The
unrestricted target is therefore not claimed as an unconditional Lean export.
Coherent-term realization is noncomputable and gives no effective term
generator or term-size bound.

For the growth input, all formal bookkeeping is discharged: on a connected
root, nonvacuous minimum-degree divergence is equivalent to the existence of
one nonempty line iterate of minimum degree at least three.  The reverse
direction uses the checked bound `2^r + 2` along the connected tail.  Proving
that witness for every connected non-path/non-cycle/non-claw graph is the
remaining Hartke--Higgins graph-theoretic lemma.

The paper's separate hard-prefix and strict-depth-hierarchy chain is not yet
an unconditional Lean result.  The exact line-depth pullback, plateau lemma,
and final strictness logic are checked in
`ILGTower.Theorem.DepthHierarchyBookkeeping`.  The actual local proof domain
is checked in `ILGTower.Theorem.RegularDepthHierarchy`: connected regular
graphs of degree at least three are line-closed, remain Whitney-general, and
therefore admit exact-depth descent.  Exactly two load-bearing premises remain
explicit: a Lean construction of the cubic CFI survivors at every finite
prefix and an unconditional proof of line-tower rigidity.  The history
homomorphism/counting-logic pullback needed for the first premise is not yet
formalized.

The `ILGProof/` library below is vendored from the prior ILG--WL repository at
the exact checked revision recorded in
[`VENDORED_PROVENANCE.md`](VENDORED_PROVENANCE.md).  Vendoring keeps CI
self-contained despite the upstream repository being private.

## Reproducible build

```bash
cd lean
lake exe cache get
lake build --wfail
bash scripts/leanchecker-sequential.sh
```

The project is pinned to Lean `v4.32.0`, mathlib commit
`81a5d257c8e410db227a6665ed08f64fea08e997`, and exact transitive dependency
commits in `lake-manifest.json`.

## Vendored ILG--WL foundation

This directory contains the paper-wide Lean 4 development. Its public entry
point is `ILGProof.lean`; the paper-oriented interface is `ILGProof.Paper`.
The formalization covers the line-graph correspondences, first-order transfer
and counterexample, strict third-order gain, the complete backward-transfer
proof, and the semantic neural expressivity bounds.

Start with [`THEOREM_INDEX.md`](THEOREM_INDEX.md). It is the canonical map
from every numbered paper result and every named Appendix A lemma to exact
Lean declarations and theorem-bearing source modules. Coverage limitations
and cited results that remain external to Lean are recorded there explicitly.

## Paper-oriented layout

The `ILGProof/Paper/` façades organize the existing proofs by the order and
topics in the paper. They are intentionally thin: each façade documents the
paper labels and canonical declarations, then imports the modules containing
the proofs.

| Façade | Paper results |
| --- | --- |
| `ILGProof.Paper.Correspondences` | `lem:ilg1gnn-linegraph-mpnn`, `prop:ilg-kwl`, `cor:global-edge-fwl` |
| `ILGProof.Paper.FirstOrder` | `prop:forward-transfer`, `prop:first-order-loss`, `cor:first-order-equiv` |
| `ILGProof.Paper.ThirdOrder` | `prop:ilg-gains`, `thm:backward-transfer`, `cor:strict-three`, and every named Appendix A lemma |
| `ILGProof.Paper.NeuralExpressivity` | `prop:expressivity` |
| `ILGProof.Paper` | aggregate import of all four façades |

The corresponding proof implementations remain grouped by mathematical
dependency under `Framework/`, `VertexRefinement/`, `PairRefinement/`,
`BackwardTransfer/`, `Examples/`, `Matrix/`, and `Finite/`. This keeps the
large dependency graph stable while giving readers a short paper-facing
route into it.

## Main-text coverage at a glance

| Paper label | Lean coverage |
| --- | --- |
| `lem:ilg1gnn-linegraph-mpnn` | Exact run-level and readout-level ILG-1-GNN/line-graph MPNN correspondence |
| `prop:ilg-kwl` | Exact direct ILG/line-graph color and graph-equivalence theorems, with the neighbor-based `k = 1` case separated from direct tuples at `k >= 2` |
| `cor:global-edge-fwl` | Exact global-edge/folklore recurrence at all tuple arities; the literal folklore-WL/standard-WL arity shift is proved internally at `k = 3`, while the generic printed shift uses the cited external theorem |
| `prop:forward-transfer` | Exact all-round 1-WL forward transfer to line graphs |
| `prop:first-order-loss` | Exact equal-order first-order backward-failure witness and quotient certificates |
| `cor:first-order-equiv` | Universal direction and strict witness packaged at `k = 1`; the printed `k = 2` extension uses the cited external 1-WL/2-WL equivalence |
| `prop:ilg-gains` | Exact Shrikhande/rook witness, including the line-graph `0`-versus-`48` separating count and direct/global-edge ILG-3 forms |
| `thm:backward-transfer` | Exact pair-refinement core and literal separate-coordinate/direct ILG-3 forms |
| `cor:strict-three` | Fully supported by the formal containment theorem and formal strict witness; there is no redundant single declaration restating the relation-valued corollary |
| `prop:expressivity` | Fixed-depth finite-family semantic lower bound and feature/relation-aware upper factorization/readout bound |

The precise declaration names, files, and scope notes are in the theorem
index rather than duplicated here.

## Appendix A implementation map

`ILGProof/BackwardTransfer/Theorem1.lean` assembles the complete printed
backward-transfer proof. `THEOREM_INDEX.md` maps each named printed lemma;
the table below gives the broader dependency stages.

| Appendix A stage | Representative Lean modules |
| --- | --- |
| A.1 Pair coherent algebra bridge | `PairRefinement/Exact`, `Stable`, `CoherentAlgebra`, `GraphCoherentClosure`, `RefinementClosure`, `LevelSetTransport`, `Bridge*`, `StablePairBridge`; exceptional classifications in `GraphInvariants`, `LineGraphInvariants`, `PawClassification`, `DiamondChunk*`, `SmallDegreeClassifications`; direct cases in `DirectRoots` |
| A.2 Stable line data and root profiles | `BackwardTransfer/LineBridge`, `LineLocalData`, `LineCoherentSubalgebra`, `StableLineSelectors`, `RootProfiles`, `EndpointDegreeRecovery`, `StarProfileRecovery`, `DartProfileRecovery` |
| A.3 Profile-oriented ordinary algebra | `BackwardTransfer/ProfileOrientedRootSpace`, `ProfileOrientedRootTransport`, `ConcreteProfileOrientedRootFrames`, `RecoveredRootBasicMatrices` |
| A.4 Diagonal and root-edge profile cells | `BackwardTransfer/RecoveredRootDiagonal*`, `RootDiagonalProfileCells`, `DistanceOneProfileCells`, `SignedIncidence`, `EqualFiberCancellation`, `EqualFiberDistanceOne`, `UnequalFiberDistanceOne` |
| A.5 Root-distance propagation | `BackwardTransfer/RootProfileDistanceInduction`, `RootDistanceCarrier`, `RootDistanceMatrices`, `RootDistanceCompression`, `RootProfileCellTransport`, `RootAlgebraHadamardClosure` |
| A.6 Completion | `BackwardTransfer/ResidualContext`, `RecoveredConcreteRootTransport`, `StableRootConverse`, `Theorem1`, `Theorem1ThreeWL` |

Shared matrix infrastructure lives in `ILGProof/Matrix/`; finite
stabilization and enumeration support lives in `ILGProof/Finite/` and the
relevant pair-refinement classification modules.

## Audit entry points

- `ILGProof.lean` imports the complete development through the paper façades.
- `ILGProofAudit.lean` guards the expected axiom footprint of the canonical
  declarations in printed paper order.
- `ILGProof/Paper.lean` is the aggregate paper-facing import.
- `ILGProof/BackwardTransfer.lean` is the aggregate internal import for the
  complete Appendix A proof.

The audit is theorem-bearing: it names the results rather than relying on
documentation alone. If a declaration disappears, is renamed, or gains an
unexpected axiom, the default build fails.

## Verification

From this directory, run:

```bash
lake exe cache get
lake build --wfail
bash scripts/leanchecker-sequential.sh
```

The project is pinned to Lean `v4.32.0` and mathlib revision
`81a5d257c8e410db227a6665ed08f64fea08e997`. It contains no `sorry`, `admit`,
or custom `axiom` declarations. The guarded headline results use only Lean's
standard foundational axioms (`propext`, `Classical.choice`, and
`Quot.sound`), or a subset of them.

`lake build --wfail` compiles the public entry point, all paper façades, and
the audit. The sequential script then builds and replays theorem-bearing
modules through LeanChecker one at a time; it explicitly reports and skips
only declaration-free import aggregators, then explicitly rebuilds
`ILGProof.Paper`, `ILGProof`, and `ILGProofAudit`. Do not invoke LeanChecker
without a module name or on the broad `ILGProof` prefix on a
memory-constrained machine, because that loads many large environments
together.

## Formalization conventions

The WL developments use literal, collision-free refinement signatures. The
direct tuple construction represents the paper only for `k >= 2`; ordinary
neighbor-based `k = 1` is formalized separately. Cross-graph GNN equivalence
compares canonical exact histograms at every finite round, avoiding any
identification of independently named stable colors.

The neural theorem is semantic. Hidden states and shared message,
aggregation, update, feature, and readout maps are pure functions with exact
multiset aggregation. On a finite graph family at fixed depth, the lower
construction uses shared finite real state and token-coordinate spaces and
explicit summed one-hot messages. It does not assert literal ReLU/MLP
realizability or a width uniform over unbounded inputs.


## Neural adapter additions (8 September 2026)

The public `ILGTower` import includes
`ILGTower.Neural.UniversalAdapter` and `ILGTower.Neural.FiniteQuotient`.
The first checks family-level root/top and connected/order lifting from
explicit graph-theoretic endpoint premises. Its four theorems use no axioms.
The second checks multiplicity-preserving finite regrouping, pair updates and
readouts; its footprint contains only standard Lean foundations.
`ILGTower.Neural.LayerNormalization` checks the centered one-hot decoder
identities underlying the paper's finite-execution simulation. The full
neural interpolation argument remains a paper proof, not a Lean theorem.

```sh
lake env lean -DwarningAsError=true NeuralAdapterAudit.lean
lake env lean -DwarningAsError=true LayerNormalizationAudit.lean
```

This guarded audit does not claim formal verification of the Python class
builder, autograd, floating-point arithmetic, CUDA kernels or trained weights.
