# Hostile audit: Tower Lean layer, stage 1

Audit date: 2026-08-10
Branch: `lean-verification`
Repository base: `ed489ba5a4556059cbc3283563eb3bb548dcf41d`
Vendored `ILGProof` provenance: `lukeyf/ilg-wl@6438a67`
Lean: `v4.32.0`
mathlib: `81a5d257c8e410db227a6665ed08f64fea08e997`

## Scope

The audit covered the following source modules and their public aggregate and
trust-audit files:

- `ILGTower/Graph/IteratedLineGraph.lean`
- `ILGTower/Graph/LineGeometry.lean`
- `ILGTower/Theorem/Statement.lean`
- `ILGTower/Combinatorics/NestedMatching.lean`
- `ILGTower/Theorem/ConditionalReduction.lean`
- `ILGTower/WL/TupleCompleteness.lean`
- `ILGTower/Combinatorics/KneserPairs.lean`
- `ILGTower/Algebra/BlockQuotient.lean`
- `ILGTower.lean`
- `ILGTowerAudit.lean`

The concurrently developed `LineTwoCenter` route and modules created after
this audit snapshot were deliberately excluded.

## Defects found and repaired

1. `LineGeometry.lean` used `native_decide` in five finite exceptional-graph
   proofs.  `#print axioms` exposed generated compiler-trust axioms in the
   three public triangle/claw isomorphism theorems.  All five occurrences were
   replaced by kernel-reduced `decide`; theorem statements are unchanged.
   Post-repair axiom checks report only `propext`, `Classical.choice`, and
   `Quot.sound`.

2. `ILGTower.lean` imported only `ConditionalReduction`.  Consequently a
   root aggregate/audit build did not elaborate `LineGeometry`,
   `TupleCompleteness`, `KneserPairs`, or `BlockQuotient`, allowing stale
   object files to mask broken source.  The four imports were added and
   `ILGTowerAudit.lean` now contains explicit axiom guards for their central
   public results.

3. The three finite compactness theorems in `NestedMatching.lean` stated
   unused `Fintype` instances, causing a warning-fatal build to fail.  Their
   assumptions now use the proposition-level `[Finite α] [Finite β]`; the
   core proof installs local `Fintype.ofFinite` instances.  Names and
   conclusions are unchanged.  An isolated warning-fatal build passed, and
   all three results have only the standard foundational axiom footprint.

## Checks performed

- Each of the eight scoped theorem modules was elaborated directly from its
  current `.lean` source, serially, with warnings treated as errors.  This
  does not trust the module's own cached `.olean`.
- `NestedMatching` was additionally rebuilt as an isolated Lake module with
  warning-fatal logging after its repair.
- A source scan found no `sorry`, `admit`, custom `axiom`, `opaque`, `unsafe`,
  or remaining `native_decide` declaration in the scoped Tower layer.
- Fresh `#print axioms` probes covered line degree/growth and connectivity,
  all three triangle/claw isomorphisms, full-width tuple completeness,
  Kneser connectivity/distance, block-normalized multiplication/injectivity,
  and all three nested-matching compactness results.  Their dependencies are
  limited to the expected Lean foundations (`propext`, `Classical.choice`,
  `Quot.sound`), with the axiom-free iterator identity depending on none.
- The final full aggregate rebuild was intentionally deferred because another
  proof route was being integrated and a cold rebuild of the 55k-line vendored
  prerequisite would immediately be invalidated.  The aggregate and expanded
  audit must be run once after integration.

## Scope verdict

The checked declarations say what their types advertise.  In particular,
`LineWLTowerStatement` is only a definition of the target proposition.  No
theorem proves it, no custom axiom assumes it, and the conditional assembly
theorems retain their high-degree-completeness and inverse-line-descent
premises as ordinary explicit arguments.  The packaged `Fintype` changes at
line-graph levels do not create a soundness hole: the adapter's equality of
`Fintype` instances is justified by the subsingleton instance and its public
result has only the standard foundational footprint.

## Remaining theorem gap

This stage does **not** verify the Tower theorem.  The missing central bridge
is a theorem deriving isomorphism (or full-width tuple signatures) from
all-depth **3-WL** equivalence in the high-degree connected regime.  The
current Kneser-pair and block-normalization modules prove only their abstract
graph/matrix ingredients; they are not yet connected to the stable 3-WL
coherent-algebra data.  A complete all-simple-graphs result additionally
needs formal component extraction/synchronization and a justified inverse
line-graph descent (including Whitney exceptional handling).  The one-step
minimum-degree inequality and the explicit conditional reducer do not supply
those missing implications.

## Source snapshot (SHA-256)

```text
f2bff3f4bb68ea249ed57de80fdab14d4c4a03b6459b20634a4ed9b72580d9b4  ILGTower/Graph/IteratedLineGraph.lean
b45af03f5a33e26e8677e656a653f2114b9be0269855ca99aed484842b0cbf7d  ILGTower/Graph/LineGeometry.lean
eea50b70d785f196b738eae1820d8e0b98a30c9f4aa6fa4803312b662af8dca7  ILGTower/Theorem/Statement.lean
783f7c795c3965a748186f03d60b0a7b6914145f8e33564c477609ade073f119  ILGTower/Combinatorics/NestedMatching.lean
250a2ca8dcc952d041a5d0f6c0aae2790d356a9f33c47966c7540d946f66f0ac  ILGTower/Theorem/ConditionalReduction.lean
c3802bf2fc1fd0afe93b55256372f8e1dcf45844cf976d6d29d626096b0f006e  ILGTower/WL/TupleCompleteness.lean
ce35d0504f59d818deaea11dfe6a04fd7e0f4fa6f31b08ec1c8f7a8273d8d6fe  ILGTower/Combinatorics/KneserPairs.lean
7c5cc83eedb3709662fd39f0e34495399f3fc6c25b6829b17110203c0c4b2668  ILGTower/Algebra/BlockQuotient.lean
4f6cba9321198e05932c1c92a248d137eb1447ebe7c1a978a52547a5724029c2  ILGTower.lean
c82bad3be702c1c3e36ec851d0fb48d6e87594f48ca6c17968af2122c86576b7  ILGTowerAudit.lean
1738161bc5ebe597406149b128b6c516a1f0ec00d946cf0bbeddaf79050ef53a  lakefile.toml
2773c517aa90b66ea8a2c52bddddf84393157797f8341be0df45294fff7fd32e  lean-toolchain
61814731af26c86f95929184b7d21ae159f9e7932ab3dbe825aed09c9dc588a4  lake-manifest.json
```
