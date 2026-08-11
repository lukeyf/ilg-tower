import ILGProof.BackwardTransfer
import ILGProof.Examples.ShrikhandeRookThreeWLStrictGain
import ILGProof.Framework.StableTupleEquivalence

/-!
# Paper results: strict gain and backward transfer at `3`-WL

This declaration-free facade is the paper-facing entry point for the
third-order expressivity results.  It groups the concrete strict-gain witness
with the universal backward-transfer theorem; the long Appendix A dependency
chain remains organized by mathematical stage under
`ILGProof.BackwardTransfer`.

## `prop:ilg-gains`

The Shrikhande and `4 x 4` rook graphs, their common `SRG(16,6,2,2)`
parameters, their all-round root pair-refinement equivalence, and their exact
line-graph `0`-versus-`48` separating count are proved in
`ILGProof.Examples.ShrikhandeRookGraphs` and
`ILGProof.Examples.ShrikhandeRookSeparation`.

`ILGProof.Examples.ShrikhandeRookThreeWLStrictGain` packages those
certificates in the paper's terminology as:

* `shrikhande_rook_separateCoordinateThreeWL_strict_gain`;
* `shrikhande_rook_directILGThree_strict_gain`;
* `shrikhande_rook_globalEdgeILGThree_strict_gain`.

## `thm:backward-transfer`

The exact pair-refinement core assembled from Appendix A is
`ILGProof.BackwardTransfer.backwardTransfer_pairRefinement` in
`ILGProof.BackwardTransfer.Theorem1`.  The literal stable-signature paper
statement is
`ILGProof.BackwardTransfer.backwardTransfer_stableSeparateCoordinateThreeWL`.
The same module exposes the all-round exact form
`backwardTransfer_separateCoordinateThreeWL` and the root-edge form
`backwardTransfer_directILGThree`.  The checked theorem
`ILGProof.Framework.stableGraphTupleRefinementEquivalent_iff_exact` bridges
the paper's stable signatures to the all-round exact encoding, while the
internally proved arity shift bridges pair refinement to separate-coordinate
`3`-WL.

The Appendix A proof includes the stable-pair/coherent-algebra bridge,
kernel-checked exceptional-root classifications, line-local endpoint, star,
and dart recovery, mixed-Gram and profile-oriented root transport, diagonal
extraction, equal-fiber cancellation, distance-zero and distance-one cells,
the all-distance induction, Hadamard closure, and the stable-root converse.

## `cor:strict-three`

The paper's strict containment conclusion is fully supported by two formal
components: `backwardTransfer_stableSeparateCoordinateThreeWL` supplies the
universal containment direction and
`shrikhande_rook_directILGThree_strict_gain` supplies a Whitney-general
strict witness.  The project does not introduce a separate abstract `≺`
relation merely to restate their conjunction.
-/
