import ILGProof.BackwardTransfer.Theorem1
import ILGProof.BackwardTransfer.Theorem1ThreeWL

/-!
# Public backward-transfer import

This declaration-free compatibility module is the public namespace-level
entry point for the complete backward-transfer proof.  The pair-refinement
core is declared in `ILGProof.BackwardTransfer.Theorem1`.  The all-round
separate-coordinate `3`-WL theorem, its stable-signature paper form, and the
checked bridge between those formulations are exposed by
`ILGProof.BackwardTransfer.Theorem1ThreeWL`.  Importing this module imports
both proof stages, so the aggregator is on the public theorem path rather
than an unrelated collection of stale imports.
-/
