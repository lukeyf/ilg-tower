import ILGProof.Matrix.HadamardSpan
import ILGProof.Paper

/-!
# Formal verification for the ILG--WL paper

The public import for the complete formal development.  Paper-facing results
are grouped by printed claim under `ILGProof.Paper`: correspondences,
first-order transfer and strictness, third-order gain and backward transfer,
and neural expressivity.  Those declaration-free facades document the stable
fully qualified theorem pointers and their precise formal scope while leaving
the established theorem namespaces unchanged.

The full Appendix A pair-refinement proof, literal separate-coordinate
`3`-WL theorem, stable-signature paper form, and the checked bridge between
the two formulations are imported through `ILGProof.Paper.ThirdOrder`.
Direct and global-edge ILG/line-graph
correspondences and the exact arity-`2` convention bridge are imported through
`ILGProof.Paper.Correspondences`; the first-order hierarchy and concrete
equal-order witness through `ILGProof.Paper.FirstOrder`; and the constructive
finite-family lower bound plus feature- and relation-aware neural converse
through `ILGProof.Paper.NeuralExpressivity`.

Shared matrix infrastructure remains available from this root import as part
of the public verification library.
-/
