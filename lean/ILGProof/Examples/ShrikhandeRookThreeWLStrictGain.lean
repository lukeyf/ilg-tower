import ILGProof.Examples.ShrikhandeRookSeparation
import ILGProof.Framework.GlobalEdge
import ILGProof.PairRefinement.ArityShift

/-!
# Literal 3-WL strict gain on the Shrikhande/rook witness

This module packages the existing exact finite certificates for the
Shrikhande graph and the `4 × 4` rook graph in the paper's literal
separate-coordinate `3`-WL and direct ILG-`3` terminology.

The roots have equal all-round separate-coordinate triple signatures, while
their line graphs do not.  Since direct ILG-`3` is literally triple
refinement on the line graph, the same pair is indistinguishable by root
`3`-WL but distinguished by direct ILG-`3`.
-/

set_option autoImplicit false

namespace ILGProof.Examples

open ILGProof.Framework ILGProof.PairRefinement

/-- The concrete strict-gain witness in literal separate-coordinate `3`-WL
form: the Whitney-general strongly regular roots have equal all-round
triple-refinement signatures, but their line graphs do not. -/
theorem shrikhande_rook_separateCoordinateThreeWL_strict_gain :
    WhitneyGeneral shrikhandeGraph ∧
    WhitneyGeneral rook4x4Graph ∧
    shrikhandeGraph.IsSRGWith 16 6 2 2 ∧
    rook4x4Graph.IsSRGWith 16 6 2 2 ∧
    Fintype.card shrikhandeGraph.edgeSet = 48 ∧
    Fintype.card rook4x4Graph.edgeSet = 48 ∧
    ExactGraphTupleRefinementEquivalent (k := 3)
      shrikhandeGraph rook4x4Graph ∧
    ¬ExactGraphTupleRefinementEquivalent (k := 3)
      shrikhandeGraph.lineGraph rook4x4Graph.lineGraph := by
  refine ⟨shrikhande_whitneyGeneral, rook4x4_whitneyGeneral,
    shrikhande_isSRG, rook4x4_isSRG,
    shrikhande_rook_edge_counts.1, shrikhande_rook_edge_counts.2,
    ?_, ?_⟩
  · exact tupleThreeEquivalent_of_pairRefinementEquivalent
      shrikhande_rook_root_pair_equivalent
  · intro hLine
    exact shrikhande_rook_line_pair_not_equivalent
      (pairRefinementEquivalent_of_tupleThreeEquivalent hLine)

/-- Direct ILG-`3` is strictly stronger than separate-coordinate root
`3`-WL on the concrete Shrikhande/rook pair: root `3`-WL does not distinguish
the pair, whereas direct ILG-`3` does. -/
theorem shrikhande_rook_directILGThree_strict_gain :
    ExactGraphTupleRefinementEquivalent (k := 3)
      shrikhandeGraph rook4x4Graph ∧
    ¬DirectILGEquivalent (k := 3) shrikhandeGraph rook4x4Graph := by
  refine ⟨tupleThreeEquivalent_of_pairRefinementEquivalent
    shrikhande_rook_root_pair_equivalent, ?_⟩
  intro hILG
  exact shrikhande_rook_line_pair_not_equivalent
    (pairRefinementEquivalent_of_tupleThreeEquivalent
    ((directILGEquivalent_iff_lineGraph
      shrikhandeGraph rook4x4Graph).1 hILG))

/-- The same literal root `3`-WL witness is separated by the paper's
pair-state global-edge ILG-`3` presentation. -/
theorem shrikhande_rook_globalEdgeILGThree_strict_gain :
    ExactGraphTupleRefinementEquivalent (k := 3)
      shrikhandeGraph rook4x4Graph ∧
    ¬GlobalEdgeILGThreeEquivalent shrikhandeGraph rook4x4Graph := by
  refine ⟨tupleThreeEquivalent_of_pairRefinementEquivalent
    shrikhande_rook_root_pair_equivalent, ?_⟩
  intro hILG
  exact shrikhande_rook_line_pair_not_equivalent
    ((globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement
      shrikhandeGraph rook4x4Graph).1 hILG)

end ILGProof.Examples
