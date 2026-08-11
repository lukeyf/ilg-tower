import ILGProof.PairRefinement.PawClassification
import Lean.Elab.Tactic.Decide

set_option autoImplicit false

namespace ILGProof.PairRefinement

theorem no_compact_diamond_fin_six_000 :
    ∀ s : SixEdgeChunk false false false,
      CompactDiamondDegreeProfile s.1.1 →
      CoversVertices s.1.1 →
      False := by
  unfold CompactDiamondDegreeProfile degreeMultiplicity encodedLineGraph
    upperEdgesMeet CoversVertices SixEdgeChunk SixEdgeChunkMembership FiveEdgeSet
  set_option maxRecDepth 100000 in
    decide +kernel

end ILGProof.PairRefinement
