import ILGProof.PairRefinement.PawClassification
import Lean.Elab.Tactic.Decide

set_option autoImplicit false

namespace ILGProof.PairRefinement

/-- The encoded edge `0-4` on six vertices. -/
private def sixEdge04 : UpperEdge 6 := ⟨(0, 4), by decide⟩

-- Check cheap membership and coverage conditions before the degree profile.
set_option maxHeartbeats 400000 in
-- Kernel reduction of this finite classification exceeds the default budget on CI.
private theorem no_compact_diamond_fin_six_000_without_04 :
    ∀ s : SixEdgeChunk false false false,
      sixEdge04 ∉ s.1.1 →
      CoversVertices s.1.1 →
      CompactDiamondDegreeProfile s.1.1 →
      False := by
  unfold CompactDiamondDegreeProfile degreeMultiplicity encodedLineGraph
    upperEdgesMeet CoversVertices SixEdgeChunk
    SixEdgeChunkMembership FiveEdgeSet
  set_option maxRecDepth 100000 in
    decide +kernel

set_option maxHeartbeats 400000 in
-- Kernel reduction of this finite classification exceeds the default budget on CI.
private theorem no_compact_diamond_fin_six_000_with_04 :
    ∀ s : SixEdgeChunk false false false,
      sixEdge04 ∈ s.1.1 →
      CoversVertices s.1.1 →
      CompactDiamondDegreeProfile s.1.1 →
      False := by
  unfold CompactDiamondDegreeProfile degreeMultiplicity encodedLineGraph
    upperEdgesMeet CoversVertices SixEdgeChunk
    SixEdgeChunkMembership FiveEdgeSet
  set_option maxRecDepth 100000 in
    decide +kernel

theorem no_compact_diamond_fin_six_000 :
    ∀ s : SixEdgeChunk false false false,
      CompactDiamondDegreeProfile s.1.1 →
      CoversVertices s.1.1 →
      False := by
  intro s hprofile hcover
  by_cases h04 : sixEdge04 ∈ s.1.1
  · exact no_compact_diamond_fin_six_000_with_04 s h04 hcover hprofile
  · exact no_compact_diamond_fin_six_000_without_04 s h04 hcover hprofile

end ILGProof.PairRefinement
