import ILGProof.PairRefinement.PawClassification
import ILGProof.PairRefinement.DiamondChunk000
import ILGProof.PairRefinement.DiamondChunk001
import ILGProof.PairRefinement.DiamondChunk010
import ILGProof.PairRefinement.DiamondChunk011
import ILGProof.PairRefinement.DiamondChunk100
import ILGProof.PairRefinement.DiamondChunk101
import ILGProof.PairRefinement.DiamondChunk110
import ILGProof.PairRefinement.DiamondChunk111
import Mathlib.Tactic.IntervalCases
import Lean.Elab.Tactic.Decide

/-!
# Finite classification for the directly resolved roots

This module assembles the bounded paw and diamond classifications.  For the
diamond, only five-edge encodings need to be checked.  The six-vertex search
is split into eight disjoint chunks; the theorem below recombines those
kernel-checked cases without adding any trust assumption.  The chunk modules
form two balanced import chains, limiting a clean Lake build to two concurrent
expensive classifiers while leaving the logical eight-way partition unchanged.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

/-- The only covered five-edge encoding on four vertices with the diamond
line-degree profile is the diamond. -/
theorem compact_diamond_fin_four :
    ∀ s : FiveEdgeSet 4,
      CompactDiamondDegreeProfile s.1 →
      CoversVertices s.1 →
      GraphIsoWitness (graphOfUpperEdgeSet s.1) diamondGraph := by
  unfold CompactDiamondDegreeProfile degreeMultiplicity GraphIsoWitness
    encodedLineGraph upperEdgesMeet CoversVertices FiveEdgeSet
  set_option maxRecDepth 100000 in
    decide +kernel

/-- No covered five-edge encoding on five vertices has the diamond
line-degree profile. -/
theorem no_compact_diamond_fin_five :
    ∀ s : FiveEdgeSet 5,
      CompactDiamondDegreeProfile s.1 → CoversVertices s.1 → False := by
  unfold CompactDiamondDegreeProfile degreeMultiplicity encodedLineGraph
    upperEdgesMeet CoversVertices FiveEdgeSet
  set_option maxRecDepth 100000 in
    decide +kernel

/-- Recombine the eight disjoint six-vertex computations. -/
theorem no_compact_diamond_fin_six
    (s : FiveEdgeSet 6)
    (hprofile : CompactDiamondDegreeProfile s.1)
    (hcover : CoversVertices s.1) : False := by
  by_cases h01 : sixEdge01 ∈ s.1
  · by_cases h02 : sixEdge02 ∈ s.1
    · by_cases h03 : sixEdge03 ∈ s.1
      · exact no_compact_diamond_fin_six_111
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
      · exact no_compact_diamond_fin_six_110
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
    · by_cases h03 : sixEdge03 ∈ s.1
      · exact no_compact_diamond_fin_six_101
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
      · exact no_compact_diamond_fin_six_100
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
  · by_cases h02 : sixEdge02 ∈ s.1
    · by_cases h03 : sixEdge03 ∈ s.1
      · exact no_compact_diamond_fin_six_011
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
      · exact no_compact_diamond_fin_six_010
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
    · by_cases h03 : sixEdge03 ∈ s.1
      · exact no_compact_diamond_fin_six_001
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover
      · exact no_compact_diamond_fin_six_000
          ⟨s, by simp [SixEdgeChunkMembership, h01, h02, h03]⟩
          hprofile hcover

/-- Every connected graph with fewer than seven vertices and the diamond
line profile is a diamond.  The non-computational reduction first proves that
only four, five, or six vertices are possible; the finite classifiers then
settle those three cases. -/
theorem diamond_fin_classification {n : Nat} (hn : n < 7)
    (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (hprofile : HasDiamondLineProfile G) (hconnected : G.Connected) :
    Nonempty (G ≃g diamondGraph) := by
  let s := upperEdgeSet G
  have heq : graphOfUpperEdgeSet s = G :=
    graphOfUpperEdgeSet_upperEdgeSet G
  have hprofile' : HasDiamondLineProfile (graphOfUpperEdgeSet s) := by
    simpa only [heq] using hprofile
  have hcompact : CompactDiamondLineProfile s :=
    (diamond_profile_iff_compact s).mp hprofile'
  have hcard : s.card = 5 := hcompact.1
  have hnonempty : s.Nonempty := Finset.card_pos.mp (by omega)
  have hconnected' : (graphOfUpperEdgeSet s).Connected := by
    simpa only [heq] using hconnected
  have hcover : CoversVertices s :=
    coversVertices_of_connected s hnonempty hconnected'
  have hs5 :
      s ∈ (Finset.univ : Finset (UpperEdge n)).powersetCard 5 :=
    Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, hcompact.1⟩
  let s5 : FiveEdgeSet n := ⟨s, hs5⟩
  have hdegree : CompactDiamondDegreeProfile s5.1 := by
    change degreeMultiplicity (encodedLineGraph s) 3 = 4 ∧
      degreeMultiplicity (encodedLineGraph s) 4 = 1
    exact hcompact.2
  have hcover5 : CoversVertices s5.1 := by
    simpa only [s5] using hcover
  have hedgeBound : 5 ≤ n.choose 2 := by
    calc
      5 = Fintype.card G.edgeSet := hprofile.1.symm
      _ = G.edgeFinset.card := SimpleGraph.edgeFinset_card.symm
      _ ≤ n.choose 2 := by
        simpa using G.card_edgeFinset_le_card_choose_two
  have hnlow : 4 ≤ n := by
    by_contra hnot
    have hnle : n ≤ 3 := by omega
    have hchoose : n.choose 2 ≤ (3 : Nat).choose 2 :=
      Nat.choose_le_choose 2 hnle
    norm_num at hchoose
    omega
  interval_cases n
  · have hiso := nonempty_iso_of_graphIsoWitness
      (compact_diamond_fin_four s5 hdegree hcover5)
    simpa only [s5, heq] using hiso
  · exact (no_compact_diamond_fin_five s5 hdegree hcover5).elim
  · exact (no_compact_diamond_fin_six s5 hdegree hcover5).elim

end ILGProof.PairRefinement
