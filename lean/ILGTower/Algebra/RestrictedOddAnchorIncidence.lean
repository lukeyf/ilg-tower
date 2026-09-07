import ILGTower.Algebra.IntersectionNormalizedIncidence

/-!
# The coherent incidence from restricted edge blocks to padded root blocks

The complement of the padded domain cuts the edge-centred blocks into the
restricted `S_h°` classes.  Multiplying the already checked complete
edge-to-padded-root incidence by this canonical diagonal selector gives the
exact restricted incidence.  Both matrices have one shared coherent term in
the connected minimum-degree-five all-depth-equivalent branch.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RestrictedOddAnchorIncidence

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u v

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance restrictedLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _
local instance restrictedLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance restrictedLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance restrictedPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- Canonical diagonal complement of the padded domain. -/
def outsidePaddedSelector : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  Matrix.diagonal fun eta ↦ if IsPadded G eta then 0 else 1

/-- Same-level coherent syntax for the complement of a partial parabolic's
domain. -/
def outsidePaddedSelectorTerm (qPadding : CoherentTerm) : CoherentTerm :=
  .sub .identity (.hadamard .identity qPadding)

theorem outsidePaddedSelectorTerm_matrix (qPadding : CoherentTerm)
    (hqPadding : CoherentTerm.matrixEval
      G.lineGraph.lineGraph.lineGraph.Adj qPadding = paddedParabolicMatrix G) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.lineGraph.Adj
        (outsidePaddedSelectorTerm qPadding) = outsidePaddedSelector G := by
  ext eta zeta
  unfold outsidePaddedSelectorTerm outsidePaddedSelector
  simp only [CoherentTerm.matrixEval, Matrix.sub_apply, Matrix.hadamard_apply, hqPadding]
  by_cases heq : eta = zeta
  · subst zeta
    by_cases hp : IsPadded G eta
    · obtain ⟨u, hu⟩ := hp
      have hSame : SamePaddedCenter G eta eta := ⟨u, hu, hu⟩
      simp [predicateMatrix, paddedParabolicMatrix, hSame, show IsPadded G eta from ⟨u, hu⟩]
    · have hSame : ¬SamePaddedCenter G eta eta := by
        rintro ⟨u, hu, _⟩
        exact hp ⟨u, hu⟩
      simp [predicateMatrix, paddedParabolicMatrix, hSame, hp]
  · simp [predicateMatrix, heq]

/-- Complete incidence from the restricted edge-centred blocks. -/
def restrictedEdgeToPaddedRootIncidence :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  outsidePaddedSelector G * edgeToPaddedRootIncidence G

/-- Exact block entries after the source-domain restriction. -/
theorem restrictedEdgeToPaddedRootIncidence_apply
    (eta zeta : LineThreeVertex G) :
    restrictedEdgeToPaddedRootIncidence G eta zeta =
      if ¬IsPadded G eta ∧ IsPadded G zeta ∧
        paddedRoot G zeta ∈ (center G.lineGraph eta).1 then 1 else 0 := by
  unfold restrictedEdgeToPaddedRootIncidence outsidePaddedSelector
  rw [Matrix.diagonal_mul]
  by_cases hEta : IsPadded G eta <;>
    by_cases hZeta : IsPadded G zeta <;>
    by_cases hInc : paddedRoot G zeta ∈ (center G.lineGraph eta).1 <;>
    simp [edgeToPaddedRootIncidence, predicateMatrix, hEta, hZeta, hInc]

local instance restrictedPackagedVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance restrictedPackagedAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _

/-- Shared coherent provenance of the actual restricted incidence, with no
additional geometric or term-existence hypothesis. -/
theorem exists_restrictedEdgeToPaddedRootIncidenceTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ q : CoherentTerm,
      CoherentTerm.matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj q =
        restrictedEdgeToPaddedRootIncidence G.graph ∧
      CoherentTerm.matrixEval H.graph.lineGraph.lineGraph.lineGraph.Adj q =
        restrictedEdgeToPaddedRootIncidence H.graph := by
  obtain ⟨qPadding, hPaddingG, hPaddingH⟩ :=
    exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth G H
      hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qIncidence, hIncidenceG, hIncidenceH⟩ :=
    exists_edgeToPaddedRootIncidenceTerm G H hConnectedG hConnectedH
      hDegreeG hDegreeH hAll
  refine ⟨.mul (outsidePaddedSelectorTerm qPadding) qIncidence, ?_, ?_⟩
  · change CoherentTerm.matrixEval _ (outsidePaddedSelectorTerm qPadding) *
        CoherentTerm.matrixEval _ qIncidence = _
    rw [outsidePaddedSelectorTerm_matrix G.graph qPadding hPaddingG, hIncidenceG]
    rfl
  · change CoherentTerm.matrixEval _ (outsidePaddedSelectorTerm qPadding) *
        CoherentTerm.matrixEval _ qIncidence = _
    rw [outsidePaddedSelectorTerm_matrix H.graph qPadding hPaddingH, hIncidenceH]
    rfl

end ILGTower.Algebra.RestrictedOddAnchorIncidence
