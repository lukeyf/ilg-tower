import ILGTower.Algebra.PartialBlockNormalizedProduct
import ILGTower.Algebra.RestrictedOddAnchorIncidence
import ILGTower.Algebra.RecoveredPaddedMatrixLift
import ILGTower.Graph.InternalTagCanonicalAnchor

/-!
# The actual coherent odd row before its last internal lift

The normalized intersection incidence is composed with an arbitrary padded
root-matrix lift, on the full ambient third-line carrier.  This constructs
the manuscript's R_circle(V), with exact B-transpose-times-V entries and
zero rows on the padded domain.  All selected fibre multiplicities are
cancelled intrinsically and independently.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OddAnchorRow

open ILGProof.PairRefinement.StablePairPartition
open ILGProof.BackwardTransfer
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.Algebra.RecoveredPaddedMatrixLift
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.Algebra.RestrictedOddAnchorIncidence
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.InternalTagCanonicalAnchor
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

open scoped BigOperators

universe u v

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

/-- Intrinsic reciprocal diagonal of a supported parabolic. -/
def partialNormalizerTerm (qE : CoherentTerm) : CoherentTerm :=
  .entrywise (fun a ↦ a⁻¹) (.hadamard .identity (.mul qE qE))

theorem partialNormalizerTerm_matrix
    {F V : Type*} [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
    (adj : F → F → Prop) (Selected : F → Prop) (classOf : F → V)
    (qE : CoherentTerm)
    (hqE : matrixEval adj qE = partialEquivalence Selected classOf) :
    matrixEval adj (partialNormalizerTerm qE) = partialNormalizer Selected classOf := by
  rw [partialNormalizer_eq_intrinsic]
  ext f g
  unfold partialNormalizerTerm
  simp only [matrixEval, Matrix.hadamard_apply, hqE, predicateMatrix, Matrix.diagonal_apply]
  by_cases hfg : f = g <;> simp [hfg]

section Graph

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj := Classical.decRel _
local instance lineTwoAdjDecidable : DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineThreeAdjDecidable : DecidableRel G.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

def rootIncidenceRow : Matrix (LineThreeVertex G) X ℝ :=
  fun eta x ↦ if ¬ IsPadded G eta then
    unsignedIncidenceMatrix G x (center G.lineGraph eta) else 0

def rootSumRow (M : Matrix X X ℝ) : Matrix (LineThreeVertex G) X ℝ :=
  rootIncidenceRow G * M

def paddedRow (M : Matrix X X ℝ) : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  rowLift (IsPadded G) (paddedRoot G) (rootSumRow G M)

theorem restrictedIncidence_eq_rowLift :
    restrictedEdgeToPaddedRootIncidence G =
      rowLift (IsPadded G) (paddedRoot G) (rootIncidenceRow G) := by
  ext eta zeta
  rw [restrictedEdgeToPaddedRootIncidence_apply]
  simp only [rowLift, rootIncidenceRow, unsignedIncidenceMatrix_apply]
  split_ifs <;> simp_all

theorem paddedMatrixLift_eq_matrixLift (M : Matrix X X ℝ) :
    paddedMatrixLift G M = matrixLift (IsPadded G) (paddedRoot G) M := by
  ext eta zeta
  by_cases hEta : IsPadded G eta
  · by_cases hZeta : IsPadded G zeta
    · rw [paddedMatrixLift_apply_of_paddedAt G M
        ((isPaddedAt_paddedRoot_iff G eta).mpr hEta)
        ((isPaddedAt_paddedRoot_iff G zeta).mpr hZeta)]
      simp [matrixLift, hEta, hZeta]
    · rw [paddedMatrixLift_apply_eq_zero_of_not_padded_right G M hZeta]
      simp [matrixLift, hZeta]
  · rw [paddedMatrixLift_apply_eq_zero_of_not_padded_left G M hEta]
    simp [matrixLift, hEta]

theorem paddedRoot_cover (hDegree : ∀ x, 5 ≤ G.degree x) :
    ∀ x, ∃ eta, IsPadded G eta ∧ paddedRoot G eta = x := by
  intro x
  obtain ⟨h, hh⟩ := internalRoot_surjective G hDegree x
  let eta := h.1.2.1.out.1
  have hPadded : IsPaddedAt G h.1.1 eta := h.2 eta (Sym2.out_fst_mem h.1.2.1)
  exact ⟨eta, ⟨_, hPadded⟩, (paddedRoot_eq_of_paddedAt G hPadded).trans hh⟩

/-- Literal ambient normalized multiplication, with only actual padded
representatives contributing to the product. -/
theorem restrictedIncidence_normalized_paddedLift
    (hDegree : ∀ x, 5 ≤ G.degree x) (M : Matrix X X ℝ) :
    restrictedEdgeToPaddedRootIncidence G *
        partialNormalizer (IsPadded G) (paddedRoot G) * paddedMatrixLift G M =
      paddedRow G M := by
  rw [restrictedIncidence_eq_rowLift, paddedMatrixLift_eq_matrixLift]
  exact rowLift_mul_normalizer_mul_matrixLift (IsPadded G) (paddedRoot G)
    (paddedRoot_cover G hDegree) (rootIncidenceRow G) M

end Graph

attribute [local instance] lineAdjDecidable lineTwoAdjDecidable lineThreeAdjDecidable

local instance packagedVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance packagedAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _

/-- The irregular odd row is one shared actual coherent term on the two
third-line carriers.  Its provenance is constructed from the already proved
intersection and arbitrary padded-lift theorems. -/
theorem exists_paddedRowTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (t : CoherentTerm) :
    ∃ q : CoherentTerm,
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj q =
        paddedRow G.graph (matrixEval G.graph.Adj t) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.Adj q =
        paddedRow H.graph (matrixEval H.graph.Adj t) := by
  obtain ⟨qH, hH_G, hH_H⟩ := exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qI, hI_G, hI_H⟩ := exists_restrictedEdgeToPaddedRootIncidenceTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qM, hM_G, hM_H⟩ := exists_paddedMatrixLiftTerm_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll t
  refine ⟨.mul (.mul qI (partialNormalizerTerm qH)) qM, ?_, ?_⟩
  · simp only [matrixEval, hI_G, hM_G]
    rw [partialNormalizerTerm_matrix _ (IsPadded G.graph) (paddedRoot G.graph) qH
      (hH_G.trans (partialParabolic_paddedRoot_eq G.graph).symm)]
    exact restrictedIncidence_normalized_paddedLift G.graph hDegreeG _
  · simp only [matrixEval, hI_H, hM_H]
    rw [partialNormalizerTerm_matrix _ (IsPadded H.graph) (paddedRoot H.graph) qH
      (hH_H.trans (partialParabolic_paddedRoot_eq H.graph).symm)]
    exact restrictedIncidence_normalized_paddedLift H.graph hDegreeH _

end ILGTower.Algebra.OddAnchorRow
