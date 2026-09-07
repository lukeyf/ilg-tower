import ILGTower.Algebra.OddAnchorRow
import ILGTower.Algebra.InternalClassLift
import ILGTower.Algebra.HighDegreeForwardTerm
import ILGTower.Graph.OddAnchorInternalClasses

/-! # Shared coherent Grams for the actual odd internal lift -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OddAnchorCoherentInternal

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.HighDegreeForwardTerm
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.InternalClassLift
open ILGTower.Algebra.OddAnchorRow
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.Algebra.RestrictedOddAnchorIncidence
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks
open ILGTower.CenterQuotientMediator

universe u v

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (K : FiniteSimpleGraph) : DecidableEq K.Vertex := Classical.decEq _
local instance adjDecidable (K : FiniteSimpleGraph) : DecidableRel K.graph.Adj := Classical.decRel _

variable {X : Type*} [Fintype X] [DecidableEq X]
variable (K : SimpleGraph X) [DecidableRel K.Adj]

local instance lineAdjDecidable : DecidableRel K.lineGraph.Adj := Classical.decRel _
local instance lineTwoAdjDecidable : DecidableRel K.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineThreeAdjDecidable : DecidableRel K.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _
local instance lineFourAdjDecidable : DecidableRel K.lineGraph.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

def sourceRelation (eta zeta : LineThreeVertex K) : Prop :=
  ClassRelation (fun eta ↦ ¬ IsPadded K eta) (center K.lineGraph) eta zeta

def targetRelation (eta zeta : LineThreeVertex K) : Prop :=
  ClassRelation (IsPadded K) (paddedRoot K) eta zeta

def sourceParabolicTerm (qPadding : CoherentTerm) : CoherentTerm :=
  let Z := outsidePaddedSelectorTerm qPadding
  .mul (.mul Z HighDegreeCenter.centerParabolicTerm) Z

theorem sourceParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5)
    (qPadding : CoherentTerm)
    (hPadding : matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj qPadding =
      paddedParabolicMatrix G.graph) :
    matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj (sourceParabolicTerm qPadding) =
      predicateMatrix (sourceRelation G.graph) := by
  unfold sourceParabolicTerm
  simp only [matrixEval]
  rw [outsidePaddedSelectorTerm_matrix G.graph qPadding hPadding,
    centerParabolicTerm_edgeCenter_matrix G hDegree]
  ext eta zeta
  simp [outsidePaddedSelector, Matrix.diagonal_mul, Matrix.mul_diagonal,
    fullParabolic, predicateMatrix, sourceRelation, ClassRelation]
  split_ifs <;> simp_all

theorem targetParabolic_matrix :
    paddedParabolicMatrix K = predicateMatrix (targetRelation K) := by
  rw [← partialParabolic_paddedRoot_eq]
  ext eta zeta
  simp only [partialParabolic, predicateMatrix, targetRelation, ClassRelation]
  split_ifs <;> simp_all

set_option maxHeartbeats 1600000 in
-- Raw fourth-line carrier instances require additional elaboration work.
/-- The three Grams needed for the odd fourth-line row are all constructed
at one actual common level, using the same high-degree all-depth pair. -/
theorem exists_internalGramTerms
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (t : CoherentTerm) :
    ∃ qSource qTarget qRow : CoherentTerm,
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qSource =
        forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
          (predicateMatrix (sourceRelation G.graph)) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qSource =
        forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph
          (predicateMatrix (sourceRelation H.graph)) ∧
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
        forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
          (predicateMatrix (targetRelation G.graph)) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
        forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph
          (predicateMatrix (targetRelation H.graph)) ∧
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qRow =
        forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
          (paddedRow G.graph (matrixEval G.graph.Adj t)) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qRow =
        forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph
          (paddedRow H.graph (matrixEval H.graph.Adj t)) := by
  obtain ⟨qH, hH_G, hH_H⟩ := exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qR, hR_G, hR_H⟩ := exists_paddedRowTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll t
  obtain ⟨qSource, hS_G, hS_H⟩ := exists_thirdLineForwardTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
    (sourceParabolicTerm qH)
  obtain ⟨qTarget, hT_G, hT_H⟩ := exists_thirdLineForwardTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll qH
  obtain ⟨qRow, hRow_G, hRow_H⟩ := exists_thirdLineForwardTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll qR
  refine ⟨qSource, qTarget, qRow, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hS_G.trans (congrArg (forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph)
      (sourceParabolicTerm_matrix G hDegreeG qH hH_G))
  · exact hS_H.trans (congrArg (forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph)
      (sourceParabolicTerm_matrix H hDegreeH qH hH_H))
  · exact hT_G.trans (congrArg (forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph)
      (hH_G.trans (targetParabolic_matrix G.graph)))
  · exact hT_H.trans (congrArg (forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph)
      (hH_H.trans (targetParabolic_matrix H.graph)))
  · exact hRow_G.trans (congrArg (forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph) hR_G)
  · exact hRow_H.trans (congrArg (forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph) hR_H)

end ILGTower.Algebra.OddAnchorCoherentInternal
