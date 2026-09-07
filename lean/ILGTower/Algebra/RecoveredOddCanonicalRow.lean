import ILGTower.Algebra.OddAnchorCoherentInternal
import ILGTower.Algebra.OddCanonicalAnchorRow
import ILGTower.Algebra.RootTermInflation

/-!
# A shared coherent odd row on the full canonical even anchor

All components are the actual fourth-line matrices.  The three shared
Grams construct both internal domains and their normalized rectangular row;
intrinsic target normalization then extends that row to every full
canonical root block.  No rectangular transport or class alignment premise
is supplied by the caller.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddCanonicalRow

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.InternalClassLift
open ILGTower.Algebra.OddAnchorCoherentInternal
open ILGTower.Algebra.OddAnchorInternalRow
open ILGTower.Algebra.OddAnchorRow
open ILGTower.Algebra.OddCanonicalAnchorRow
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.Algebra.RootTermInflation
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.InternalTagCanonicalAnchor
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks
open ILGTower.OddAnchorInternalClasses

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

theorem sourceSelectorTerm_matrix
    (qSource : CoherentTerm)
    (hqSource : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qSource =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (predicateMatrix (sourceRelation K))) :
    matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj (internalSelectorTerm qSource) =
      internalSourceSelector K := by
  ext t s
  rw [internalSelectorTerm_apply K.lineGraph.lineGraph.lineGraph
    (fun eta ↦ ¬ IsPadded K eta) (center K.lineGraph) qSource hqSource]
  simp only [internalSourceSelector, InternalSource, Matrix.diagonal_apply, ite_and]
  split_ifs <;> norm_num

theorem targetSelectorTerm_matrix
    (qTarget : CoherentTerm)
    (hqTarget : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (predicateMatrix (targetRelation K))) :
    matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj (internalSelectorTerm qTarget) =
      internalTargetSelector K := by
  ext t s
  rw [internalSelectorTerm_apply K.lineGraph.lineGraph.lineGraph
    (IsPadded K) (paddedRoot K) qTarget hqTarget]
  simp only [internalTargetSelector, InternalTarget, Matrix.diagonal_apply, ite_and]
  split_ifs <;> norm_num

theorem targetParabolicTerm_matrix
    (qTarget : CoherentTerm)
    (hqTarget : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (predicateMatrix (targetRelation K))) :
    matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj (internalParabolicTerm qTarget) =
      partialEquivalence (InternalTarget K) (canonicalRoot K) := by
  ext t s
  rw [internalParabolicTerm_apply K.lineGraph.lineGraph.lineGraph
    (IsPadded K) (paddedRoot K) qTarget hqTarget]
  have hRel := targetInternalClassRelation_iff_canonicalRoot K t s
  simp only [ClassRelation] at hRel
  unfold partialEquivalence
  split_ifs <;> aesop

theorem internalRowTerm_matrix
    (M : Matrix X X ℝ) (qSource qTarget qRow : CoherentTerm)
    (hqSource : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qSource =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (predicateMatrix (sourceRelation K)))
    (hqTarget : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (predicateMatrix (targetRelation K)))
    (hqRow : matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qRow =
      forwardIncidenceLift K.lineGraph.lineGraph.lineGraph (paddedRow K M)) :
    matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
      (quarterLiftTerm (internalSelectorTerm qSource) qRow (internalSelectorTerm qTarget)) =
        internalRow K M := by
  unfold quarterLiftTerm
  simp only [matrixEval, sourceSelectorTerm_matrix K qSource hqSource,
    targetSelectorTerm_matrix K qTarget hqTarget, hqRow]
  rfl

def canonicalRowTerm (qSource qTarget qRow : CoherentTerm) : CoherentTerm :=
  .mul
    (.mul
      (quarterLiftTerm (internalSelectorTerm qSource) qRow (internalSelectorTerm qTarget))
      (partialNormalizerTerm (internalParabolicTerm qTarget)))
    (.mul (internalSelectorTerm qTarget) (rootParabolicTerm 2))

theorem canonicalRowTerm_matrix
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5)
    (M : Matrix G.Vertex G.Vertex ℝ) (qSource qTarget qRow : CoherentTerm)
    (hqSource : matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qSource =
      forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
        (predicateMatrix (sourceRelation G.graph)))
    (hqTarget : matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTarget =
      forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
        (predicateMatrix (targetRelation G.graph)))
    (hqRow : matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qRow =
      forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph (paddedRow G.graph M)) :
    matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj
      (canonicalRowTerm qSource qTarget qRow) = canonicalRow G.graph M := by
  have hFull : matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj
      (rootParabolicTerm 2) = fullCanonicalParabolic G.graph := by
    rw [fullCanonicalParabolic_eq_sameRootParabolic]
    exact rootParabolicTerm_matrix G 2 (evenPrefix_of_minDegree_five G hDegree 2).minDegree
  unfold canonicalRowTerm
  simp only [matrixEval]
  rw [internalRowTerm_matrix G.graph M qSource qTarget qRow hqSource hqTarget hqRow,
    partialNormalizerTerm_matrix _ (InternalTarget G.graph) (canonicalRoot G.graph) _
      (targetParabolicTerm_matrix G.graph qTarget hqTarget),
    targetSelectorTerm_matrix G.graph qTarget hqTarget, hFull]
  rfl

set_option maxHeartbeats 1600000 in
-- Raw fourth-line carrier instances require additional elaboration work.
/-- Actual canonical odd-row construction on both graphs, without a
caller-supplied rectangular incidence or alignment certificate. -/
theorem exists_canonicalRowTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (t : CoherentTerm) :
    ∃ q : CoherentTerm,
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q =
        canonicalRow G.graph (matrixEval G.graph.Adj t) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q =
        canonicalRow H.graph (matrixEval H.graph.Adj t) := by
  obtain ⟨qSource, qTarget, qRow, hS_G, hS_H, hT_G, hT_H, hR_G, hR_H⟩ :=
    exists_internalGramTerms G H hConnectedG hConnectedH hDegreeG hDegreeH hAll t
  exact ⟨canonicalRowTerm qSource qTarget qRow,
    canonicalRowTerm_matrix G hDegreeG _ qSource qTarget qRow hS_G hT_G hR_G,
    canonicalRowTerm_matrix H hDegreeH _ qSource qTarget qRow hS_H hT_H hR_H⟩

end ILGTower.Algebra.RecoveredOddCanonicalRow
