import ILGTower.Algebra.OddAnchorCoherentInternal
import ILGTower.Algebra.CenterTermInflation

/-! # Carrying a chosen odd-history domain to the actual fourth-line anchor -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OddAnchorChosenDomain

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.HighDegreeForwardTerm
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.InternalClassLift
open ILGTower.Algebra.OddAnchorCoherentInternal
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.Algebra.RestrictedOddAnchorIncidence
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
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

def chosenParentTerm (qPadding qChosen : CoherentTerm) : CoherentTerm :=
  let Z := outsidePaddedSelectorTerm qPadding
  .mul (.mul Z (.hadamard .identity (centerInflateTerm qChosen))) Z

def ChosenInternal (Chosen : K.edgeSet → Prop) (t : LineFourVertex K) : Prop :=
  Internal K.lineGraph.lineGraph.lineGraph (fun eta ↦ ¬ IsPadded K eta)
    (center K.lineGraph) t ∧
  Chosen (internalClass K.lineGraph.lineGraph.lineGraph (center K.lineGraph) t)

set_option maxHeartbeats 800000 in
-- Reconcile the nested finite carrier used by the two-line inflation.
theorem chosenParentTerm_matrix
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5)
    (Chosen : G.graph.edgeSet → Prop) (qPadding qChosen : CoherentTerm)
    (hPadding : matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj qPadding =
      paddedParabolicMatrix G.graph)
    (hChosen : ∀ h k, matrixEval G.graph.lineGraph.Adj qChosen h k =
      if h = k ∧ Chosen h then 1 else 0) :
    matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj (chosenParentTerm qPadding qChosen) =
      Matrix.of (fun eta zeta ↦ if eta = zeta ∧ ¬ IsPadded G.graph eta ∧
        Chosen (center G.graph.lineGraph eta) then 1 else 0) := by
  have hLine : MinDegreeAtLeast G.lineGraph 5 :=
    HighDegreeTail.minDegree_five_iteratedLineGraph G hDegree 1
  have hInfl : matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj
      (centerInflateTerm qChosen) =
      CenterBlockInflation.centerInflate G.graph.lineGraph
        (matrixEval G.graph.lineGraph.Adj qChosen) :=
    centerInflateTerm_matrix G.graph.lineGraph hLine qChosen
  change (matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj
      (outsidePaddedSelectorTerm qPadding) *
    (matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj .identity).hadamard
      (matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj (centerInflateTerm qChosen)) *
    matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj
      (outsidePaddedSelectorTerm qPadding)) = _
  rw [outsidePaddedSelectorTerm_matrix G.graph qPadding hPadding,
    hInfl]
  ext eta zeta
  simp only [outsidePaddedSelector, Matrix.diagonal_mul, Matrix.mul_diagonal,
    Matrix.hadamard_apply, CenterBlockInflation.centerInflate_apply, hChosen,
    matrixEval, predicateMatrix]
  by_cases heq : eta = zeta
  · subst zeta
    by_cases hP : IsPadded G.graph eta <;>
      by_cases hC : Chosen (center G.graph.lineGraph eta) <;> simp [hP, hC]
  · simp [heq]

/-- Every chosen old edge-history still has a physical representative after
the odd anchor move. -/
theorem exists_chosenInternal_representative
    (hDegree : ∀ x, 5 ≤ K.degree x) (Chosen : K.edgeSet → Prop)
    (h : K.edgeSet) (hh : Chosen h) :
    ∃ t : LineFourVertex K, ChosenInternal K Chosen t ∧
      internalClass K.lineGraph.lineGraph.lineGraph (center K.lineGraph) t = h := by
  obtain ⟨t, ht, hclass⟩ := sourceInternalClass_covers_edges K hDegree h
  exact ⟨t, ⟨ht, hclass.symm ▸ hh⟩, hclass⟩

set_option maxHeartbeats 1600000 in
-- The two fourth-line evaluations share several nested finite carrier instances.
/-- The actual chosen-domain diagonal is a shared coherent term, built from
the old edge-domain term by a centre inflation and one unsigned Gram. -/
theorem exists_chosenInternalSelectorTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H)
    (ChosenG : G.graph.edgeSet → Prop) (ChosenH : H.graph.edgeSet → Prop)
    (qChosen : CoherentTerm)
    (hChosenG : ∀ h k, matrixEval G.graph.lineGraph.Adj qChosen h k =
      if h = k ∧ ChosenG h then 1 else 0)
    (hChosenH : ∀ h k, matrixEval H.graph.lineGraph.Adj qChosen h k =
      if h = k ∧ ChosenH h then 1 else 0) :
    ∃ q : CoherentTerm,
      (∀ t s, matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q t s =
        if t = s ∧ ChosenInternal G.graph ChosenG t then 1 else 0) ∧
      (∀ t s, matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q t s =
        if t = s ∧ ChosenInternal H.graph ChosenH t then 1 else 0) := by
  obtain ⟨qH, hH_G, hH_H⟩ := exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qSGram, hS_G, hS_H⟩ := exists_thirdLineForwardTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
    (sourceParabolicTerm qH)
  obtain ⟨qCGram, hC_G, hC_H⟩ := exists_thirdLineForwardTerm
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
    (chosenParentTerm qH qChosen)
  have hS_G' := hS_G.trans (congrArg (forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph)
    (sourceParabolicTerm_matrix G hDegreeG qH hH_G))
  have hS_H' := hS_H.trans (congrArg (forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph)
    (sourceParabolicTerm_matrix H hDegreeH qH hH_H))
  have hC_G' := hC_G.trans (congrArg (forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph)
    (chosenParentTerm_matrix G hDegreeG ChosenG qH qChosen hH_G hChosenG))
  have hC_H' := hC_H.trans (congrArg (forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph)
    (chosenParentTerm_matrix H hDegreeH ChosenH qH qChosen hH_H hChosenH))
  refine ⟨selectedInternalTerm (internalSelectorTerm qSGram) qCGram, ?_, ?_⟩
  · intro t s
    have hh := selectedInternalTerm_apply G.graph.lineGraph.lineGraph.lineGraph
      (fun eta ↦ ¬ IsPadded G.graph eta) (center G.graph.lineGraph) ChosenG
      (internalSelectorTerm qSGram) qCGram
      (internalSelectorTerm_apply _ _ _ qSGram hS_G') (by
        apply hC_G'.trans
        congr 1
        ext eta zeta
        simp only [Matrix.of_apply]
        split_ifs <;> norm_num) t s
    apply hh.trans
    unfold ChosenInternal
    split_ifs <;> norm_num
  · intro t s
    have hh := selectedInternalTerm_apply H.graph.lineGraph.lineGraph.lineGraph
      (fun eta ↦ ¬ IsPadded H.graph eta) (center H.graph.lineGraph) ChosenH
      (internalSelectorTerm qSGram) qCGram
      (internalSelectorTerm_apply _ _ _ qSGram hS_H') (by
        apply hC_H'.trans
        congr 1
        ext eta zeta
        simp only [Matrix.of_apply]
        split_ifs <;> norm_num) t s
    apply hh.trans
    unfold ChosenInternal
    split_ifs <;> norm_num

end ILGTower.Algebra.OddAnchorChosenDomain
