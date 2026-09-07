import ILGTower.Algebra.OddPhysicalEndpointFrame
import ILGTower.Algebra.OddAnchorChosenDomain

/-! # Joint construction of odd-distance physical endpoint frames -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section
namespace ILGTower.Algebra.JointOddPhysicalEndpointFrame

open ILGTower.Algebra.PhysicalEndpointFrame
open ILGTower.Algebra.CoherentOddPartialCover
open ILGTower.Algebra.OddAnchorChosenDomain
open ILGTower.Algebra.OddCanonicalAnchorRow
open ILGTower.Algebra.OddCurrentLineTransport
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.OddPhysicalEndpointFrame
open ILGTower.Algebra.RecoveredOddCanonicalRow
open ILGTower.EvenEndpointTerms
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.HighDegreeOddCompiler
open ILGTower.HighDegreeTail
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u v
local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph) : DecidableRel G.graph.Adj :=
  Classical.decRel _
local instance lineAdjDecidable {X : Type*} (K : SimpleGraph X) : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _

theorem current_connected (G : FiniteSimpleGraph.{u})
    (hConnected : G.graph.Connected) (hDegree : MinDegreeAtLeast G 5) (m : Nat) :
    (evenGraph G m).Connected := by
  change (evenLevel G m).graph.Connected
  rw [evenLevel_eq_iteratedLineGraph]
  exact (connected_tower_of_minDegree_five G hConnected hDegree (2 * m)).1

theorem current_minDegree (G : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast G 5) (m : Nat) :
    MinDegreeAtLeast (evenLevel G m) 5 := by
  rw [evenLevel_eq_iteratedLineGraph]
  exact minDegree_five_iteratedLineGraph G hDegree (2 * m)

theorem current_allDepth (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat) :
    AllDepthThreeWLEquivalent (evenLevel G m) (evenLevel H m) := by
  rw [evenLevel_eq_iteratedLineGraph, evenLevel_eq_iteratedLineGraph]
  exact hAll.shift (2 * m)

set_option maxHeartbeats 1600000 in
-- Composing the actual fourth-line carrier with the current even graph needs
-- additional elaboration of finite carrier instances.
/-- The odd branch constructs both actual coherent frames from the original
shared relation term.  No chosen-domain, Gram, or rectangular term is a premise. -/
theorem exists_jointFrames
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat)
    (SG : G.Vertex → G.Vertex → Prop) (SH : H.Vertex → H.Vertex → Prop)
    (AG BG : G.Vertex → Prop) (AH BH : H.Vertex → Prop)
    (hDistanceG : AtDistance G (2 * m + 1) SG)
    (hDistanceH : AtDistance H (2 * m + 1) SH)
    (hTypedG : ∀ {x y}, SG x y → AG x ∧ BG y)
    (hTypedH : ∀ {x y}, SH x y → AH x ∧ BH y)
    (hDisjointG : ∀ x, ¬ (AG x ∧ BG x))
    (hDisjointH : ∀ x, ¬ (AH x ∧ BH x))
    (qS : CoherentTerm)
    (hqSG : ∀ x y, CoherentTerm.matrixEval G.graph.Adj qS x y =
      if SG x y then 1 else 0)
    (hqSH : ∀ x y, CoherentTerm.matrixEval H.graph.Adj qS x y =
      if SH x y then 1 else 0) :
    ∃ terms : Terms,
      Nonempty (Frame G (evenLevel G (m + 2)) SG terms) ∧
      Nonempty (Frame H (evenLevel H (m + 2)) SH terms) := by
  let PG := evenPrefix_of_minDegree_five G hDegreeG m
  let PH := evenPrefix_of_minDegree_five H hDegreeH m
  have hCG := current_connected G hConnectedG hDegreeG m
  have hCH := current_connected H hConnectedH hDegreeH m
  have hDG := current_minDegree G hDegreeG m
  have hDH := current_minDegree H hDegreeH m
  have hAllCurrent := current_allDepth G H hAll m
  obtain ⟨qOldDomain, hOldG, hOldH⟩ :=
    exists_oddEndpointOrientationSelectorTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll m qS
  have hOldG' := currentLineSelector_apply G m SG qOldDomain
    (selectorTerm_apply G m PG SG AG BG hDistanceG hTypedG hDisjointG
      qS qOldDomain hqSG hOldG)
  have hOldH' := currentLineSelector_apply H m SH qOldDomain
    (selectorTerm_apply H m PH SH AH BH hDistanceH hTypedH hDisjointH
      qS qOldDomain hqSH hOldH)
  obtain ⟨qDomain, hDomainG, hDomainH⟩ := exists_chosenInternalSelectorTerm
    (evenLevel G m) (evenLevel H m) hCG hCH hDG hDH hAllCurrent
    (fun h ↦ Selected G m SG ((oddToCurrentLineEquiv G m).symm h))
    (fun h ↦ Selected H m SH ((oddToCurrentLineEquiv H m).symm h))
    qOldDomain hOldG' hOldH'
  obtain ⟨qRow, hRowG, hRowH⟩ := exists_canonicalRowTerm
    (evenLevel G m) (evenLevel H m) hCG hCH hDG hDH hAllCurrent
    (state m).alternating
  have hDomainG' : ∀ t z,
      CoherentTerm.matrixEval (evenGraph G (m + 2)).Adj qDomain t z =
        if t = z ∧ SelectedAnchor G m SG t then 1 else 0 := by
    intro t z
    apply (hDomainG t z).trans
    unfold ChosenInternal SelectedAnchor
      OddAnchorInternalRow.InternalSource OddCanonicalEndpointSemantics.sourceHistory
      OddAnchorInternalRow.sourceClass
    simp only [evenGraph]
    congr! 12
  have hDomainH' : ∀ t z,
      CoherentTerm.matrixEval (evenGraph H (m + 2)).Adj qDomain t z =
        if t = z ∧ SelectedAnchor H m SH t then 1 else 0 := by
    intro t z
    apply (hDomainH t z).trans
    unfold ChosenInternal SelectedAnchor
      OddAnchorInternalRow.InternalSource OddCanonicalEndpointSemantics.sourceHistory
      OddAnchorInternalRow.sourceClass
    simp only [evenGraph]
    congr! 12
  refine ⟨OddPhysicalEndpointFrame.terms m qDomain qRow, ⟨?_, ?_⟩⟩
  · exact ⟨frame G m PG hConnectedG hDG SG AG BG hDistanceG hTypedG hDisjointG
      qDomain qRow hDomainG' hRowG⟩
  · exact ⟨frame H m PH hConnectedH hDH SH AH BH hDistanceH hTypedH hDisjointH
      qDomain qRow hDomainH' hRowH⟩

end ILGTower.Algebra.JointOddPhysicalEndpointFrame
