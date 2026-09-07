import ILGProof.BackwardTransfer.Theorem1ThreeWL
import ILGProof.PairRefinement.FiniteRootEncoding
import Mathlib.Combinatorics.SimpleGraph.Acyclic
import Lean.Elab.Tactic.Decide

/-!
# Connected backward transfer including the Whitney exception

This module packages the paper's connected-graph completion of the
Whitney-general backward-transfer theorem.  Stable line-graph `3`-WL
equivalence transfers to the roots unless the two roots are the triangle and
the claw, in either order.
-/

set_option autoImplicit false

noncomputable section

namespace ILGProof.BackwardTransfer

open Framework PairRefinement

universe u v

/-- A connected three-vertex graph with three edges is the triangle. -/
private theorem connectedLineTriangleCodeThree :
    ∀ s : Finset (UpperEdge 3),
      Fintype.card (graphOfUpperEdgeSet s).edgeSet = 3 →
      GraphIsoWitness (graphOfUpperEdgeSet s) k3Graph := by
  decide +kernel

/-- A connected four-vertex, three-edge graph whose three line vertices all
have degree two is the claw. -/
private theorem connectedLineTriangleCodeFour :
    ∀ s : Finset (UpperEdge 4),
      (graphOfUpperEdgeSet s).Connected →
      Fintype.card (graphOfUpperEdgeSet s).edgeSet = 3 →
      degreeMultiplicity (graphOfUpperEdgeSet s).lineGraph 2 = 3 →
      GraphIsoWitness (graphOfUpperEdgeSet s) clawGraph := by
  unfold degreeMultiplicity
  decide +kernel

/-- The two connected roots whose line graph has the order and degree
profile of `K₃` are exactly `K₃` and `K₁,₃`. -/
theorem connected_exceptional_of_lineTriangleProfile
    {X : Type u} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hConnected : G.Connected)
    (hEdges : Fintype.card G.edgeSet = 3)
    (hLineDegree : degreeMultiplicity G.lineGraph 2 = 3) :
    Nonempty (G ≃g k3Graph) ∨ Nonempty (G ≃g clawGraph) := by
  classical
  have hCardLe : Fintype.card X ≤ 4 := by
    simpa only [Nat.card_eq_fintype_card, hEdges] using
      hConnected.card_vert_le_card_edgeSet_add_one
  have hChoose : 3 ≤ (Fintype.card X).choose 2 := by
    have h := G.card_edgeFinset_le_card_choose_two
    rw [G.edgeFinset_card, hEdges] at h
    exact h
  have hCardGe : 3 ≤ Fintype.card X := by
    by_contra h
    have hSmall : Fintype.card X ≤ 2 := by omega
    have hChooseSmall := Nat.choose_le_choose 2 hSmall
    norm_num at hChooseSmall
    omega
  have hCardCases : Fintype.card X = 3 ∨ Fintype.card X = 4 := by
    omega
  rcases hCardCases with hCard | hCard
  · left
    let F := G.overFin hCard
    letI : DecidableRel F.Adj := Classical.decRel _
    let e : G ≃g F := G.overFinIso hCard
    have hFEdges : Fintype.card F.edgeSet = 3 := by
      calc
        Fintype.card F.edgeSet = F.edgeFinset.card := F.card_edgeSet
        _ = G.edgeFinset.card := e.card_edgeFinset_eq.symm
        _ = Fintype.card G.edgeSet := G.edgeFinset_card
        _ = 3 := hEdges
    let s := upperEdgeSet F
    have heq : graphOfUpperEdgeSet s = F :=
      graphOfUpperEdgeSet_upperEdgeSet F
    have hCode : GraphIsoWitness (graphOfUpperEdgeSet s) k3Graph :=
      connectedLineTriangleCodeThree s
        (by simpa only [heq] using hFEdges)
    obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hCode
    exact ⟨e.trans (by simpa only [heq] using f)⟩
  · right
    let F := G.overFin hCard
    letI : DecidableRel F.Adj := Classical.decRel _
    let e : G ≃g F := G.overFinIso hCard
    have hFConnected : F.Connected := e.connected_iff.mp hConnected
    have hFEdges : Fintype.card F.edgeSet = 3 := by
      calc
        Fintype.card F.edgeSet = F.edgeFinset.card := F.card_edgeSet
        _ = G.edgeFinset.card := e.card_edgeFinset_eq.symm
        _ = Fintype.card G.edgeSet := G.edgeFinset_card
        _ = 3 := hEdges
    have hFLineDegree : degreeMultiplicity F.lineGraph 2 = 3 :=
      (degreeMultiplicity_eq_of_iso G.lineGraph F.lineGraph
        e.lineGraph 2).symm.trans hLineDegree
    let s := upperEdgeSet F
    have heq : graphOfUpperEdgeSet s = F :=
      graphOfUpperEdgeSet_upperEdgeSet F
    have hEqIso : graphOfUpperEdgeSet s ≃g F :=
      { toEquiv := Equiv.refl (Fin 4)
        map_rel_iff' := by
          intro a b
          simp only [Equiv.refl_apply, heq] }
    have hCodeLineDegree :
        degreeMultiplicity (graphOfUpperEdgeSet s).lineGraph 2 = 3 :=
      (degreeMultiplicity_eq_of_iso (graphOfUpperEdgeSet s).lineGraph
        F.lineGraph hEqIso.lineGraph 2).trans hFLineDegree
    have hCode : GraphIsoWitness (graphOfUpperEdgeSet s) clawGraph :=
      connectedLineTriangleCodeFour s
        (by simpa only [heq] using hFConnected)
        (by simpa only [heq] using hFEdges)
        hCodeLineDegree
    obtain ⟨f⟩ := nonempty_iso_of_graphIsoWitness hCode
    exact ⟨e.trans (by simpa only [heq] using f)⟩

/-- The concrete exceptional roots both have three edges. -/
theorem card_edgeSet_eq_three_of_whitneyExceptional
    {X : Type u} [Fintype X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hExceptional :
      Nonempty (G ≃g k3Graph) ∨ Nonempty (G ≃g clawGraph)) :
    Fintype.card G.edgeSet = 3 := by
  classical
  rcases hExceptional with hK3 | hClaw
  · calc
      Fintype.card G.edgeSet = G.edgeFinset.card := G.card_edgeSet
      _ = k3Graph.edgeFinset.card := hK3.some.card_edgeFinset_eq
      _ = 3 := by decide
  · calc
      Fintype.card G.edgeSet = G.edgeFinset.card := G.card_edgeSet
      _ = clawGraph.edgeFinset.card := hClaw.some.card_edgeFinset_eq
      _ = 3 := by decide

/-- The line graph of either exceptional root has three vertices of degree
two. -/
theorem lineDegreeMultiplicity_two_eq_three_of_whitneyExceptional
    {X : Type u} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hExceptional :
      Nonempty (G ≃g k3Graph) ∨ Nonempty (G ≃g clawGraph)) :
    degreeMultiplicity G.lineGraph 2 = 3 := by
  classical
  rcases hExceptional with hK3 | hClaw
  · calc
      degreeMultiplicity G.lineGraph 2 =
          degreeMultiplicity k3Graph.lineGraph 2 :=
        degreeMultiplicity_eq_of_iso G.lineGraph k3Graph.lineGraph
          hK3.some.lineGraph 2
      _ = 3 := by decide
  · calc
      degreeMultiplicity G.lineGraph 2 =
          degreeMultiplicity clawGraph.lineGraph 2 :=
        degreeMultiplicity_eq_of_iso G.lineGraph clawGraph.lineGraph
          hClaw.some.lineGraph 2
      _ = 3 := by decide

/-- A connected graph line-equivalent to an exceptional root is itself one
of the two exceptional roots. -/
theorem whitneyExceptional_of_connected_of_linePairEquivalent
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hConnectedH : H.Connected)
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hExceptionalG :
      Nonempty (G ≃g k3Graph) ∨ Nonempty (G ≃g clawGraph)) :
    Nonempty (H ≃g k3Graph) ∨ Nonempty (H ≃g clawGraph) := by
  classical
  apply connected_exceptional_of_lineTriangleProfile H hConnectedH
  · calc
      Fintype.card H.edgeSet = Fintype.card G.edgeSet :=
        (card_edgeSet_eq_of_exactLineGraphPairRefinementEquivalent
          G H hLine).symm
      _ = 3 := card_edgeSet_eq_three_of_whitneyExceptional G hExceptionalG
  · calc
      degreeMultiplicity H.lineGraph 2 =
          degreeMultiplicity G.lineGraph 2 :=
        (lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
          G H hLine 2).symm
      _ = 3 :=
        lineDegreeMultiplicity_two_eq_three_of_whitneyExceptional
          G hExceptionalG

/-- A connected non-Whitney-general graph is one of the two Whitney
exceptions. -/
theorem whitneyExceptional_of_connected_of_not_whitneyGeneral
    {X : Type u} (G : SimpleGraph X) (hConnected : G.Connected)
    (hNotGeneral : ¬ WhitneyGeneral G) :
    Nonempty (G ≃g k3Graph) ∨ Nonempty (G ≃g clawGraph) := by
  classical
  by_cases hK3 : Nonempty (G ≃g k3Graph)
  · exact Or.inl hK3
  by_cases hClaw : Nonempty (G ≃g clawGraph)
  · exact Or.inr hClaw
  exact False.elim (hNotGeneral ⟨hConnected, hK3, hClaw⟩)

/-- Isomorphic graphs have the same stable separate-coordinate `3`-WL
signature. -/
theorem stableSeparateCoordinateThreeWL_of_iso
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {G : SimpleGraph X} {H : SimpleGraph Y} (e : G ≃g H) :
    StableGraphTupleRefinementEquivalent (k := 3) G H := by
  rw [stableGraphTupleRefinementEquivalent_iff_exact]
  exact tupleThreeEquivalent_of_pairRefinementEquivalent
    (exactGraphPairRefinementEquivalent_of_iso e)

/-- **Connected completion (Corollary 4).**  For connected finite simple
graphs, stable line-graph `3`-WL equivalence transfers to the roots, except
for the triangle/claw pair. -/
theorem backwardTransfer_connectedCompletion
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hConnectedG : G.Connected) (hConnectedH : H.Connected)
    (hLine : StableGraphTupleRefinementEquivalent (k := 3)
      G.lineGraph H.lineGraph) :
    StableGraphTupleRefinementEquivalent (k := 3) G H ∨
      (Nonempty (G ≃g k3Graph) ∧ Nonempty (H ≃g clawGraph)) ∨
      (Nonempty (G ≃g clawGraph) ∧ Nonempty (H ≃g k3Graph)) := by
  classical
  by_cases hGeneralG : WhitneyGeneral G
  · by_cases hGeneralH : WhitneyGeneral H
    · exact Or.inl
        (backwardTransfer_stableSeparateCoordinateThreeWL
          G H hGeneralG hGeneralH hLine)
    · have hExceptionalH :=
        whitneyExceptional_of_connected_of_not_whitneyGeneral
          H hConnectedH hGeneralH
      have hLinePair :
          ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph :=
        pairRefinementEquivalent_of_tupleThreeEquivalent
          ((stableGraphTupleRefinementEquivalent_iff_exact
            G.lineGraph H.lineGraph).mp hLine)
      have hExceptionalG :=
        whitneyExceptional_of_connected_of_linePairEquivalent
          H G hConnectedG (exactGraphPairRefinementEquivalent_symm hLinePair)
          hExceptionalH
      rcases hExceptionalG with hGK3 | hGClaw <;>
        rcases hExceptionalH with hHK3 | hHClaw
      · obtain ⟨eG⟩ := hGK3
        obtain ⟨eH⟩ := hHK3
        exact Or.inl (stableSeparateCoordinateThreeWL_of_iso
          (eG.trans eH.symm))
      · exact Or.inr (Or.inl ⟨hGK3, hHClaw⟩)
      · exact Or.inr (Or.inr ⟨hGClaw, hHK3⟩)
      · obtain ⟨eG⟩ := hGClaw
        obtain ⟨eH⟩ := hHClaw
        exact Or.inl (stableSeparateCoordinateThreeWL_of_iso
          (eG.trans eH.symm))
  · have hExceptionalG :=
      whitneyExceptional_of_connected_of_not_whitneyGeneral
        G hConnectedG hGeneralG
    have hLinePair :
        ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph :=
      pairRefinementEquivalent_of_tupleThreeEquivalent
        ((stableGraphTupleRefinementEquivalent_iff_exact
          G.lineGraph H.lineGraph).mp hLine)
    have hExceptionalH :=
      whitneyExceptional_of_connected_of_linePairEquivalent
        G H hConnectedH hLinePair hExceptionalG
    rcases hExceptionalG with hGK3 | hGClaw <;>
      rcases hExceptionalH with hHK3 | hHClaw
    · obtain ⟨eG⟩ := hGK3
      obtain ⟨eH⟩ := hHK3
      exact Or.inl (stableSeparateCoordinateThreeWL_of_iso
        (eG.trans eH.symm))
    · exact Or.inr (Or.inl ⟨hGK3, hHClaw⟩)
    · exact Or.inr (Or.inr ⟨hGClaw, hHK3⟩)
    · obtain ⟨eG⟩ := hGClaw
      obtain ⟨eH⟩ := hHClaw
      exact Or.inl (stableSeparateCoordinateThreeWL_of_iso
        (eG.trans eH.symm))

end ILGProof.BackwardTransfer
