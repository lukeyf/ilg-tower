import ILGTower.Theorem.EndpointSignatureCriterion
import ILGTower.Graph.ProlificGrowthReduction
import ILGTower.WL.FiniteTopExtraction

/-!
# Root order and the final signature on connected graphs

Empty final iterates come from paths. For nonempty final iterates, connected
backward transfer applies at each level. Positive line levels cannot be
claws, and equal root orders exclude the triangle/claw pair at the root.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.ConnectedOrderCriterion

open ILGProof.PairRefinement ILGProof.BackwardTransfer
open PathLineExtinction

universe u v

local instance (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex := Classical.decEq _
local instance (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj := Classical.decRel _

private theorem line_not_isomorphic_claw (G : FiniteSimpleGraph.{u}) :
    ¬ Nonempty (G.lineGraph.graph ≃g clawGraph) := by
  rintro ⟨e⟩
  let f := e.symm
  have hAdj : ∀ i j, G.graph.lineGraph.Adj (f i) (f j) ↔ clawGraph.Adj i j :=
    fun _ _ ↦ f.map_rel_iff
  have h := LineGraphClawFree.adjacent_pair_among_three_line_neighbors G.graph
    (f 0) (f 1) (f 2) (f 3)
    ((hAdj 0 1).mpr (by decide)) ((hAdj 0 2).mpr (by decide))
    ((hAdj 0 3).mpr (by decide))
    (fun h ↦ (by decide : (1 : Fin 4) ≠ 2) (f.injective h))
    (fun h ↦ (by decide : (1 : Fin 4) ≠ 3) (f.injective h))
    (fun h ↦ (by decide : (2 : Fin 4) ≠ 3) (f.injective h))
  rcases h with h | h | h
  · exact (by decide : ¬ clawGraph.Adj 1 2) ((hAdj 1 2).mp h)
  · exact (by decide : ¬ clawGraph.Adj 1 3) ((hAdj 1 3).mp h)
  · exact (by decide : ¬ clawGraph.Adj 2 3) ((hAdj 2 3).mp h)

private theorem connected_backward
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : G.graph.Connected) (hH : H.graph.Connected)
    (hLine : ThreeWLEquivalent G.lineGraph H.lineGraph) :
    ThreeWLEquivalent G H ∨
      (Nonempty (G.graph ≃g k3Graph) ∧ Nonempty (H.graph ≃g clawGraph)) ∨
      (Nonempty (G.graph ≃g clawGraph) ∧ Nonempty (H.graph ≃g k3Graph)) := by
  classical
  have hFG : FiniteSimpleGraph.instFintypeVertex G.lineGraph =
      G.graph.fintypeEdgeSet := Subsingleton.elim _ _
  have hFH : FiniteSimpleGraph.instFintypeVertex H.lineGraph =
      H.graph.fintypeEdgeSet := Subsingleton.elim _ _
  unfold ThreeWLEquivalent at hLine ⊢
  rw [hFG, hFH] at hLine
  exact backwardTransfer_connectedCompletion G.graph H.graph hG hH hLine

private theorem nonempty_parent (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : Nonempty (G.iteratedLineGraph (r + 1)).Vertex) :
    Nonempty (G.iteratedLineGraph r).Vertex := by
  obtain ⟨e⟩ := h
  exact ⟨e.1.out.1⟩

private theorem isomorphic_path_of_connected_edgeless
    (G : FiniteSimpleGraph.{u}) (hG : G.graph.Connected)
    (hEdge : ¬ G.graph.edgeSet.Nonempty) :
    Nonempty (G.graph ≃g SimpleGraph.pathGraph 1) := by
  classical
  have hZero : Fintype.card G.graph.edgeSet = 0 :=
    Fintype.card_eq_zero_iff.mpr ⟨fun e ↦ hEdge ⟨e.1, e.2⟩⟩
  have hLe : Fintype.card G.Vertex ≤ 1 := by
    simpa only [Nat.card_eq_fintype_card, hZero, Nat.zero_add] using
      hG.card_vert_le_card_edgeSet_add_one
  have hPos := Fintype.card_pos_iff.mpr hG.nonempty
  have hOne : Fintype.card G.Vertex = 1 := by omega
  let e : G.Vertex ≃ Fin 1 := Fintype.equivFinOfCardEq hOne
  refine ⟨{ toEquiv := e, map_rel_iff' := ?_ }⟩
  intro x y
  have hxy : x = y := e.injective (Subsingleton.elim _ _)
  subst y
  simp

/-- A connected graph whose iterate becomes empty must be a nonempty path. -/
theorem isomorphic_path_of_empty_iterate
    (G : FiniteSimpleGraph.{u}) (hG : G.graph.Connected) (r : Nat)
    (hEmpty : IsEmpty (G.iteratedLineGraph r).Vertex) :
    ∃ n, 0 < n ∧ Nonempty (G.graph ≃g SimpleGraph.pathGraph n) := by
  induction r generalizing G with
  | zero =>
      obtain ⟨x⟩ := hG.nonempty
      exact False.elim (hEmpty.false x)
  | succ r ih =>
      by_cases hEdge : G.graph.edgeSet.Nonempty
      · have hLineConnected := LineGeometry.FiniteSimpleGraph.lineGraph_connected G hG hEdge
        have hIter : G.lineGraph.iteratedLineGraph r = G.iteratedLineGraph (r + 1) := by
          change (G.iteratedLineGraph 1).iteratedLineGraph r = _
          rw [← FiniteSimpleGraph.iteratedLineGraph_add]
          congr 1
          omega
        have hLineEmpty : IsEmpty (G.lineGraph.iteratedLineGraph r).Vertex := by
          rw [hIter]
          exact hEmpty
        obtain ⟨n, hn, hPath⟩ := ih G.lineGraph hLineConnected hLineEmpty
        exact ⟨n + 1, by omega, isomorphic_path_succ_of_lineGraph G n hn hG hPath⟩
      · exact ⟨1, by decide, isomorphic_path_of_connected_edgeless G hG hEdge⟩

private theorem level_one_of_nonempty_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : G.graph.Connected) (hH : H.graph.Connected) (r : Nat) (hr : 0 < r)
    (hVG : Nonempty (G.iteratedLineGraph r).Vertex)
    (hVH : Nonempty (H.iteratedLineGraph r).Vertex)
    (hTop : LevelThreeWLEquivalent r G H) : LevelThreeWLEquivalent 1 G H := by
  induction r with
  | zero => omega
  | succ r ih =>
      cases r with
      | zero => exact hTop
      | succ r =>
          have hPG := nonempty_parent G (r + 1) hVG
          have hPH := nonempty_parent H (r + 1) hVH
          have hCG := ProlificGrowthReduction.iteratedLineGraph_connected_of_connected_of_nonempty
            G hG (r + 1) hPG
          have hCH := ProlificGrowthReduction.iteratedLineGraph_connected_of_connected_of_nonempty
            H hH (r + 1) hPH
          have hBack := connected_backward
            (G.iteratedLineGraph (r + 1)) (H.iteratedLineGraph (r + 1)) hCG hCH hTop
          rcases hBack with hBack | hBack | hBack
          · exact ih (by omega) hPG hPH hBack
          · exact False.elim (line_not_isomorphic_claw (H.iteratedLineGraph r) hBack.2)
          · exact False.elim (line_not_isomorphic_claw (G.iteratedLineGraph r) hBack.1)

/-- On connected graphs, equal root orders resolve all losses from a finite
sequence of line transformations. No external reconstruction theorem is used. -/
theorem threeWLEquivalent_of_order_and_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : G.graph.Connected) (hH : H.graph.Connected) (r : Nat)
    (hOrder : Fintype.card G.Vertex = Fintype.card H.Vertex)
    (hTop : LevelThreeWLEquivalent r G H) : ThreeWLEquivalent G H := by
  classical
  have hTopOrder := card_eq_of_threeWLEquivalent hTop
  by_cases hVG : Nonempty (G.iteratedLineGraph r).Vertex
  · have hVH : Nonempty (H.iteratedLineGraph r).Vertex := by
      apply Fintype.card_pos_iff.mp
      rw [← hTopOrder]
      exact Fintype.card_pos_iff.mpr hVG
    cases r with
    | zero => exact hTop
    | succ r =>
        have hLine := level_one_of_nonempty_top G H hG hH (r + 1) (by omega) hVG hVH hTop
        rcases connected_backward G H hG hH hLine with hRoot | hEx | hEx
        · exact hRoot
        · have hCardG : Fintype.card G.Vertex = 3 := by
            simpa using Fintype.card_congr hEx.1.some.toEquiv
          have hCardH : Fintype.card H.Vertex = 4 := by
            simpa using Fintype.card_congr hEx.2.some.toEquiv
          omega
        · have hCardG : Fintype.card G.Vertex = 4 := by
            simpa using Fintype.card_congr hEx.1.some.toEquiv
          have hCardH : Fintype.card H.Vertex = 3 := by
            simpa using Fintype.card_congr hEx.2.some.toEquiv
          omega
  · have hEmptyG : IsEmpty (G.iteratedLineGraph r).Vertex := not_nonempty_iff.mp hVG
    have hEmptyH : IsEmpty (H.iteratedLineGraph r).Vertex := by
      apply Fintype.card_eq_zero_iff.mp
      rw [← hTopOrder]
      exact Fintype.card_eq_zero_iff.mpr hEmptyG
    obtain ⟨n, _hn, ⟨eG⟩⟩ := isomorphic_path_of_empty_iterate G hG r hEmptyG
    obtain ⟨m, _hm, ⟨eH⟩⟩ := isomorphic_path_of_empty_iterate H hH r hEmptyH
    have hn : Fintype.card G.Vertex = n := by simpa using Fintype.card_congr eG.toEquiv
    have hm : Fintype.card H.Vertex = m := by simpa using Fintype.card_congr eH.toEquiv
    have hnm : n = m := by omega
    cases hnm
    exact ThreeWLEquivalent.of_iso (eG.trans eH.symm)

/-- The connected endpoint criterion with root order in place of root WL. -/
theorem cumulativeThreeWLEquivalent_iff_order_and_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : G.graph.Connected) (hH : H.graph.Connected) (r : Nat) :
    CumulativeThreeWLEquivalent r G H ↔
      Fintype.card G.Vertex = Fintype.card H.Vertex ∧ LevelThreeWLEquivalent r G H := by
  rw [EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_root_and_top]
  constructor
  · rintro ⟨hRoot, hTop⟩
    exact ⟨card_eq_of_threeWLEquivalent hRoot, hTop⟩
  · rintro ⟨hOrder, hTop⟩
    exact ⟨threeWLEquivalent_of_order_and_top G H hG hH r hOrder hTop, hTop⟩

end ILGTower.ConnectedOrderCriterion
