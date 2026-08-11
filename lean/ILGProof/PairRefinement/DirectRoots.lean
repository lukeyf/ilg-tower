import ILGProof.PairRefinement.FiniteRootClassification

/-!
# Directly resolved roots

This file formalizes the final lemma of Appendix A.1.  Exact pair refinement
of the line graphs preserves root-edge count and line-degree multiplicities.
Those invariants resolve `K₁`, `K₂`, the paw, and the diamond among connected
roots.  The paw and diamond uniqueness steps use the bounded, kernel-checked
classifications in `FiniteRootClassification.lean`.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}

/-- Literal exact pair-refinement equivalence is symmetric. -/
theorem exactGraphPairRefinementEquivalent_symm
    [Fintype X] [Fintype Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (hWL : ExactGraphPairRefinementEquivalent G H) :
    ExactGraphPairRefinementEquivalent H G :=
  fun s gamma => (hWL s gamma).symm

/-- A connected finite graph with no edges is `K₁`. -/
theorem connected_iso_k1_of_card_edgeSet_eq_zero
    [Fintype X] (G : SimpleGraph X) [DecidableRel G.Adj]
    (hconnected : G.Connected)
    (hedges : Fintype.card G.edgeSet = 0) :
    Nonempty (G ≃g k1Graph) := by
  have hbound := hconnected.card_vert_le_card_edgeSet_add_one
  haveI := hconnected.nonempty
  have hpositive : 0 < Fintype.card X := Fintype.card_pos_iff.mpr inferInstance
  have hcard : Fintype.card X = 1 := by
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, hedges] at hbound
    omega
  have hgraph : G.overFin hcard = k1Graph := Subsingleton.elim _ _
  exact ⟨by simpa only [hgraph] using G.overFinIso hcard⟩

/-- A connected finite graph with exactly one edge is `K₂`. -/
theorem connected_iso_k2_of_card_edgeSet_eq_one
    [Fintype X] (G : SimpleGraph X) [DecidableRel G.Adj]
    (hconnected : G.Connected)
    (hedges : Fintype.card G.edgeSet = 1) :
    Nonempty (G ≃g k2Graph) := by
  classical
  have hbound := hconnected.card_vert_le_card_edgeSet_add_one
  have hedgeFinset : G.edgeFinset.Nonempty := by
    rw [← Finset.card_pos, SimpleGraph.edgeFinset_card, hedges]
    decide
  have hne : G ≠ ⊥ := SimpleGraph.edgeFinset_nonempty.mp hedgeFinset
  obtain ⟨x, y, hxy⟩ := SimpleGraph.ne_bot_iff_exists_adj.mp hne
  letI : Nontrivial X := hxy.nontrivial
  have hcard : Fintype.card X = 2 := by
    have hlower : 2 ≤ Fintype.card X := Fintype.one_lt_card
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, hedges] at hbound
    omega
  let F := G.overFin hcard
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso hcard
  have hFedges : Fintype.card F.edgeSet = 1 := by
    calc
      Fintype.card F.edgeSet = Fintype.card G.edgeSet :=
        (Fintype.card_congr e.mapEdgeSet).symm
      _ = 1 := hedges
  have hk2edges : Fintype.card k2Graph.edgeSet = 1 := by decide
  have hgraph : F = k2Graph := by
    apply SimpleGraph.edgeFinset_inj.mp
    apply Finset.eq_of_subset_of_card_le
      (SimpleGraph.edgeFinset_mono le_top)
    rw [SimpleGraph.edgeFinset_card, SimpleGraph.edgeFinset_card,
      hFedges, hk2edges]
  exact ⟨by simpa only [hgraph] using e⟩

/-- The connected paw line profile reconstructs the root as a paw. -/
theorem connected_iso_paw_of_lineProfile
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hconnected : G.Connected) (hprofile : HasPawLineProfile G) :
    Nonempty (G ≃g pawGraph) := by
  classical
  let n := Fintype.card X
  have hn : n < 6 := by
    have hbound := hconnected.card_vert_le_card_edgeSet_add_one
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, hprofile.1] at hbound
    omega
  let F := G.overFin (rfl : Fintype.card X = n)
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso (rfl : Fintype.card X = n)
  have hconnectedF : F.Connected := e.connected_iff.mp hconnected
  have hedge : Fintype.card G.edgeSet = Fintype.card F.edgeSet :=
    Fintype.card_congr e.mapEdgeSet
  have hline := e.lineGraph
  have hprofileF : HasPawLineProfile F := by
    refine ⟨?_, ?_, ?_⟩
    · exact hedge.symm.trans hprofile.1
    · exact
        (degreeMultiplicity_eq_of_iso G.lineGraph F.lineGraph hline 2).symm.trans
          hprofile.2.1
    · exact
        (degreeMultiplicity_eq_of_iso G.lineGraph F.lineGraph hline 3).symm.trans
          hprofile.2.2
  have hFiso := paw_fin_classification hn F hprofileF hconnectedF
  exact hFiso.map e.trans

/-- The connected diamond line profile reconstructs the root as a diamond. -/
theorem connected_iso_diamond_of_lineProfile
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hconnected : G.Connected) (hprofile : HasDiamondLineProfile G) :
    Nonempty (G ≃g diamondGraph) := by
  classical
  let n := Fintype.card X
  have hn : n < 7 := by
    have hbound := hconnected.card_vert_le_card_edgeSet_add_one
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, hprofile.1] at hbound
    omega
  let F := G.overFin (rfl : Fintype.card X = n)
  letI : DecidableRel F.Adj := Classical.decRel _
  let e : G ≃g F := G.overFinIso (rfl : Fintype.card X = n)
  have hconnectedF : F.Connected := e.connected_iff.mp hconnected
  have hedge : Fintype.card G.edgeSet = Fintype.card F.edgeSet :=
    Fintype.card_congr e.mapEdgeSet
  have hline := e.lineGraph
  have hprofileF : HasDiamondLineProfile F := by
    refine ⟨?_, ?_, ?_⟩
    · exact hedge.symm.trans hprofile.1
    · exact
        (degreeMultiplicity_eq_of_iso G.lineGraph F.lineGraph hline 3).symm.trans
          hprofile.2.1
    · exact
        (degreeMultiplicity_eq_of_iso G.lineGraph F.lineGraph hline 4).symm.trans
          hprofile.2.2
  have hFiso := diamond_fin_classification hn F hprofileF hconnectedF
  exact hFiso.map e.trans

/-- Left-root form of the directly-resolved-roots argument. -/
theorem directlyResolvedRoots_left
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hconnectedH : H.Connected)
    (hWL : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hsmallG : IsDirectlyResolvedRoot G) :
    Nonempty (G ≃g H) := by
  classical
  have hedgeWL :=
    card_edgeSet_eq_of_exactLineGraphPairRefinementEquivalent G H hWL
  rcases hsmallG with hGk1 | hGk2 | hGpaw | hGdiamond
  · rcases hGk1 with ⟨eG⟩
    have hGedges : Fintype.card G.edgeSet = 0 := by
      calc
        Fintype.card G.edgeSet = Fintype.card k1Graph.edgeSet :=
          Fintype.card_congr eG.mapEdgeSet
        _ = 0 := by decide
    have hHedges : Fintype.card H.edgeSet = 0 := hedgeWL.symm.trans hGedges
    rcases connected_iso_k1_of_card_edgeSet_eq_zero H hconnectedH hHedges with ⟨eH⟩
    exact ⟨eG.trans eH.symm⟩
  · rcases hGk2 with ⟨eG⟩
    have hGedges : Fintype.card G.edgeSet = 1 := by
      calc
        Fintype.card G.edgeSet = Fintype.card k2Graph.edgeSet :=
          Fintype.card_congr eG.mapEdgeSet
        _ = 1 := by decide
    have hHedges : Fintype.card H.edgeSet = 1 := hedgeWL.symm.trans hGedges
    rcases connected_iso_k2_of_card_edgeSet_eq_one H hconnectedH hHedges with ⟨eH⟩
    exact ⟨eG.trans eH.symm⟩
  · rcases hGpaw with ⟨eG⟩
    have hHprofile : HasPawLineProfile H := by
      refine ⟨?_, ?_, ?_⟩
      · exact hedgeWL.symm.trans <|
          (Fintype.card_congr eG.mapEdgeSet).trans card_pawGraph_edgeSet
      · calc
          degreeMultiplicity H.lineGraph 2 = degreeMultiplicity G.lineGraph 2 :=
            (lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
              G H hWL 2).symm
          _ = degreeMultiplicity pawGraph.lineGraph 2 :=
            degreeMultiplicity_eq_of_iso G.lineGraph pawGraph.lineGraph
              eG.lineGraph 2
          _ = 2 := pawGraph_lineDegreeMultiplicity_two
      · calc
          degreeMultiplicity H.lineGraph 3 = degreeMultiplicity G.lineGraph 3 :=
            (lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
              G H hWL 3).symm
          _ = degreeMultiplicity pawGraph.lineGraph 3 :=
            degreeMultiplicity_eq_of_iso G.lineGraph pawGraph.lineGraph
              eG.lineGraph 3
          _ = 2 := pawGraph_lineDegreeMultiplicity_three
    rcases connected_iso_paw_of_lineProfile H hconnectedH hHprofile with ⟨eH⟩
    exact ⟨eG.trans eH.symm⟩
  · rcases hGdiamond with ⟨eG⟩
    have hHprofile : HasDiamondLineProfile H := by
      refine ⟨?_, ?_, ?_⟩
      · exact hedgeWL.symm.trans <|
          (Fintype.card_congr eG.mapEdgeSet).trans card_diamondGraph_edgeSet
      · calc
          degreeMultiplicity H.lineGraph 3 = degreeMultiplicity G.lineGraph 3 :=
            (lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
              G H hWL 3).symm
          _ = degreeMultiplicity diamondGraph.lineGraph 3 :=
            degreeMultiplicity_eq_of_iso G.lineGraph diamondGraph.lineGraph
              eG.lineGraph 3
          _ = 4 := diamondGraph_lineDegreeMultiplicity_three
      · calc
          degreeMultiplicity H.lineGraph 4 = degreeMultiplicity G.lineGraph 4 :=
            (lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
              G H hWL 4).symm
          _ = degreeMultiplicity diamondGraph.lineGraph 4 :=
            degreeMultiplicity_eq_of_iso G.lineGraph diamondGraph.lineGraph
              eG.lineGraph 4
          _ = 1 := diamondGraph_lineDegreeMultiplicity_four
    rcases connected_iso_diamond_of_lineProfile H hconnectedH hHprofile with ⟨eH⟩
    exact ⟨eG.trans eH.symm⟩

/-- **Directly resolved roots (Appendix A.1).**  If Whitney-general roots have
exact-pair-equivalent line graphs and either root is `K₁`, `K₂`, the paw, or
the diamond, then the roots are isomorphic. -/
theorem directlyResolvedRoots
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hWL : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hsmall : IsDirectlyResolvedRoot G ∨ IsDirectlyResolvedRoot H) :
    Nonempty (G ≃g H) := by
  classical
  rcases hsmall with hsmallG | hsmallH
  · exact directlyResolvedRoots_left G H hH.1 hWL hsmallG
  · exact (directlyResolvedRoots_left H G hG.1
      (exactGraphPairRefinementEquivalent_symm hWL) hsmallH).map
        SimpleGraph.Iso.symm

end ILGProof.PairRefinement
