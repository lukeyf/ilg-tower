import ILGProof.PairRefinement.DirectRoots

/-!
# Residual context for backward transfer

The directly resolved roots are handled separately in Appendix A.1.  This
module packages the hypotheses in the complementary, uniform branch of the
backward-transfer proof and derives the elementary consequences used by the
incidence and distance constructions.

In particular, excluding the directly resolved roots excludes `K₁` and
`K₂`.  Connectedness then forces each root to have at least three vertices,
so every root vertex has an incident edge.  No stronger order or degree
claim is made here.
-/

set_option autoImplicit false
-- The decidability instances are intentionally bundled with the residual
-- context because they supply the finite root-edge and line-graph types.
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}

/-- The hypotheses remaining after the four directly resolved roots have
been split off from the proof of backward transfer. -/
structure ResidualContext
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj] : Prop where
  whitneyG : WhitneyGeneral G
  whitneyH : WhitneyGeneral H
  notDirectG : ¬IsDirectlyResolvedRoot G
  notDirectH : ¬IsDirectlyResolvedRoot H
  lineEquivalent : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph

namespace ResidualContext

variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- Construct the residual package directly from the negation of the
disjunction used by the directly-resolved-root case split. -/
theorem of_not_direct
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hnot : ¬(IsDirectlyResolvedRoot G ∨ IsDirectlyResolvedRoot H)) :
    ResidualContext G H where
  whitneyG := hG
  whitneyH := hH
  notDirectG := fun h => hnot (Or.inl h)
  notDirectH := fun h => hnot (Or.inr h)
  lineEquivalent := hLine

variable {G H}

theorem connectedG (C : ResidualContext G H) : G.Connected := C.whitneyG.1

theorem connectedH (C : ResidualContext G H) : H.Connected := C.whitneyH.1

/-- A connected finite graph outside the directly resolved class has at
least three vertices.  Only the `K₁` and `K₂` alternatives in that class are
needed for this bound. -/
private theorem three_le_card_of_connected_not_direct
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (hconnected : K.Connected) (hnot : ¬IsDirectlyResolvedRoot K) :
    3 ≤ Fintype.card Z := by
  have hpositive : 0 < Fintype.card Z :=
    Fintype.card_pos_iff.mpr hconnected.nonempty
  by_contra hthree
  have hsmall : Fintype.card Z = 1 ∨ Fintype.card Z = 2 := by omega
  rcases hsmall with hcard | hcard
  · have hbound := K.card_edgeFinset_le_card_choose_two
    rw [hcard] at hbound
    norm_num at hbound
    have hedges : Fintype.card K.edgeSet = 0 := by
      simp [hbound]
    have hiso :=
      connected_iso_k1_of_card_edgeSet_eq_zero K hconnected hedges
    exact hnot (Or.inl hiso)
  · letI : Nontrivial Z :=
      Fintype.one_lt_card_iff_nontrivial.mp (by omega)
    obtain ⟨z⟩ := hconnected.nonempty
    obtain ⟨w, hzw⟩ :=
      hconnected.preconnected.exists_adj_of_nontrivial z
    have hne : K ≠ ⊥ :=
      SimpleGraph.ne_bot_iff_exists_adj.mpr ⟨z, w, hzw⟩
    have hedgeNonempty : K.edgeFinset.Nonempty :=
      SimpleGraph.edgeFinset_nonempty.mpr hne
    have hedgePositive : 0 < K.edgeFinset.card :=
      Finset.card_pos.mpr hedgeNonempty
    have hbound := K.card_edgeFinset_le_card_choose_two
    rw [hcard] at hbound
    norm_num at hbound
    have hedgecard : K.edgeFinset.card = 1 := by omega
    have hedges : Fintype.card K.edgeSet = 1 := by
      simpa only [SimpleGraph.edgeFinset_card] using hedgecard
    have hiso :=
      connected_iso_k2_of_card_edgeSet_eq_one K hconnected hedges
    exact hnot (Or.inr (Or.inl hiso))

/-- The `G` root has at least three vertices. -/
theorem three_le_card_G (C : ResidualContext G H) :
    3 ≤ Fintype.card X :=
  three_le_card_of_connected_not_direct G C.connectedG C.notDirectG

/-- The `H` root has at least three vertices. -/
theorem three_le_card_H (C : ResidualContext G H) :
    3 ≤ Fintype.card Y :=
  three_le_card_of_connected_not_direct H C.connectedH C.notDirectH

/-- The residual `G` vertex type is nontrivial. -/
theorem nontrivialG (C : ResidualContext G H) : Nontrivial X :=
  Fintype.one_lt_card_iff_nontrivial.mp (by
    have h := C.three_le_card_G
    omega)

/-- The residual `H` vertex type is nontrivial. -/
theorem nontrivialH (C : ResidualContext G H) : Nontrivial Y :=
  Fintype.one_lt_card_iff_nontrivial.mp (by
    have h := C.three_le_card_H
    omega)

/-- No vertex of the residual `G` root is isolated. -/
theorem not_isIsolated_G (C : ResidualContext G H) (x : X) :
    ¬G.IsIsolated x := by
  letI : Nontrivial X := C.nontrivialG
  exact C.connectedG.preconnected.not_isIsolated x

/-- No vertex of the residual `H` root is isolated. -/
theorem not_isIsolated_H (C : ResidualContext G H) (y : Y) :
    ¬H.IsIsolated y := by
  letI : Nontrivial Y := C.nontrivialH
  exact C.connectedH.preconnected.not_isIsolated y

/-- Every residual `G` vertex has an adjacent vertex. -/
theorem exists_adj_G (C : ResidualContext G H) (x : X) :
    ∃ y, G.Adj x y :=
  SimpleGraph.exists_adj_iff_not_isIsolated.mpr (C.not_isIsolated_G x)

/-- Every residual `H` vertex has an adjacent vertex. -/
theorem exists_adj_H (C : ResidualContext G H) (y : Y) :
    ∃ x, H.Adj y x :=
  SimpleGraph.exists_adj_iff_not_isIsolated.mpr (C.not_isIsolated_H y)

/-- Every residual `G` vertex belongs to a root edge. -/
theorem exists_incident_edge_G (C : ResidualContext G H) (x : X) :
    ∃ e : G.edgeSet, x ∈ (e : Sym2 X) := by
  obtain ⟨y, hxy⟩ := C.exists_adj_G x
  refine ⟨⟨s(x, y), ?_⟩, ?_⟩
  · exact hxy
  · simp

/-- Every residual `H` vertex belongs to a root edge. -/
theorem exists_incident_edge_H (C : ResidualContext G H) (y : Y) :
    ∃ e : H.edgeSet, y ∈ (e : Sym2 Y) := by
  obtain ⟨x, hyx⟩ := C.exists_adj_H y
  refine ⟨⟨s(y, x), ?_⟩, ?_⟩
  · exact hyx
  · simp

/-- The residual `G` root has at least one edge. -/
theorem edgeSet_nonempty_G (C : ResidualContext G H) :
    Nonempty G.edgeSet := by
  obtain ⟨x⟩ := C.connectedG.nonempty
  obtain ⟨e, _⟩ := C.exists_incident_edge_G x
  exact ⟨e⟩

/-- The residual `H` root has at least one edge. -/
theorem edgeSet_nonempty_H (C : ResidualContext G H) :
    Nonempty H.edgeSet := by
  obtain ⟨y⟩ := C.connectedH.nonempty
  obtain ⟨e, _⟩ := C.exists_incident_edge_H y
  exact ⟨e⟩

/-- Every residual `G` vertex has positive degree. -/
theorem degree_pos_G (C : ResidualContext G H) (x : X) :
    0 < G.degree x :=
  (G.degree_pos_iff_exists_adj x).mpr (C.exists_adj_G x)

/-- Every residual `H` vertex has positive degree. -/
theorem degree_pos_H (C : ResidualContext G H) (y : Y) :
    0 < H.degree y :=
  (H.degree_pos_iff_exists_adj y).mpr (C.exists_adj_H y)

end ResidualContext
end ILGProof.BackwardTransfer
