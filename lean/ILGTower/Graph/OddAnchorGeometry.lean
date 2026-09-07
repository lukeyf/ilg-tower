import ILGTower.Graph.FourStepTagGeometry

/-!
# Physical nonemptiness for the odd endpoint anchor

Only two geometric facts are needed by reciprocal intersection normalization:
the edge-centred Kneser fibre meets the padded vertex fibre exactly at an
incident vertex, and the complement of the padded domain inside each
edge-centred fibre contains an internal edge.  The explicit witnesses below
avoid counting either fibre or proving a complete rook-graph classification.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.OddAnchorGeometry

open scoped Sym2
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.KneserCenterRelation
open ILGTower.CenterQuotientMediator

universe u
variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj := Classical.decRel _
local instance lineTwoAdjDecidable : DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineThreeAdjDecidable : DecidableRel G.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

private theorem center_mem_edge (y : LineTwoVertex G)
    (e : G.edgeSet) (he : e ∈ y.1) : center G y ∈ e.1 := by
  have hmem : e = y.1.out.1 ∨ e = y.1.out.2 := by
    have : e ∈ s(y.1.out.1, y.1.out.2) := by
      rwa [Sym2.mk, y.1.out_eq]
    exact Sym2.mem_iff.mp this
  rcases hmem with rfl | rfl
  · exact center_mem_out_fst G y
  · exact center_mem_out_snd G y

/-- Two spare incident edges can be chosen while keeping a prescribed edge. -/
theorem exists_two_other_incident
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) (h : G.edgeSet)
    (hu : u ∈ h.1) :
    ∃ a b : G.edgeSet, u ∈ a.1 ∧ u ∈ b.1 ∧
      h ≠ a ∧ h ≠ b ∧ a ≠ b := by
  classical
  let prescribed : IncidentEdge G u := ⟨h, hu⟩
  let choices : Finset (IncidentEdge G u) := Finset.univ.erase prescribed
  have hcard : 1 < choices.card := by
    have hc := hDegree u
    have : choices.card = G.degree u - 1 := by
      simp [choices, card_incidentEdge]
    omega
  obtain ⟨a, ha, b, hb, hab⟩ := Finset.one_lt_card.mp hcard
  have ha' : a ≠ prescribed := (Finset.mem_erase.mp ha).1
  have hb' : b ≠ prescribed := (Finset.mem_erase.mp hb).1
  refine ⟨a.1, b.1, a.2, b.2, ?_, ?_, ?_⟩
  · exact fun heq ↦ ha' (Subtype.ext heq.symm)
  · exact fun heq ↦ hb' (Subtype.ext heq.symm)
  · exact fun heq ↦ hab (Subtype.ext heq)

private def wedge (h a : G.edgeSet) (hne : h ≠ a)
    {u : X} (hu : u ∈ h.1) (au : u ∈ a.1) : LineTwoVertex G :=
  lineTwoVertexOfAdjacentEdges G
    (SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨hne, u, hu, au⟩)

private theorem wedge_center (h a : G.edgeSet) (hne : h ≠ a)
    {u : X} (hu : u ∈ h.1) (au : u ∈ a.1) :
    center G (wedge G h a hne hu au) = u :=
  center_lineTwoVertexOfAdjacentEdges G _ hu au

private theorem wedge_left_mem (h a : G.edgeSet) (hne : h ≠ a)
    {u : X} (hu : u ∈ h.1) (au : u ∈ a.1) :
    h ∈ (wedge G h a hne hu au).1 :=
  left_mem_lineTwoVertexOfAdjacentEdges G _

private theorem wedge_ne (h a b : G.edgeSet)
    (ha : h ≠ a) (hb : h ≠ b) (hab : a ≠ b)
    {u : X} (hu : u ∈ h.1) (au : u ∈ a.1) (bu : u ∈ b.1) :
    wedge G h a ha hu au ≠ wedge G h b hb hu bu := by
  intro heq
  have : s(h, a) = s(h, b) := congrArg Subtype.val heq
  rcases Sym2.eq_iff.mp this with hStraight | hSwap
  · exact hab hStraight.2
  · exact ha hSwap.2.symm

/-- Exact support of the two overlapping physical parabolics. -/
theorem exists_edgeCenter_padded_iff
    (hDegree : ∀ u, 5 ≤ G.degree u) (h : G.edgeSet) (u : X) :
    (∃ eta : LineThreeVertex G,
      center G.lineGraph eta = h ∧ IsPaddedAt G u eta) ↔ u ∈ h.1 := by
  constructor
  · rintro ⟨eta, hCenter, hPadded⟩
    let y := eta.1.out.1
    have hhy : h ∈ y.1 := by
      rw [← hCenter]
      exact center_mem_out_fst G.lineGraph eta
    have hyu : center G y = u := hPadded y (Sym2.out_fst_mem eta.1)
    simpa only [hyu] using center_mem_edge G y h hhy
  · intro hu
    obtain ⟨a, b, hau, hbu, hha, hhb, hab⟩ :=
      exists_two_other_incident G hDegree u h hu
    let y := wedge G h a hha hu hau
    let z := wedge G h b hhb hu hbu
    have hyz : G.lineGraph.lineGraph.Adj y z :=
      SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨wedge_ne G h a b hha hhb hab hu hau hbu,
          h, wedge_left_mem G h a hha hu hau, wedge_left_mem G h b hhb hu hbu⟩
    let eta := lineTwoVertexOfAdjacentEdges G.lineGraph hyz
    refine ⟨eta, ?_, ?_⟩
    · exact center_lineTwoVertexOfAdjacentEdges G.lineGraph hyz
        (wedge_left_mem G h a hha hu hau) (wedge_left_mem G h b hhb hu hbu)
    · intro w hw
      change w ∈ s(y, z) at hw
      rcases Sym2.mem_iff.mp hw with rfl | rfl
      · exact wedge_center G h a hha hu hau
      · exact wedge_center G h b hhb hu hbu

/-- Every edge-centred fibre has an internal fourth-line edge after deleting
the entire padded domain.  This is the needed nonempty odd row carrier. -/
theorem exists_internal_edge_outside_padded
    (hDegree : ∀ u, 5 ≤ G.degree u) (h : G.edgeSet) :
    ∃ t : LineFourVertex G, ∀ eta ∈ t.1,
      center G.lineGraph eta = h ∧ ¬ IsPadded G eta := by
  let u := h.1.out.1
  let v := h.1.out.2
  have hu : u ∈ h.1 := Sym2.out_fst_mem h.1
  have hv : v ∈ h.1 := Sym2.out_snd_mem h.1
  have huv : u ≠ v := by
    intro heq
    apply G.not_isDiag_of_mem_edgeSet h.2
    rw [← h.1.out_eq]
    exact heq
  obtain ⟨a₁, a₂, ha₁u, ha₂u, hha₁, hha₂, ha₁a₂⟩ :=
    exists_two_other_incident G hDegree u h hu
  obtain ⟨b, _, hbv, _, hhb, _, _⟩ :=
    exists_two_other_incident G hDegree v h hv
  let y₁ := wedge G h a₁ hha₁ hu ha₁u
  let y₂ := wedge G h a₂ hha₂ hu ha₂u
  let z := wedge G h b hhb hv hbv
  have hy₁ : center G y₁ = u := wedge_center G h a₁ hha₁ hu ha₁u
  have hy₂ : center G y₂ = u := wedge_center G h a₂ hha₂ hu ha₂u
  have hz : center G z = v := wedge_center G h b hhb hv hbv
  have hy₁z : y₁ ≠ z := fun heq ↦ huv (hy₁.symm.trans ((congrArg (center G) heq).trans hz))
  have hy₂z : y₂ ≠ z := fun heq ↦ huv (hy₂.symm.trans ((congrArg (center G) heq).trans hz))
  have hy₁y₂ : y₁ ≠ y₂ := wedge_ne G h a₁ a₂ hha₁ hha₂ ha₁a₂ hu ha₁u ha₂u
  have adj₁ : G.lineGraph.lineGraph.Adj y₁ z :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hy₁z, h, wedge_left_mem G h a₁ hha₁ hu ha₁u,
        wedge_left_mem G h b hhb hv hbv⟩
  have adj₂ : G.lineGraph.lineGraph.Adj y₂ z :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hy₂z, h, wedge_left_mem G h a₂ hha₂ hu ha₂u,
        wedge_left_mem G h b hhb hv hbv⟩
  let eta₁ := lineTwoVertexOfAdjacentEdges G.lineGraph adj₁
  let eta₂ := lineTwoVertexOfAdjacentEdges G.lineGraph adj₂
  have hEta₁ : center G.lineGraph eta₁ = h :=
    center_lineTwoVertexOfAdjacentEdges G.lineGraph adj₁
      (wedge_left_mem G h a₁ hha₁ hu ha₁u) (wedge_left_mem G h b hhb hv hbv)
  have hEta₂ : center G.lineGraph eta₂ = h :=
    center_lineTwoVertexOfAdjacentEdges G.lineGraph adj₂
      (wedge_left_mem G h a₂ hha₂ hu ha₂u) (wedge_left_mem G h b hhb hv hbv)
  have hNot₁ : ¬ IsPadded G eta₁ := by
    rintro ⟨w, hw⟩
    have hw₁ := hw y₁ (left_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₁)
    have hwz := hw z (right_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₁)
    exact huv (hy₁.symm.trans (hw₁.trans (hwz.symm.trans hz)))
  have hNot₂ : ¬ IsPadded G eta₂ := by
    rintro ⟨w, hw⟩
    have hw₂ := hw y₂ (left_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₂)
    have hwz := hw z (right_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₂)
    exact huv (hy₂.symm.trans (hw₂.trans (hwz.symm.trans hz)))
  have hEtaNe : eta₁ ≠ eta₂ := by
    intro heq
    have : s(y₁, z) = s(y₂, z) := congrArg Subtype.val heq
    rcases Sym2.eq_iff.mp this with hStraight | hSwap
    · exact hy₁y₂ hStraight.1
    · exact hy₁z hSwap.1
  have hAdj : G.lineGraph.lineGraph.lineGraph.Adj eta₁ eta₂ :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hEtaNe, z, right_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₁,
        right_mem_lineTwoVertexOfAdjacentEdges G.lineGraph adj₂⟩
  refine ⟨⟨s(eta₁, eta₂), hAdj⟩, ?_⟩
  intro eta heta
  rcases Sym2.mem_iff.mp heta with rfl | rfl
  · exact ⟨hEta₁, hNot₁⟩
  · exact ⟨hEta₂, hNot₂⟩

end ILGTower.OddAnchorGeometry
