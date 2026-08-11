import ILGTower.Graph.LineTwoCenter
import ILGTower.Combinatorics.KneserPairs

/-!
# Four common neighbours in the second line graph

This file is purely graph-theoretic.  It identifies the relation on
`L²(G)` consisting of distinct, nonadjacent pairs with exactly four common
neighbours.  Such a pair is exactly a pair of disjoint two-edge wedges with
the same root centre.  On every centre fibre of root degree at least five,
the relation is the Kneser graph on two-subsets; its reflexive square has
diameter at most two.

No coherent-algebra or Weisfeiler--Leman definability claim is made here.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.KneserCenterRelation

open ILGProof.BackwardTransfer
open ILGTower.LineTwoCenter

universe u

/-! ## A generic common-neighbour count in a line graph -/

namespace GenericLineGraph

variable {V : Type u} [Fintype V] [DecidableEq V]
variable (K : SimpleGraph V) [DecidableRel K.Adj]

local instance lineAdjDecidable : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _

/-- An endpoint of an actual edge, retaining the incidence proof. -/
abbrev EdgeEndpoint (e : K.edgeSet) := {x : V // x ∈ e.1}

/-- Cross pairs of endpoints which are themselves edges of `K`. -/
abbrev AdjacentCrossPair (e f : K.edgeSet) :=
  {p : EdgeEndpoint K e × EdgeEndpoint K f // K.Adj p.1.1 p.2.1}

private noncomputable def commonLeftEndpoint
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) : V :=
  Classical.choose
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).1)).2

private theorem commonLeftEndpoint_mem_left
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) :
    commonLeftEndpoint K e f m ∈ e.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).1)).2).1

private theorem commonLeftEndpoint_mem_middle
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) :
    commonLeftEndpoint K e f m ∈ m.1.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).1)).2).2

private noncomputable def commonRightEndpoint
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) : V :=
  Classical.choose
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).2)).2

private theorem commonRightEndpoint_mem_right
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) :
    commonRightEndpoint K e f m ∈ f.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).2)).2).1

private theorem commonRightEndpoint_mem_middle
    (e f : K.edgeSet) (m : K.lineGraph.commonNeighbors e f) :
    commonRightEndpoint K e f m ∈ m.1.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp
      (((SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mp m.2).2)).2).2

private theorem commonEndpoints_ne
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (m : K.lineGraph.commonNeighbors e f) :
    commonLeftEndpoint K e f m ≠ commonRightEndpoint K e f m := by
  intro h
  have hleft : commonLeftEndpoint K e f m ∈ e.1.toFinset :=
    Sym2.mem_toFinset.mpr (commonLeftEndpoint_mem_left K e f m)
  have hright : commonLeftEndpoint K e f m ∈ f.1.toFinset := by
    rw [h]
    exact Sym2.mem_toFinset.mpr (commonRightEndpoint_mem_right K e f m)
  exact (Finset.disjoint_left.mp hdisjoint) hleft hright

private theorem commonMiddle_eq
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (m : K.lineGraph.commonNeighbors e f) :
    m.1.1 = s(commonLeftEndpoint K e f m,
      commonRightEndpoint K e f m) := by
  apply Sym2.eq_of_ne_mem (commonEndpoints_ne K e f hdisjoint m)
  · exact commonLeftEndpoint_mem_middle K e f m
  · exact commonRightEndpoint_mem_middle K e f m
  · exact Sym2.mem_mk_left _ _
  · exact Sym2.mem_mk_right _ _

private theorem commonEndpoints_adj
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (m : K.lineGraph.commonNeighbors e f) :
    K.Adj (commonLeftEndpoint K e f m)
      (commonRightEndpoint K e f m) := by
  rw [← K.mem_edgeSet, ← commonMiddle_eq K e f hdisjoint m]
  exact m.1.2

private noncomputable def commonToCross
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (m : K.lineGraph.commonNeighbors e f) : AdjacentCrossPair K e f :=
  ⟨(⟨commonLeftEndpoint K e f m, commonLeftEndpoint_mem_left K e f m⟩,
      ⟨commonRightEndpoint K e f m, commonRightEndpoint_mem_right K e f m⟩),
    commonEndpoints_adj K e f hdisjoint m⟩

private theorem right_not_mem_left
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (_a : EdgeEndpoint K e) (b : EdgeEndpoint K f) : b.1 ∉ e.1 := by
  intro hb
  exact (Finset.disjoint_left.mp hdisjoint)
    (Sym2.mem_toFinset.mpr hb) (Sym2.mem_toFinset.mpr b.2)

private theorem left_not_mem_right
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (a : EdgeEndpoint K e) (_b : EdgeEndpoint K f) : a.1 ∉ f.1 := by
  intro ha
  exact (Finset.disjoint_left.mp hdisjoint)
    (Sym2.mem_toFinset.mpr a.2) (Sym2.mem_toFinset.mpr ha)

private noncomputable def crossToCommon
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (p : AdjacentCrossPair K e f) : K.lineGraph.commonNeighbors e f := by
  let middle : K.edgeSet := ⟨s(p.1.1.1, p.1.2.1), p.2⟩
  refine ⟨middle,
    (SimpleGraph.mem_commonNeighbors (G := K.lineGraph)).mpr ⟨?_, ?_⟩⟩
  · apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨p.1.1.1, p.1.1.2, Sym2.mem_mk_left _ _⟩⟩
    intro heq
    apply right_not_mem_left K e f hdisjoint p.1.1 p.1.2
    exact Eq.mp
      (congrArg (fun t : Sym2 V => p.1.2.1 ∈ t)
        (congrArg Subtype.val heq).symm)
      (Sym2.mem_mk_right _ _)
  · apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨p.1.2.1, p.1.2.2, Sym2.mem_mk_right _ _⟩⟩
    intro heq
    apply left_not_mem_right K e f hdisjoint p.1.1 p.1.2
    exact Eq.mp
      (congrArg (fun t : Sym2 V => p.1.1.1 ∈ t)
        (congrArg Subtype.val heq).symm)
      (Sym2.mem_mk_left _ _)

private theorem eq_left_endpoint_of_mem_cross
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (a : EdgeEndpoint K e) (b : EdgeEndpoint K f) {x : V}
    (hxe : x ∈ e.1) (hcross : x ∈ s(a.1, b.1)) : x = a.1 := by
  rcases (Sym2.mem_iff.mp hcross) with h | h
  · exact h
  · exfalso
    apply right_not_mem_left K e f hdisjoint a b
    simpa only [h] using hxe

private theorem eq_right_endpoint_of_mem_cross
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset)
    (a : EdgeEndpoint K e) (b : EdgeEndpoint K f) {x : V}
    (hxf : x ∈ f.1) (hcross : x ∈ s(a.1, b.1)) : x = b.1 := by
  rcases (Sym2.mem_iff.mp hcross) with h | h
  · exfalso
    apply left_not_mem_right K e f hdisjoint a b
    simpa only [h] using hxf
  · exact h

/-- For two endpoint-disjoint edges of an arbitrary finite graph, common
neighbours in the line graph are naturally the adjacent cross pairs. -/
noncomputable def commonNeighborsEquivAdjacentCrossPairs
    (e f : K.edgeSet)
    (hdisjoint : Disjoint e.1.toFinset f.1.toFinset) :
    K.lineGraph.commonNeighbors e f ≃ AdjacentCrossPair K e f where
  toFun := commonToCross K e f hdisjoint
  invFun := crossToCommon K e f hdisjoint
  left_inv := by
    intro m
    apply Subtype.ext
    apply Subtype.ext
    exact (commonMiddle_eq K e f hdisjoint m).symm
  right_inv := by
    intro p
    apply Subtype.ext
    apply Prod.ext
    · apply Subtype.ext
      apply eq_left_endpoint_of_mem_cross K e f hdisjoint p.1.1 p.1.2
      · exact commonLeftEndpoint_mem_left K e f
          (crossToCommon K e f hdisjoint p)
      · exact commonLeftEndpoint_mem_middle K e f
          (crossToCommon K e f hdisjoint p)
    · apply Subtype.ext
      apply eq_right_endpoint_of_mem_cross K e f hdisjoint p.1.1 p.1.2
      · exact commonRightEndpoint_mem_right K e f
          (crossToCommon K e f hdisjoint p)
      · exact commonRightEndpoint_mem_middle K e f
          (crossToCommon K e f hdisjoint p)

/-- Every actual edge has exactly two endpoints. -/
theorem card_edgeEndpoint (e : K.edgeSet) :
    Fintype.card (EdgeEndpoint K e) = 2 := by
  classical
  calc
    Fintype.card (EdgeEndpoint K e) = e.1.toFinset.card := by
      simpa only [EdgeEndpoint, Sym2.mem_toFinset] using
        (Fintype.card_coe e.1.toFinset)
    _ = 2 := Sym2.card_toFinset_of_not_isDiag e.1
      (K.not_isDiag_of_mem_edgeSet e.2)

/-- Distinct, nonadjacent line vertices have disjoint endpoint sets. -/
theorem endpointFinsets_disjoint_of_ne_of_not_adj
    (e f : K.edgeSet) (hne : e ≠ f) (hnadj : ¬K.lineGraph.Adj e f) :
    Disjoint e.1.toFinset f.1.toFinset := by
  rw [Finset.disjoint_left]
  intro x hxe hxf
  apply hnadj
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  exact ⟨hne, ⟨x, Sym2.mem_toFinset.mp hxe, Sym2.mem_toFinset.mp hxf⟩⟩

/-- Exactly four common line neighbours means that all four cross pairs of
endpoints are edges. -/
theorem card_commonNeighbors_eq_four_iff_all_cross_adj
    (e f : K.edgeSet) (hne : e ≠ f) (hnadj : ¬K.lineGraph.Adj e f) :
    Fintype.card (K.lineGraph.commonNeighbors e f) = 4 ↔
      ∀ a : EdgeEndpoint K e, ∀ b : EdgeEndpoint K f, K.Adj a.1 b.1 := by
  classical
  let hdisjoint := endpointFinsets_disjoint_of_ne_of_not_adj K e f hne hnadj
  have hcardEquiv :
      Fintype.card (K.lineGraph.commonNeighbors e f) =
        Fintype.card (AdjacentCrossPair K e f) :=
    Fintype.card_congr
      (commonNeighborsEquivAdjacentCrossPairs K e f hdisjoint)
  have hambient : Fintype.card (EdgeEndpoint K e × EdgeEndpoint K f) = 4 := by
    simp [card_edgeEndpoint K]
  constructor
  · intro hfour a b
    have hsubtype : Fintype.card (AdjacentCrossPair K e f) = 4 := by
      rw [← hcardEquiv]
      exact hfour
    have hcardSame :
        Fintype.card (AdjacentCrossPair K e f) =
          Fintype.card (EdgeEndpoint K e × EdgeEndpoint K f) := by
      omega
    have hsurjective : Function.Surjective
        (Subtype.val : AdjacentCrossPair K e f →
          EdgeEndpoint K e × EdgeEndpoint K f) :=
      ((Fintype.bijective_iff_injective_and_card Subtype.val).mpr
        ⟨Subtype.val_injective, hcardSame⟩).2
    obtain ⟨p, hp⟩ := hsurjective (a, b)
    simpa only [hp] using p.2
  · intro hall
    rw [hcardEquiv]
    let allCrossEquiv : AdjacentCrossPair K e f ≃
        EdgeEndpoint K e × EdgeEndpoint K f :=
      { toFun := Subtype.val
        invFun := fun p => ⟨p, hall p.1 p.2⟩
        left_inv := fun _ => Subtype.ext rfl
        right_inv := fun _ => rfl }
    exact (Fintype.card_congr allCrossEquiv).trans hambient

end GenericLineGraph

/-! ## The four-common-neighbour relation on `L²(G)` -/

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

/-- The exact number of common neighbours of two vertices of `L²(G)`. -/
def commonNeighborCount (y z : LineTwoVertex G) : Nat :=
  Fintype.card (G.lineGraph.lineGraph.commonNeighbors y z)

/-- The graph-theoretic relation `D`: distinct, nonadjacent `L²(G)`
vertices with exactly four common `L²(G)` neighbours. -/
def FourCommonNeighbor (y z : LineTwoVertex G) : Prop :=
  y ≠ z ∧ ¬G.lineGraph.lineGraph.Adj y z ∧
    commonNeighborCount G y z = 4

/-- The root centre of a second-line vertex belongs to every one of its two
constituent root edges. -/
theorem center_mem_constituent
    (y : LineTwoVertex G) {e : G.edgeSet} (he : e ∈ y.1) :
    center G y ∈ e.1 := by
  have he' : e ∈ s(y.1.out.1, y.1.out.2) := by
    exact Eq.mpr
      (congrArg (fun p : Sym2 G.edgeSet => e ∈ p) y.1.out_eq) he
  rcases (Sym2.mem_iff.mp he') with h | h
  · rw [h]
    exact center_mem_out_fst G y
  · rw [h]
    exact center_mem_out_snd G y

private theorem constituent_ne_of_disjoint
    {y z : LineTwoVertex G}
    (hdisjoint : Disjoint y.1.toFinset z.1.toFinset)
    {e f : G.edgeSet} (he : e ∈ y.1) (hf : f ∈ z.1) : e ≠ f := by
  intro h
  exact (Finset.disjoint_left.mp hdisjoint)
    (Sym2.mem_toFinset.mpr he)
    (Sym2.mem_toFinset.mpr (h ▸ hf))

/-- Equal root centres make every cross pair of constituent root edges
adjacent in `L(G)`, provided the two wedges are endpoint-disjoint in `L(G)`. -/
theorem all_cross_adj_of_same_center
    {y z : LineTwoVertex G}
    (hdisjoint : Disjoint y.1.toFinset z.1.toFinset)
    (hcenter : center G y = center G z)
    (a : GenericLineGraph.EdgeEndpoint G.lineGraph y)
    (b : GenericLineGraph.EdgeEndpoint G.lineGraph z) :
    G.lineGraph.Adj a.1 b.1 := by
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  refine ⟨constituent_ne_of_disjoint G hdisjoint a.2 b.2, ?_⟩
  refine ⟨center G y, center_mem_constituent G y a.2, ?_⟩
  rw [hcenter]
  exact center_mem_constituent G z b.2

/-- A common line neighbour of the two legs of a root wedge either passes
through the wedge centre or is the edge joining the two outer endpoints. -/
private theorem commonLineNeighbor_center_or_outerPair
    (w : RootWedge G) (middle : G.edgeSet)
    (hsource : G.lineGraph.Adj w.source middle)
    (htarget : G.lineGraph.Adj middle w.target) :
    w.center ∈ middle.1 ∨
      middle.1 = s(w.sourceOuter, w.targetOuter) := by
  by_cases hcenter : w.center ∈ middle.1
  · exact Or.inl hcenter
  · right
    obtain ⟨a, haSource, haMiddle⟩ :=
      (SimpleGraph.lineGraph_adj_iff_exists.mp hsource).2
    obtain ⟨b, hbMiddle, hbTarget⟩ :=
      (SimpleGraph.lineGraph_adj_iff_exists.mp htarget).2
    have haNeCenter : a ≠ w.center := by
      intro ha
      apply hcenter
      simpa only [ha] using haMiddle
    have hbNeCenter : b ≠ w.center := by
      intro hb
      apply hcenter
      simpa only [hb] using hbMiddle
    have haOuter : a = w.sourceOuter := by
      rw [w.source_eq, Sym2.mem_iff] at haSource
      rcases haSource with ha | ha
      · exact (haNeCenter ha).elim
      · exact ha
    have hbOuter : b = w.targetOuter := by
      rw [w.target_eq, Sym2.mem_iff] at hbTarget
      rcases hbTarget with hb | hb
      · exact (hbNeCenter hb).elim
      · exact hb
    apply Sym2.eq_of_ne_mem w.sourceOuter_ne_targetOuter
    · simpa only [haOuter] using haMiddle
    · simpa only [hbOuter] using hbMiddle
    · exact Sym2.mem_mk_left _ _
    · exact Sym2.mem_mk_right _ _

/-- An edge through a wedge centre which is adjacent to the outer-pair edge
must be one of the two wedge legs. -/
private theorem eq_source_or_target_of_center_mem_of_adj_outerPair
    (w : RootWedge G) {through outerPair : G.edgeSet}
    (hcenter : w.center ∈ through.1)
    (houter : outerPair.1 = s(w.sourceOuter, w.targetOuter))
    (hadj : G.lineGraph.Adj through outerPair) :
    through = w.source ∨ through = w.target := by
  obtain ⟨x, hxThrough, hxOuter⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  rw [houter, Sym2.mem_iff] at hxOuter
  rcases hxOuter with hx | hx
  · left
    apply Subtype.ext
    apply Sym2.eq_of_ne_mem w.center_ne_sourceOuter
    · exact hcenter
    · simpa only [hx] using hxThrough
    · exact w.center_mem_source
    · exact w.sourceOuter_mem_source
  · right
    apply Subtype.ext
    apply Sym2.eq_of_ne_mem w.center_ne_targetOuter
    · exact hcenter
    · simpa only [hx] using hxThrough
    · exact w.center_mem_target
    · exact w.targetOuter_mem_target

/-- If all four cross pairs of two disjoint `L(G)` edges are adjacent in
`L(G)`, their represented root wedges have the same centre. -/
theorem center_eq_of_all_cross_adj
    {y z : LineTwoVertex G}
    (hdisjoint : Disjoint y.1.toFinset z.1.toFinset)
    (hall : ∀ a : GenericLineGraph.EdgeEndpoint G.lineGraph y,
      ∀ b : GenericLineGraph.EdgeEndpoint G.lineGraph z,
        G.lineGraph.Adj a.1 b.1) :
    center G y = center G z := by
  let wy := orientedRootWedge G y
  let wz := orientedRootWedge G z
  have hys : wy.source ∈ y.1 := by
    rw [← orientedRootWedge_pair G y]
    exact Sym2.mem_mk_left _ _
  have hyt : wy.target ∈ y.1 := by
    rw [← orientedRootWedge_pair G y]
    exact Sym2.mem_mk_right _ _
  have hzs : wz.source ∈ z.1 := by
    rw [← orientedRootWedge_pair G z]
    exact Sym2.mem_mk_left _ _
  have hzt : wz.target ∈ z.1 := by
    rw [← orientedRootWedge_pair G z]
    exact Sym2.mem_mk_right _ _
  have hss : G.lineGraph.Adj wy.source wz.source :=
    hall ⟨wy.source, hys⟩ ⟨wz.source, hzs⟩
  have hts : G.lineGraph.Adj wy.target wz.source :=
    hall ⟨wy.target, hyt⟩ ⟨wz.source, hzs⟩
  have hst : G.lineGraph.Adj wy.source wz.target :=
    hall ⟨wy.source, hys⟩ ⟨wz.target, hzt⟩
  have htt : G.lineGraph.Adj wy.target wz.target :=
    hall ⟨wy.target, hyt⟩ ⟨wz.target, hzt⟩
  have hsClass := commonLineNeighbor_center_or_outerPair G wy wz.source
    hss hts.symm
  have htClass := commonLineNeighbor_center_or_outerPair G wy wz.target
    hst htt.symm
  change wy.center = wz.center
  rcases hsClass with hsCenter | hsOuter
  · rcases htClass with htCenter | htOuter
    · exact wz.center_eq_of_mem_source_of_mem_target
        hsCenter htCenter
    · rcases eq_source_or_target_of_center_mem_of_adj_outerPair
          G wy hsCenter htOuter wz.adjacent with heq | heq
      · exact (constituent_ne_of_disjoint G hdisjoint hys hzs
          heq.symm).elim
      · exact (constituent_ne_of_disjoint G hdisjoint hyt hzs
          heq.symm).elim
  · rcases htClass with htCenter | htOuter
    · rcases eq_source_or_target_of_center_mem_of_adj_outerPair
          G wy htCenter hsOuter wz.adjacent.symm with heq | heq
      · exact (constituent_ne_of_disjoint G hdisjoint hys hzt
          heq.symm).elim
      · exact (constituent_ne_of_disjoint G hdisjoint hyt hzt
          heq.symm).elim
    · have heq : wz.source = wz.target := by
        apply Subtype.ext
        exact hsOuter.trans htOuter.symm
      exact (wz.adjacent.ne heq).elim

/-- **Exact four-neighbour characterization.**  The `D` relation on
`L²(G)` is precisely disjointness of the represented `L(G)` edges together
with equality of their root centres. -/
theorem fourCommonNeighbor_iff_disjoint_and_same_center
    (y z : LineTwoVertex G) :
    FourCommonNeighbor G y z ↔
      Disjoint y.1.toFinset z.1.toFinset ∧ center G y = center G z := by
  constructor
  · rintro ⟨hne, hnadj, hfour⟩
    let hdisjoint :=
      GenericLineGraph.endpointFinsets_disjoint_of_ne_of_not_adj
        G.lineGraph y z hne hnadj
    refine ⟨hdisjoint, center_eq_of_all_cross_adj G hdisjoint ?_⟩
    exact (GenericLineGraph.card_commonNeighbors_eq_four_iff_all_cross_adj
      G.lineGraph y z hne hnadj).mp hfour
  · rintro ⟨hdisjoint, hcenter⟩
    have hne : y ≠ z := by
      intro h
      subst z
      have hy : y.1.out.1 ∈ y.1.toFinset :=
        Sym2.mem_toFinset.mpr (Sym2.out_fst_mem y.1)
      exact (Finset.disjoint_left.mp hdisjoint) hy hy
    have hnadj : ¬G.lineGraph.lineGraph.Adj y z := by
      intro hadj
      obtain ⟨e, hey, hez⟩ :=
        (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
      exact (Finset.disjoint_left.mp hdisjoint)
        (Sym2.mem_toFinset.mpr hey) (Sym2.mem_toFinset.mpr hez)
    refine ⟨hne, hnadj, ?_⟩
    apply (GenericLineGraph.card_commonNeighbors_eq_four_iff_all_cross_adj
      G.lineGraph y z hne hnadj).mpr
    exact all_cross_adj_of_same_center G hdisjoint hcenter

/-! ## The Kneser graph inside a centre fibre -/

/-- The centre-fibre incidence pair, converted from a non-diagonal `Sym2`
to the corresponding two-element finset. -/
noncomputable def centerFiberKneserPair
    (u : X) (y : centerFiber G u) :
    KneserPairs.Pair (IncidentEdge G u) := by
  let p := centerFiberToIncidentPair G u y
  exact ⟨p.1.toFinset,
    Sym2.card_toFinset_of_not_isDiag p.1 p.2⟩

private theorem centerFiberToIncidentPair_map_val
    (u : X) (y : centerFiber G u) :
    (centerFiberToIncidentPair G u y).1.map Subtype.val = y.1.1 := by
  change ((y.1.1.attachWith _).map Subtype.val) = y.1.1
  exact Sym2.attachWith_map_subtypeVal _

/-- Membership in the Kneser pair is exactly membership among the two root
edges represented by the second-line vertex. -/
theorem mem_centerFiberKneserPair_iff
    (u : X) (y : centerFiber G u) (e : IncidentEdge G u) :
    e ∈ (centerFiberKneserPair G u y).1 ↔ e.1 ∈ y.1.1 := by
  change e ∈ (centerFiberToIncidentPair G u y).1.toFinset ↔ _
  rw [Sym2.mem_toFinset]
  constructor
  · intro he
    have hmap : e.1 ∈
        (centerFiberToIncidentPair G u y).1.map Subtype.val :=
      Sym2.mem_map.mpr ⟨e, he, rfl⟩
    rwa [centerFiberToIncidentPair_map_val G u y] at hmap
  · intro he
    have hmap : e.1 ∈
        (centerFiberToIncidentPair G u y).1.map Subtype.val := by
      rwa [centerFiberToIncidentPair_map_val G u y]
    obtain ⟨e', he', heq⟩ := Sym2.mem_map.mp hmap
    have : e' = e := Subtype.ext heq
    simpa only [this] using he'

/-- Kneser disjointness of two fibre images is literal disjointness of the
two constituent-root-edge finsets. -/
theorem centerFiberKneserPair_disjoint_iff
    (u : X) (y z : centerFiber G u) :
    Disjoint (centerFiberKneserPair G u y).1
        (centerFiberKneserPair G u z).1 ↔
      Disjoint y.1.1.toFinset z.1.1.toFinset := by
  constructor
  · intro hpair
    rw [Finset.disjoint_left]
    intro e hey hez
    have hue : u ∈ e.1 := by
      have hcenter := center_mem_constituent G y.1
        (Sym2.mem_toFinset.mp hey)
      rwa [y.2] at hcenter
    let e' : IncidentEdge G u := ⟨e, hue⟩
    apply (Finset.disjoint_left.mp hpair)
      ((mem_centerFiberKneserPair_iff G u y e').mpr
        (Sym2.mem_toFinset.mp hey))
      ((mem_centerFiberKneserPair_iff G u z e').mpr
        (Sym2.mem_toFinset.mp hez))
  · intro hroot
    rw [Finset.disjoint_left]
    intro e hey hez
    apply (Finset.disjoint_left.mp hroot)
      (Sym2.mem_toFinset.mpr
        ((mem_centerFiberKneserPair_iff G u y e).mp hey))
      (Sym2.mem_toFinset.mpr
        ((mem_centerFiberKneserPair_iff G u z e).mp hez))

/-- The fibre-to-Kneser-pair map is injective. -/
theorem centerFiberKneserPair_injective (u : X) :
    Function.Injective (centerFiberKneserPair G u) := by
  intro y z heq
  apply Subtype.ext
  apply Subtype.ext
  apply Sym2.eq_of_ne_mem
      (by
        intro h
        apply G.lineGraph.not_isDiag_of_mem_edgeSet y.1.2
        rw [← y.1.1.out_eq, Sym2.mk_isDiag_iff]
        exact h)
  · exact Sym2.out_fst_mem y.1.1
  · exact Sym2.out_snd_mem y.1.1
  · have hue : u ∈ (y.1.1.out.1 : G.edgeSet).1 := by
      have hcenter := center_mem_constituent G y.1
        (Sym2.out_fst_mem y.1.1)
      rwa [y.2] at hcenter
    let e : IncidentEdge G u := ⟨y.1.1.out.1, hue⟩
    apply (mem_centerFiberKneserPair_iff G u z e).mp
    rw [← heq]
    apply (mem_centerFiberKneserPair_iff G u y e).mpr
    exact Sym2.out_fst_mem y.1.1
  · have hue : u ∈ (y.1.1.out.2 : G.edgeSet).1 := by
      have hcenter := center_mem_constituent G y.1
        (Sym2.out_snd_mem y.1.1)
      rwa [y.2] at hcenter
    let e : IncidentEdge G u := ⟨y.1.1.out.2, hue⟩
    apply (mem_centerFiberKneserPair_iff G u z e).mp
    rw [← heq]
    apply (mem_centerFiberKneserPair_iff G u y e).mpr
    exact Sym2.out_snd_mem y.1.1

private def incidentEdgeEquivIncidenceSet (u : X) :
    IncidentEdge G u ≃ G.incidenceSet u where
  toFun e := ⟨e.1.1, e.1.2, e.2⟩
  invFun e := ⟨⟨e.1, e.2.1⟩, e.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The carrier of the Kneser graph over `u` has cardinality `degree(u)`. -/
theorem card_incidentEdge (u : X) :
    Fintype.card (IncidentEdge G u) = G.degree u := by
  calc
    Fintype.card (IncidentEdge G u) =
        Fintype.card (G.incidenceSet u) :=
      Fintype.card_congr (incidentEdgeEquivIncidenceSet G u)
    _ = G.degree u := G.card_incidenceSet_eq_degree u

/-- Number of two-subsets of a finite carrier, for the concrete
`KneserPairs.Pair` representation. -/
theorem card_kneserPairs (A : Type*) [Fintype A] [DecidableEq A] :
    Fintype.card (KneserPairs.Pair A) =
      (Fintype.card A).choose 2 := by
  classical
  let carrier : Finset (Finset A) :=
    (Finset.univ : Finset A).powersetCard 2
  let pairEquiv : KneserPairs.Pair A ≃ carrier :=
    { toFun := fun p => ⟨p.1, Finset.mem_powersetCard.mpr
        ⟨Finset.subset_univ _, p.2⟩⟩
      invFun := fun p => ⟨p.1, (Finset.mem_powersetCard.mp p.2).2⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  calc
    Fintype.card (KneserPairs.Pair A) = Fintype.card carrier :=
      Fintype.card_congr pairEquiv
    _ = carrier.card := Fintype.card_coe _
    _ = (Fintype.card A).choose 2 := by
      simp [carrier, Finset.card_powersetCard]

/-- Every Kneser pair of root edges incident to `u` is represented by a
unique vertex in the centre fibre over `u`. -/
theorem centerFiberKneserPair_surjective (u : X) :
    Function.Surjective (centerFiberKneserPair G u) := by
  intro C
  obtain ⟨a, b, hab, hC⟩ := Finset.card_eq_two.mp C.2
  let p : IncidentEdgeTwoSubset G u := ⟨s(a, b), by
    rw [Sym2.mk_isDiag_iff]
    exact hab⟩
  let y : centerFiber G u :=
    (centerFiberEquivIncidentEdgeTwoSubset G u).symm p
  refine ⟨y, ?_⟩
  apply Subtype.ext
  change (centerFiberToIncidentPair G u y).1.toFinset = C.1
  have hp : centerFiberToIncidentPair G u y = p :=
    (centerFiberEquivIncidentEdgeTwoSubset G u).apply_symm_apply p
  rw [hp]
  change s(a, b).toFinset = C.1
  rw [Sym2.toFinset_mk_eq, hC]

/-- On a fixed centre fibre, `D` is exactly Kneser adjacency (disjointness
of the corresponding incident-edge pairs). -/
theorem centerFiber_fourCommonNeighbor_iff_kneser_disjoint
    (u : X) (y z : centerFiber G u) :
    FourCommonNeighbor G y.1 z.1 ↔
      Disjoint (centerFiberKneserPair G u y).1
        (centerFiberKneserPair G u z).1 := by
  rw [fourCommonNeighbor_iff_disjoint_and_same_center,
    centerFiberKneserPair_disjoint_iff]
  exact and_iff_left (y.2.trans z.2.symm)

/-- The relation `I ∪ D ∪ D²`. -/
def ReflexiveSquare (y z : LineTwoVertex G) : Prop :=
  y = z ∨ FourCommonNeighbor G y z ∨
    ∃ w : LineTwoVertex G,
      FourCommonNeighbor G y w ∧ FourCommonNeighbor G w z

/-- The four-common-neighbour relation is symmetric. -/
theorem fourCommonNeighbor_symm {y z : LineTwoVertex G}
    (h : FourCommonNeighbor G y z) : FourCommonNeighbor G z y := by
  rw [fourCommonNeighbor_iff_disjoint_and_same_center G y z] at h
  rw [fourCommonNeighbor_iff_disjoint_and_same_center G z y]
  exact ⟨h.1.symm, h.2.symm⟩

/-- At a root vertex of degree at least five, every two vertices in its
centre fibre are equal, `D`-related, or joined by two `D` steps.  This is the
precise diameter-at-most-two statement. -/
theorem centerFiber_reflexiveSquare
    (u : X) (hdegree : 5 ≤ G.degree u)
    (y z : centerFiber G u) : ReflexiveSquare G y.1 z.1 := by
  have hcarrier : 5 ≤ Fintype.card (IncidentEdge G u) := by
    rwa [card_incidentEdge G u]
  let A := centerFiberKneserPair G u y
  let B := centerFiberKneserPair G u z
  rcases KneserPairs.eq_or_disjoint_or_exists_pair_disjoint_from_both
      hcarrier A B with hEq | hDisjoint | ⟨C, hAC, hBC⟩
  · left
    exact congrArg Subtype.val
      (centerFiberKneserPair_injective G u hEq)
  · right
    left
    apply (centerFiber_fourCommonNeighbor_iff_kneser_disjoint G u y z).mpr
    exact hDisjoint
  · obtain ⟨w, hw⟩ := centerFiberKneserPair_surjective G u C
    right
    right
    refine ⟨w.1, ?_, ?_⟩
    · apply (centerFiber_fourCommonNeighbor_iff_kneser_disjoint
        G u y w).mpr
      simpa only [A, hw] using hAC
    · apply (centerFiber_fourCommonNeighbor_iff_kneser_disjoint
        G u w z).mpr
      simpa only [B, hw] using hBC.symm

/-- `I ∪ D ∪ D²` never crosses root-centre fibres. -/
theorem center_eq_of_reflexiveSquare
    {y z : LineTwoVertex G} (h : ReflexiveSquare G y z) :
    center G y = center G z := by
  rcases h with rfl | hD | ⟨w, hyw, hwz⟩
  · rfl
  · exact
      (fourCommonNeighbor_iff_disjoint_and_same_center G y z).mp hD |>.2
  · exact
      ((fourCommonNeighbor_iff_disjoint_and_same_center G y w).mp hyw).2.trans
        ((fourCommonNeighbor_iff_disjoint_and_same_center G w z).mp hwz).2

/-- If every root degree is at least five, the connected components of
`I ∪ D ∪ D²` are exactly the root-centre fibres. -/
theorem reflexiveSquare_iff_same_center
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (y z : LineTwoVertex G) :
    ReflexiveSquare G y z ↔ center G y = center G z := by
  constructor
  · exact center_eq_of_reflexiveSquare G
  · intro hcenter
    let u := center G y
    let y' : centerFiber G u := ⟨y, rfl⟩
    let z' : centerFiber G u := ⟨z, hcenter.symm⟩
    exact centerFiber_reflexiveSquare G u (hdegree u) y' z'

end ILGTower.KneserCenterRelation
