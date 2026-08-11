import ILGProof.BackwardTransfer.LineSignatureTransport
import ILGProof.BackwardTransfer.GraphConnectivityTools
import ILGProof.BackwardTransfer.RootWedge
import ILGProof.PairRefinement.SmallDegreeClassifications

/-!
# Root configurations behind the exceptional local-signature collision

The sole collision in equation (A.3) exchanges a pendant edge of endpoint
degrees `(1,3)` with a triangular edge of endpoint degrees `(2,2)`.  This
file isolates the elementary root-graph facts used to propagate and exhaust
those configurations.  No stable-color argument occurs here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- At an endpoint of an edge, degree is excess degree plus one. -/
theorem degree_eq_endpointExcess_add_one_of_adj
    {u v : X} (huv : G.Adj u v) :
    G.degree u = endpointExcess G u + 1 := by
  unfold endpointExcess
  have hpositive : 0 < G.degree u :=
    (G.degree_pos_iff_exists_adj u).2 ⟨v, huv⟩
  omega

/-- The line degree of a root edge is the sum of its two endpoint excess
degrees.  This cardinal form is convenient when exhausting the two wings of
an exceptional edge. -/
theorem lineGraph_neighborFinset_card_mk_eq_excess_add
    {u v : X} (huv : G.Adj u v) :
    (G.lineGraph.neighborFinset (⟨s(u, v), huv⟩ : G.edgeSet)).card =
      endpointExcess G u + endpointExcess G v := by
  have hsignature := congrArg Multiset.card
    (lineLocalDegreeMultiset_mk_eq_localSignature G huv)
  have hleft := rootCommonNeighborCount_le_endpointExcess_left G huv
  have hright := rootCommonNeighborCount_le_endpointExcess_right G huv
  unfold lineLocalDegreeMultiset at hsignature
  rw [localSignature, Multiset.card_add, localWing_card hleft,
    localWing_card hright] at hsignature
  simpa using hsignature

/-- The exceptional parameter triple `(0,2,0)` is exactly a `(1,3)`
endpoint-degree pair, up to orientation, with no common root neighbor. -/
theorem endpointDegrees_of_rootEdgeLocalParameters_eq_zero_two
    {u v : X} (huv : G.Adj u v)
    (hparameters : rootEdgeLocalParameters G u v = (0, 2, 0)) :
    ((G.degree u = 1 ∧ G.degree v = 3) ∨
      (G.degree u = 3 ∧ G.degree v = 1)) ∧
      rootCommonNeighborCount G u v = 0 := by
  have hu := degree_eq_endpointExcess_add_one_of_adj G huv
  have hv := degree_eq_endpointExcess_add_one_of_adj G huv.symm
  unfold rootEdgeLocalParameters at hparameters
  simp only [Prod.mk.injEq] at hparameters
  rcases hparameters with ⟨hmin, hmax, hcommon⟩
  constructor
  · rcases le_total (endpointExcess G u) (endpointExcess G v) with hle | hle
    · rw [Nat.min_eq_left hle] at hmin
      rw [Nat.max_eq_right hle] at hmax
      left
      omega
    · rw [Nat.min_eq_right hle] at hmin
      rw [Nat.max_eq_left hle] at hmax
      right
      omega
  · exact hcommon

/-- The exceptional parameter triple `(1,1,1)` has two degree-two
endpoints and one common root neighbor. -/
theorem endpointDegrees_of_rootEdgeLocalParameters_eq_one_one
    {u v : X} (huv : G.Adj u v)
    (hparameters : rootEdgeLocalParameters G u v = (1, 1, 1)) :
    G.degree u = 2 ∧ G.degree v = 2 ∧
      rootCommonNeighborCount G u v = 1 := by
  have hu := degree_eq_endpointExcess_add_one_of_adj G huv
  have hv := degree_eq_endpointExcess_add_one_of_adj G huv.symm
  unfold rootEdgeLocalParameters at hparameters
  simp only [Prod.mk.injEq] at hparameters
  rcases hparameters with ⟨hmin, hmax, hcommon⟩
  have hleUV := min_le_left (endpointExcess G u) (endpointExcess G v)
  have hleVU := min_le_right (endpointExcess G u) (endpointExcess G v)
  have huMax := le_max_left (endpointExcess G u) (endpointExcess G v)
  have hvMax := le_max_right (endpointExcess G u) (endpointExcess G v)
  constructor
  · omega
  constructor
  · omega
  · exact hcommon

/-- A named pendant realization of the `(0,2,0)` parameter triple. -/
structure ExceptionalPendantEdge where
  pendant : X
  center : X
  adjacent : G.Adj pendant center
  pendantDegree : G.degree pendant = 1
  centerDegree : G.degree center = 3
  commonCount : rootCommonNeighborCount G pendant center = 0

/-- A named triangular realization of the `(1,1,1)` parameter triple. -/
structure ExceptionalTriangleEdge where
  left : X
  right : X
  third : X
  leftRight : G.Adj left right
  leftThird : G.Adj left third
  rightThird : G.Adj right third
  leftDegree : G.degree left = 2
  rightDegree : G.degree right = 2

/-- Orient an exceptional pendant parameter triple. -/
theorem exists_exceptionalPendantEdge_of_parameters
    {u v : X} (huv : G.Adj u v)
    (hparameters : rootEdgeLocalParameters G u v = (0, 2, 0)) :
    ∃ E : ExceptionalPendantEdge G,
      s(E.pendant, E.center) = s(u, v) := by
  obtain ⟨hdegrees, hcommon⟩ :=
    endpointDegrees_of_rootEdgeLocalParameters_eq_zero_two G huv hparameters
  rcases hdegrees with hdegrees | hdegrees
  · exact ⟨⟨u, v, huv, hdegrees.1, hdegrees.2, hcommon⟩, rfl⟩
  · refine ⟨⟨v, u, huv.symm, hdegrees.2, hdegrees.1, ?_⟩, ?_⟩
    · simpa [rootCommonNeighborCount_comm G] using hcommon
    · exact Sym2.eq_swap

/-- Complete an exceptional triangle edge by choosing its unique common
neighbor. -/
theorem exists_exceptionalTriangleEdge_of_parameters
    {u v : X} (huv : G.Adj u v)
    (hparameters : rootEdgeLocalParameters G u v = (1, 1, 1)) :
    ∃ E : ExceptionalTriangleEdge G,
      E.left = u ∧ E.right = v := by
  obtain ⟨hu, hv, hcommon⟩ :=
    endpointDegrees_of_rootEdgeLocalParameters_eq_one_one G huv hparameters
  unfold rootCommonNeighborCount at hcommon
  have hnonempty : (G.neighborFinset u ∩ G.neighborFinset v).Nonempty := by
    rw [Finset.nonempty_iff_ne_empty]
    intro hempty
    rw [hempty] at hcommon
    simp at hcommon
  obtain ⟨w, hw⟩ := hnonempty
  rw [Finset.mem_inter] at hw
  have huw := (SimpleGraph.mem_neighborFinset G u w).1 hw.1
  have hvw := (SimpleGraph.mem_neighborFinset G v w).1 hw.2
  exact ⟨⟨u, v, w, huv, huw, hvw, hu, hv⟩, rfl, rfl⟩

namespace ExceptionalPendantEdge

/-- The distinguished pendant edge. -/
def edge (E : ExceptionalPendantEdge G) : G.edgeSet :=
  ⟨s(E.pendant, E.center), E.adjacent⟩

/-- One of the other edges at the degree-three center. -/
def centerEdge (E : ExceptionalPendantEdge G) (a : X)
    (hca : G.Adj E.center a) : G.edgeSet :=
  ⟨s(E.center, a), hca⟩

/-- The degree-one endpoint has only the center as a neighbor. -/
theorem neighborFinset_pendant (E : ExceptionalPendantEdge G) :
    G.neighborFinset E.pendant = {E.center} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G E.pendant
  · intro x hx
    simp only [Finset.mem_singleton] at hx
    subst x
    exact (SimpleGraph.mem_neighborFinset G E.pendant E.center).2 E.adjacent
  · simp [E.pendantDegree]

/-- The two remaining neighbors of the degree-three center can be named
distinctly. -/
theorem exists_otherCenters (E : ExceptionalPendantEdge G) :
    ∃ a b : X, a ≠ b ∧ a ≠ E.pendant ∧ b ≠ E.pendant ∧
      G.Adj E.center a ∧ G.Adj E.center b ∧
      G.neighborFinset E.center = {E.pendant, a, b} := by
  have hp : E.pendant ∈ G.neighborFinset E.center :=
    (SimpleGraph.mem_neighborFinset G E.center E.pendant).2 E.adjacent.symm
  have heraseCard : ((G.neighborFinset E.center).erase E.pendant).card = 2 := by
    rw [Finset.card_erase_of_mem hp, G.card_neighborFinset_eq_degree,
      E.centerDegree]
  obtain ⟨a, b, hab, herase⟩ := Finset.card_eq_two.mp heraseCard
  have haErase : a ∈ (G.neighborFinset E.center).erase E.pendant := by
    rw [herase]
    simp
  have hbErase : b ∈ (G.neighborFinset E.center).erase E.pendant := by
    rw [herase]
    simp
  rw [Finset.mem_erase] at haErase hbErase
  refine ⟨a, b, hab, haErase.1, hbErase.1, ?_, ?_, ?_⟩
  · exact (SimpleGraph.mem_neighborFinset G E.center a).1 haErase.2
  · exact (SimpleGraph.mem_neighborFinset G E.center b).1 hbErase.2
  · apply Finset.ext
    intro x
    by_cases hxp : x = E.pendant
    · subst x
      simp [hp]
    · have hxErase :
          x ∈ (G.neighborFinset E.center).erase E.pendant ↔
            x ∈ ({a, b} : Finset X) := by rw [herase]
      simp only [Finset.mem_erase, Finset.mem_insert,
        Finset.mem_singleton] at hxErase
      simpa [hxp] using hxErase

/-- Once the two other center-neighbors are named, they are exactly the two
line-graph neighbors of the pendant edge. -/
theorem lineNeighborFinset_edge_eq
    (E : ExceptionalPendantEdge G)
    {a b : X} (hab : a ≠ b)
    (hap : a ≠ E.pendant) (hbp : b ≠ E.pendant)
    (hca : G.Adj E.center a) (hcb : G.Adj E.center b) :
    G.lineGraph.neighborFinset (edge G E) =
      {centerEdge G E a hca, centerEdge G E b hcb} := by
  have hlineA : G.lineGraph.Adj (edge G E) (centerEdge G E a hca) := by
    exact SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨by
        intro hedge
        have hvalue := congrArg Subtype.val hedge
        change s(E.pendant, E.center) = s(E.center, a) at hvalue
        rw [Sym2.eq_iff] at hvalue
        rcases hvalue with hvalue | hvalue
        · exact E.adjacent.ne hvalue.1
        · exact hap hvalue.1.symm,
       ⟨E.center, Sym2.mem_mk_right E.pendant E.center,
        Sym2.mem_mk_left E.center a⟩⟩
  have hlineB : G.lineGraph.Adj (edge G E) (centerEdge G E b hcb) := by
    exact SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨by
        intro hedge
        have hvalue := congrArg Subtype.val hedge
        change s(E.pendant, E.center) = s(E.center, b) at hvalue
        rw [Sym2.eq_iff] at hvalue
        rcases hvalue with hvalue | hvalue
        · exact E.adjacent.ne hvalue.1
        · exact hbp hvalue.1.symm,
       ⟨E.center, Sym2.mem_mk_right E.pendant E.center,
        Sym2.mem_mk_left E.center b⟩⟩
  have hedgeNe : centerEdge G E a hca ≠ centerEdge G E b hcb := by
    intro hedge
    have hvalue := congrArg Subtype.val hedge
    change s(E.center, a) = s(E.center, b) at hvalue
    rw [Sym2.eq_iff] at hvalue
    rcases hvalue with hvalue | hvalue
    · exact hab hvalue.2
    · exact hcb.ne hvalue.1
  have hsubset :
      ({centerEdge G E a hca, centerEdge G E b hcb} : Finset G.edgeSet) ⊆
        G.lineGraph.neighborFinset (edge G E) := by
    intro f hf
    simp only [Finset.mem_insert, Finset.mem_singleton] at hf
    rcases hf with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 hlineA
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 hlineB
  symm
  apply Finset.eq_of_subset_of_card_le hsubset
  change
    (G.lineGraph.neighborFinset
      (⟨s(E.pendant, E.center), E.adjacent⟩ : G.edgeSet)).card ≤ _
  rw [lineGraph_neighborFinset_card_mk_eq_excess_add G E.adjacent]
  have hpExcess : endpointExcess G E.pendant = 0 := by
    unfold endpointExcess
    rw [E.pendantDegree]
  have hcExcess : endpointExcess G E.center = 2 := by
    unfold endpointExcess
    rw [E.centerDegree]
  simp [hpExcess, hcExcess, hedgeNe]

/-- If the two other center-neighbors have degree two and are adjacent,
the displayed four vertices are an exhausted paw component. -/
theorem iso_paw_of_otherCenters
    (E : ExceptionalPendantEdge G) (hconnected : G.Connected)
    {a b : X} (hab : a ≠ b)
    (hap : a ≠ E.pendant) (hbp : b ≠ E.pendant)
    (hca : G.Adj E.center a) (hcb : G.Adj E.center b)
    (hcenter : G.neighborFinset E.center = {E.pendant, a, b})
    (haDegree : G.degree a = 2) (hbDegree : G.degree b = 2)
    (habAdj : G.Adj a b) :
    Nonempty (G ≃g pawGraph) := by
  have hpc : E.pendant ≠ E.center := E.adjacent.ne
  have hac : a ≠ E.center := hca.ne.symm
  have hbc : b ≠ E.center := hcb.ne.symm
  have hpa : E.pendant ≠ a := hap.symm
  have hpb : E.pendant ≠ b := hbp.symm
  have hcaNe : E.center ≠ a := hac.symm
  have hcbNe : E.center ≠ b := hbc.symm
  have hpNeighbors := E.neighborFinset_pendant
  have haNeighbors : G.neighborFinset a = {E.center, b} := by
    apply neighborFinset_eq_of_subset_of_card_eq_degree G a
    · intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with hx | hx
      · subst x
        exact (SimpleGraph.mem_neighborFinset G a E.center).2 hca.symm
      · subst x
        exact (SimpleGraph.mem_neighborFinset G a b).2 habAdj
    · simp [hcbNe, haDegree]
  have hbNeighbors : G.neighborFinset b = {E.center, a} := by
    apply neighborFinset_eq_of_subset_of_card_eq_degree G b
    · intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with hx | hx
      · subst x
        exact (SimpleGraph.mem_neighborFinset G b E.center).2 hcb.symm
      · subst x
        exact (SimpleGraph.mem_neighborFinset G b a).2 habAdj.symm
    · simp [hcaNe, hbDegree]
  let S : Finset X := {E.pendant, E.center, a, b}
  have hS : S = Finset.univ := by
    apply connected_finset_eq_univ_of_adj_closed hconnected
    · exact ⟨E.pendant, by simp [S]⟩
    · intro x y hx hxy
      simp only [S, Finset.mem_insert, Finset.mem_singleton] at hx ⊢
      rcases hx with hx | hx | hx | hx
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G E.pendant y).2 hxy
        rw [hpNeighbors] at hy
        simp only [Finset.mem_singleton] at hy
        exact Or.inr (Or.inl hy)
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G E.center y).2 hxy
        rw [hcenter] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inr (Or.inl rfl))
        · exact Or.inr (Or.inr (Or.inr rfl))
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G a y).2 hxy
        rw [haNeighbors] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        exact hy.elim (fun h => Or.inr (Or.inl h))
          (fun h => Or.inr (Or.inr (Or.inr h)))
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G b y).2 hxy
        rw [hbNeighbors] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        exact hy.elim (fun h => Or.inr (Or.inl h))
          (fun h => Or.inr (Or.inr (Or.inl h)))
  have hcard : Fintype.card X = 4 := by
    rw [← Finset.card_univ, ← hS]
    simp [S, hpc, hpa, hpb, hcaNe, hcbNe, hab]
  have hdegree3 : degreeMultiplicity G 3 = 1 := by
    unfold degreeMultiplicity
    rw [← hS]
    rw [Finset.card_eq_one]
    refine ⟨E.center, ?_⟩
    ext x
    simp only [S, Finset.mem_filter, Finset.mem_insert,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hx, hdegree⟩
      rcases hx with hx | hx | hx | hx
      · subst x
        rw [E.pendantDegree] at hdegree
        omega
      · exact hx
      · subst x
        rw [haDegree] at hdegree
        omega
      · subst x
        rw [hbDegree] at hdegree
        omega
    · intro hx
      subst x
      exact ⟨Or.inr (Or.inl rfl), E.centerDegree⟩
  have hdegree2 : degreeMultiplicity G 2 = 2 := by
    unfold degreeMultiplicity
    rw [← hS]
    rw [Finset.card_eq_two]
    refine ⟨a, b, hab, ?_⟩
    ext x
    simp only [S, Finset.mem_filter, Finset.mem_insert,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hx, hdegree⟩
      rcases hx with hx | hx | hx | hx
      · subst x
        rw [E.pendantDegree] at hdegree
        omega
      · subst x
        rw [E.centerDegree] at hdegree
        omega
      · exact Or.inl hx
      · exact Or.inr hx
    · intro hx
      rcases hx with hx | hx
      · subst x
        exact ⟨Or.inr (Or.inr (Or.inl rfl)), haDegree⟩
      · subst x
        exact ⟨Or.inr (Or.inr (Or.inr rfl)), hbDegree⟩
  have hdegree1 : degreeMultiplicity G 1 = 1 := by
    unfold degreeMultiplicity
    rw [← hS]
    rw [Finset.card_eq_one]
    refine ⟨E.pendant, ?_⟩
    ext x
    simp only [S, Finset.mem_filter, Finset.mem_insert,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hx, hdegree⟩
      rcases hx with hx | hx | hx | hx
      · exact hx
      · subst x
        rw [E.centerDegree] at hdegree
        omega
      · subst x
        rw [haDegree] at hdegree
        omega
      · subst x
        rw [hbDegree] at hdegree
        omega
    · intro hx
      subst x
      exact ⟨Or.inl rfl, E.pendantDegree⟩
  exact iso_paw_of_card_degreeMultiplicities G hcard hdegree3 hdegree2
    hdegree1

end ExceptionalPendantEdge

namespace ExceptionalTriangleEdge

/-- The distinguished triangle edge. -/
def edge (E : ExceptionalTriangleEdge G) : G.edgeSet :=
  ⟨s(E.left, E.right), E.leftRight⟩

/-- The other edge at the left endpoint. -/
def leftThirdEdge (E : ExceptionalTriangleEdge G) : G.edgeSet :=
  ⟨s(E.left, E.third), E.leftThird⟩

/-- The other edge at the right endpoint. -/
def rightThirdEdge (E : ExceptionalTriangleEdge G) : G.edgeSet :=
  ⟨s(E.right, E.third), E.rightThird⟩

theorem third_ne_left (E : ExceptionalTriangleEdge G) :
    E.third ≠ E.left := E.leftThird.ne.symm

theorem third_ne_right (E : ExceptionalTriangleEdge G) :
    E.third ≠ E.right := E.rightThird.ne.symm

theorem left_ne_right (E : ExceptionalTriangleEdge G) :
    E.left ≠ E.right := E.leftRight.ne

theorem leftThirdEdge_ne_rightThirdEdge
    (E : ExceptionalTriangleEdge G) :
    E.leftThirdEdge ≠ E.rightThirdEdge := by
  intro hedge
  have hvalue := congrArg Subtype.val hedge
  change s(E.left, E.third) = s(E.right, E.third) at hvalue
  rw [Sym2.eq_iff] at hvalue
  rcases hvalue with hvalue | hvalue
  · exact E.leftRight.ne hvalue.1
  · exact E.leftThird.ne hvalue.1

/-- The triangle edge has exactly its two other triangle edges as line
neighbors, because both of its endpoints have degree two. -/
theorem lineNeighborFinset_edge_eq (E : ExceptionalTriangleEdge G) :
    G.lineGraph.neighborFinset E.edge =
      {E.leftThirdEdge, E.rightThirdEdge} := by
  have hlineLeft : G.lineGraph.Adj E.edge E.leftThirdEdge :=
    (RootWedge.ofAdjacentEdges E.leftRight E.leftThird
      E.third_ne_right.symm).adjacent
  have hlineRight : G.lineGraph.Adj E.edge E.rightThirdEdge := by
    have h := (RootWedge.ofAdjacentEdges E.leftRight.symm E.rightThird
      E.third_ne_left.symm).adjacent
    simpa [edge, rightThirdEdge, Sym2.eq_swap] using h
  have hedgeNe : E.leftThirdEdge ≠ E.rightThirdEdge :=
    E.leftThirdEdge_ne_rightThirdEdge
  have hsubset :
      ({E.leftThirdEdge, E.rightThirdEdge} : Finset G.edgeSet) ⊆
        G.lineGraph.neighborFinset E.edge := by
    intro f hf
    simp only [Finset.mem_insert, Finset.mem_singleton] at hf
    rcases hf with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 hlineLeft
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 hlineRight
  symm
  apply Finset.eq_of_subset_of_card_le hsubset
  change
    (G.lineGraph.neighborFinset
      (⟨s(E.left, E.right), E.leftRight⟩ : G.edgeSet)).card ≤ _
  rw [lineGraph_neighborFinset_card_mk_eq_excess_add G E.leftRight]
  have hleftExcess : endpointExcess G E.left = 1 := by
    unfold endpointExcess
    rw [E.leftDegree]
  have hrightExcess : endpointExcess G E.right = 1 := by
    unfold endpointExcess
    rw [E.rightDegree]
  simp [hleftExcess, hrightExcess, hedgeNe]

/-- Each of the other two triangle edges has exactly one common root
neighbor with its degree-two triangle endpoint. -/
theorem rootCommonNeighborCount_left_third_eq_one
    (E : ExceptionalTriangleEdge G) :
    rootCommonNeighborCount G E.left E.third = 1 := by
  have hpositive : 0 < rootCommonNeighborCount G E.left E.third := by
    unfold rootCommonNeighborCount
    rw [Finset.card_pos]
    refine ⟨E.right, ?_⟩
    rw [Finset.mem_inter]
    exact ⟨(SimpleGraph.mem_neighborFinset _ _ _).2 E.leftRight,
      (SimpleGraph.mem_neighborFinset _ _ _).2 E.rightThird.symm⟩
  have hbound :=
    rootCommonNeighborCount_le_endpointExcess_left G E.leftThird
  have hleftExcess : endpointExcess G E.left = 1 := by
    unfold endpointExcess
    rw [E.leftDegree]
  omega

theorem rootCommonNeighborCount_right_third_eq_one
    (E : ExceptionalTriangleEdge G) :
    rootCommonNeighborCount G E.right E.third = 1 := by
  have hpositive : 0 < rootCommonNeighborCount G E.right E.third := by
    unfold rootCommonNeighborCount
    rw [Finset.card_pos]
    refine ⟨E.left, ?_⟩
    rw [Finset.mem_inter]
    exact ⟨(SimpleGraph.mem_neighborFinset _ _ _).2 E.leftRight.symm,
      (SimpleGraph.mem_neighborFinset _ _ _).2 E.leftThird.symm⟩
  have hbound :=
    rootCommonNeighborCount_le_endpointExcess_left G E.rightThird
  have hrightExcess : endpointExcess G E.right = 1 := by
    unfold endpointExcess
    rw [E.rightDegree]
  omega

/-- The third triangle vertex has at least the two displayed neighbors. -/
theorem two_le_thirdDegree (E : ExceptionalTriangleEdge G) :
    2 ≤ G.degree E.third := by
  have hsubset : ({E.left, E.right} : Finset X) ⊆
      G.neighborFinset E.third := by
    intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 E.leftThird.symm
    · exact (SimpleGraph.mem_neighborFinset _ _ _).2 E.rightThird.symm
  have hcard := Finset.card_le_card hsubset
  simpa [G.card_neighborFinset_eq_degree, E.left_ne_right] using hcard

/-- Above degree two, a triangle extension is neither side of the
exceptional `(0,2,0) ↔ (1,1,1)` collision. -/
theorem leftThird_parameters_ne_exceptional
    (E : ExceptionalTriangleEdge G)
    (hthird : 2 < G.degree E.third) :
    rootEdgeLocalParameters G E.left E.third ≠ (0, 2, 0) ∧
      rootEdgeLocalParameters G E.left E.third ≠ (1, 1, 1) := by
  have hle : endpointExcess G E.left ≤ endpointExcess G E.third := by
    unfold endpointExcess
    rw [E.leftDegree]
    omega
  have hcommon := E.rootCommonNeighborCount_left_third_eq_one
  rw [rootEdgeLocalParameters, Nat.min_eq_left hle,
    Nat.max_eq_right hle, hcommon]
  have hleftExcess : endpointExcess G E.left = 1 := by
    unfold endpointExcess
    rw [E.leftDegree]
  rw [hleftExcess]
  have hthirdExcess : 2 ≤ endpointExcess G E.third := by
    unfold endpointExcess
    omega
  constructor <;> intro h <;> simp only [Prod.mk.injEq] at h <;> omega

theorem rightThird_parameters_ne_exceptional
    (E : ExceptionalTriangleEdge G)
    (hthird : 2 < G.degree E.third) :
    rootEdgeLocalParameters G E.right E.third ≠ (0, 2, 0) ∧
      rootEdgeLocalParameters G E.right E.third ≠ (1, 1, 1) := by
  have hle : endpointExcess G E.right ≤ endpointExcess G E.third := by
    unfold endpointExcess
    rw [E.rightDegree]
    omega
  have hcommon := E.rootCommonNeighborCount_right_third_eq_one
  rw [rootEdgeLocalParameters, Nat.min_eq_left hle,
    Nat.max_eq_right hle, hcommon]
  have hrightExcess : endpointExcess G E.right = 1 := by
    unfold endpointExcess
    rw [E.rightDegree]
  rw [hrightExcess]
  have hthirdExcess : 2 ≤ endpointExcess G E.third := by
    unfold endpointExcess
    omega
  constructor <;> intro h <;> simp only [Prod.mk.injEq] at h <;> omega

/-- The two displayed neighbors exhaust the degree-two left endpoint. -/
theorem neighborFinset_left (E : ExceptionalTriangleEdge G) :
    G.neighborFinset E.left = {E.right, E.third} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G E.left
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G E.left E.right).2 E.leftRight
    · exact (SimpleGraph.mem_neighborFinset G E.left E.third).2 E.leftThird
  · simp [E.rightThird.ne, E.leftDegree]

/-- The two displayed neighbors exhaust the degree-two right endpoint. -/
theorem neighborFinset_right (E : ExceptionalTriangleEdge G) :
    G.neighborFinset E.right = {E.left, E.third} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G E.right
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G E.right E.left).2 E.leftRight.symm
    · exact (SimpleGraph.mem_neighborFinset G E.right E.third).2 E.rightThird
  · simp [E.leftThird.ne, E.rightDegree]

/-- The degree-two triangle endpoints are adjacent true twins. -/
theorem trueTwins (E : ExceptionalTriangleEdge G) :
    ∀ z, z ≠ E.left → z ≠ E.right →
      (G.Adj E.left z ↔ G.Adj E.right z) := by
  intro z hzLeft hzRight
  rw [← SimpleGraph.mem_neighborFinset, E.neighborFinset_left,
    ← SimpleGraph.mem_neighborFinset, E.neighborFinset_right]
  simp [hzLeft, hzRight]

/-- If the third triangle vertex also has degree two, the triangle is an
exhausted connected component and hence the whole root is `K₃`. -/
theorem iso_k3_of_thirdDegree_two
    (E : ExceptionalTriangleEdge G) (hconnected : G.Connected)
    (hthirdDegree : G.degree E.third = 2) :
    Nonempty (G ≃g k3Graph) := by
  have hthirdNeighbors :
      G.neighborFinset E.third = {E.left, E.right} := by
    apply neighborFinset_eq_of_subset_of_card_eq_degree G E.third
    · intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl
      · exact (SimpleGraph.mem_neighborFinset G E.third E.left).2
          E.leftThird.symm
      · exact (SimpleGraph.mem_neighborFinset G E.third E.right).2
          E.rightThird.symm
    · simp [E.left_ne_right, hthirdDegree]
  let S : Finset X := {E.left, E.right, E.third}
  have hS : S = Finset.univ := by
    apply connected_finset_eq_univ_of_adj_closed hconnected
    · exact ⟨E.left, by simp [S]⟩
    · intro x y hx hxy
      simp only [S, Finset.mem_insert, Finset.mem_singleton] at hx ⊢
      rcases hx with hx | hx | hx
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G E.left y).2 hxy
        rw [E.neighborFinset_left] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl
        · exact Or.inr (Or.inl rfl)
        · exact Or.inr (Or.inr rfl)
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G E.right y).2 hxy
        rw [E.neighborFinset_right] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inr rfl)
      · subst x
        have hy := (SimpleGraph.mem_neighborFinset G E.third y).2 hxy
        rw [hthirdNeighbors] at hy
        simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr (Or.inl rfl)
  have hlr : E.left ≠ E.right := E.left_ne_right
  have hlt : E.left ≠ E.third := E.third_ne_left.symm
  have hrt : E.right ≠ E.third := E.third_ne_right.symm
  have hcard : Fintype.card X = 3 := by
    rw [← Finset.card_univ, ← hS]
    simp [S, hlr, hlt, hrt]
  have hdegree : degreeMultiplicity G 2 = 3 := by
    unfold degreeMultiplicity
    have hall : ∀ x : X, G.degree x = 2 := by
      intro x
      have hx : x ∈ S := by rw [hS]; simp
      simp only [S, Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with hx | hx | hx
      · subst x
        exact E.leftDegree
      · subst x
        exact E.rightDegree
      · subst x
        exact hthirdDegree
    rw [Finset.filter_eq_self.mpr]
    · simpa using hcard
    · intro x _
      exact hall x
  exact iso_k3_of_card_degreeMultiplicity G hcard hdegree

end ExceptionalTriangleEdge

section MatchedTriangleExtension

universe v

variable {Y : Type v} [Fintype Y] [DecidableEq Y]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]

/-- If an edge at a degree-three endpoint matches a nonexceptional triangle
extension, the other pendant-side endpoint has degree two, the triangle's
third vertex has degree three, and the matched common-neighbor count is one.
-/
theorem matchedTriangleExtension_degrees
    {c a : X} (hca : G.Adj c a) (hcDegree : G.degree c = 3)
    (E : ExceptionalTriangleEdge H)
    (hthird : 2 < H.degree E.third)
    (hparameters : rootEdgeLocalParameters G c a =
      rootEdgeLocalParameters H E.left E.third) :
    G.degree a = 2 ∧ H.degree E.third = 3 ∧
      rootCommonNeighborCount G c a = 1 := by
  have haPositive := hca.degree_pos_right
  have hcommon := E.rootCommonNeighborCount_left_third_eq_one
  have hleTriangle :
      endpointExcess H E.left ≤ endpointExcess H E.third := by
    unfold endpointExcess
    rw [E.leftDegree]
    omega
  by_cases hleRoot : endpointExcess G c ≤ endpointExcess G a
  · simp only [rootEdgeLocalParameters, Nat.min_eq_left hleRoot,
      Nat.max_eq_right hleRoot, Nat.min_eq_left hleTriangle,
      Nat.max_eq_right hleTriangle, Prod.mk.injEq] at hparameters
    simp only [endpointExcess, hcDegree, E.leftDegree] at hparameters
    omega
  · have hleRoot' : endpointExcess G a ≤ endpointExcess G c :=
      Nat.le_of_not_ge hleRoot
    simp only [rootEdgeLocalParameters, Nat.min_eq_right hleRoot',
      Nat.max_eq_left hleRoot', Nat.min_eq_left hleTriangle,
      Nat.max_eq_right hleTriangle, Prod.mk.injEq] at hparameters
    simp only [endpointExcess, hcDegree, E.leftDegree] at hparameters
    omega

/-- Right-leg version of `matchedTriangleExtension_degrees`. -/
theorem matchedTriangleExtension_degrees_right
    {c a : X} (hca : G.Adj c a) (hcDegree : G.degree c = 3)
    (E : ExceptionalTriangleEdge H)
    (hthird : 2 < H.degree E.third)
    (hparameters : rootEdgeLocalParameters G c a =
      rootEdgeLocalParameters H E.right E.third) :
    G.degree a = 2 ∧ H.degree E.third = 3 ∧
      rootCommonNeighborCount G c a = 1 := by
  let E' : ExceptionalTriangleEdge H :=
    { left := E.right
      right := E.left
      third := E.third
      leftRight := E.leftRight.symm
      leftThird := E.rightThird
      rightThird := E.leftThird
      leftDegree := E.rightDegree
      rightDegree := E.leftDegree }
  exact matchedTriangleExtension_degrees G H hca hcDegree E' hthird
    hparameters

end MatchedTriangleExtension

end ILGProof.BackwardTransfer
