import ILGTower.Graph.CenterQuotientMediator

/-!
# The physical four-line tag carrier

This file formalizes the graph-theoretic carrier behind the paper's
four-step tag construction.  For a finite simple graph of minimum degree at
least five, a distinguished restricted domain in `L⁴(G)` has two physically
disjoint, nonempty fibres over every vertex of `G`: an internal fibre and a
boundary fibre.  The resulting class map onto `V(G) × Bool` is surjective,
and its forgetful map into the actual fourth line graph is injective.

The construction is deliberately independent of coherent-algebra
definability.  It closes the physical nonemptiness/disjointness part of tag
doubling; proving that this exact domain and its block lifts are values of
transported coherent terms is a subsequent compiler obligation.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.FourStepTagGeometry

open ILGTower.CenterQuotientMediator
open ILGTower.KneserCenterRelation
open ILGTower.LineTwoCenter

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance lineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- Vertices at the third line level. -/
abbrev LineThreeVertex := G.lineGraph.lineGraph.edgeSet

/-- Vertices at the fourth line level. -/
abbrev LineFourVertex := G.lineGraph.lineGraph.lineGraph.edgeSet

/-- A third-line vertex is in the padded fibre over `u` when both of its
second-line endpoints have root centre `u`. -/
def IsPaddedAt (u : X) (eta : LineThreeVertex G) : Prop :=
  ∀ y ∈ eta.1, center G y = u

/-- Membership in the full padded domain, with the centre label hidden. -/
def IsPadded (eta : LineThreeVertex G) : Prop :=
  ∃ u, IsPaddedAt G u eta

/-- An internal fourth-line tag over `u` has both third-line endpoints in
the padded fibre over `u`. -/
def IsInternalAt (u : X) (t : LineFourVertex G) : Prop :=
  ∀ eta ∈ t.1, IsPaddedAt G u eta

/-- A boundary fourth-line tag over `u` has one padded endpoint over `u`
and its other endpoint outside the full padded domain. -/
def IsBoundaryAt (u : X) (t : LineFourVertex G) : Prop :=
  ∃ eta ∈ t.1,
    IsPaddedAt G u eta ∧
      ∀ zeta ∈ t.1, zeta ≠ eta → ¬ IsPadded G zeta

/-- Labelled internal tag vertices.  The label is retained only to expose
the class map; it is uniquely determined by the physical fourth-line
vertex. -/
def InternalCarrier :=
  {p : X × LineFourVertex G // IsInternalAt G p.1 p.2}

/-- Labelled boundary tag vertices.  Again the root label is determined by
the physical vertex. -/
def BoundaryCarrier :=
  {p : X × LineFourVertex G // IsBoundaryAt G p.1 p.2}

/-- The two-tag physical carrier. -/
def TaggedCarrier := InternalCarrier G ⊕ BoundaryCarrier G

noncomputable instance internalCarrierFintype : Fintype (InternalCarrier G) := by
  classical
  exact Fintype.subtype
    (Finset.univ.filter (fun p : X × LineFourVertex G ↦
      IsInternalAt G p.1 p.2)) (by simp)

noncomputable instance boundaryCarrierFintype : Fintype (BoundaryCarrier G) := by
  classical
  exact Fintype.subtype
    (Finset.univ.filter (fun p : X × LineFourVertex G ↦
      IsBoundaryAt G p.1 p.2)) (by simp)

noncomputable instance taggedCarrierFintype : Fintype (TaggedCarrier G) :=
  instFintypeSum (InternalCarrier G) (BoundaryCarrier G)

noncomputable instance taggedCarrierDecidableEq : DecidableEq (TaggedCarrier G) :=
  Classical.decEq _

/-- The class label of a physical tag vertex. -/
def tagClass : TaggedCarrier G → X × Bool
  | Sum.inl t => (t.1.1, false)
  | Sum.inr t => (t.1.1, true)

/-- Forget all class evidence and retain the actual vertex of `L⁴(G)`. -/
def forget : TaggedCarrier G → LineFourVertex G
  | Sum.inl t => t.1.2
  | Sum.inr t => t.1.2

private theorem paddedLabel_unique {u v : X} {eta : LineThreeVertex G}
    (hu : IsPaddedAt G u eta) (hv : IsPaddedAt G v eta) : u = v := by
  let y := eta.1.out.1
  exact (hu y (Sym2.out_fst_mem eta.1)).symm.trans
    (hv y (Sym2.out_fst_mem eta.1))

private theorem internalLabel_unique {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsInternalAt G v t) : u = v := by
  let eta := t.1.out.1
  exact paddedLabel_unique G
    (hu eta (Sym2.out_fst_mem t.1))
    (hv eta (Sym2.out_fst_mem t.1))

private theorem boundaryLabel_unique {u v : X} {t : LineFourVertex G}
    (hu : IsBoundaryAt G u t) (hv : IsBoundaryAt G v t) : u = v := by
  obtain ⟨eta, heta, hpaddedEta, houtEta⟩ := hu
  obtain ⟨zeta, hzeta, hpaddedZeta, _houtZeta⟩ := hv
  have heq : zeta = eta := by
    by_contra hne
    exact (houtEta zeta hzeta hne) ⟨v, hpaddedZeta⟩
  subst zeta
  exact paddedLabel_unique G hpaddedEta hpaddedZeta

private theorem internal_not_boundary {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsBoundaryAt G v t) : False := by
  obtain ⟨eta, heta, _hpaddedEta, hout⟩ := hv
  let zeta := Sym2.Mem.other heta
  have hzeta : zeta ∈ t.1 := Sym2.other_mem heta
  have hne : zeta ≠ eta :=
    Sym2.other_ne (G.lineGraph.lineGraph.lineGraph.not_isDiag_of_mem_edgeSet t.2)
      heta
  exact (hout zeta hzeta hne) ⟨u, hu zeta hzeta⟩

/-- The carrier really is physical: no fourth-line vertex is duplicated by
different labels or by the two tag summands. -/
theorem forget_injective : Function.Injective (forget G) := by
  intro a b hab
  cases a with
  | inl a =>
      cases b with
      | inl b =>
          change a.1.2 = b.1.2 at hab
          have hlabel : a.1.1 = b.1.1 :=
            internalLabel_unique G a.2 (by simpa only [← hab] using b.2)
          apply congrArg Sum.inl
          apply Subtype.ext
          exact Prod.ext hlabel hab
      | inr b =>
          change a.1.2 = b.1.2 at hab
          exfalso
          exact internal_not_boundary G a.2 (by simpa only [← hab] using b.2)
  | inr a =>
      cases b with
      | inl b =>
          change a.1.2 = b.1.2 at hab
          exfalso
          exact internal_not_boundary G b.2 (by simpa only [hab] using a.2)
      | inr b =>
          change a.1.2 = b.1.2 at hab
          have hlabel : a.1.1 = b.1.1 :=
            boundaryLabel_unique G a.2 (by simpa only [← hab] using b.2)
          apply congrArg Sum.inr
          apply Subtype.ext
          exact Prod.ext hlabel hab

/-! ## Explicit witnesses for both tags -/

private noncomputable def incidentEmbedding
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    Fin 5 ↪ IncidentEdge G u :=
  (Fin.castLEEmb (by
    simpa only [Fintype.card_fin, card_incidentEdge G u] using hDegree u)).trans
      (Fintype.equivFin (IncidentEdge G u)).symm.toEmbedding

private noncomputable def chosenIncident
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) (i : Fin 5) :
    IncidentEdge G u :=
  incidentEmbedding G hDegree u i

private theorem chosenIncident_ne
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) {i j : Fin 5}
    (hij : i ≠ j) :
    chosenIncident G hDegree u i ≠ chosenIncident G hDegree u j :=
  (incidentEmbedding G hDegree u).injective.ne hij

private theorem lineAdj_of_incident_ne
    {u : X} (a b : IncidentEdge G u) (hab : a ≠ b) :
    G.lineGraph.Adj a.1 b.1 := by
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  exact ⟨fun h ↦ hab (Subtype.ext h), ⟨u, a.2, b.2⟩⟩

private def wedgeOfIncident
    {u : X} (a b : IncidentEdge G u) (hab : a ≠ b) :
    LineTwoVertex G :=
  lineTwoVertexOfAdjacentEdges G (lineAdj_of_incident_ne G a b hab)

@[simp]
private theorem center_wedgeOfIncident
    {u : X} (a b : IncidentEdge G u) (hab : a ≠ b) :
    center G (wedgeOfIncident G a b hab) = u := by
  exact center_lineTwoVertexOfAdjacentEdges G
    (lineAdj_of_incident_ne G a b hab) a.2 b.2

@[simp]
private theorem left_mem_wedgeOfIncident
    {u : X} (a b : IncidentEdge G u) (hab : a ≠ b) :
    a.1 ∈ (wedgeOfIncident G a b hab).1 :=
  left_mem_lineTwoVertexOfAdjacentEdges G
    (lineAdj_of_incident_ne G a b hab)

private theorem wedge_ne_of_second_ne
    {u : X} (a b c : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    wedgeOfIncident G a b hab ≠ wedgeOfIncident G a c hac := by
  intro h
  have hval := congrArg Subtype.val h
  change s(a.1, b.1) = s(a.1, c.1) at hval
  rw [Sym2.eq_iff] at hval
  rcases hval with hstraight | hswap
  · exact hbc (Subtype.ext hstraight.2)
  · exact hab (Subtype.ext hswap.2).symm

private theorem wedges_adj_of_shared_first
    {u : X} (a b c : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    G.lineGraph.lineGraph.Adj
      (wedgeOfIncident G a b hab) (wedgeOfIncident G a c hac) := by
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  exact ⟨wedge_ne_of_second_ne G a b c hab hac hbc,
    ⟨a.1, left_mem_wedgeOfIncident G a b hab,
      left_mem_wedgeOfIncident G a c hac⟩⟩

private def paddedEdge
    {u : X} (a b c : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    LineThreeVertex G :=
  ⟨s(wedgeOfIncident G a b hab, wedgeOfIncident G a c hac),
    wedges_adj_of_shared_first G a b c hab hac hbc⟩

private theorem paddedEdge_isPaddedAt
    {u : X} (a b c : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    IsPaddedAt G u (paddedEdge G a b c hab hac hbc) := by
  intro y hy
  change y ∈ s(wedgeOfIncident G a b hab,
    wedgeOfIncident G a c hac) at hy
  rcases Sym2.mem_iff.mp hy with rfl | rfl <;>
    simp only [center_wedgeOfIncident]

private theorem paddedEdge_ne
    {u : X} (a b c d : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (had : a ≠ d)
    (hbc : b ≠ c) (hbd : b ≠ d) (hcd : c ≠ d) :
    paddedEdge G a b c hab hac hbc ≠
      paddedEdge G a b d hab had hbd := by
  intro h
  have hval := congrArg Subtype.val h
  change s(wedgeOfIncident G a b hab, wedgeOfIncident G a c hac) =
    s(wedgeOfIncident G a b hab, wedgeOfIncident G a d had) at hval
  rw [Sym2.eq_iff] at hval
  rcases hval with hstraight | hswap
  · exact wedge_ne_of_second_ne G a c d hac had hcd hstraight.2
  · exact wedge_ne_of_second_ne G a b d hab had hbd hswap.1

private theorem paddedEdges_adj
    {u : X} (a b c d : IncidentEdge G u)
    (hab : a ≠ b) (hac : a ≠ c) (had : a ≠ d)
    (hbc : b ≠ c) (hbd : b ≠ d) (hcd : c ≠ d) :
    G.lineGraph.lineGraph.lineGraph.Adj
      (paddedEdge G a b c hab hac hbc)
      (paddedEdge G a b d hab had hbd) := by
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  exact ⟨paddedEdge_ne G a b c d hab hac had hbc hbd hcd,
    ⟨wedgeOfIncident G a b hab, Sym2.mem_mk_left _ _,
      Sym2.mem_mk_left _ _⟩⟩

private noncomputable def internalWitness
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : LineFourVertex G := by
  let a := chosenIncident G hDegree u 0
  let b := chosenIncident G hDegree u 1
  let c := chosenIncident G hDegree u 2
  let d := chosenIncident G hDegree u 3
  have hab : a ≠ b := chosenIncident_ne G hDegree u (by decide)
  have hac : a ≠ c := chosenIncident_ne G hDegree u (by decide)
  have had : a ≠ d := chosenIncident_ne G hDegree u (by decide)
  have hbc : b ≠ c := chosenIncident_ne G hDegree u (by decide)
  have hbd : b ≠ d := chosenIncident_ne G hDegree u (by decide)
  have hcd : c ≠ d := chosenIncident_ne G hDegree u (by decide)
  exact ⟨s(paddedEdge G a b c hab hac hbc,
      paddedEdge G a b d hab had hbd),
    paddedEdges_adj G a b c d hab hac had hbc hbd hcd⟩

private theorem internalWitness_spec
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    IsInternalAt G u (internalWitness G hDegree u) := by
  dsimp only [internalWitness]
  intro eta heta
  rw [Sym2.mem_iff] at heta
  rcases heta with rfl | rfl
  · exact paddedEdge_isPaddedAt G _ _ _ _ _ _
  · exact paddedEdge_isPaddedAt G _ _ _ _ _ _

private noncomputable def internalCarrierWitness
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : InternalCarrier G :=
  ⟨(u, internalWitness G hDegree u), internalWitness_spec G hDegree u⟩

private theorem otherEndpoint_ne
    (a : G.edgeSet) (u : X) (hua : u ∈ a.1) :
    Sym2.Mem.other hua ≠ u :=
  Sym2.other_ne (G.not_isDiag_of_mem_edgeSet a.2) hua

private noncomputable def alternateAtOtherEndpoint
    (hDegree : ∀ u, 5 ≤ G.degree u) {u : X}
    (a : IncidentEdge G u) : IncidentEdge G (Sym2.Mem.other a.2) := by
  let v := Sym2.Mem.other a.2
  let aAtV : IncidentEdge G v := ⟨a.1, Sym2.other_mem a.2⟩
  exact Classical.choose
    (exists_ne_incidentEdge G v (le_trans (by omega) (hDegree v)) aAtV)

private theorem alternateAtOtherEndpoint_ne
    (hDegree : ∀ u, 5 ≤ G.degree u) {u : X}
    (a : IncidentEdge G u) :
    alternateAtOtherEndpoint G hDegree a ≠
      ⟨a.1, Sym2.other_mem a.2⟩ :=
  Classical.choose_spec
    (exists_ne_incidentEdge G (Sym2.Mem.other a.2)
      (le_trans (by omega) (hDegree (Sym2.Mem.other a.2)))
      ⟨a.1, Sym2.other_mem a.2⟩)

private noncomputable def boundaryOutsideEdge
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : LineThreeVertex G := by
  let a := chosenIncident G hDegree u 0
  let b := chosenIncident G hDegree u 1
  let d := alternateAtOtherEndpoint G hDegree a
  have hab : a ≠ b := chosenIncident_ne G hDegree u (by decide)
  have had : (⟨a.1, Sym2.other_mem a.2⟩ :
      IncidentEdge G (Sym2.Mem.other a.2)) ≠ d :=
    (alternateAtOtherEndpoint_ne G hDegree a).symm
  have hpq : wedgeOfIncident G a b hab ≠
      wedgeOfIncident G ⟨a.1, Sym2.other_mem a.2⟩ d had := by
    intro h
    have hc := congrArg (center G) h
    simp only [center_wedgeOfIncident] at hc
    exact otherEndpoint_ne G a.1 u a.2 hc.symm
  have hadj : G.lineGraph.lineGraph.Adj
      (wedgeOfIncident G a b hab)
      (wedgeOfIncident G ⟨a.1, Sym2.other_mem a.2⟩ d had) := by
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    exact ⟨hpq, ⟨a.1, left_mem_wedgeOfIncident G a b hab,
      left_mem_wedgeOfIncident G
        ⟨a.1, Sym2.other_mem a.2⟩ d had⟩⟩
  exact ⟨s(wedgeOfIncident G a b hab,
      wedgeOfIncident G ⟨a.1, Sym2.other_mem a.2⟩ d had), hadj⟩

private theorem boundaryOutsideEdge_not_padded
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    ¬ IsPadded G (boundaryOutsideEdge G hDegree u) := by
  rintro ⟨v, hv⟩
  let a := chosenIncident G hDegree u 0
  let b := chosenIncident G hDegree u 1
  let d := alternateAtOtherEndpoint G hDegree a
  have hab : a ≠ b := chosenIncident_ne G hDegree u (by decide)
  have had : (⟨a.1, Sym2.other_mem a.2⟩ :
      IncidentEdge G (Sym2.Mem.other a.2)) ≠ d :=
    (alternateAtOtherEndpoint_ne G hDegree a).symm
  have hleft : center G (wedgeOfIncident G a b hab) = v :=
    hv _ (by
      change wedgeOfIncident G a b hab ∈
        (boundaryOutsideEdge G hDegree u).1
      dsimp only [boundaryOutsideEdge]
      exact Sym2.mem_mk_left _ _)
  have hright :
      center G (wedgeOfIncident G
        ⟨a.1, Sym2.other_mem a.2⟩ d had) = v :=
    hv _ (by
      change wedgeOfIncident G ⟨a.1, Sym2.other_mem a.2⟩ d had ∈
        (boundaryOutsideEdge G hDegree u).1
      dsimp only [boundaryOutsideEdge]
      exact Sym2.mem_mk_right _ _)
  simp only [center_wedgeOfIncident] at hleft hright
  exact otherEndpoint_ne G a.1 u a.2 (hleft.trans hright.symm).symm

private noncomputable def boundaryInsideEdge
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : LineThreeVertex G := by
  let a := chosenIncident G hDegree u 0
  let b := chosenIncident G hDegree u 1
  let c := chosenIncident G hDegree u 2
  have hab : a ≠ b := chosenIncident_ne G hDegree u (by decide)
  have hac : a ≠ c := chosenIncident_ne G hDegree u (by decide)
  have hbc : b ≠ c := chosenIncident_ne G hDegree u (by decide)
  exact paddedEdge G a b c hab hac hbc

private theorem boundaryInsideEdge_padded
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    IsPaddedAt G u (boundaryInsideEdge G hDegree u) := by
  dsimp only [boundaryInsideEdge]
  exact paddedEdge_isPaddedAt G _ _ _ _ _ _

private theorem boundaryEdges_ne
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    boundaryInsideEdge G hDegree u ≠ boundaryOutsideEdge G hDegree u := by
  intro h
  apply boundaryOutsideEdge_not_padded G hDegree u
  exact ⟨u, h ▸ boundaryInsideEdge_padded G hDegree u⟩

private theorem boundaryEdges_adj
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    G.lineGraph.lineGraph.lineGraph.Adj
      (boundaryInsideEdge G hDegree u)
      (boundaryOutsideEdge G hDegree u) := by
  let a := chosenIncident G hDegree u 0
  let b := chosenIncident G hDegree u 1
  have hab : a ≠ b := chosenIncident_ne G hDegree u (by decide)
  apply SimpleGraph.lineGraph_adj_iff_exists.mpr
  refine ⟨boundaryEdges_ne G hDegree u, wedgeOfIncident G a b hab, ?_, ?_⟩
  · dsimp only [boundaryInsideEdge, paddedEdge]
    exact Sym2.mem_mk_left _ _
  · dsimp only [boundaryOutsideEdge]
    exact Sym2.mem_mk_left _ _

private noncomputable def boundaryWitness
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : LineFourVertex G :=
  ⟨s(boundaryInsideEdge G hDegree u, boundaryOutsideEdge G hDegree u),
    boundaryEdges_adj G hDegree u⟩

private theorem boundaryWitness_spec
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) :
    IsBoundaryAt G u (boundaryWitness G hDegree u) := by
  refine ⟨boundaryInsideEdge G hDegree u, Sym2.mem_mk_left _ _,
    boundaryInsideEdge_padded G hDegree u, ?_⟩
  intro zeta hzeta hne
  change zeta ∈ s(boundaryInsideEdge G hDegree u,
    boundaryOutsideEdge G hDegree u) at hzeta
  rcases Sym2.mem_iff.mp hzeta with heq | heq
  · exact (hne heq).elim
  · simpa only [heq] using boundaryOutsideEdge_not_padded G hDegree u

private noncomputable def boundaryCarrierWitness
    (hDegree : ∀ u, 5 ≤ G.degree u) (u : X) : BoundaryCarrier G :=
  ⟨(u, boundaryWitness G hDegree u), boundaryWitness_spec G hDegree u⟩

/-- Every root vertex has both an internal and a boundary tag.  Hence the
four-line class map onto `V(G) × Bool` is surjective, including for
irregular graphs. -/
theorem tagClass_surjective
    (hDegree : ∀ u, 5 ≤ G.degree u) :
    Function.Surjective (tagClass G) := by
  rintro ⟨u, tag⟩
  cases tag with
  | false => exact ⟨Sum.inl (internalCarrierWitness G hDegree u), rfl⟩
  | true => exact ⟨Sum.inr (boundaryCarrierWitness G hDegree u), rfl⟩

/-- The same conclusion stated as a physical embedding into `L⁴(G)` plus
a surjective class map. -/
theorem exists_physical_two_tag_carrier
    (hDegree : ∀ u, 5 ≤ G.degree u) :
    ∃ (T : Type u) (_ : Fintype T) (_ : DecidableEq T)
      (_embed : T ↪ LineFourVertex G) (classOf : T → X × Bool),
      Function.Surjective classOf := by
  classical
  refine ⟨TaggedCarrier G, inferInstance, inferInstance,
    ⟨forget G, forget_injective G⟩, tagClass G, tagClass_surjective G hDegree⟩

end ILGTower.FourStepTagGeometry
