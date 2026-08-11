import ILGProof.BackwardTransfer.RootWedge

/-!
# The root center of a vertex of the second line graph

A vertex of `L²(G)` is an unordered pair of adjacent edges of `G`, hence a
two-edge wedge in `G`.  This file chooses an orientation only to reuse
`RootWedge`; it proves that the resulting root center is independent of that
orientation.  The center fibres partition `V(L²(G))`, and the fibre over `u`
is naturally equivalent to the unordered pairs of distinct root edges
incident to `u`.

Nothing here asserts that these fibres are definable by a coherent
configuration or by Weisfeiler--Leman refinement.  The results are purely
graph-theoretic.
-/

set_option autoImplicit false

namespace ILGTower.LineTwoCenter

open ILGProof.BackwardTransfer

universe u

variable {X : Type u} (G : SimpleGraph X)

/-- Vertices of the second line graph, written without an additional alias. -/
abbrev LineTwoVertex := G.lineGraph.edgeSet

/-- The canonical oriented root wedge represented by a vertex of `L²(G)`.
The orientation is the arbitrary, but fixed, orientation supplied by
`Sym2.out`. -/
noncomputable def orientedRootWedge (y : LineTwoVertex G) : RootWedge G where
  source := y.1.out.1
  target := y.1.out.2
  adjacent := by
    have hy : s(y.1.out.1, y.1.out.2) ∈ G.lineGraph.edgeSet := by
      simpa only [y.1.out_eq] using y.2
    change G.lineGraph.Adj y.1.out.1 y.1.out.2 at hy
    exact hy

@[simp]
theorem orientedRootWedge_source (y : LineTwoVertex G) :
    (orientedRootWedge G y).source = y.1.out.1 := rfl

@[simp]
theorem orientedRootWedge_target (y : LineTwoVertex G) :
    (orientedRootWedge G y).target = y.1.out.2 := rfl

/-- Forgetting the canonical orientation recovers the original `L²(G)`
vertex. -/
theorem orientedRootWedge_pair (y : LineTwoVertex G) :
    s((orientedRootWedge G y).source, (orientedRootWedge G y).target) = y.1 :=
  y.1.out_eq

/-- Two orientations of the same unordered pair of root edges have the same
root center. -/
theorem rootWedge_center_eq_of_pair_eq
    {w₁ w₂ : RootWedge G}
    (hpair : s(w₁.source, w₁.target) = s(w₂.source, w₂.target)) :
    w₁.center = w₂.center := by
  rw [Sym2.eq_iff] at hpair
  rcases hpair with h | h
  · exact w₂.center_eq_of_mem_source_of_mem_target
      (by rw [← h.1]; exact w₁.center_mem_source)
      (by rw [← h.2]; exact w₁.center_mem_target)
  · exact w₂.center_eq_of_mem_source_of_mem_target
      (by rw [← h.2]; exact w₁.center_mem_target)
      (by rw [← h.1]; exact w₁.center_mem_source)

/-- The unique root vertex shared by the two root edges represented by an
`L²(G)` vertex. -/
noncomputable def center (y : LineTwoVertex G) : X :=
  (orientedRootWedge G y).center

/-- Any oriented root wedge representing `y` computes the canonical center
of `y`.  This is the precise orientation-independence statement. -/
theorem rootWedge_center_eq_center
    (y : LineTwoVertex G) (w : RootWedge G)
    (hpair : s(w.source, w.target) = y.1) :
    w.center = center G y := by
  apply rootWedge_center_eq_of_pair_eq (G := G)
  exact hpair.trans (orientedRootWedge_pair G y).symm

/-- The center belongs to the first canonically oriented root edge. -/
theorem center_mem_out_fst (y : LineTwoVertex G) :
    center G y ∈ (y.1.out.1 : G.edgeSet).1 :=
  (orientedRootWedge G y).center_mem_source

/-- The center belongs to the second canonically oriented root edge. -/
theorem center_mem_out_snd (y : LineTwoVertex G) :
    center G y ∈ (y.1.out.2 : G.edgeSet).1 :=
  (orientedRootWedge G y).center_mem_target

/-- A common endpoint of the two constituent root edges is necessarily the
canonical center. -/
theorem eq_center_of_mem_out_fst_of_mem_out_snd
    (y : LineTwoVertex G) {x : X}
    (hfst : x ∈ (y.1.out.1 : G.edgeSet).1)
    (hsnd : x ∈ (y.1.out.2 : G.edgeSet).1) :
    x = center G y :=
  (orientedRootWedge G y).center_eq_of_mem_source_of_mem_target hfst hsnd

/-- Exact characterization of the center by incidence with the two
constituent root edges. -/
theorem center_eq_iff_mem_out (y : LineTwoVertex G) (x : X) :
    center G y = x ↔
      x ∈ (y.1.out.1 : G.edgeSet).1 ∧
        x ∈ (y.1.out.2 : G.edgeSet).1 := by
  constructor
  · rintro rfl
    exact ⟨center_mem_out_fst G y, center_mem_out_snd G y⟩
  · rintro ⟨hfst, hsnd⟩
    exact (eq_center_of_mem_out_fst_of_mem_out_snd G y hfst hsnd).symm

/-- The centre fibre `W_u` inside `V(L²(G))`. -/
noncomputable def centerFiber (u : X) : Set (LineTwoVertex G) :=
  {y | center G y = u}

theorem mem_centerFiber_iff (u : X) (y : LineTwoVertex G) :
    y ∈ centerFiber G u ↔
      u ∈ (y.1.out.1 : G.edgeSet).1 ∧
        u ∈ (y.1.out.2 : G.edgeSet).1 := by
  exact center_eq_iff_mem_out G y u

/-- Orientation-free fibre characterization.  For any presentation of `y`
as an unordered pair `s(e, f)`, membership in `W_u` says exactly that both
root edges are incident to `u`. -/
theorem mem_centerFiber_iff_of_pair_eq
    (u : X) (y : LineTwoVertex G) {e f : G.edgeSet}
    (hpair : s(e, f) = y.1) :
    y ∈ centerFiber G u ↔ u ∈ e.1 ∧ u ∈ f.1 := by
  have horient :
      s(e, f) = s(y.1.out.1, y.1.out.2) :=
    hpair.trans (orientedRootWedge_pair G y).symm
  rw [Sym2.eq_iff] at horient
  rcases horient with h | h
  · simpa only [h.1, h.2] using mem_centerFiber_iff G u y
  · simpa only [h.1, h.2, and_comm] using mem_centerFiber_iff G u y

/-- Every `L²(G)` vertex lies in the fibre of its center. -/
theorem mem_own_centerFiber (y : LineTwoVertex G) :
    y ∈ centerFiber G (center G y) := rfl

/-- Distinct center fibres are disjoint. -/
theorem centerFiber_disjoint {u v : X} (huv : u ≠ v) :
    Disjoint (centerFiber G u) (centerFiber G v) := by
  rw [Set.disjoint_left]
  intro y hyu hyv
  exact huv (hyu.symm.trans hyv)

/-- Equivalently, a vertex cannot lie in two different center fibres. -/
theorem center_eq_of_mem_centerFibers
    {u v : X} {y : LineTwoVertex G}
    (hyu : y ∈ centerFiber G u) (hyv : y ∈ centerFiber G v) :
    u = v :=
  hyu.symm.trans hyv

/-- The center fibres form a genuine partition: every `L²(G)` vertex has
exactly one fibre label. -/
theorem existsUnique_mem_centerFiber (y : LineTwoVertex G) :
    ∃! u : X, y ∈ centerFiber G u := by
  refine ⟨center G y, mem_own_centerFiber G y, ?_⟩
  intro u hyu
  exact hyu.symm

/-- Root edges incident to `u`, retained as edges of `G`. -/
abbrev IncidentEdge (u : X) :=
  {e : G.edgeSet // u ∈ (e : G.edgeSet).1}

/-- Unordered pairs of two distinct root edges incident to `u`.  These are
the literal two-subsets of the incident-edge type, represented as a
non-diagonal `Sym2`. -/
def IncidentEdgeTwoSubset (u : X) :=
  {p : Sym2 (IncidentEdge G u) // ¬p.IsDiag}

private theorem all_edges_incident_of_mem_centerFiber
    (u : X) (y : centerFiber G u) :
    ∀ e ∈ y.1.1, u ∈ (e : G.edgeSet).1 := by
  intro e he
  have hinc := (mem_centerFiber_iff G u y.1).mp y.2
  have hout : e = y.1.1.out.1 ∨ e = y.1.1.out.2 := by
    have he' : e ∈ s(y.1.1.out.1, y.1.1.out.2) := by
      rwa [Sym2.mk, y.1.1.out_eq]
    exact Sym2.mem_iff.mp he'
  rcases hout with rfl | rfl
  · exact hinc.1
  · exact hinc.2

/-- Send a center-fibre vertex to its unordered pair of incident root edges. -/
noncomputable def centerFiberToIncidentPair
    (u : X) (y : centerFiber G u) : IncidentEdgeTwoSubset G u := by
  let hinc : ∀ e ∈ y.1.1, u ∈ (e : G.edgeSet).1 :=
    all_edges_incident_of_mem_centerFiber G u y
  refine ⟨y.1.1.attachWith hinc, ?_⟩
  intro hdiag
  have hmapped : (y.1.1.attachWith hinc).map Subtype.val = y.1.1 :=
    Sym2.attachWith_map_subtypeVal hinc
  have hmappedDiag : ((y.1.1.attachWith hinc).map Subtype.val).IsDiag :=
    hdiag.map
  exact G.lineGraph.not_isDiag_of_mem_edgeSet y.1.2
    (hmapped ▸ hmappedDiag)

private noncomputable def incidentPairToCenterFiber
    (u : X) (p : IncidentEdgeTwoSubset G u) : centerFiber G u := by
  rcases p with ⟨p, hp⟩
  let edgePair : Sym2 G.edgeSet := p.map Subtype.val
  have hedge : edgePair ∈ G.lineGraph.edgeSet := by
    induction p using Sym2.ind with
    | _ e f =>
        change G.lineGraph.Adj e.1 f.1
        apply SimpleGraph.lineGraph_adj_iff_exists.mpr
        constructor
        · intro hef
          apply hp
          exact Subtype.ext_iff.mpr hef
        · exact ⟨u, e.2, f.2⟩
  let y : LineTwoVertex G := ⟨edgePair, hedge⟩
  refine ⟨y, ?_⟩
  apply (center_eq_iff_mem_out G y u).mpr
  have hall : ∀ e ∈ edgePair, u ∈ (e : G.edgeSet).1 := by
    intro e he
    induction p using Sym2.ind with
    | _ a b =>
        change e ∈ s(a.1, b.1) at he
        rcases (Sym2.mem_iff.mp he) with rfl | rfl
        · exact a.2
        · exact b.2
  exact ⟨hall _ (Sym2.out_fst_mem edgePair),
    hall _ (Sym2.out_snd_mem edgePair)⟩

/-- The centre fibre over `u` is exactly the type of two-subsets of root
edges incident to `u`. -/
noncomputable def centerFiberEquivIncidentEdgeTwoSubset (u : X) :
    centerFiber G u ≃ IncidentEdgeTwoSubset G u where
  toFun := centerFiberToIncidentPair G u
  invFun := incidentPairToCenterFiber G u
  left_inv := by
    intro y
    apply Subtype.ext
    simp only [incidentPairToCenterFiber]
    apply Subtype.ext
    change ((centerFiberToIncidentPair G u y).1.map Subtype.val) = y.1.1
    exact Sym2.attachWith_map_subtypeVal
      (all_edges_incident_of_mem_centerFiber G u y)
  right_inv := by
    intro p
    apply Subtype.ext
    apply Sym2.map.injective Subtype.val_injective
    change
      (((p.1.map Subtype.val).attachWith _).map Subtype.val) =
        p.1.map Subtype.val
    exact Sym2.attachWith_map_subtypeVal _

end ILGTower.LineTwoCenter
