import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Canonical root wedges

Two adjacent vertices of a line graph are two distinct root edges with a
unique common endpoint.  This file packages that geometry.  The center is
chosen from the witnessed nonempty intersection and immediately proved
unique, so every subsequent construction is independent of the witness.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u} (G : SimpleGraph X)

/-- An ordered root wedge: a source edge and target edge which are adjacent
as vertices of the line graph. -/
structure RootWedge where
  source : G.edgeSet
  target : G.edgeSet
  adjacent : G.lineGraph.Adj source target

namespace RootWedge

variable {G}

/-- A witnessed common endpoint of the two wedge edges.  Uniqueness is proved
below, so this noncomputable choice has no observable ambiguity. -/
noncomputable def center (w : RootWedge G) : X :=
  Classical.choose
    (SimpleGraph.lineGraph_adj_iff_exists.mp w.adjacent).2

/-- The chosen center lies on the source edge. -/
theorem center_mem_source (w : RootWedge G) : w.center ∈ w.source.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp w.adjacent).2).1

/-- The chosen center lies on the target edge. -/
theorem center_mem_target (w : RootWedge G) : w.center ∈ w.target.1 :=
  (Classical.choose_spec
    (SimpleGraph.lineGraph_adj_iff_exists.mp w.adjacent).2).2

/-- The center is the unique common endpoint of the two distinct root edges. -/
theorem center_eq_of_mem_source_of_mem_target
    (w : RootWedge G) {x : X}
    (hsource : x ∈ w.source.1) (htarget : x ∈ w.target.1) :
    x = w.center := by
  by_contra hne
  have hedgeEq : w.source.1 = w.target.1 :=
    Sym2.eq_of_ne_mem hne hsource w.center_mem_source
      htarget w.center_mem_target
  exact w.adjacent.1 (Subtype.ext hedgeEq)

/-- Any two common-endpoint witnesses agree. -/
theorem common_endpoint_unique
    (w : RootWedge G) {x y : X}
    (hxs : x ∈ w.source.1) (hxt : x ∈ w.target.1)
    (hys : y ∈ w.source.1) (hyt : y ∈ w.target.1) :
    x = y :=
  (w.center_eq_of_mem_source_of_mem_target hxs hxt).trans
    (w.center_eq_of_mem_source_of_mem_target hys hyt).symm

/-- The non-central endpoint of the source edge. -/
noncomputable def sourceOuter (w : RootWedge G) : X :=
  Sym2.Mem.other w.center_mem_source

/-- The non-central endpoint of the target edge. -/
noncomputable def targetOuter (w : RootWedge G) : X :=
  Sym2.Mem.other w.center_mem_target

/-- Source-edge decomposition into center and outer endpoint. -/
theorem source_eq (w : RootWedge G) :
    w.source.1 = s(w.center, w.sourceOuter) := by
  exact (Sym2.other_spec w.center_mem_source).symm

/-- Target-edge decomposition into center and outer endpoint. -/
theorem target_eq (w : RootWedge G) :
    w.target.1 = s(w.center, w.targetOuter) := by
  exact (Sym2.other_spec w.center_mem_target).symm

theorem sourceOuter_mem_source (w : RootWedge G) :
    w.sourceOuter ∈ w.source.1 :=
  Sym2.other_mem w.center_mem_source

theorem targetOuter_mem_target (w : RootWedge G) :
    w.targetOuter ∈ w.target.1 :=
  Sym2.other_mem w.center_mem_target

theorem sourceOuter_ne_center (w : RootWedge G) :
    w.sourceOuter ≠ w.center :=
  Sym2.other_ne (G.not_isDiag_of_mem_edgeSet w.source.2)
    w.center_mem_source

theorem targetOuter_ne_center (w : RootWedge G) :
    w.targetOuter ≠ w.center :=
  Sym2.other_ne (G.not_isDiag_of_mem_edgeSet w.target.2)
    w.center_mem_target

theorem center_ne_sourceOuter (w : RootWedge G) :
    w.center ≠ w.sourceOuter := w.sourceOuter_ne_center.symm

theorem center_ne_targetOuter (w : RootWedge G) :
    w.center ≠ w.targetOuter := w.targetOuter_ne_center.symm

/-- The source outer endpoint cannot also lie on the target edge. -/
theorem sourceOuter_not_mem_target (w : RootWedge G) :
    w.sourceOuter ∉ w.target.1 := by
  intro h
  exact w.sourceOuter_ne_center
    (w.center_eq_of_mem_source_of_mem_target w.sourceOuter_mem_source h)

/-- The target outer endpoint cannot also lie on the source edge. -/
theorem targetOuter_not_mem_source (w : RootWedge G) :
    w.targetOuter ∉ w.source.1 := by
  intro h
  exact w.targetOuter_ne_center
    (w.center_eq_of_mem_source_of_mem_target h w.targetOuter_mem_target)

/-- The two outer endpoints of a wedge are distinct. -/
theorem sourceOuter_ne_targetOuter (w : RootWedge G) :
    w.sourceOuter ≠ w.targetOuter := by
  intro h
  apply w.sourceOuter_not_mem_target
  rw [h]
  exact w.targetOuter_mem_target

/-- Build a wedge from explicit root edges `uv` and `uw`. -/
def ofAdjacentEdges {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    RootWedge G where
  source := ⟨s(u, v), huv⟩
  target := ⟨s(u, w), huw⟩
  adjacent := SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨by
    intro hedge
    have hval := congrArg Subtype.val hedge
    rw [Sym2.eq_iff] at hval
    rcases hval with h | h
    · exact hvw h.2
    · exact huw.ne h.1, ⟨u, Sym2.mem_mk_left u v,
      Sym2.mem_mk_left u w⟩⟩

@[simp]
theorem ofAdjacentEdges_source {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    (ofAdjacentEdges huv huw hvw).source = ⟨s(u, v), huv⟩ := rfl

@[simp]
theorem ofAdjacentEdges_target {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    (ofAdjacentEdges huv huw hvw).target = ⟨s(u, w), huw⟩ := rfl

@[simp]
theorem ofAdjacentEdges_center {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    (ofAdjacentEdges huv huw hvw).center = u := by
  symm
  apply center_eq_of_mem_source_of_mem_target
  · exact Sym2.mem_mk_left u v
  · exact Sym2.mem_mk_left u w

@[simp]
theorem ofAdjacentEdges_sourceOuter {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    (ofAdjacentEdges huv huw hvw).sourceOuter = v := by
  let wedge := ofAdjacentEdges huv huw hvw
  have hmem := wedge.sourceOuter_mem_source
  have hne := wedge.sourceOuter_ne_center
  rw [ofAdjacentEdges_center] at hne
  change wedge.sourceOuter ∈ s(u, v) at hmem
  rcases (Sym2.mem_iff.mp hmem) with h | h
  · exact (hne h).elim
  · exact h

@[simp]
theorem ofAdjacentEdges_targetOuter {u v w : X}
    (huv : G.Adj u v) (huw : G.Adj u w) (hvw : v ≠ w) :
    (ofAdjacentEdges huv huw hvw).targetOuter = w := by
  let wedge := ofAdjacentEdges huv huw hvw
  have hmem := wedge.targetOuter_mem_target
  have hne := wedge.targetOuter_ne_center
  rw [ofAdjacentEdges_center] at hne
  change wedge.targetOuter ∈ s(u, w) at hmem
  rcases (Sym2.mem_iff.mp hmem) with h | h
  · exact (hne h).elim
  · exact h

/-- A wedge is closed when its two outer endpoints are adjacent in the root. -/
def IsClosed (w : RootWedge G) : Prop :=
  G.Adj w.sourceOuter w.targetOuter

/-- A wedge is open when its two outer endpoints are nonadjacent. -/
def IsOpen (w : RootWedge G) : Prop := ¬w.IsClosed

/-- In an open root wedge, a root edge is adjacent in the line graph to
both legs exactly when it is a third edge through the wedge center.  The
closed-wedge exception would be the edge joining the two outer endpoints. -/
theorem isOpen_commonNeighbor_iff
    (w : RootWedge G) (hOpen : w.IsOpen) (middle : G.edgeSet) :
    (G.lineGraph.Adj w.source middle ∧
        G.lineGraph.Adj middle w.target) ↔
      (w.center ∈ middle.1 ∧
        middle ≠ w.source ∧ middle ≠ w.target) := by
  constructor
  · rintro ⟨hsource, htarget⟩
    have hneSource : middle ≠ w.source := hsource.symm.ne
    have hneTarget : middle ≠ w.target := htarget.ne
    refine ⟨?_, hneSource, hneTarget⟩
    by_contra hcenter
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
    have hmiddle : middle.1 =
        s(w.sourceOuter, w.targetOuter) := by
      apply Sym2.eq_of_ne_mem w.sourceOuter_ne_targetOuter
      · simpa only [haOuter] using haMiddle
      · simpa only [hbOuter] using hbMiddle
      · exact Sym2.mem_mk_left _ _
      · exact Sym2.mem_mk_right _ _
    apply hOpen
    change G.Adj w.sourceOuter w.targetOuter
    rw [← G.mem_edgeSet]
    simpa only [hmiddle] using middle.2
  · rintro ⟨hcenter, hneSource, hneTarget⟩
    constructor
    · exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneSource.symm,
          ⟨w.center, w.center_mem_source, hcenter⟩⟩
    · exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneTarget,
          ⟨w.center, hcenter, w.center_mem_target⟩⟩

theorem isOpen_iff_not_isClosed (w : RootWedge G) :
    w.IsOpen ↔ ¬w.IsClosed := Iff.rfl

theorem isClosed_or_isOpen (w : RootWedge G) :
    w.IsClosed ∨ w.IsOpen := Classical.em _

noncomputable instance isClosedDecidable (w : RootWedge G) :
    Decidable w.IsClosed :=
  Classical.propDecidable _

noncomputable instance isOpenDecidable (w : RootWedge G) :
    Decidable w.IsOpen :=
  Classical.propDecidable _

/-- The closing root edge of a closed wedge. -/
noncomputable def closingEdge
    (w : RootWedge G) (hclosed : w.IsClosed) : G.edgeSet :=
  ⟨s(w.sourceOuter, w.targetOuter), hclosed⟩

@[simp]
theorem closingEdge_val (w : RootWedge G) (hclosed : w.IsClosed) :
    (w.closingEdge hclosed).1 = s(w.sourceOuter, w.targetOuter) := rfl

theorem sourceOuter_mem_closingEdge
    (w : RootWedge G) (hclosed : w.IsClosed) :
    w.sourceOuter ∈ (w.closingEdge hclosed).1 :=
  Sym2.mem_mk_left _ _

theorem targetOuter_mem_closingEdge
    (w : RootWedge G) (hclosed : w.IsClosed) :
    w.targetOuter ∈ (w.closingEdge hclosed).1 :=
  Sym2.mem_mk_right _ _

theorem center_not_mem_closingEdge
    (w : RootWedge G) (hclosed : w.IsClosed) :
    w.center ∉ (w.closingEdge hclosed).1 := by
  rw [closingEdge_val, Sym2.mem_iff]
  exact not_or_intro w.center_ne_sourceOuter w.center_ne_targetOuter

theorem closingEdge_ne_source
    (w : RootWedge G) (hclosed : w.IsClosed) :
    w.closingEdge hclosed ≠ w.source := by
  intro h
  apply w.center_not_mem_closingEdge hclosed
  rw [h]
  exact w.center_mem_source

theorem closingEdge_ne_target
    (w : RootWedge G) (hclosed : w.IsClosed) :
    w.closingEdge hclosed ≠ w.target := by
  intro h
  apply w.center_not_mem_closingEdge hclosed
  rw [h]
  exact w.center_mem_target

/-- A source leg is adjacent in the line graph to the closing edge. -/
theorem source_adj_closingEdge
    (w : RootWedge G) (hclosed : w.IsClosed) :
    G.lineGraph.Adj w.source (w.closingEdge hclosed) :=
  SimpleGraph.lineGraph_adj_iff_exists.mpr
    ⟨w.closingEdge_ne_source hclosed |>.symm,
      ⟨w.sourceOuter, w.sourceOuter_mem_source,
        w.sourceOuter_mem_closingEdge hclosed⟩⟩

/-- The closing edge is adjacent in the line graph to the target leg. -/
theorem closingEdge_adj_target
    (w : RootWedge G) (hclosed : w.IsClosed) :
    G.lineGraph.Adj (w.closingEdge hclosed) w.target :=
  SimpleGraph.lineGraph_adj_iff_exists.mpr
    ⟨w.closingEdge_ne_target hclosed,
      ⟨w.targetOuter, w.targetOuter_mem_closingEdge hclosed,
        w.targetOuter_mem_target⟩⟩

end RootWedge
end ILGProof.BackwardTransfer
