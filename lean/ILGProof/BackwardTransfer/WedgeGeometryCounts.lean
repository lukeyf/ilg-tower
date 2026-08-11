import ILGProof.BackwardTransfer.HighHighProjector
import ILGProof.BackwardTransfer.WedgeLocalData

/-!
# The high--high counting geometry of a mixed root wedge

This file isolates the graph-theoretic part of the mixed-wedge argument in
Appendix A.  It does not use coherent-algebra transport: it only describes
the two possible degree patterns and counts the high--high root edges seen
from their line-graph legs.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- An unordered-pair equality with one displayed entry shifted by one can
only use the exchanged matching.  This is the elementary degree-pair step
behind the two mixed-wedge patterns. -/
theorem sym2_eq_successor_exchange {low a b : Nat}
    (h : s(low, a) = s(low + 1, b)) :
    a = low + 1 ∧ b = low := by
  rcases Sym2.eq_iff.mp h with haligned | hexchanged
  · omega
  · exact ⟨hexchanged.2, hexchanged.1.symm⟩

/-- The closed realization of a mixed wedge: its center has degree `low`
and both outer endpoints have degree `low + 1`. -/
structure ClosedLowHighPattern (w : RootWedge G) (low : Nat) : Prop where
  isClosed : w.IsClosed
  centerDegree : G.degree w.center = low
  sourceOuterDegree : G.degree w.sourceOuter = low + 1
  targetOuterDegree : G.degree w.targetOuter = low + 1

/-- The open realization of a mixed wedge: its center has degree `low + 1`
and both outer endpoints have degree `low`. -/
structure OpenHighLowPattern (w : RootWedge G) (low : Nat) : Prop where
  isOpen : w.IsOpen
  centerDegree : G.degree w.center = low + 1
  sourceOuterDegree : G.degree w.sourceOuter = low
  targetOuterDegree : G.degree w.targetOuter = low

/-- High-degree neighbors of a root vertex.  In the mixed-wedge application
the high degree is `low + 1`. -/
def highNeighborFinset (high : Nat) (vertex : X) : Finset X :=
  (G.neighborFinset vertex).filter fun other => G.degree other = high

@[simp]
theorem mem_highNeighborFinset_iff (high : Nat) (vertex other : X) :
    other ∈ highNeighborFinset G high vertex ↔
      G.Adj vertex other ∧ G.degree other = high := by
  simp [highNeighborFinset, SimpleGraph.mem_neighborFinset]

/-- A high-neighbor finset of cardinality one has a canonical graph-theoretic
description: its sole member is adjacent to the base vertex and has the
prescribed degree. -/
theorem exists_unique_highNeighbor_of_card_eq_one
    {high : Nat} {vertex : X}
    (hcard : (highNeighborFinset G high vertex).card = 1) :
    ∃ other : X,
      highNeighborFinset G high vertex = {other} ∧
        G.Adj vertex other ∧ G.degree other = high := by
  obtain ⟨other, hsingleton⟩ := Finset.card_eq_one.mp hcard
  refine ⟨other, hsingleton, ?_⟩
  apply (mem_highNeighborFinset_iff G high vertex other).mp
  rw [hsingleton]
  simp

/-- Two members of a one-element finset are equal. -/
private theorem eq_of_mem_of_mem_of_card_eq_one
    {Z : Type*} [DecidableEq Z] {S : Finset Z} {a b : Z}
    (ha : a ∈ S) (hb : b ∈ S) (hcard : S.card = 1) : a = b := by
  obtain ⟨x, hx⟩ := Finset.card_eq_one.mp hcard
  rw [hx] at ha hb
  exact (Finset.mem_singleton.mp ha).trans (Finset.mem_singleton.mp hb).symm

/-- Every endpoint of a high--high edge has the prescribed high degree. -/
theorem IsHighHighEdge.degree_eq_of_mem {high : Nat} {edge : G.edgeSet}
    (hhigh : IsHighHighEdge G high edge) {vertex : X}
    (hvertex : vertex ∈ edge.1) :
    G.degree vertex = high := by
  rcases edge with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ u v =>
      change vertex ∈ s(u, v) at hvertex
      change s(G.degree u, G.degree v) = s(high, high) at hhigh
      rcases Sym2.mem_iff.mp hvertex with rfl | rfl <;>
        rcases Sym2.eq_iff.mp hhigh with haligned | hexchanged <;>
        simp_all

/-- With a unique high-degree neighbor at `vertex`, any two high--high edges
through `vertex` coincide. -/
theorem IsHighHighEdge.eq_of_common_vertex_of_highNeighbor_card_eq_one
    {high : Nat} {edge other : G.edgeSet} {vertex : X}
    (hedge : IsHighHighEdge G high edge)
    (hother : IsHighHighEdge G high other)
    (hvertexEdge : vertex ∈ edge.1) (hvertexOther : vertex ∈ other.1)
    (hcard : (highNeighborFinset G high vertex).card = 1) :
    edge = other := by
  let edgeOuter := Sym2.Mem.other hvertexEdge
  let otherOuter := Sym2.Mem.other hvertexOther
  have hedgeOuterMem : edgeOuter ∈ highNeighborFinset G high vertex := by
    rw [mem_highNeighborFinset_iff]
    constructor
    · rw [← G.mem_edgeSet, Sym2.other_spec hvertexEdge]
      exact edge.2
    · exact hedge.degree_eq_of_mem G (Sym2.other_mem hvertexEdge)
  have hotherOuterMem : otherOuter ∈ highNeighborFinset G high vertex := by
    rw [mem_highNeighborFinset_iff]
    constructor
    · rw [← G.mem_edgeSet, Sym2.other_spec hvertexOther]
      exact other.2
    · exact hother.degree_eq_of_mem G (Sym2.other_mem hvertexOther)
  have houter : edgeOuter = otherOuter :=
    eq_of_mem_of_mem_of_card_eq_one hedgeOuterMem hotherOuterMem hcard
  apply Subtype.ext
  calc
    edge.1 = s(vertex, edgeOuter) := (Sym2.other_spec hvertexEdge).symm
    _ = s(vertex, otherOuter) := by rw [houter]
    _ = other.1 := Sym2.other_spec hvertexOther

/-- A common line neighbor of the two wedge legs either passes through the
wedge center or is the edge joining the two outer endpoints. -/
theorem RootWedge.commonNeighbor_center_or_outerPair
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

/-- A high--high edge adjacent to the source leg of a closed low--high wedge
must meet that leg at its high outer endpoint. -/
theorem ClosedLowHighPattern.sourceOuter_mem_of_source_adj_highHigh
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low)
    {middle : G.edgeSet} (hadj : G.lineGraph.Adj w.source middle)
    (hhigh : IsHighHighEdge G (low + 1) middle) :
    w.sourceOuter ∈ middle.1 := by
  obtain ⟨a, haSource, haMiddle⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  rw [w.source_eq, Sym2.mem_iff] at haSource
  rcases haSource with haCenter | haOuter
  · have haDegree := hhigh.degree_eq_of_mem G haMiddle
    rw [haCenter, pattern.centerDegree] at haDegree
    omega
  · simpa only [haOuter] using haMiddle

/-- The target-leg counterpart of
`sourceOuter_mem_of_source_adj_highHigh`. -/
theorem ClosedLowHighPattern.targetOuter_mem_of_highHigh_adj_target
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low)
    {middle : G.edgeSet} (hadj : G.lineGraph.Adj middle w.target)
    (hhigh : IsHighHighEdge G (low + 1) middle) :
    w.targetOuter ∈ middle.1 := by
  obtain ⟨a, haMiddle, haTarget⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  rw [w.target_eq, Sym2.mem_iff] at haTarget
  rcases haTarget with haCenter | haOuter
  · have haDegree := hhigh.degree_eq_of_mem G haMiddle
    rw [haCenter, pattern.centerDegree] at haDegree
    omega
  · simpa only [haOuter] using haMiddle

/-- In the closed low--high pattern, the closing edge is high--high. -/
theorem ClosedLowHighPattern.closingEdge_isHighHigh
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low) :
    IsHighHighEdge G (low + 1) (w.closingEdge pattern.isClosed) := by
  unfold IsHighHighEdge edgeEndpointDegrees
  rw [RootWedge.closingEdge_val]
  simp [pattern.sourceOuterDegree, pattern.targetOuterDegree]

/-- In the closed low--high pattern, the closing edge is the only high--high
edge adjacent to both wedge legs. -/
theorem ClosedLowHighPattern.highHighCommonNeighborFinset_eq_singleton
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low) :
    highHighCommonNeighborFinset G (low + 1) w.source w.target =
      {w.closingEdge pattern.isClosed} := by
  classical
  ext middle
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and, Finset.mem_singleton]
  constructor
  · rintro ⟨hsource, hhigh, htarget⟩
    rcases RootWedge.commonNeighbor_center_or_outerPair G w middle
        hsource htarget with
      hcenter | houter
    · have hdegree := hhigh.degree_eq_of_mem G hcenter
      rw [pattern.centerDegree] at hdegree
      omega
    · apply Subtype.ext
      simpa only [RootWedge.closingEdge_val] using houter
  · rintro rfl
    exact ⟨w.source_adj_closingEdge pattern.isClosed,
      pattern.closingEdge_isHighHigh G,
      w.closingEdge_adj_target pattern.isClosed⟩

/-- The closed low--high wedge has exactly one common high--high line
neighbor. -/
@[simp]
theorem ClosedLowHighPattern.highHighCommonNeighborCount_eq_one
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low) :
    highHighCommonNeighborCount G (low + 1) w.source w.target = 1 := by
  rw [highHighCommonNeighborCount,
    pattern.highHighCommonNeighborFinset_eq_singleton G]
  simp

/-- For a mixed-degree edge `uv` whose high endpoint is `v`, the high--high
line neighbors of the edge are in bijection with the high-degree root
neighbors of `v`. -/
theorem highHighCommonNeighborCount_self_mk
    {u v : X} (huv : G.Adj u v) {high : Nat}
    (hu : G.degree u ≠ high) (hv : G.degree v = high) :
    highHighCommonNeighborCount G high
        (⟨s(u, v), huv⟩ : G.edgeSet) (⟨s(u, v), huv⟩ : G.edgeSet) =
      (highNeighborFinset G high v).card := by
  classical
  let edge : G.edgeSet := ⟨s(u, v), huv⟩
  let common := highHighCommonNeighborFinset G high edge edge
  let neighbors := highNeighborFinset G high v
  have hvMiddle (middle : {middle : G.edgeSet // middle ∈ common}) :
      v ∈ middle.1.1 := by
    have hmiddle :
        G.lineGraph.Adj edge middle.1 ∧
          IsHighHighEdge G high middle.1 ∧
          G.lineGraph.Adj middle.1 edge := by
      simpa only [common, highHighCommonNeighborFinset,
        Finset.mem_filter, Finset.mem_univ, true_and] using middle.2
    obtain ⟨a, haEdge, haMiddle⟩ :=
      (SimpleGraph.lineGraph_adj_iff_exists.mp hmiddle.1).2
    have haDegree := hmiddle.2.1.degree_eq_of_mem G haMiddle
    change a ∈ s(u, v) at haEdge
    rcases Sym2.mem_iff.mp haEdge with hau | hav
    · subst a
      exact (hu haDegree).elim
    · simpa only [hav] using haMiddle
  let toNeighbor :
      {middle : G.edgeSet // middle ∈ common} →
        {other : X // other ∈ neighbors} :=
    fun middle =>
      ⟨Sym2.Mem.other (hvMiddle middle), by
        rw [mem_highNeighborFinset_iff]
        constructor
        · rw [← G.mem_edgeSet, Sym2.other_spec (hvMiddle middle)]
          exact middle.1.2
        · have hprops :
              G.lineGraph.Adj edge middle.1 ∧
                IsHighHighEdge G high middle.1 ∧
                G.lineGraph.Adj middle.1 edge := by
            simpa only [common, highHighCommonNeighborFinset,
              Finset.mem_filter, Finset.mem_univ, true_and] using middle.2
          have hmiddle : IsHighHighEdge G high middle.1 := hprops.2.1
          exact hmiddle.degree_eq_of_mem G
            (Sym2.other_mem (hvMiddle middle))⟩
  let fromNeighbor :
      {other : X // other ∈ neighbors} →
        {middle : G.edgeSet // middle ∈ common} :=
    fun other => by
      have hother := (mem_highNeighborFinset_iff G high v other.1).mp other.2
      let middle : G.edgeSet := ⟨s(v, other.1), hother.1⟩
      have hmiddleHigh : IsHighHighEdge G high middle := by
        unfold IsHighHighEdge edgeEndpointDegrees
        simp [middle, hv, hother.2]
      have hne : edge ≠ middle := by
        intro heq
        have hedgeHigh : IsHighHighEdge G high edge := by
          simpa only [heq] using hmiddleHigh
        exact hu (hedgeHigh.degree_eq_of_mem G (Sym2.mem_mk_left u v))
      have hadj : G.lineGraph.Adj edge middle :=
        SimpleGraph.lineGraph_adj_iff_exists.mpr
          ⟨hne, ⟨v, Sym2.mem_mk_right u v,
            Sym2.mem_mk_left v other.1⟩⟩
      refine ⟨middle, ?_⟩
      simp only [common, highHighCommonNeighborFinset,
        Finset.mem_filter, Finset.mem_univ, true_and]
      exact ⟨hadj, hmiddleHigh, hadj.symm⟩
  let equivalence :
      {middle : G.edgeSet // middle ∈ common} ≃
        {other : X // other ∈ neighbors} :=
    { toFun := toNeighbor
      invFun := fromNeighbor
      left_inv := by
        intro middle
        apply Subtype.ext
        apply Subtype.ext
        exact Sym2.other_spec (hvMiddle middle)
      right_inv := by
        intro other
        apply Subtype.ext
        apply Sym2.congr_right.mp
        exact Sym2.other_spec (hvMiddle (fromNeighbor other)) }
  change common.card = neighbors.card
  simpa only [Fintype.card_coe] using Fintype.card_congr equivalence

/-- Self-count for a source leg in the closed low--high pattern. -/
theorem ClosedLowHighPattern.highHighCommonNeighborCount_source_self
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low) :
    highHighCommonNeighborCount G (low + 1) w.source w.source =
      (highNeighborFinset G (low + 1) w.sourceOuter).card := by
  let source : G.edgeSet :=
    ⟨s(w.center, w.sourceOuter), w.center_adj_sourceOuter⟩
  have hsource : source = w.source := by
    apply Subtype.ext
    exact w.source_eq.symm
  have hlow : G.degree w.center ≠ low + 1 := by
    rw [pattern.centerDegree]
    omega
  have hcount := highHighCommonNeighborCount_self_mk G
    w.center_adj_sourceOuter hlow pattern.sourceOuterDegree
  change highHighCommonNeighborCount G (low + 1) source source =
    (highNeighborFinset G (low + 1) w.sourceOuter).card at hcount
  simpa only [hsource] using hcount

/-- Self-count for a target leg in the closed low--high pattern. -/
theorem ClosedLowHighPattern.highHighCommonNeighborCount_target_self
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low) :
    highHighCommonNeighborCount G (low + 1) w.target w.target =
      (highNeighborFinset G (low + 1) w.targetOuter).card := by
  let target : G.edgeSet :=
    ⟨s(w.center, w.targetOuter), w.center_adj_targetOuter⟩
  have htarget : target = w.target := by
    apply Subtype.ext
    exact w.target_eq.symm
  have hlow : G.degree w.center ≠ low + 1 := by
    rw [pattern.centerDegree]
    omega
  have hcount := highHighCommonNeighborCount_self_mk G
    w.center_adj_targetOuter hlow pattern.targetOuterDegree
  change highHighCommonNeighborCount G (low + 1) target target =
    (highNeighborFinset G (low + 1) w.targetOuter).card at hcount
  simpa only [htarget] using hcount

/-- For an open high--low wedge, imposing the second leg does not remove any
high--high common neighbor of the source leg with itself: every such edge
already passes through the high center. -/
theorem OpenHighLowPattern.highHighCommonNeighborFinset_eq_source_self
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low) :
    highHighCommonNeighborFinset G (low + 1) w.source w.target =
      highHighCommonNeighborFinset G (low + 1) w.source w.source := by
  classical
  ext middle
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hsource, hhigh, htarget⟩
    exact ⟨hsource, hhigh, hsource.symm⟩
  · rintro ⟨hsource, hhigh, _⟩
    obtain ⟨a, haSource, haMiddle⟩ :=
      (SimpleGraph.lineGraph_adj_iff_exists.mp hsource).2
    have hcenter : w.center ∈ middle.1 := by
      rw [w.source_eq, Sym2.mem_iff] at haSource
      rcases haSource with haCenter | haOuter
      · simpa only [haCenter] using haMiddle
      · have haDegree := hhigh.degree_eq_of_mem G haMiddle
        rw [haOuter, pattern.sourceOuterDegree] at haDegree
        omega
    have hneTarget : middle ≠ w.target := by
      intro heq
      subst middle
      have hdegree := hhigh.degree_eq_of_mem G w.targetOuter_mem_target
      rw [pattern.targetOuterDegree] at hdegree
      omega
    refine ⟨hsource, hhigh, ?_⟩
    exact SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hneTarget, ⟨w.center, hcenter, w.center_mem_target⟩⟩

/-- The common high--high count of an open high--low wedge is the number of
high-degree neighbors of its center. -/
theorem OpenHighLowPattern.highHighCommonNeighborCount_eq_highNeighbors
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low) :
    highHighCommonNeighborCount G (low + 1) w.source w.target =
      (highNeighborFinset G (low + 1) w.center).card := by
  rw [highHighCommonNeighborCount,
    pattern.highHighCommonNeighborFinset_eq_source_self G,
    ← highHighCommonNeighborCount]
  let source : G.edgeSet :=
    ⟨s(w.sourceOuter, w.center), w.center_adj_sourceOuter.symm⟩
  have hsource : source = w.source := by
    apply Subtype.ext
    rw [w.source_eq]
    exact Sym2.eq_swap
  have hlow : G.degree w.sourceOuter ≠ low + 1 := by
    rw [pattern.sourceOuterDegree]
    omega
  have hcount := highHighCommonNeighborCount_self_mk G
    w.center_adj_sourceOuter.symm hlow pattern.centerDegree
  change highHighCommonNeighborCount G (low + 1) source source =
    (highNeighborFinset G (low + 1) w.center).card at hcount
  simpa only [hsource] using hcount

/-- Self-count for the target leg in the open high--low pattern. -/
theorem OpenHighLowPattern.highHighCommonNeighborCount_target_self
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low) :
    highHighCommonNeighborCount G (low + 1) w.target w.target =
      (highNeighborFinset G (low + 1) w.center).card := by
  let target : G.edgeSet :=
    ⟨s(w.targetOuter, w.center), w.center_adj_targetOuter.symm⟩
  have htarget : target = w.target := by
    apply Subtype.ext
    rw [w.target_eq]
    exact Sym2.eq_swap
  have hlow : G.degree w.targetOuter ≠ low + 1 := by
    rw [pattern.targetOuterDegree]
    omega
  have hcount := highHighCommonNeighborCount_self_mk G
    w.center_adj_targetOuter.symm hlow pattern.centerDegree
  change highHighCommonNeighborCount G (low + 1) target target =
    (highNeighborFinset G (low + 1) w.center).card at hcount
  simpa only [htarget] using hcount

/-- A high--high edge adjacent to the source leg of an open high--low wedge
must meet it at the high center. -/
theorem OpenHighLowPattern.center_mem_of_source_adj_highHigh
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    {middle : G.edgeSet} (hadj : G.lineGraph.Adj w.source middle)
    (hhigh : IsHighHighEdge G (low + 1) middle) :
    w.center ∈ middle.1 := by
  obtain ⟨a, haSource, haMiddle⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  rw [w.source_eq, Sym2.mem_iff] at haSource
  rcases haSource with haCenter | haOuter
  · simpa only [haCenter] using haMiddle
  · have haDegree := hhigh.degree_eq_of_mem G haMiddle
    rw [haOuter, pattern.sourceOuterDegree] at haDegree
    omega

/-- The target-leg counterpart of
`center_mem_of_source_adj_highHigh`. -/
theorem OpenHighLowPattern.center_mem_of_highHigh_adj_target
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    {middle : G.edgeSet} (hadj : G.lineGraph.Adj middle w.target)
    (hhigh : IsHighHighEdge G (low + 1) middle) :
    w.center ∈ middle.1 := by
  obtain ⟨a, haMiddle, haTarget⟩ :=
    (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
  rw [w.target_eq, Sym2.mem_iff] at haTarget
  rcases haTarget with haCenter | haOuter
  · simpa only [haCenter] using haMiddle
  · have haDegree := hhigh.degree_eq_of_mem G haMiddle
    rw [haOuter, pattern.targetOuterDegree] at haDegree
    omega

/-- The high--high common-neighbor finset is symmetric in its two displayed
line vertices. -/
theorem highHighCommonNeighborFinset_comm (high : Nat)
    (edge other : G.edgeSet) :
    highHighCommonNeighborFinset G high edge other =
      highHighCommonNeighborFinset G high other edge := by
  classical
  ext middle
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hleft, hhigh, hright⟩
    exact ⟨hright.symm, hhigh, hleft.symm⟩
  · rintro ⟨hright, hhigh, hleft⟩
    exact ⟨hleft.symm, hhigh, hright.symm⟩

theorem highHighCommonNeighborCount_comm (high : Nat)
    (edge other : G.edgeSet) :
    highHighCommonNeighborCount G high edge other =
      highHighCommonNeighborCount G high other edge := by
  unfold highHighCommonNeighborCount
  rw [highHighCommonNeighborFinset_comm G]

/-- At the high center of an open pattern, two non-high edges see exactly
one common high--high edge when the center has one high-degree neighbor. -/
theorem OpenHighLowPattern.source_commonCount_eq_one_of_center_mem_of_not_high
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    {middle : G.edgeSet} (hcenter : w.center ∈ middle.1)
    (hmiddle : ¬IsHighHighEdge G (low + 1) middle)
    (hunique : (highNeighborFinset G (low + 1) w.center).card = 1) :
    highHighCommonNeighborCount G (low + 1) w.source middle = 1 := by
  classical
  obtain ⟨highOuter, hsingleton, hcenterHighOuter, houterDegree⟩ :=
    exists_unique_highNeighbor_of_card_eq_one G hunique
  let highEdge : G.edgeSet :=
    ⟨s(w.center, highOuter), hcenterHighOuter⟩
  have hhighEdge : IsHighHighEdge G (low + 1) highEdge := by
    unfold IsHighHighEdge edgeEndpointDegrees
    simp [highEdge, pattern.centerDegree, houterDegree]
  have hsourceNotHigh : ¬IsHighHighEdge G (low + 1) w.source := by
    intro hsource
    have hdegree := hsource.degree_eq_of_mem G w.sourceOuter_mem_source
    rw [pattern.sourceOuterDegree] at hdegree
    omega
  have hsourceHighEdge : G.lineGraph.Adj w.source highEdge := by
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨w.center, w.center_mem_source,
      Sym2.mem_mk_left w.center highOuter⟩⟩
    intro heq
    apply hsourceNotHigh
    simpa only [heq] using hhighEdge
  have hhighEdgeMiddle : G.lineGraph.Adj highEdge middle := by
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨w.center, Sym2.mem_mk_left w.center highOuter,
      hcenter⟩⟩
    intro heq
    apply hmiddle
    simpa only [← heq] using hhighEdge
  have hfinset :
      highHighCommonNeighborFinset G (low + 1) w.source middle =
        {highEdge} := by
    ext common
    simp only [highHighCommonNeighborFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨hsource, hcommonHigh, _⟩
      have hcommonCenter :=
        pattern.center_mem_of_source_adj_highHigh G hsource hcommonHigh
      apply hcommonHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one G
        hhighEdge hcommonCenter (Sym2.mem_mk_left _ _) hunique
    · rintro rfl
      exact ⟨hsourceHighEdge, hhighEdge, hhighEdgeMiddle⟩
  unfold highHighCommonNeighborCount
  rw [hfinset]
  simp

/-- If the second edge is itself the center's unique high--high edge, the
common high--high count with the non-high source leg is zero. -/
theorem OpenHighLowPattern.source_commonCount_eq_zero_of_center_mem_of_high
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    {middle : G.edgeSet} (hcenter : w.center ∈ middle.1)
    (hmiddle : IsHighHighEdge G (low + 1) middle)
    (hunique : (highNeighborFinset G (low + 1) w.center).card = 1) :
    highHighCommonNeighborCount G (low + 1) w.source middle = 0 := by
  classical
  unfold highHighCommonNeighborCount
  apply Finset.card_eq_zero.mpr
  apply Finset.ext
  intro common
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hsource, hcommonHigh, hcommonMiddle⟩
    exfalso
    have hcommonCenter :=
      pattern.center_mem_of_source_adj_highHigh G hsource hcommonHigh
    have heq := hcommonHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one
      G hmiddle hcommonCenter hcenter hunique
    exact hcommonMiddle.ne heq
  · intro hmem
    simp at hmem

/-- Target-leg version of the preceding one-count lemma. -/
theorem OpenHighLowPattern.target_commonCount_eq_one_of_center_mem_of_not_high
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    {middle : G.edgeSet} (hcenter : w.center ∈ middle.1)
    (hmiddle : ¬IsHighHighEdge G (low + 1) middle)
    (hunique : (highNeighborFinset G (low + 1) w.center).card = 1) :
    highHighCommonNeighborCount G (low + 1) middle w.target = 1 := by
  classical
  obtain ⟨highOuter, _, hcenterHighOuter, houterDegree⟩ :=
    exists_unique_highNeighbor_of_card_eq_one G hunique
  let highEdge : G.edgeSet :=
    ⟨s(w.center, highOuter), hcenterHighOuter⟩
  have hhighEdge : IsHighHighEdge G (low + 1) highEdge := by
    unfold IsHighHighEdge edgeEndpointDegrees
    simp [highEdge, pattern.centerDegree, houterDegree]
  have htargetNotHigh : ¬IsHighHighEdge G (low + 1) w.target := by
    intro htarget
    have hdegree := htarget.degree_eq_of_mem G w.targetOuter_mem_target
    rw [pattern.targetOuterDegree] at hdegree
    omega
  have hmiddleHighEdge : G.lineGraph.Adj middle highEdge := by
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨w.center, hcenter,
      Sym2.mem_mk_left w.center highOuter⟩⟩
    intro heq
    apply hmiddle
    simpa only [heq] using hhighEdge
  have hhighEdgeTarget : G.lineGraph.Adj highEdge w.target := by
    apply SimpleGraph.lineGraph_adj_iff_exists.mpr
    refine ⟨?_, ⟨w.center, Sym2.mem_mk_left w.center highOuter,
      w.center_mem_target⟩⟩
    intro heq
    apply htargetNotHigh
    simpa only [← heq] using hhighEdge
  have hfinset :
      highHighCommonNeighborFinset G (low + 1) middle w.target =
        {highEdge} := by
    ext common
    simp only [highHighCommonNeighborFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨_, hcommonHigh, htarget⟩
      have hcommonCenter :=
        pattern.center_mem_of_highHigh_adj_target G htarget hcommonHigh
      apply hcommonHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one G
        hhighEdge hcommonCenter (Sym2.mem_mk_left _ _) hunique
    · rintro rfl
      exact ⟨hmiddleHighEdge, hhighEdge, hhighEdgeTarget⟩
  unfold highHighCommonNeighborCount
  rw [hfinset]
  simp

/-- Root neighbors of the open center that correspond to two-step
intermediates after the two low outer neighbors and the unique high neighbor
have been excluded. -/
def openTwoStepNeighborFinset (w : RootWedge G) (low : Nat) : Finset X :=
  (((G.neighborFinset w.center).erase w.sourceOuter).erase w.targetOuter).filter
    fun other => G.degree other ≠ low + 1

/-- When the open center has one high-degree neighbor, the eligible center
neighbors have cardinality `low - 2`, written without truncated subtraction
in the form used by the mixed-wedge argument. -/
theorem OpenHighLowPattern.openTwoStepNeighborFinset_card_add_two
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    (hunique : (highNeighborFinset G (low + 1) w.center).card = 1) :
    (openTwoStepNeighborFinset G w low).card + 2 = low := by
  classical
  let base :=
    ((G.neighborFinset w.center).erase w.sourceOuter).erase w.targetOuter
  have hsourceMem : w.sourceOuter ∈ G.neighborFinset w.center :=
    (SimpleGraph.mem_neighborFinset G _ _).2 w.center_adj_sourceOuter
  have htargetMem :
      w.targetOuter ∈ (G.neighborFinset w.center).erase w.sourceOuter := by
    rw [Finset.mem_erase, SimpleGraph.mem_neighborFinset]
    exact ⟨w.sourceOuter_ne_targetOuter.symm, w.center_adj_targetOuter⟩
  have hbaseCard : base.card = G.degree w.center - 2 := by
    dsimp only [base]
    rw [Finset.card_erase_of_mem htargetMem,
      Finset.card_erase_of_mem hsourceMem,
      G.card_neighborFinset_eq_degree]
    omega
  have hfilterHigh :
      base.filter (fun other => G.degree other = low + 1) =
        highNeighborFinset G (low + 1) w.center := by
    ext other
    simp only [base, Finset.mem_filter, Finset.mem_erase,
      SimpleGraph.mem_neighborFinset, mem_highNeighborFinset_iff]
    constructor
    · rintro ⟨⟨hneTarget, hneSource, hadj⟩, hdegree⟩
      exact ⟨hadj, hdegree⟩
    · rintro ⟨hadj, hdegree⟩
      refine ⟨⟨?_, ?_, hadj⟩, hdegree⟩
      · intro heq
        rw [heq, pattern.targetOuterDegree] at hdegree
        omega
      · intro heq
        rw [heq, pattern.sourceOuterDegree] at hdegree
        omega
  have hpartition :
      1 + (base.filter fun other => G.degree other ≠ low + 1).card =
        (low + 1) - 2 := by
    calc
      1 + (base.filter fun other => G.degree other ≠ low + 1).card =
          (base.filter fun other => G.degree other = low + 1).card +
            (base.filter fun other => ¬G.degree other = low + 1).card := by
        rw [hfilterHigh, hunique]
      _ = base.card := Finset.card_filter_add_card_filter_not
        (s := base) (fun other => G.degree other = low + 1)
      _ = G.degree w.center - 2 := hbaseCard
      _ = (low + 1) - 2 := by rw [pattern.centerDegree]
  change
    (base.filter fun other => G.degree other ≠ low + 1).card + 2 = low
  omega

/-- Under the one-high-neighbor conclusion of the Gram stage, a closed
low--high wedge has no two-step walk in the unique-high--high relation. -/
theorem ClosedLowHighPattern.uniqueHighHighTwoStepCount_eq_zero
    {w : RootWedge G} {low : Nat} (pattern : ClosedLowHighPattern G w low)
    (hsourceUnique :
      (highNeighborFinset G (low + 1) w.sourceOuter).card = 1) :
    uniqueHighHighTwoStepCount G (low + 1) w.source w.target = 0 := by
  classical
  unfold uniqueHighHighTwoStepCount
  apply Finset.card_eq_zero.mpr
  apply Finset.ext
  intro middle
  simp only [uniqueHighHighTwoStepFinset, Finset.mem_filter,
    Finset.mem_univ, true_and,
    uniqueHighHighStepPredicate]
  constructor
  · rintro ⟨⟨hsource, hsourceCount⟩, ⟨htarget, _⟩⟩
    exfalso
    by_cases hmiddleHigh : IsHighHighEdge G (low + 1) middle
    · change (highHighCommonNeighborFinset G (low + 1)
        w.source middle).card = 1 at hsourceCount
      obtain ⟨common, hcommon⟩ := Finset.card_eq_one.mp hsourceCount
      have hcommonMem : common ∈
          highHighCommonNeighborFinset G (low + 1) w.source middle := by
        rw [hcommon]
        simp
      have hcommonData :
          G.lineGraph.Adj w.source common ∧
            IsHighHighEdge G (low + 1) common ∧
            G.lineGraph.Adj common middle := by
        simpa only [highHighCommonNeighborFinset, Finset.mem_filter,
          Finset.mem_univ, true_and] using hcommonMem
      have hmiddleOuter :=
        pattern.sourceOuter_mem_of_source_adj_highHigh G hsource hmiddleHigh
      have hcommonOuter :=
        pattern.sourceOuter_mem_of_source_adj_highHigh G
          hcommonData.1 hcommonData.2.1
      have heq := hmiddleHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one
        G hcommonData.2.1 hmiddleOuter hcommonOuter hsourceUnique
      exact hcommonData.2.2.ne heq.symm
    · have hcenter : w.center ∈ middle.1 := by
        rcases RootWedge.commonNeighbor_center_or_outerPair G w middle
            hsource htarget with hcenter | houter
        · exact hcenter
        · have heq : middle = w.closingEdge pattern.isClosed := by
            apply Subtype.ext
            simpa only [RootWedge.closingEdge_val] using houter
          have hhigh : IsHighHighEdge G (low + 1) middle := by
            rw [heq]
            exact pattern.closingEdge_isHighHigh G
          exact (hmiddleHigh hhigh).elim
      change (highHighCommonNeighborFinset G (low + 1)
        w.source middle).card = 1 at hsourceCount
      obtain ⟨common, hcommon⟩ := Finset.card_eq_one.mp hsourceCount
      have hcommonMem : common ∈
          highHighCommonNeighborFinset G (low + 1) w.source middle := by
        rw [hcommon]
        simp
      have hcommonData :
          G.lineGraph.Adj w.source common ∧
            IsHighHighEdge G (low + 1) common ∧
            G.lineGraph.Adj common middle := by
        simpa only [highHighCommonNeighborFinset, Finset.mem_filter,
          Finset.mem_univ, true_and] using hcommonMem
      have hsourceOuterCommon :=
        pattern.sourceOuter_mem_of_source_adj_highHigh G
          hcommonData.1 hcommonData.2.1
      obtain ⟨a, haCommon, haMiddle⟩ :=
        (SimpleGraph.lineGraph_adj_iff_exists.mp hcommonData.2.2).2
      have haDegree := hcommonData.2.1.degree_eq_of_mem G haCommon
      have haNeCenter : a ≠ w.center := by
        intro ha
        rw [ha, pattern.centerDegree] at haDegree
        omega
      have haNeSourceOuter : a ≠ w.sourceOuter := by
        intro ha
        have hmiddleVal : middle.1 = w.source.1 :=
          Sym2.eq_of_ne_mem w.center_ne_sourceOuter hcenter
            (by simpa only [ha] using haMiddle)
            w.center_mem_source w.sourceOuter_mem_source
        exact hsource.ne (Subtype.ext hmiddleVal).symm
      have hcommonVal : common.1 = s(w.sourceOuter, a) :=
        Sym2.eq_of_ne_mem haNeSourceOuter.symm hsourceOuterCommon haCommon
          (Sym2.mem_mk_left _ _) (Sym2.mem_mk_right _ _)
      have haNeighbor : a ∈ highNeighborFinset G (low + 1) w.sourceOuter := by
        rw [mem_highNeighborFinset_iff]
        refine ⟨?_, haDegree⟩
        rw [← G.mem_edgeSet, ← hcommonVal]
        exact common.2
      have htargetNeighbor :
          w.targetOuter ∈ highNeighborFinset G (low + 1) w.sourceOuter := by
        rw [mem_highNeighborFinset_iff]
        exact ⟨pattern.isClosed, pattern.targetOuterDegree⟩
      have haTarget : a = w.targetOuter :=
        eq_of_mem_of_mem_of_card_eq_one haNeighbor htargetNeighbor hsourceUnique
      have hmiddleVal : middle.1 = w.target.1 :=
        Sym2.eq_of_ne_mem w.center_ne_targetOuter hcenter
          (by simpa only [haTarget] using haMiddle)
          w.center_mem_target w.targetOuter_mem_target
      exact htarget.ne (Subtype.ext hmiddleVal)
  · intro hmem
    simp at hmem

/-- Under the one-high-neighbor conclusion of the Gram stage, an open
high--low wedge has exactly `low - 2` two-step intermediates in the
unique-high--high relation.  The additive statement avoids truncated
subtraction and is the form used in the mixed-wedge contradiction. -/
theorem OpenHighLowPattern.uniqueHighHighTwoStepCount_add_two
    {w : RootWedge G} {low : Nat} (pattern : OpenHighLowPattern G w low)
    (hcenterUnique :
      (highNeighborFinset G (low + 1) w.center).card = 1) :
    uniqueHighHighTwoStepCount G (low + 1) w.source w.target + 2 = low := by
  classical
  obtain ⟨q, _, hcenterQ, hqDegree⟩ :=
    exists_unique_highNeighbor_of_card_eq_one G hcenterUnique
  let qEdge : G.edgeSet := ⟨s(w.center, q), hcenterQ⟩
  have hqCenter : w.center ∈ qEdge.1 := by
    simp [qEdge]
  have hqHigh : IsHighHighEdge G (low + 1) qEdge := by
    unfold IsHighHighEdge edgeEndpointDegrees
    simp [qEdge, pattern.centerDegree, hqDegree]
  have hsourceNotHigh : ¬IsHighHighEdge G (low + 1) w.source := by
    intro hhigh
    have hdegree := hhigh.degree_eq_of_mem G w.sourceOuter_mem_source
    rw [pattern.sourceOuterDegree] at hdegree
    omega
  have htargetNotHigh : ¬IsHighHighEdge G (low + 1) w.target := by
    intro hhigh
    have hdegree := hhigh.degree_eq_of_mem G w.targetOuter_mem_target
    rw [pattern.targetOuterDegree] at hdegree
    omega
  have hqNeSource : qEdge ≠ w.source := by
    intro heq
    apply hsourceNotHigh
    simpa only [← heq] using hqHigh
  have hqNeTarget : qEdge ≠ w.target := by
    intro heq
    apply htargetNotHigh
    simpa only [← heq] using hqHigh
  have hsourceQ : G.lineGraph.Adj w.source qEdge :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hqNeSource.symm, ⟨w.center, w.center_mem_source, hqCenter⟩⟩
  have hqTarget : G.lineGraph.Adj qEdge w.target :=
    SimpleGraph.lineGraph_adj_iff_exists.mpr
      ⟨hqNeTarget, ⟨w.center, hqCenter, w.center_mem_target⟩⟩
  have highEdge_eq_qEdge
      {edge : G.edgeSet} (hhigh : IsHighHighEdge G (low + 1) edge)
      (hcenter : w.center ∈ edge.1) : edge = qEdge := by
    exact hhigh.eq_of_common_vertex_of_highNeighbor_card_eq_one G hqHigh
      hcenter hqCenter hcenterUnique
  have hsourceQCommonEmpty :
      highHighCommonNeighborFinset G (low + 1) w.source qEdge = ∅ := by
    ext common
    simp only [highHighCommonNeighborFinset, Finset.mem_filter,
      Finset.mem_univ, true_and]
    constructor
    · rintro ⟨hsource, hhigh, hcommonQ⟩
      have hcenter :=
        pattern.center_mem_of_source_adj_highHigh G hsource hhigh
      have heq := highEdge_eq_qEdge hhigh hcenter
      subst common
      exact (hcommonQ.ne rfl).elim
    · intro hfalse
      simp at hfalse
  have sourceCommon_eq_singleton
      (middle : G.edgeSet) (hcenter : w.center ∈ middle.1)
      (hmiddleNeQ : middle ≠ qEdge) :
      highHighCommonNeighborFinset G (low + 1) w.source middle =
        {qEdge} := by
    ext common
    simp only [highHighCommonNeighborFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨hsource, hhigh, _⟩
      exact highEdge_eq_qEdge hhigh
        (pattern.center_mem_of_source_adj_highHigh G hsource hhigh)
    · rintro rfl
      refine ⟨hsourceQ, hqHigh, ?_⟩
      exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hmiddleNeQ.symm, ⟨w.center, hqCenter, hcenter⟩⟩
  have targetCommon_eq_singleton
      (middle : G.edgeSet) (hcenter : w.center ∈ middle.1)
      (hmiddleNeQ : middle ≠ qEdge) :
      highHighCommonNeighborFinset G (low + 1) middle w.target =
        {qEdge} := by
    ext common
    simp only [highHighCommonNeighborFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨_, hhigh, htarget⟩
      exact highEdge_eq_qEdge hhigh
        (pattern.center_mem_of_highHigh_adj_target G htarget hhigh)
    · rintro rfl
      refine ⟨?_, hqHigh, hqTarget⟩
      exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hmiddleNeQ, ⟨w.center, hcenter, hqCenter⟩⟩
  let incident : Finset G.edgeSet :=
    Finset.univ.filter fun edge : G.edgeSet => w.center ∈ edge.1
  let incidentEquiv :
      {edge : G.edgeSet // w.center ∈ (edge.1 : Sym2 X)} ≃
        G.incidenceSet w.center :=
    { toFun := fun edge => ⟨edge.1.1, edge.1.2, edge.2⟩
      invFun := fun edge => ⟨⟨edge.1, edge.2.1⟩, edge.2.2⟩
      left_inv := by intro edge; rfl
      right_inv := by intro edge; rfl }
  have hincidentCard : incident.card = G.degree w.center := by
    calc
      incident.card = Fintype.card
          {edge : G.edgeSet // w.center ∈ (edge.1 : Sym2 X)} := by
        exact (Fintype.card_subtype
          (fun edge : G.edgeSet => w.center ∈ (edge.1 : Sym2 X))).symm
      _ = Fintype.card (G.incidenceSet w.center) :=
        Fintype.card_congr incidentEquiv
      _ = G.degree w.center := G.card_incidenceSet_eq_degree w.center
  have hsourceMem : w.source ∈ incident := by
    simp [incident, w.center_mem_source]
  have htargetMem : w.target ∈ incident := by
    simp [incident, w.center_mem_target]
  have hqMem : qEdge ∈ incident := by
    simp [incident, hqCenter]
  have htargetAfterSource : w.target ∈ incident.erase w.source :=
    Finset.mem_erase.mpr ⟨w.adjacent.ne.symm, htargetMem⟩
  have hqAfterBoth : qEdge ∈ (incident.erase w.source).erase w.target :=
    Finset.mem_erase.mpr ⟨hqNeTarget,
      Finset.mem_erase.mpr ⟨hqNeSource, hqMem⟩⟩
  have hfinset :
      uniqueHighHighTwoStepFinset G (low + 1) w.source w.target =
        ((incident.erase w.source).erase w.target).erase qEdge := by
    ext middle
    simp only [uniqueHighHighTwoStepFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, uniqueHighHighStepPredicate,
      Finset.mem_erase]
    constructor
    · rintro ⟨⟨hsourceMiddle, hsourceCount⟩,
          ⟨hmiddleTarget, _⟩⟩
      have hgeometry :=
        (w.isOpen_commonNeighbor_iff pattern.isOpen middle).mp
          ⟨hsourceMiddle, hmiddleTarget⟩
      refine ⟨?_, hgeometry.2.2, hgeometry.2.1, ?_⟩
      · intro hmiddleQ
        subst middle
        unfold highHighCommonNeighborCount at hsourceCount
        rw [hsourceQCommonEmpty] at hsourceCount
        simp at hsourceCount
      · simpa [incident] using hgeometry.1
    · rintro ⟨hmiddleNeQ, hmiddleNeTarget,
          hmiddleNeSource, hmiddleIncident⟩
      have hcenter : w.center ∈ middle.1 := by
        simpa [incident] using hmiddleIncident
      have hadj :=
        (w.isOpen_commonNeighbor_iff pattern.isOpen middle).mpr
          ⟨hcenter, hmiddleNeSource, hmiddleNeTarget⟩
      refine ⟨⟨hadj.1, ?_⟩, ⟨hadj.2, ?_⟩⟩
      · unfold highHighCommonNeighborCount
        rw [sourceCommon_eq_singleton middle hcenter hmiddleNeQ]
        simp
      · unfold highHighCommonNeighborCount
        rw [targetCommon_eq_singleton middle hcenter hmiddleNeQ]
        simp
  have hcardSource : (incident.erase w.source).card + 1 = incident.card :=
    Finset.card_erase_add_one hsourceMem
  have hcardTarget :
      ((incident.erase w.source).erase w.target).card + 1 =
        (incident.erase w.source).card :=
    Finset.card_erase_add_one htargetAfterSource
  have hcardQ :
      (((incident.erase w.source).erase w.target).erase qEdge).card + 1 =
        ((incident.erase w.source).erase w.target).card :=
    Finset.card_erase_add_one hqAfterBoth
  unfold uniqueHighHighTwoStepCount
  rw [hfinset]
  rw [pattern.centerDegree] at hincidentCard
  omega

end ILGProof.BackwardTransfer
