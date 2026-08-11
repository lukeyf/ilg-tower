import ILGProof.BackwardTransfer.WedgeGeometryCounts
import ILGProof.BackwardTransfer.DiamondGeometry

/-!
# Diagonal two-step counts for the exceptional mixed wedge

This file supplies the diagonal part of the `U^2` geometry used after the
mixed-wedge Gram stage.  At low degree two, a closed low--high wedge has two
admissible `U`-steps from either leg.  For an open high--low wedge, a diagonal
count of two forces the corresponding degree-two outer endpoint to be
adjacent to the center's unique degree-three neighbor.

The arguments here are purely graph-theoretic.  Coherent-algebra transport
is deliberately left to the mixed-wedge exclusion module.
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

/-! ## Reversing an ordered root wedge -/

namespace RootWedge

/-- Reverse the order of the two legs of a root wedge. -/
def reverse (w : RootWedge G) : RootWedge G where
  source := w.target
  target := w.source
  adjacent := w.adjacent.symm

@[simp]
theorem reverse_source (w : RootWedge G) : w.reverse.source = w.target := rfl

@[simp]
theorem reverse_target (w : RootWedge G) : w.reverse.target = w.source := rfl

@[simp]
theorem reverse_center (w : RootWedge G) : w.reverse.center = w.center := by
  symm
  apply w.reverse.center_eq_of_mem_source_of_mem_target
  · exact w.center_mem_target
  · exact w.center_mem_source

@[simp]
theorem reverse_sourceOuter (w : RootWedge G) :
    w.reverse.sourceOuter = w.targetOuter := by
  have hmem : w.reverse.sourceOuter ∈ w.target.1 :=
    w.reverse.sourceOuter_mem_source
  have hne : w.reverse.sourceOuter ≠ w.center := by
    simpa only [reverse_center] using w.reverse.sourceOuter_ne_center
  rw [w.target_eq, Sym2.mem_iff] at hmem
  rcases hmem with hcenter | houter
  · exact (hne hcenter).elim
  · exact houter

@[simp]
theorem reverse_targetOuter (w : RootWedge G) :
    w.reverse.targetOuter = w.sourceOuter := by
  have hmem : w.reverse.targetOuter ∈ w.source.1 :=
    w.reverse.targetOuter_mem_target
  have hne : w.reverse.targetOuter ≠ w.center := by
    simpa only [reverse_center] using w.reverse.targetOuter_ne_center
  rw [w.source_eq, Sym2.mem_iff] at hmem
  rcases hmem with hcenter | houter
  · exact (hne hcenter).elim
  · exact houter

theorem reverse_isClosed_iff (w : RootWedge G) :
    w.reverse.IsClosed ↔ w.IsClosed := by
  unfold IsClosed
  rw [reverse_sourceOuter G w, reverse_targetOuter G w]
  constructor <;> exact fun h => h.symm

theorem reverse_isOpen_iff (w : RootWedge G) :
    w.reverse.IsOpen ↔ w.IsOpen := by
  unfold IsOpen IsClosed
  rw [reverse_sourceOuter G w, reverse_targetOuter G w]
  constructor
  · intro hreverse hforward
    exact hreverse hforward.symm
  · intro hforward hreverse
    exact hforward hreverse.symm

end RootWedge

/-- Reversing a closed low--high wedge exchanges its two high outer
endpoints and preserves the degree pattern. -/
theorem ClosedLowHighPattern.reverse {w : RootWedge G} {low : Nat}
    (pattern : ClosedLowHighPattern G w low) :
    ClosedLowHighPattern G w.reverse low where
  isClosed := (RootWedge.reverse_isClosed_iff G w).2 pattern.isClosed
  centerDegree := by
    rw [RootWedge.reverse_center G w]
    exact pattern.centerDegree
  sourceOuterDegree := by
    rw [RootWedge.reverse_sourceOuter G w]
    exact pattern.targetOuterDegree
  targetOuterDegree := by
    rw [RootWedge.reverse_targetOuter G w]
    exact pattern.sourceOuterDegree

/-- Reversing an open high--low wedge exchanges its two low outer endpoints
and preserves the degree pattern. -/
theorem OpenHighLowPattern.reverse {w : RootWedge G} {low : Nat}
    (pattern : OpenHighLowPattern G w low) :
    OpenHighLowPattern G w.reverse low where
  isOpen := (RootWedge.reverse_isOpen_iff G w).2 pattern.isOpen
  centerDegree := by
    rw [RootWedge.reverse_center G w]
    exact pattern.centerDegree
  sourceOuterDegree := by
    rw [RootWedge.reverse_sourceOuter G w]
    exact pattern.targetOuterDegree
  targetOuterDegree := by
    rw [RootWedge.reverse_targetOuter G w]
    exact pattern.sourceOuterDegree

/-! ## Small general helpers -/

/-- The unique-high--high step relation is symmetric. -/
theorem uniqueHighHighStepPredicate_comm_iff (high : Nat)
    (edge other : G.edgeSet) :
    uniqueHighHighStepPredicate G high edge other ↔
      uniqueHighHighStepPredicate G high other edge := by
  constructor
  · rintro ⟨hadj, hcount⟩
    refine ⟨hadj.symm, ?_⟩
    rw [highHighCommonNeighborCount_comm G]
    exact hcount
  · rintro ⟨hadj, hcount⟩
    refine ⟨hadj.symm, ?_⟩
    rw [highHighCommonNeighborCount_comm G]
    exact hcount

/-- The degree-two center of a closed pattern has exactly the two displayed
outer endpoints as root neighbors. -/
theorem ClosedLowHighPattern.neighborFinset_center_eq
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2) :
    G.neighborFinset w.center = {w.sourceOuter, w.targetOuter} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G w.center
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_sourceOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_targetOuter
  · have hsource : w.sourceOuter ∉ ({w.targetOuter} : Finset X) := by
      simpa only [Finset.mem_singleton] using w.sourceOuter_ne_targetOuter
    rw [Finset.card_insert_of_notMem hsource]
    simpa using pattern.centerDegree.symm

/-- A degree-three open center with the displayed third degree-three
neighbor has exactly the two wedge outers and that neighbor as neighbors. -/
theorem OpenHighLowPattern.neighborFinset_center_eq
    {w : RootWedge G} (pattern : OpenHighLowPattern G w 2)
    {r : X} (hcenterR : G.Adj w.center r) (hrDegree : G.degree r = 3) :
    G.neighborFinset w.center =
      {w.sourceOuter, w.targetOuter, r} := by
  have hrNeSource : r ≠ w.sourceOuter := by
    intro hr
    rw [hr, pattern.sourceOuterDegree] at hrDegree
    omega
  have hrNeTarget : r ≠ w.targetOuter := by
    intro hr
    rw [hr, pattern.targetOuterDegree] at hrDegree
    omega
  apply neighborFinset_eq_of_subset_of_card_eq_degree G w.center
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_sourceOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_targetOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2 hcenterR
  · have htarget : w.targetOuter ∉ ({r} : Finset X) := by
      simpa only [Finset.mem_singleton] using hrNeTarget.symm
    have hsource :
        w.sourceOuter ∉ ({w.targetOuter, r} : Finset X) := by
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or]
      exact ⟨w.sourceOuter_ne_targetOuter, hrNeSource.symm⟩
    rw [Finset.card_insert_of_notMem hsource,
      Finset.card_insert_of_notMem htarget]
    simpa using pattern.centerDegree.symm

/-! ## The closed diagonal counts -/

/-- At the source leg of a closed `2--3` pattern, every adjacent line edge
other than the closing high--high edge has that closing edge as its unique
high--high common neighbor. -/
theorem ClosedLowHighPattern.source_commonNeighborFinset_eq_singleton
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2)
    (hsourceUnique : (highNeighborFinset G 3 w.sourceOuter).card = 1)
    {middle : G.edgeSet} (hadj : G.lineGraph.Adj w.source middle)
    (hneClosing : middle ≠ w.closingEdge pattern.isClosed) :
    highHighCommonNeighborFinset G 3 w.source middle =
      {w.closingEdge pattern.isClosed} := by
  classical
  let closing := w.closingEdge pattern.isClosed
  have hclosingHigh : IsHighHighEdge G 3 closing := by
    simpa only [closing] using pattern.closingEdge_isHighHigh G
  have hclosingMiddle : G.lineGraph.Adj closing middle := by
    obtain ⟨x, hxSource, hxMiddle⟩ :=
      (SimpleGraph.lineGraph_adj_iff_exists.mp hadj).2
    rw [w.source_eq, Sym2.mem_iff] at hxSource
    rcases hxSource with hxCenter | hxOuter
    · have hcenter : w.center ∈ middle.1 := by
        simpa only [hxCenter] using hxMiddle
      let other := Sym2.Mem.other hcenter
      have hotherAdj : G.Adj w.center other := by
        rw [← G.mem_edgeSet, Sym2.other_spec hcenter]
        exact middle.2
      have hotherMem : other ∈ G.neighborFinset w.center :=
        (SimpleGraph.mem_neighborFinset G _ _).2 hotherAdj
      rw [pattern.neighborFinset_center_eq G] at hotherMem
      simp only [Finset.mem_insert, Finset.mem_singleton] at hotherMem
      have hotherNeSource : other ≠ w.sourceOuter := by
        intro hother
        have hmiddleSource : middle = w.source := by
          apply Subtype.ext
          calc
            middle.1 = s(w.center, other) := (Sym2.other_spec hcenter).symm
            _ = s(w.center, w.sourceOuter) := by rw [hother]
            _ = w.source.1 := w.source_eq.symm
        exact hadj.ne hmiddleSource.symm
      have hotherTarget : other = w.targetOuter :=
        hotherMem.resolve_left hotherNeSource
      have hmiddleTarget : middle = w.target := by
        apply Subtype.ext
        calc
          middle.1 = s(w.center, other) := (Sym2.other_spec hcenter).symm
          _ = s(w.center, w.targetOuter) := by rw [hotherTarget]
          _ = w.target.1 := w.target_eq.symm
      rw [hmiddleTarget]
      exact w.closingEdge_adj_target pattern.isClosed
    · have houter : w.sourceOuter ∈ middle.1 := by
        simpa only [hxOuter] using hxMiddle
      exact SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hneClosing.symm,
          ⟨w.sourceOuter, w.sourceOuter_mem_closingEdge pattern.isClosed,
            houter⟩⟩
  ext common
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and, Finset.mem_singleton]
  constructor
  · rintro ⟨hsource, hcommonHigh, _⟩
    have hcommonOuter :=
      pattern.sourceOuter_mem_of_source_adj_highHigh G hsource hcommonHigh
    exact hcommonHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one G
      hclosingHigh hcommonOuter
        (w.sourceOuter_mem_closingEdge pattern.isClosed) hsourceUnique
  · rintro rfl
    exact ⟨w.source_adj_closingEdge pattern.isClosed,
      hclosingHigh, hclosingMiddle⟩

/-- The closing high--high edge has no high--high common line neighbor with
the source leg when the source outer endpoint has one high neighbor. -/
theorem ClosedLowHighPattern.source_closing_commonNeighborCount_eq_zero
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2)
    (hsourceUnique : (highNeighborFinset G 3 w.sourceOuter).card = 1) :
    highHighCommonNeighborCount G 3 w.source
      (w.closingEdge pattern.isClosed) = 0 := by
  classical
  unfold highHighCommonNeighborCount
  apply Finset.card_eq_zero.mpr
  apply Finset.ext
  intro common
  simp only [highHighCommonNeighborFinset, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hsource, hcommonHigh, hcommonClosing⟩
    exfalso
    have hcommonOuter :=
      pattern.sourceOuter_mem_of_source_adj_highHigh G hsource hcommonHigh
    have heq :=
      hcommonHigh.eq_of_common_vertex_of_highNeighbor_card_eq_one G
        (pattern.closingEdge_isHighHigh G) hcommonOuter
        (w.sourceOuter_mem_closingEdge pattern.isClosed) hsourceUnique
    exact hcommonClosing.ne heq
  · intro hfalse
    simp at hfalse

/-- Exact source-leg characterization of the unique-high--high step relation
in the closed `2--3` pattern. -/
theorem ClosedLowHighPattern.source_uniqueHighHighStep_iff
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2)
    (hsourceUnique : (highNeighborFinset G 3 w.sourceOuter).card = 1)
    (middle : G.edgeSet) :
    uniqueHighHighStepPredicate G 3 w.source middle ↔
      G.lineGraph.Adj w.source middle ∧
        middle ≠ w.closingEdge pattern.isClosed := by
  constructor
  · rintro ⟨hadj, hcount⟩
    refine ⟨hadj, ?_⟩
    intro hmiddle
    subst middle
    rw [pattern.source_closing_commonNeighborCount_eq_zero G
      hsourceUnique] at hcount
    omega
  · rintro ⟨hadj, hneClosing⟩
    refine ⟨hadj, ?_⟩
    unfold highHighCommonNeighborCount
    rw [pattern.source_commonNeighborFinset_eq_singleton G hsourceUnique
      hadj hneClosing]
    simp

/-- The source leg of a closed `2--3` pattern has diagonal `U^2` count two. -/
theorem ClosedLowHighPattern.uniqueHighHighTwoStepCount_source_self_eq_two
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2)
    (hsourceUnique : (highNeighborFinset G 3 w.sourceOuter).card = 1) :
    uniqueHighHighTwoStepCount G 3 w.source w.source = 2 := by
  classical
  let closing := w.closingEdge pattern.isClosed
  have hfinset :
      uniqueHighHighTwoStepFinset G 3 w.source w.source =
        (G.lineGraph.neighborFinset w.source).erase closing := by
    ext middle
    simp only [uniqueHighHighTwoStepFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_erase,
      SimpleGraph.mem_neighborFinset]
    constructor
    · rintro ⟨hforward, _⟩
      have hcharacter :=
        (pattern.source_uniqueHighHighStep_iff G hsourceUnique middle).mp
          hforward
      exact ⟨hcharacter.2, hcharacter.1⟩
    · rintro ⟨hneClosing, hadj⟩
      have hforward :=
        (pattern.source_uniqueHighHighStep_iff G hsourceUnique middle).2
          ⟨hadj, hneClosing⟩
      exact ⟨hforward,
        (uniqueHighHighStepPredicate_comm_iff G 3 w.source middle).mp
          hforward⟩
  have hclosingMem : closing ∈ G.lineGraph.neighborFinset w.source :=
    (SimpleGraph.mem_neighborFinset G.lineGraph _ _).2
      (w.source_adj_closingEdge pattern.isClosed)
  have hlineCard : (G.lineGraph.neighborFinset w.source).card = 3 := by
    let source : G.edgeSet :=
      ⟨s(w.center, w.sourceOuter), w.center_adj_sourceOuter⟩
    have hsource : source = w.source := by
      apply Subtype.ext
      exact w.source_eq.symm
    rw [← hsource]
    rw [lineGraph_neighborFinset_card_mk_eq_excess_add G
      w.center_adj_sourceOuter]
    simp [endpointExcess, pattern.centerDegree,
      pattern.sourceOuterDegree]
  unfold uniqueHighHighTwoStepCount
  rw [hfinset, Finset.card_erase_of_mem hclosingMem, hlineCard]

/-- The target leg of a closed `2--3` pattern has the same diagonal count. -/
theorem ClosedLowHighPattern.uniqueHighHighTwoStepCount_target_self_eq_two
    {w : RootWedge G} (pattern : ClosedLowHighPattern G w 2)
    (htargetUnique : (highNeighborFinset G 3 w.targetOuter).card = 1) :
    uniqueHighHighTwoStepCount G 3 w.target w.target = 2 := by
  have hreverse :=
    pattern.reverse.uniqueHighHighTwoStepCount_source_self_eq_two G
      (by simpa using htargetUnique)
  simpa using hreverse

/-! ## What a diagonal count of two forces in the open pattern -/

/-- If the source diagonal count of an open `3--2` wedge is two, then its
degree-two source outer endpoint is adjacent to the center's unique
degree-three neighbor. -/
theorem OpenHighLowPattern.sourceOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
    {w : RootWedge G} (pattern : OpenHighLowPattern G w 2)
    {r : X}
    (hsingleton : highNeighborFinset G 3 w.center = {r})
    (hcenterR : G.Adj w.center r) (hrDegree : G.degree r = 3)
    (hcount : uniqueHighHighTwoStepCount G 3 w.source w.source = 2) :
    G.Adj w.sourceOuter r := by
  classical
  have hcenterUnique : (highNeighborFinset G 3 w.center).card = 1 := by
    rw [hsingleton]
    simp
  have hrNeSource : r ≠ w.sourceOuter := by
    intro hr
    rw [hr, pattern.sourceOuterDegree] at hrDegree
    omega
  let rEdge : G.edgeSet := ⟨s(w.center, r), hcenterR⟩
  have hrCenter : w.center ∈ rEdge.1 := by
    simp [rEdge]
  have hrHigh : IsHighHighEdge G 3 rEdge := by
    unfold IsHighHighEdge edgeEndpointDegrees
    simp [rEdge, pattern.centerDegree, hrDegree]
  have hcenterNeighbors :=
    pattern.neighborFinset_center_eq G hcenterR hrDegree
  have hsourceTargetCount :
      highHighCommonNeighborCount G 3 w.source w.target = 1 := by
    calc
      highHighCommonNeighborCount G 3 w.source w.target =
          (highNeighborFinset G 3 w.center).card := by
        simpa using pattern.highHighCommonNeighborCount_eq_highNeighbors G
      _ = 1 := hcenterUnique
  have hsourceTargetStep :
      uniqueHighHighStepPredicate G 3 w.source w.target :=
    ⟨w.adjacent, hsourceTargetCount⟩
  have htargetSourceStep :
      uniqueHighHighStepPredicate G 3 w.target w.source :=
    (uniqueHighHighStepPredicate_comm_iff G 3 w.source w.target).mp
      hsourceTargetStep
  by_contra hsourceR
  have hfinset :
      uniqueHighHighTwoStepFinset G 3 w.source w.source = {w.target} := by
    ext middle
    simp only [uniqueHighHighTwoStepFinset, Finset.mem_filter,
      Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨hsourceMiddle, _⟩
      obtain ⟨x, hxSource, hxMiddle⟩ :=
        (SimpleGraph.lineGraph_adj_iff_exists.mp hsourceMiddle.1).2
      rw [w.source_eq, Sym2.mem_iff] at hxSource
      rcases hxSource with hxCenter | hxOuter
      · have hcenter : w.center ∈ middle.1 := by
          simpa only [hxCenter] using hxMiddle
        let other := Sym2.Mem.other hcenter
        have hotherAdj : G.Adj w.center other := by
          rw [← G.mem_edgeSet, Sym2.other_spec hcenter]
          exact middle.2
        have hotherMem : other ∈ G.neighborFinset w.center :=
          (SimpleGraph.mem_neighborFinset G _ _).2 hotherAdj
        rw [hcenterNeighbors] at hotherMem
        simp only [Finset.mem_insert, Finset.mem_singleton] at hotherMem
        rcases hotherMem with hotherSource | hotherTarget | hotherR
        · have hmiddleSource : middle = w.source := by
            apply Subtype.ext
            calc
              middle.1 = s(w.center, other) := (Sym2.other_spec hcenter).symm
              _ = s(w.center, w.sourceOuter) := by rw [hotherSource]
              _ = w.source.1 := w.source_eq.symm
          exact (hsourceMiddle.1.ne hmiddleSource.symm).elim
        · apply Subtype.ext
          calc
            middle.1 = s(w.center, other) := (Sym2.other_spec hcenter).symm
            _ = s(w.center, w.targetOuter) := by rw [hotherTarget]
            _ = w.target.1 := w.target_eq.symm
        · have hmiddleR : middle = rEdge := by
            apply Subtype.ext
            calc
              middle.1 = s(w.center, other) := (Sym2.other_spec hcenter).symm
              _ = s(w.center, r) := by rw [hotherR]
              _ = rEdge.1 := rfl
          subst middle
          have hzero :=
            pattern.source_commonCount_eq_zero_of_center_mem_of_high G
              hrCenter hrHigh hcenterUnique
          have hcountZero := hsourceMiddle.2
          rw [hzero] at hcountZero
          omega
      · have houter : w.sourceOuter ∈ middle.1 := by
          simpa only [hxOuter] using hxMiddle
        have hsourceCount := hsourceMiddle.2
        change (highHighCommonNeighborFinset G 3
          w.source middle).card = 1 at hsourceCount
        obtain ⟨common, hcommon⟩ := Finset.card_eq_one.mp hsourceCount
        have hcommonMem : common ∈
            highHighCommonNeighborFinset G 3 w.source middle := by
          rw [hcommon]
          simp
        have hcommonData :
            G.lineGraph.Adj w.source common ∧
              IsHighHighEdge G 3 common ∧
              G.lineGraph.Adj common middle := by
          simpa only [highHighCommonNeighborFinset, Finset.mem_filter,
            Finset.mem_univ, true_and] using hcommonMem
        have hcommonCenter :=
          pattern.center_mem_of_source_adj_highHigh G
            hcommonData.1 hcommonData.2.1
        have hcommonEq :=
          hcommonData.2.1.eq_of_common_vertex_of_highNeighbor_card_eq_one G
            hrHigh hcommonCenter hrCenter hcenterUnique
        subst common
        obtain ⟨z, hzREdge, hzMiddle⟩ :=
          (SimpleGraph.lineGraph_adj_iff_exists.mp hcommonData.2.2).2
        change z ∈ s(w.center, r) at hzREdge
        rcases Sym2.mem_iff.mp hzREdge with hzCenter | hzR
        · have hcenter : w.center ∈ middle.1 := by
            simpa only [hzCenter] using hzMiddle
          have hmiddleSourceVal : middle.1 = w.source.1 :=
            Sym2.eq_of_ne_mem w.sourceOuter_ne_center houter hcenter
              w.sourceOuter_mem_source w.center_mem_source
          exact (hsourceMiddle.1.ne (Subtype.ext hmiddleSourceVal).symm).elim
        · have hrMiddle : r ∈ middle.1 := by
            simpa only [hzR] using hzMiddle
          have hmiddleVal : middle.1 = s(w.sourceOuter, r) :=
            Sym2.eq_of_ne_mem hrNeSource.symm houter hrMiddle
              (Sym2.mem_mk_left _ _) (Sym2.mem_mk_right _ _)
          exfalso
          apply hsourceR
          rw [← G.mem_edgeSet, ← hmiddleVal]
          exact middle.2
    · rintro rfl
      exact ⟨hsourceTargetStep, htargetSourceStep⟩
  have hone : uniqueHighHighTwoStepCount G 3 w.source w.source = 1 := by
    unfold uniqueHighHighTwoStepCount
    rw [hfinset]
    simp
  omega

/-- The target diagonal counterpart of the preceding source theorem. -/
theorem OpenHighLowPattern.targetOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
    {w : RootWedge G} (pattern : OpenHighLowPattern G w 2)
    {r : X}
    (hsingleton : highNeighborFinset G 3 w.center = {r})
    (hcenterR : G.Adj w.center r) (hrDegree : G.degree r = 3)
    (hcount : uniqueHighHighTwoStepCount G 3 w.target w.target = 2) :
    G.Adj w.targetOuter r := by
  have hreverse :=
    pattern.reverse.sourceOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two G
      (r := r) (by simpa using hsingleton) (by simpa using hcenterR)
      hrDegree (by simpa using hcount)
  simpa using hreverse

end ILGProof.BackwardTransfer
