import ILGProof.BackwardTransfer.K4Exhaustion
import ILGProof.BackwardTransfer.MixedClosedWedgeProfiles

/-!
# The forced `K₄` in the mixed closed-profile branch

This file formalizes the unique-intermediate argument in the mixed
closed-wedge contradiction.
For the right closed representative, its closing edge is the unique common
edge in the pulled-back right closing fiber.  The two stable colors through
that witness therefore have intersection number one.  Transporting that
intersection number to the left root identifies the unique intermediate
with the matching edge at the left center.  Wedge-type visibility applied
to the two transported leg relations then supplies the remaining two edges
of the displayed `K₄`.

All uniqueness statements below are explicit finite-set or unique-incidence
statements; no choice of a witness is treated as canonical without proof.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-! ## A generic unique-closing-edge lemma -/

/-- If the center has no incident edge in the closing edge's diagonal fiber,
then the closing edge is the unique common line neighbor in that fiber. -/
theorem RootWedge.eq_closingEdge_of_commonNeighbor_of_centerFiber_eq_zero
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hEq : EqualityCompatible P)
    (w : RootWedge G) (hclosed : w.IsClosed)
    (xi : FiberColor P)
    (_hclosing : P.diagonalFiberColor hEq (w.closingEdge hclosed) = xi)
    (hcenterZero : starProfile G P w.center xi = 0)
    {middle : G.edgeSet}
    (hsource : G.lineGraph.Adj w.source middle)
    (htarget : G.lineGraph.Adj middle w.target)
    (hmiddle : P.diagonalFiberColor hEq middle = xi) :
    middle = w.closingEdge hclosed := by
  rcases (w.isClosed_commonNeighbor_iff G hclosed middle).mp
      ⟨hsource, htarget⟩ with hcenter | hclosingEdge
  · have hmiddleFiber : middle ∈ edgeFiber G P xi :=
      (mem_edgeFiber_iff_diagonalFiberColor G P hEq xi middle).mpr hmiddle
    exact (not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
      G P hcenterZero hcenter.1 hmiddleFiber).elim
  · exact hclosingEdge

/-- Under the same zero-coordinate hypothesis, the stable-color
decomposition through the closing edge has multiplicity exactly one. -/
theorem RootWedge.closingEdge_intersectionCount_eq_one
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hclosed : w.IsClosed)
    (xi : FiberColor P)
    (hclosing : P.diagonalFiberColor hEq (w.closingEdge hclosed) = xi)
    (hcenterZero : starProfile G P w.center xi = 0) :
    intersectionCount P.color
        (P.color w.source (w.closingEdge hclosed))
        (P.color (w.closingEdge hclosed) w.target)
        w.source w.target = 1 := by
  classical
  let closing := w.closingEdge hclosed
  have hfilter :
      (Finset.univ.filter fun middle : G.edgeSet =>
        P.color w.source middle = P.color w.source closing ∧
          P.color middle w.target = P.color closing w.target) = {closing} := by
    ext middle
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hsourceColor, htargetColor⟩
      have hsourceAdj : G.lineGraph.Adj w.source middle :=
        (hAdj.iff_of_color_eq hsourceColor).mpr
          (w.source_adj_closingEdge hclosed)
      have htargetAdj : G.lineGraph.Adj middle w.target :=
        (hAdj.iff_of_color_eq htargetColor).mpr
          (w.closingEdge_adj_target hclosed)
      have hmiddleFiber : P.diagonalFiberColor hEq middle = xi := by
        calc
          P.diagonalFiberColor hEq middle =
              P.targetFiberColor hEq (P.color w.source middle) :=
            (P.targetFiberColor_color hEq w.source middle).symm
          _ = P.targetFiberColor hEq (P.color w.source closing) :=
            congrArg (P.targetFiberColor hEq) hsourceColor
          _ = P.diagonalFiberColor hEq closing :=
            P.targetFiberColor_color hEq w.source closing
          _ = xi := hclosing
      exact w.eq_closingEdge_of_commonNeighbor_of_centerFiber_eq_zero
        G P hEq hclosed xi hclosing hcenterZero
        hsourceAdj htargetAdj hmiddleFiber
    · rintro rfl
      exact ⟨rfl, rfl⟩
  rw [intersectionCount, hfilter]
  simp

/-! ## The transported unique witness -/

namespace CrossMixedClosedWedgeProfiles

variable {G H} {wG : RootWedge G} {wH : RootWedge H}

/-- The first right-root leg color through its closing-edge witness. -/
def rightSourceClosingColor
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    LineColorH G H :=
  (LinePartitionH G H).color wH.source (wH.closingEdge M.closedH)

/-- The second right-root leg color through its closing-edge witness. -/
def rightClosingTargetColor
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    LineColorH G H :=
  (LinePartitionH G H).color (wH.closingEdge M.closedH) wH.target

/-- The first witness-leg color pulled back to the left stable colors. -/
def leftSourceMatchingColor
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    LineColorG G H :=
  (lineColorEquiv G H Ctxt.lineEquivalent).symm M.rightSourceClosingColor

/-- The second witness-leg color pulled back to the left stable colors. -/
def leftMatchingTargetColor
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    LineColorG G H :=
  (lineColorEquiv G H Ctxt.lineEquivalent).symm M.rightClosingTargetColor

/-- The right closing edge is the unique common edge in the transported
right closing fiber. -/
theorem rightClosingEdge_unique_common
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    {middle : H.edgeSet}
    (hsource : H.lineGraph.Adj wH.source middle)
    (htarget : H.lineGraph.Adj middle wH.target)
    (hmiddle : (LinePartitionH G H).diagonalFiberColor
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ middle =
      (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
        M.rightClosingFiber) :
    middle = wH.closingEdge M.closedH := by
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  apply wH.eq_closingEdge_of_commonNeighbor_of_centerFiber_eq_zero
    H PH B.equalityCompatibleQ M.closedH
    (B.fiberColorEquiv M.rightClosingFiber)
  · simp only [rightClosingFiber, Equiv.apply_symm_apply]
    rfl
  · exact M.rightCenter_rightClosingFiber_eq_zero
  · exact hsource
  · exact htarget
  · exact hmiddle

/-- The decomposition through the right closing edge has intersection
number exactly one. -/
theorem rightClosing_intersectionNumber_eq_one
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    (LinePartitionH G H).intersectionNumber
        M.rightSourceClosingColor M.rightClosingTargetColor
        ((LinePartitionH G H).color wH.source wH.target) = 1 := by
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  rw [PH.intersectionNumber_eq_count _ _ _ rfl]
  apply wH.closingEdge_intersectionCount_eq_one
    H PH B.equalityCompatibleQ B.adjacencyCompatibleQ M.closedH
    (B.fiberColorEquiv M.rightClosingFiber)
  · simp only [rightClosingFiber, Equiv.apply_symm_apply]
    rfl
  · exact M.rightCenter_rightClosingFiber_eq_zero

/-- Intersection-number transport carries the multiplicity-one
decomposition to the left representative. -/
theorem leftMatching_intersectionNumber_eq_one
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    (LinePartitionG G H).intersectionNumber
        M.leftSourceMatchingColor M.leftMatchingTargetColor
        ((LinePartitionG G H).color wG.source wG.target) = 1 := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have htransport := B.intersectionNumber_eq
    M.leftSourceMatchingColor M.leftMatchingTargetColor
    (PG.color wG.source wG.target)
  have hright := M.rightClosing_intersectionNumber_eq_one
  rw [show lineColorEquiv G H Ctxt.lineEquivalent
        M.leftSourceMatchingColor =
      M.rightSourceClosingColor by
        simp [leftSourceMatchingColor],
    show lineColorEquiv G H Ctxt.lineEquivalent
        M.leftMatchingTargetColor =
      M.rightClosingTargetColor by
        simp [leftMatchingTargetColor],
    show lineColorEquiv G H Ctxt.lineEquivalent
        (PG.color wG.source wG.target) =
      PH.color wH.source wH.target by exact M.color.symm] at htransport
  exact htransport.symm.trans hright

/-- The complete displayed `K₄` witness.  The six adjacency fields are in
the exact orientation expected by `ExhaustedK4Configuration` with vertices
`(center, sourceOuter, targetOuter, partner)`. -/
structure ForcedK4Witness
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) where
  partner : X
  partner_profile :
    starProfile G (LinePartitionG G H) partner =
      starProfile G (LinePartitionG G H) wG.center
  center_partner : G.Adj wG.center partner
  matchingEdge_mem :
    (⟨s(wG.center, partner), center_partner⟩ : G.edgeSet) ∈
      edgeFiber G (LinePartitionG G H) M.rightClosingFiber
  source_matching_color :
    (LinePartitionG G H).color wG.source
        (⟨s(wG.center, partner), center_partner⟩ : G.edgeSet) =
      M.leftSourceMatchingColor
  matching_target_color :
    (LinePartitionG G H).color
        (⟨s(wG.center, partner), center_partner⟩ : G.edgeSet)
        wG.target = M.leftMatchingTargetColor
  unique_intermediate : ∀ middle : G.edgeSet,
    (LinePartitionG G H).color wG.source middle =
        M.leftSourceMatchingColor →
      (LinePartitionG G H).color middle wG.target =
        M.leftMatchingTargetColor →
      middle =
        (⟨s(wG.center, partner), center_partner⟩ : G.edgeSet)
  center_sourceOuter : G.Adj wG.center wG.sourceOuter
  center_targetOuter : G.Adj wG.center wG.targetOuter
  sourceOuter_targetOuter : G.Adj wG.sourceOuter wG.targetOuter
  sourceOuter_partner : G.Adj wG.sourceOuter partner
  targetOuter_partner : G.Adj wG.targetOuter partner

namespace ForcedK4Witness

/-- Add four degree-three equalities to turn the forced adjacency witness
directly into the input structure of `K4Exhaustion.lean`. -/
theorem toExhaustedK4
    {Ctxt : ResidualContext G H}
    {M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH}
    (K : ForcedK4Witness M)
    (degree_center : G.degree wG.center = 3)
    (degree_sourceOuter : G.degree wG.sourceOuter = 3)
    (degree_targetOuter : G.degree wG.targetOuter = 3)
    (degree_partner : G.degree K.partner = 3) :
    ExhaustedK4Configuration G wG.center wG.sourceOuter
      wG.targetOuter K.partner where
  ab := K.center_sourceOuter
  ac := K.center_targetOuter
  ad := K.center_partner
  bc := K.sourceOuter_targetOuter
  bd := K.sourceOuter_partner
  cd := K.targetOuter_partner
  degree_a := degree_center
  degree_b := degree_sourceOuter
  degree_c := degree_targetOuter
  degree_d := degree_partner

end ForcedK4Witness

/-- **Forced `K₄` in the mixed closed-wedge branch.**  The unique transported
intersection-number witness is the matching edge at the left center, and
the two corresponding right-root wedges are closed.  Cross-root wedge
visibility therefore supplies both edges from the matching partner to the
outer endpoints. -/
noncomputable def forcedK4Witness
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    ForcedK4Witness M := by
  classical
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let hpartnerExists :=
    M.rightClosingFiber_isPerfectMatching_left wG.center rfl
  let partner := Classical.choose hpartnerExists
  have hpartner := (Classical.choose_spec hpartnerExists).1
  rcases hpartner with ⟨hpartnerProfile, hpartnerEdge⟩
  let hcenterPartner : G.Adj wG.center partner :=
    Classical.choose hpartnerEdge
  have hmatchingMem := Classical.choose_spec hpartnerEdge
  let matching : G.edgeSet :=
    ⟨s(wG.center, partner), hcenterPartner⟩
  have hleftCount : intersectionCount PG.color
      M.leftSourceMatchingColor M.leftMatchingTargetColor
      wG.source wG.target = 1 := by
    rw [← PG.intersectionNumber_eq_count
      M.leftSourceMatchingColor M.leftMatchingTargetColor
      (PG.color wG.source wG.target) rfl]
    exact M.leftMatching_intersectionNumber_eq_one
  rw [intersectionCount] at hleftCount
  have hmiddleExists := Finset.card_eq_one.mp hleftCount
  let middle := Classical.choose hmiddleExists
  have hsingleton := Classical.choose_spec hmiddleExists
  have hmiddleMem : middle ∈
      (Finset.univ.filter fun candidate : G.edgeSet =>
        PG.color wG.source candidate = M.leftSourceMatchingColor ∧
          PG.color candidate wG.target = M.leftMatchingTargetColor) := by
    rw [hsingleton]
    change middle ∈ ({middle} : Finset G.edgeSet)
    simp
  have hmiddleColors := (Finset.mem_filter.mp hmiddleMem).2
  have hrightSourceAdjacent :
      IsAdjacentLineColor H PH M.rightSourceClosingColor := by
    unfold IsAdjacentLineColor
    apply (B.adjacencyCompatibleQ.iff_of_color_eq ?_).mpr
      (wH.source_adj_closingEdge M.closedH)
    calc
      PH.color (PH.representative M.rightSourceClosingColor).1
          (PH.representative M.rightSourceClosingColor).2 =
          M.rightSourceClosingColor :=
        PH.color_representative M.rightSourceClosingColor
      _ = PH.color wH.source (wH.closingEdge M.closedH) := rfl
  have hleftSourceAdjacent :
      IsAdjacentLineColor G PG M.leftSourceMatchingColor := by
    apply (B.adjacencyRepresentative_iff
      M.leftSourceMatchingColor).mpr
    simpa only [IsAdjacentLineColor, leftSourceMatchingColor,
      Equiv.apply_symm_apply] using hrightSourceAdjacent
  have hmiddleSourceAdj : G.lineGraph.Adj wG.source middle := by
    apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mpr
      hleftSourceAdjacent
    exact hmiddleColors.1.trans
      (PG.color_representative M.leftSourceMatchingColor).symm
  have hrightTargetAdjacent :
      IsAdjacentLineColor H PH M.rightClosingTargetColor := by
    unfold IsAdjacentLineColor
    apply (B.adjacencyCompatibleQ.iff_of_color_eq ?_).mpr
      (wH.closingEdge_adj_target M.closedH)
    calc
      PH.color (PH.representative M.rightClosingTargetColor).1
          (PH.representative M.rightClosingTargetColor).2 =
          M.rightClosingTargetColor :=
        PH.color_representative M.rightClosingTargetColor
      _ = PH.color (wH.closingEdge M.closedH) wH.target := rfl
  have hleftTargetAdjacent :
      IsAdjacentLineColor G PG M.leftMatchingTargetColor := by
    apply (B.adjacencyRepresentative_iff
      M.leftMatchingTargetColor).mpr
    simpa only [IsAdjacentLineColor, leftMatchingTargetColor,
      Equiv.apply_symm_apply] using hrightTargetAdjacent
  have hmiddleTargetAdj : G.lineGraph.Adj middle wG.target := by
    apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mpr
      hleftTargetAdjacent
    exact hmiddleColors.2.trans
      (PG.color_representative M.leftMatchingTargetColor).symm
  have hsourceColorTargetFiber :
      PG.targetFiberColor B.equalityCompatibleP
          M.leftSourceMatchingColor = M.rightClosingFiber := by
    apply B.fiberColorEquiv.injective
    calc
      B.fiberColorEquiv
          (PG.targetFiberColor B.equalityCompatibleP
            M.leftSourceMatchingColor) =
          PH.targetFiberColor B.equalityCompatibleQ
            (e M.leftSourceMatchingColor) :=
        B.fiberColorEquiv_target M.leftSourceMatchingColor
      _ = PH.targetFiberColor B.equalityCompatibleQ
          M.rightSourceClosingColor := by
        simp only [e, leftSourceMatchingColor, Equiv.apply_symm_apply]
      _ = PH.diagonalFiberColor B.equalityCompatibleQ
          (wH.closingEdge M.closedH) :=
        PH.targetFiberColor_color B.equalityCompatibleQ
          wH.source (wH.closingEdge M.closedH)
      _ = B.fiberColorEquiv M.rightClosingFiber := by
        simp only [rightClosingFiber, Equiv.apply_symm_apply]
        apply Subtype.ext
        rfl
  have hmiddleFiber :
      PG.diagonalFiberColor B.equalityCompatibleP middle =
        M.rightClosingFiber := by
    calc
      PG.diagonalFiberColor B.equalityCompatibleP middle =
          PG.targetFiberColor B.equalityCompatibleP
            (PG.color wG.source middle) :=
        (PG.targetFiberColor_color B.equalityCompatibleP
          wG.source middle).symm
      _ = PG.targetFiberColor B.equalityCompatibleP
          M.leftSourceMatchingColor :=
        congrArg (PG.targetFiberColor B.equalityCompatibleP)
          hmiddleColors.1
      _ = M.rightClosingFiber := hsourceColorTargetFiber
  have hmiddleCenter : wG.center ∈ middle.1 := by
    rcases (wG.isClosed_commonNeighbor_iff G M.closedG middle).mp
        ⟨hmiddleSourceAdj, hmiddleTargetAdj⟩ with hcenter | hclosing
    · exact hcenter.1
    · have hmiddleFiberClosing :
          PG.diagonalFiberColor B.equalityCompatibleP
              (wG.closingEdge M.closedG) = M.rightClosingFiber := by
        rw [← hclosing]
        exact hmiddleFiber
      have hleftFiber :
          PG.diagonalFiberColor B.equalityCompatibleP
              (wG.closingEdge M.closedG) = M.leftClosingFiber := rfl
      exact (M.closingFibers_ne
        (hleftFiber.symm.trans hmiddleFiberClosing)).elim
  have hmiddleMatching : middle = matching := by
    obtain ⟨uniqueEdge, _huniqueEdgeData, huniqueEdge⟩ :=
      existsUnique_incident_edgeFiber_of_starProfile_coordinate_eq_one
        G PG M.leftCenter_rightClosingFiber_eq_one
    have hmiddleEqUnique : middle = uniqueEdge := huniqueEdge middle ⟨
      (mem_edgeFiber_iff_diagonalFiberColor G PG
        B.equalityCompatibleP M.rightClosingFiber middle).mpr hmiddleFiber,
      hmiddleCenter⟩
    have hmatchingEqUnique : matching = uniqueEdge := huniqueEdge matching ⟨
      hmatchingMem, by simp [matching]⟩
    exact hmiddleEqUnique.trans hmatchingEqUnique.symm
  have hsourceMatchingColor :
      PG.color wG.source matching = M.leftSourceMatchingColor := by
    rw [← hmiddleMatching]
    exact hmiddleColors.1
  have hmatchingTargetColor :
      PG.color matching wG.target = M.leftMatchingTargetColor := by
    rw [← hmiddleMatching]
    exact hmiddleColors.2
  have huniqueIntermediate : ∀ candidate : G.edgeSet,
      PG.color wG.source candidate = M.leftSourceMatchingColor →
        PG.color candidate wG.target = M.leftMatchingTargetColor →
        candidate = matching := by
    intro candidate hsourceColor htargetColor
    have hcandidateMem : candidate ∈
        (Finset.univ.filter fun edge : G.edgeSet =>
          PG.color wG.source edge = M.leftSourceMatchingColor ∧
            PG.color edge wG.target = M.leftMatchingTargetColor) :=
      Finset.mem_filter.mpr
        ⟨Finset.mem_univ candidate, hsourceColor, htargetColor⟩
    rw [hsingleton] at hcandidateMem
    have hcandidateMiddle : candidate = middle := by
      simpa only [Finset.mem_singleton] using hcandidateMem
    exact hcandidateMiddle.trans hmiddleMatching
  have hpartnerNeSource : partner ≠ wG.sourceOuter := by
    intro h
    apply M.centerProfiles_ne
    exact hpartnerProfile.symm.trans
      ((congrArg (starProfile G PG) h).trans M.sourceOuterProfiles.1)
  have hpartnerNeTarget : partner ≠ wG.targetOuter := by
    intro h
    apply M.centerProfiles_ne
    exact hpartnerProfile.symm.trans
      ((congrArg (starProfile G PG) h).trans M.targetOuterProfiles.1)
  let leftSourceWedge : RootWedge G := RootWedge.ofAdjacentEdges
    wG.center_adj_sourceOuter hcenterPartner hpartnerNeSource.symm
  let rightSourceWedge : RootWedge H := RootWedge.ofAdjacentEdges
    wH.center_adj_sourceOuter.symm M.closedH wH.center_ne_targetOuter
  have hleftSourceWedgeSource : leftSourceWedge.source = wG.source := by
    apply Subtype.ext
    simp only [leftSourceWedge, RootWedge.ofAdjacentEdges_source,
      wG.source_eq]
  have hleftSourceWedgeTarget : leftSourceWedge.target = matching := by
    apply Subtype.ext
    rfl
  have hrightSourceWedgeSource : rightSourceWedge.source = wH.source := by
    apply Subtype.ext
    simp only [rightSourceWedge, RootWedge.ofAdjacentEdges_source,
      wH.source_eq, Sym2.eq_swap]
  have hrightSourceWedgeTarget :
      rightSourceWedge.target = wH.closingEdge M.closedH := by
    apply Subtype.ext
    rfl
  have hsourceWedgeColor :
      PH.color rightSourceWedge.source rightSourceWedge.target =
        e (PG.color leftSourceWedge.source leftSourceWedge.target) := by
    rw [hrightSourceWedgeSource, hrightSourceWedgeTarget,
      hleftSourceWedgeSource, hleftSourceWedgeTarget,
      hsourceMatchingColor]
    simp only [e, leftSourceMatchingColor, Equiv.apply_symm_apply]
    rfl
  have hrightSourceWedgeClosed : rightSourceWedge.IsClosed := by
    change H.Adj rightSourceWedge.sourceOuter rightSourceWedge.targetOuter
    simp only [rightSourceWedge, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter]
    exact wH.center_adj_targetOuter
  have hleftSourceWedgeClosed : leftSourceWedge.IsClosed := by
    by_contra hopenLeft
    have hopenRight :=
      (Ctxt.crossWedgeOpennessCompatible G H leftSourceWedge
        rightSourceWedge hsourceWedgeColor).mp hopenLeft
    exact hopenRight hrightSourceWedgeClosed
  have hsourcePartner : G.Adj wG.sourceOuter partner := by
    change G.Adj leftSourceWedge.sourceOuter
      leftSourceWedge.targetOuter at hleftSourceWedgeClosed
    simp only [leftSourceWedge, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter] at hleftSourceWedgeClosed
    exact hleftSourceWedgeClosed
  let leftTargetWedge : RootWedge G := RootWedge.ofAdjacentEdges
    hcenterPartner wG.center_adj_targetOuter hpartnerNeTarget
  let rightTargetWedge : RootWedge H := RootWedge.ofAdjacentEdges
    M.closedH.symm wH.center_adj_targetOuter.symm
      wH.sourceOuter_ne_center
  have hleftTargetWedgeSource : leftTargetWedge.source = matching := by
    apply Subtype.ext
    rfl
  have hleftTargetWedgeTarget : leftTargetWedge.target = wG.target := by
    apply Subtype.ext
    simp only [leftTargetWedge, RootWedge.ofAdjacentEdges_target,
      wG.target_eq]
  have hrightTargetWedgeSource :
      rightTargetWedge.source = wH.closingEdge M.closedH := by
    apply Subtype.ext
    simp only [rightTargetWedge, RootWedge.ofAdjacentEdges_source,
      RootWedge.closingEdge_val, Sym2.eq_swap]
  have hrightTargetWedgeTarget : rightTargetWedge.target = wH.target := by
    apply Subtype.ext
    simp only [rightTargetWedge, RootWedge.ofAdjacentEdges_target,
      wH.target_eq, Sym2.eq_swap]
  have htargetWedgeColor :
      PH.color rightTargetWedge.source rightTargetWedge.target =
        e (PG.color leftTargetWedge.source leftTargetWedge.target) := by
    rw [hrightTargetWedgeSource, hrightTargetWedgeTarget,
      hleftTargetWedgeSource, hleftTargetWedgeTarget,
      hmatchingTargetColor]
    simp only [e, leftMatchingTargetColor, Equiv.apply_symm_apply]
    rfl
  have hrightTargetWedgeClosed : rightTargetWedge.IsClosed := by
    change H.Adj rightTargetWedge.sourceOuter rightTargetWedge.targetOuter
    simp only [rightTargetWedge, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter]
    exact wH.center_adj_sourceOuter.symm
  have hleftTargetWedgeClosed : leftTargetWedge.IsClosed := by
    by_contra hopenLeft
    have hopenRight :=
      (Ctxt.crossWedgeOpennessCompatible G H leftTargetWedge
        rightTargetWedge htargetWedgeColor).mp hopenLeft
    exact hopenRight hrightTargetWedgeClosed
  have hpartnerTarget : G.Adj partner wG.targetOuter := by
    change G.Adj leftTargetWedge.sourceOuter
      leftTargetWedge.targetOuter at hleftTargetWedgeClosed
    simp only [leftTargetWedge, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter] at hleftTargetWedgeClosed
    exact hleftTargetWedgeClosed
  exact
    { partner := partner
      partner_profile := hpartnerProfile
      center_partner := hcenterPartner
      matchingEdge_mem := hmatchingMem
      source_matching_color := hsourceMatchingColor
      matching_target_color := hmatchingTargetColor
      unique_intermediate := huniqueIntermediate
      center_sourceOuter := wG.center_adj_sourceOuter
      center_targetOuter := wG.center_adj_targetOuter
      sourceOuter_targetOuter := M.closedG
      sourceOuter_partner := hsourcePartner
      targetOuter_partner := hpartnerTarget.symm }

end CrossMixedClosedWedgeProfiles

end ILGProof.BackwardTransfer
