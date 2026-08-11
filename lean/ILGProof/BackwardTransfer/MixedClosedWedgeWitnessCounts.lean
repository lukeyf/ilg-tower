import ILGProof.BackwardTransfer.MixedClosedWedgeProfiles
import ILGProof.BackwardTransfer.MatchingWitnessGeometry

/-!
# Applying the `W_ξ²` values to a mixed closed relation

This module instantiates the two local formulas from (A.8) on the two
corresponding closed representatives.  On the left, the pulled-back right
closing fiber is the unique matching edge at the `x`-center, giving the
same-clique value `κ-2`.  On the right, the actual closing edge is the
matching edge between the two outer `x`-vertices, giving the cross-match
value zero.  Coherent transport equates the entries and forces `κ = 2`.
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

namespace CrossMixedClosedWedgeProfiles

variable {G H} {wG : RootWedge G} {wH : RootWedge H}

/-- The left representative is a same-clique pair for `W_ξ`, and hence has
two-step value `κ-2`. -/
theorem left_twoStepWeight_eq_residualValency_sub_two
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    pairFiberWitnessTwoStepWeight G (LinePartitionG G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
      M.rightClosingFiber wG.source wG.target =
        M.residualValency - 2 := by
  let PG := LinePartitionG G H
  obtain ⟨partner, hpartner, _⟩ :=
    M.rightClosingFiber_isPerfectMatching_left wG.center rfl
  rcases hpartner with ⟨hpartnerProfile, hcenterPartner, hpartnerFiber⟩
  have hsourceZero : starProfile G PG wG.sourceOuter
      M.rightClosingFiber = 0 := by
    rw [M.sourceOuterProfiles.1]
    exact M.rightCenter_rightClosingFiber_eq_zero
  have htargetZero : starProfile G PG wG.targetOuter
      M.rightClosingFiber = 0 := by
    rw [M.targetOuterProfiles.1]
    exact M.rightCenter_rightClosingFiber_eq_zero
  have hdegree : G.degree wG.center = M.residualValency + 1 :=
    M.left_degree_eq_residualValency_add_one (Or.inl rfl)
  have hcount := pairFiberWitnessTwoStepWeight_sameClique
    G PG (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    M.rightClosingFiber
    wG.center_adj_sourceOuter wG.center_adj_targetOuter hcenterPartner
    wG.sourceOuter_ne_targetOuter
    M.leftCenter_rightClosingFiber_eq_one hsourceZero htargetZero
    hpartnerFiber hdegree
  have hsource :
      (⟨s(wG.center, wG.sourceOuter), wG.center_adj_sourceOuter⟩ :
        G.edgeSet) = wG.source := by
    apply Subtype.ext
    exact wG.source_eq.symm
  have htarget :
      (⟨s(wG.center, wG.targetOuter), wG.center_adj_targetOuter⟩ :
        G.edgeSet) = wG.target := by
    apply Subtype.ext
    exact wG.target_eq.symm
  rw [hsource, htarget] at hcount
  simpa only [PG] using hcount

/-- The right representative is a cross-match pair for its actual closing
fiber, and hence has two-step value zero. -/
theorem right_twoStepWeight_eq_zero
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    pairFiberWitnessTwoStepWeight H (LinePartitionH G H)
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
        M.rightClosingFiber) wH.source wH.target = 0 := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let xiH := B.fiberColorEquiv M.rightClosingFiber
  have hsourceOne : starProfile H PH wH.sourceOuter xiH = 1 := by
    calc
      starProfile H PH wH.sourceOuter xiH =
          transportedStarProfileQ G H PG PH B wH.sourceOuter
            M.rightClosingFiber := rfl
      _ = starProfile G PG wG.center M.rightClosingFiber :=
        congrFun M.sourceOuterProfiles.2 M.rightClosingFiber
      _ = 1 := M.leftCenter_rightClosingFiber_eq_one
  have htargetOne : starProfile H PH wH.targetOuter xiH = 1 := by
    calc
      starProfile H PH wH.targetOuter xiH =
          transportedStarProfileQ G H PG PH B wH.targetOuter
            M.rightClosingFiber := rfl
      _ = starProfile G PG wG.center M.rightClosingFiber :=
        congrFun M.targetOuterProfiles.2 M.rightClosingFiber
      _ = 1 := M.leftCenter_rightClosingFiber_eq_one
  have hcenterZero : starProfile H PH wH.center xiH = 0 := by
    exact M.rightCenter_rightClosingFiber_eq_zero
  have hclosingFiber :
      (wH.closingEdge M.closedH) ∈ edgeFiber H PH xiH := by
    apply (mem_edgeFiber_iff_diagonalFiberColor H PH
      B.equalityCompatibleQ xiH (wH.closingEdge M.closedH)).mpr
    change PH.diagonalFiberColor B.equalityCompatibleQ
      (wH.closingEdge M.closedH) = B.fiberColorEquiv M.rightClosingFiber
    simp only [rightClosingFiber, Equiv.apply_symm_apply]
    rfl
  have hcount := pairFiberWitnessTwoStepWeight_crossMatch
    H PH B.equalityCompatibleQ xiH
    wH.center_adj_sourceOuter.symm wH.center_adj_targetOuter.symm
    M.closedH hsourceOne htargetOne hcenterZero hclosingFiber
  have hsource :
      (⟨s(wH.sourceOuter, wH.center),
        wH.center_adj_sourceOuter.symm⟩ : H.edgeSet) = wH.source := by
    apply Subtype.ext
    exact Sym2.eq_swap.trans wH.source_eq.symm
  have htarget :
      (⟨s(wH.targetOuter, wH.center),
        wH.center_adj_targetOuter.symm⟩ : H.edgeSet) = wH.target := by
    apply Subtype.ext
    exact Sym2.eq_swap.trans wH.target_eq.symm
  rw [hsource, htarget] at hcount
  simpa only [PH, B, xiH] using hcount

/-- The two displayed outer vertices and the matching partner are three
distinct neighbors of the left center. -/
theorem three_le_left_center_degree
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    3 ≤ G.degree wG.center := by
  let PG := LinePartitionG G H
  obtain ⟨partner, hpartner, _⟩ :=
    M.rightClosingFiber_isPerfectMatching_left wG.center rfl
  rcases hpartner with ⟨hpartnerProfile, hcenterPartner, _⟩
  have hpartnerSource : partner ≠ wG.sourceOuter := by
    intro h
    subst partner
    apply M.centerProfiles_ne
    exact hpartnerProfile.symm.trans M.sourceOuterProfiles.1
  have hpartnerTarget : partner ≠ wG.targetOuter := by
    intro h
    subst partner
    apply M.centerProfiles_ne
    exact hpartnerProfile.symm.trans M.targetOuterProfiles.1
  let neighbors : Finset X :=
    {wG.sourceOuter, wG.targetOuter, partner}
  have hcard : neighbors.card = 3 := by
    simp [neighbors, wG.sourceOuter_ne_targetOuter,
      hpartnerSource.symm, hpartnerTarget.symm]
  have hsubset : neighbors ⊆ G.neighborFinset wG.center := by
    intro z hz
    simp only [neighbors, Finset.mem_insert, Finset.mem_singleton] at hz
    rcases hz with rfl | rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        wG.center_adj_sourceOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        wG.center_adj_targetOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2 hcenterPartner
  rw [← G.card_neighborFinset_eq_degree, ← hcard]
  exact Finset.card_le_card hsubset

/-- **Numerical conclusion of (A.8).**  The common residual valency is
exactly two. -/
theorem residualValency_eq_two
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    M.residualValency = 2 := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have htransport := B.pairFiberWitnessTwoStepWeight_transport
    M.rightClosingFiber M.color
  have hzero : M.residualValency - 2 = 0 := by
    calc
      M.residualValency - 2 =
          pairFiberWitnessTwoStepWeight G (LinePartitionG G H)
            B.equalityCompatibleP M.rightClosingFiber
            wG.source wG.target :=
        M.left_twoStepWeight_eq_residualValency_sub_two.symm
      _ = pairFiberWitnessTwoStepWeight H (LinePartitionH G H)
            B.equalityCompatibleQ (B.fiberColorEquiv M.rightClosingFiber)
            wH.source wH.target := htransport.symm
      _ = 0 := M.right_twoStepWeight_eq_zero
  have hle : M.residualValency ≤ 2 := Nat.sub_eq_zero_iff_le.mp hzero
  have hdegree := M.left_degree_eq_residualValency_add_one (Or.inl rfl)
  have hlower := M.three_le_left_center_degree
  omega

end CrossMixedClosedWedgeProfiles

end ILGProof.BackwardTransfer
