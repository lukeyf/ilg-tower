import ILGProof.BackwardTransfer.CentralStarProfileInterface
import ILGProof.BackwardTransfer.ProfileClassGeometry
import ILGProof.BackwardTransfer.TwoProfileArithmetic

/-!
# Profile data of a mixed closed transported relation

This file starts the mixed closed-wedge contradiction branch.  It packages
two corresponding closed wedges whose transported center star profiles are
different, and derives the endpoint orientation forced by the already
recovered unordered endpoint-profile pairs.  It then exposes the additive
the star-profile difference relation and the two closing-edge fibers in
common left coordinates.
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

/-- Target-edge counterpart of `endpointStarProfiles_wedgeSource`. -/
theorem endpointStarProfiles_wedgeTarget
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C) (w : RootWedge G) :
    endpointStarProfiles G P w.target =
      s(starProfile G P w.center, starProfile G P w.targetOuter) := by
  unfold endpointStarProfiles
  rw [w.target_eq, Sym2.map_mk]

/-- Target-edge counterpart for transported right-root profiles. -/
theorem transportedEndpointStarProfilesQ_wedgeTarget
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition G.edgeSet C)
    (Q : StablePairPartition H.edgeSet D) {e : C ≃ D}
    (B : StablePairPartition.BasisAlgebraBridge
      P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (w : RootWedge H) :
    transportedEndpointStarProfilesQ G H P Q B w.target =
      s(transportedStarProfileQ G H P Q B w.center,
        transportedStarProfileQ G H P Q B w.targetOuter) := by
  unfold transportedEndpointStarProfilesQ
  rw [w.target_eq, Sym2.map_mk]

/-- Two corresponding closed wedges in the contradiction branch, with
different center profiles after pulling the right coordinates back. -/
structure CrossMixedClosedWedgeProfiles
    (Ctxt : ResidualContext G H) (wG : RootWedge G)
    (wH : RootWedge H) : Prop where
  closedG : wG.IsClosed
  closedH : wH.IsClosed
  color : (LinePartitionH G H).color wH.source wH.target =
    lineColorEquiv G H Ctxt.lineEquivalent
      ((LinePartitionG G H).color wG.source wG.target)
  centerProfiles_ne :
    starProfile G (LinePartitionG G H) wG.center ≠
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center

namespace CrossMixedClosedWedgeProfiles

variable {G H} {wG : RootWedge G} {wH : RootWedge H}

/-- The closing-edge fiber of the left wedge. -/
def leftClosingFiber
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    FiberColor (LinePartitionG G H) :=
  (LinePartitionG G H).diagonalFiberColor
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (wG.closingEdge M.closedG)

/-- The right closing-edge fiber, pulled back to the left fiber labels. -/
def rightClosingFiber
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    FiberColor (LinePartitionG G H) :=
  (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.symm
    ((LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
      (wH.closingEdge M.closedH))

/-- The source outer endpoint profiles are exchanged because the fixed
unordered source-edge profile pair contains the two distinct center
profiles. -/
theorem sourceOuterProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    starProfile G (LinePartitionG G H) wG.sourceOuter =
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center ∧
      transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.sourceOuter =
        starProfile G (LinePartitionG G H) wG.center := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hpairs := (Ctxt.recoveredEndpointStarProfiles G H).transport
    (Ctxt.sourceVertexColor_transport_of_pairColor G H M.color)
  rw [endpointStarProfiles_wedgeSource G (LinePartitionG G H) wG,
    transportedEndpointStarProfilesQ_wedgeSource G H
      (LinePartitionG G H) (LinePartitionH G H) B wH,
    Sym2.eq_iff] at hpairs
  rcases hpairs with hdirect | hswap
  · exact (M.centerProfiles_ne hdirect.1).elim
  · exact ⟨hswap.2, hswap.1.symm⟩

/-- The target outer endpoint profiles are exchanged for the same reason. -/
theorem targetOuterProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    starProfile G (LinePartitionG G H) wG.targetOuter =
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center ∧
      transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.targetOuter =
        starProfile G (LinePartitionG G H) wG.center := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hpairs := (Ctxt.recoveredEndpointStarProfiles G H).transport
    (Ctxt.targetVertexColor_transport_of_pairColor G H M.color)
  rw [endpointStarProfiles_wedgeTarget G (LinePartitionG G H) wG,
    transportedEndpointStarProfilesQ_wedgeTarget G H
      (LinePartitionG G H) (LinePartitionH G H) B wH,
    Sym2.eq_iff] at hpairs
  rcases hpairs with hdirect | hswap
  · exact (M.centerProfiles_ne hdirect.1).elim
  · exact ⟨hswap.2, hswap.1.symm⟩

/-- The exact additive star-profile comparison attached to the mixed pair. -/
theorem starDifference
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    ClosedWedgeStarDifference G (LinePartitionG G H)
      (starProfile G (LinePartitionG G H) wG.center)
      (transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center)
      M.leftClosingFiber M.rightClosingFiber :=
  Ctxt.closedWedgeStarDifference_transport G H wG wH
    M.closedG M.closedH M.color

/-- Different center profiles force the two closing-edge fibers to be
different. -/
theorem closingFibers_ne
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    M.leftClosingFiber ≠ M.rightClosingFiber := by
  intro hEq
  exact M.centerProfiles_ne
    (M.starDifference.profiles_eq_of_closingFiber_eq G
      (LinePartitionG G H) hEq)

/-- Away from the two closing fibers, the center-profile coordinates agree. -/
theorem centerCoordinate_eq_of_ne
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    (delta : FiberColor (LinePartitionG G H))
    (hleft : M.leftClosingFiber ≠ delta)
    (hright : M.rightClosingFiber ≠ delta) :
    starProfile G (LinePartitionG G H) wG.center delta =
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center delta :=
  M.starDifference.coordinate_eq_of_ne G (LinePartitionG G H)
    hleft hright

/-- The left closing edge joins the two vertices carrying the transported
right-center profile. -/
theorem leftClosingEdge_endpointProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    endpointStarProfiles G (LinePartitionG G H)
        (wG.closingEdge M.closedG) =
      s(transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center,
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center) := by
  unfold endpointStarProfiles
  rw [RootWedge.closingEdge_val, Sym2.map_mk,
    M.sourceOuterProfiles.1, M.targetOuterProfiles.1]

/-- The transported right closing edge joins the two vertices carrying the
left-center profile. -/
theorem rightClosingEdge_transportedEndpointProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    transportedEndpointStarProfilesQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        (wH.closingEdge M.closedH) =
      s(starProfile G (LinePartitionG G H) wG.center,
        starProfile G (LinePartitionG G H) wG.center) := by
  unfold transportedEndpointStarProfilesQ
  rw [RootWedge.closingEdge_val, Sym2.map_mk,
    M.sourceOuterProfiles.2, M.targetOuterProfiles.2]

/-- Every edge in the left closing fiber has endpoint-profile pair
`{y,y}`. -/
theorem leftClosingFiber_endpointProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H)
      M.leftClosingFiber) :
    endpointStarProfiles G (LinePartitionG G H) edge =
      s(transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center,
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center) := by
  let PG := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hconst : EndpointProfilesConstantOnFiber G PG M.leftClosingFiber :=
    endpointProfilesConstantOnFiber_of_vertexColor_const G PG
      (Ctxt.recoveredEndpointStarProfiles G H).left_const
      M.leftClosingFiber
  have hclosing : wG.closingEdge M.closedG ∈
      edgeFiber G PG M.leftClosingFiber := by
    apply (mem_edgeFiber_iff_diagonalFiberColor G PG
      B.equalityCompatibleP M.leftClosingFiber
      (wG.closingEdge M.closedG)).mpr
    rfl
  exact (hconst hedge hclosing).trans M.leftClosingEdge_endpointProfiles

/-- Every edge in the pulled-back right closing fiber on the left root has
endpoint-profile pair `{x,x}`. -/
theorem rightClosingFiber_endpointProfiles_left
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H)
      M.rightClosingFiber) :
    endpointStarProfiles G (LinePartitionG G H) edge =
      s(starProfile G (LinePartitionG G H) wG.center,
        starProfile G (LinePartitionG G H) wG.center) := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hdiagG : PG.diagonalFiberColor B.equalityCompatibleP edge =
      M.rightClosingFiber :=
    (mem_edgeFiber_iff_diagonalFiberColor G PG
      B.equalityCompatibleP M.rightClosingFiber edge).mp hedge
  have hdiagH : B.fiberColorEquiv M.rightClosingFiber =
      PH.diagonalFiberColor B.equalityCompatibleQ
        (wH.closingEdge M.closedH) := by
    simp only [rightClosingFiber, Equiv.apply_symm_apply]
    rfl
  have hvertexColor :
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor edge) =
        PH.vertexColor (wH.closingEdge M.closedH) := by
    have hfiber := congrArg B.fiberColorEquiv hdiagG
    rw [hdiagH] at hfiber
    exact congrArg Subtype.val hfiber
  have htransport := (Ctxt.recoveredEndpointStarProfiles G H).transport
    hvertexColor
  exact htransport.trans M.rightClosingEdge_transportedEndpointProfiles

/-- The left center has no incident edge in the left closing fiber. -/
theorem leftCenter_leftClosingFiber_eq_zero
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    starProfile G (LinePartitionG G H) wG.center
      M.leftClosingFiber = 0 := by
  let PG := LinePartitionG G H
  by_contra hne
  have hpos : 0 < starProfile G PG wG.center M.leftClosingFiber :=
    Nat.pos_of_ne_zero hne
  rw [starProfile_coordinate_eq_incidentFiber_card] at hpos
  obtain ⟨edge, hedge⟩ := Finset.card_pos.mp hpos
  have hedgeData := Finset.mem_filter.mp hedge
  have hmem := starProfile_mem_endpointStarProfiles G PG edge hedgeData.2
  rw [M.leftClosingFiber_endpointProfiles hedgeData.1] at hmem
  have heq : starProfile G PG wG.center =
      transportedStarProfileQ G H PG (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent) wH.center := by
    rw [Sym2.mem_iff] at hmem
    exact hmem.elim id id
  exact M.centerProfiles_ne heq

/-- The transported right center has one incident edge in the left closing
fiber. -/
theorem rightCenter_leftClosingFiber_eq_one
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    transportedStarProfileQ G H (LinePartitionG G H)
      (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
      wH.center M.leftClosingFiber = 1 := by
  have hcoordinate := M.starDifference.coordinate G
    (LinePartitionG G H) (delta := M.leftClosingFiber)
  have hne := M.closingFibers_ne
  rw [M.leftCenter_leftClosingFiber_eq_zero] at hcoordinate
  symm
  simpa only [if_true, if_neg hne.symm, Nat.zero_add, Nat.add_zero] using
    hcoordinate

/-- The transported right center has no incident edge in its own closing
fiber. -/
theorem rightCenter_rightClosingFiber_eq_zero
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    transportedStarProfileQ G H (LinePartitionG G H)
      (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
      wH.center M.rightClosingFiber = 0 := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let beta := PH.diagonalFiberColor B.equalityCompatibleQ
    (wH.closingEdge M.closedH)
  have hzeroNative : starProfile H PH wH.center beta = 0 := by
    by_contra hne
    have hpos : 0 < starProfile H PH wH.center beta :=
      Nat.pos_of_ne_zero hne
    rw [starProfile_coordinate_eq_incidentFiber_card] at hpos
    obtain ⟨edge, hedge⟩ := Finset.card_pos.mp hpos
    have hedgeData := Finset.mem_filter.mp hedge
    have hconst : EndpointProfilesConstantOnFiber H PH beta :=
      endpointProfilesConstantOnFiber_of_vertexColor_const H PH
        (Ctxt.recoveredEndpointStarProfiles G H).right_const beta
    have hclosing : wH.closingEdge M.closedH ∈ edgeFiber H PH beta := by
      apply (mem_edgeFiber_iff_diagonalFiberColor H PH
        B.equalityCompatibleQ beta (wH.closingEdge M.closedH)).mpr
      rfl
    have hmem := starProfile_mem_endpointStarProfiles H PH edge hedgeData.2
    rw [hconst hedgeData.1 hclosing] at hmem
    unfold endpointStarProfiles at hmem
    rw [RootWedge.closingEdge_val, Sym2.map_mk, Sym2.mem_iff] at hmem
    rcases hmem with hsource | htarget
    · have htransported :
          transportedStarProfileQ G H PG PH B wH.center =
            transportedStarProfileQ G H PG PH B wH.sourceOuter := by
        funext delta
        exact congrFun hsource (B.fiberColorEquiv delta)
      apply M.centerProfiles_ne
      exact M.sourceOuterProfiles.2.symm.trans htransported.symm
    · have htransported :
          transportedStarProfileQ G H PG PH B wH.center =
            transportedStarProfileQ G H PG PH B wH.targetOuter := by
        funext delta
        exact congrFun htarget (B.fiberColorEquiv delta)
      apply M.centerProfiles_ne
      exact M.targetOuterProfiles.2.symm.trans htransported.symm
  change starProfile H PH wH.center
      (B.fiberColorEquiv M.rightClosingFiber) = 0
  simpa only [rightClosingFiber, Equiv.apply_symm_apply] using hzeroNative

/-- The left center has one incident edge in the pulled-back right closing
fiber. -/
theorem leftCenter_rightClosingFiber_eq_one
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    starProfile G (LinePartitionG G H) wG.center
      M.rightClosingFiber = 1 := by
  have hcoordinate := M.starDifference.coordinate G
    (LinePartitionG G H) (delta := M.rightClosingFiber)
  have hne := M.closingFibers_ne
  rw [M.rightCenter_rightClosingFiber_eq_zero] at hcoordinate
  simpa only [if_true, if_neg hne, Nat.add_zero, Nat.zero_add] using
    hcoordinate

/-- The left closing fiber is a perfect matching on the transported
right-center profile class. -/
theorem leftClosingFiber_isPerfectMatching
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    IsFiberPerfectMatchingOnStarClass G (LinePartitionG G H)
      M.leftClosingFiber
      (transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center) := by
  apply edgeFiber_isPerfectMatchingOnStarClass_of_coordinate_eq_one
    G (LinePartitionG G H) M.rightCenter_leftClosingFiber_eq_one
  intro edge hedge
  exact M.leftClosingFiber_endpointProfiles hedge

/-- The pulled-back right closing fiber is a perfect matching on the left
center profile class. -/
theorem rightClosingFiber_isPerfectMatching_left
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    IsFiberPerfectMatchingOnStarClass G (LinePartitionG G H)
      M.rightClosingFiber
      (starProfile G (LinePartitionG G H) wG.center) := by
  apply edgeFiber_isPerfectMatchingOnStarClass_of_coordinate_eq_one
    G (LinePartitionG G H) M.leftCenter_rightClosingFiber_eq_one
  intro edge hedge
  exact M.rightClosingFiber_endpointProfiles_left hedge

/-- Every left diagonal fiber satisfies the two-profile pattern following
the star-profile difference identity: equal coordinates give the ordinary
cross-class case, while the two
exceptional fibers are the internal matchings. -/
theorem twoStarProfileFiberPattern_left
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    (delta : FiberColor (LinePartitionG G H)) :
    TwoStarProfileFiberPattern G (LinePartitionG G H) delta
      (starProfile G (LinePartitionG G H) wG.center)
      (transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center) := by
  by_cases hright : delta = M.rightClosingFiber
  · subst delta
    exact Or.inr (Or.inl
      ⟨M.leftCenter_rightClosingFiber_eq_one,
        M.rightCenter_rightClosingFiber_eq_zero,
        fun hedge => M.rightClosingFiber_endpointProfiles_left hedge⟩)
  · by_cases hleft : delta = M.leftClosingFiber
    · subst delta
      exact Or.inr (Or.inr
        ⟨M.leftCenter_leftClosingFiber_eq_zero,
          M.rightCenter_leftClosingFiber_eq_one,
          fun hedge => M.leftClosingFiber_endpointProfiles hedge⟩)
    · exact Or.inl (M.centerCoordinate_eq_of_ne delta
        (Ne.symm hleft) (Ne.symm hright))

/-- No vertex in the connected left root lies outside the two mixed profile
classes. -/
theorem every_left_vertex_has_one_of_centerProfiles
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) (u : X) :
    starProfile G (LinePartitionG G H) u =
        starProfile G (LinePartitionG G H) wG.center ∨
      starProfile G (LinePartitionG G H) u =
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center := by
  let PG := LinePartitionG G H
  let x := starProfile G PG wG.center
  let y := transportedStarProfileQ G H PG (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent) wH.center
  let S : Set X := {z | starProfile G PG z = x ∨ starProfile G PG z = y}
  have hconst : ∀ alpha : FiberColor PG,
      EndpointProfilesConstantOnFiber G PG alpha := fun alpha =>
    endpointProfilesConstantOnFiber_of_vertexColor_const G PG
      (Ctxt.recoveredEndpointStarProfiles G H).left_const alpha
  have hclosed : ∀ {a b : X}, a ∈ S → G.Adj a b → b ∈ S := by
    intro a b ha hab
    exact no_edge_from_two_starClasses_to_third G PG
      (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
      M.centerProfiles_ne rfl M.sourceOuterProfiles.1
      hconst M.twoStarProfileFiberPattern_left hab ha
  have hS : S = Set.univ := connected_set_eq_univ_of_adj_closed
    Ctxt.connectedG ⟨wG.center, Or.inl rfl⟩ hclosed
  have hu : u ∈ S := by rw [hS]; trivial
  exact hu

/-- The common degree contribution away from the two matching fibers. -/
def residualValency
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) : Nat :=
  profileSumAway (starProfile G (LinePartitionG G H) wG.center)
    M.rightClosingFiber M.leftClosingFiber

/-- Both mixed center profiles have total coordinate sum `κ+1`. -/
theorem centerProfileTotals
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH) :
    (∑ delta : FiberColor (LinePartitionG G H),
        starProfile G (LinePartitionG G H) wG.center delta =
      M.residualValency + 1) ∧
    (∑ delta : FiberColor (LinePartitionG G H),
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H)
          (lineBasisBridge G H Ctxt.lineEquivalent) wH.center delta =
      M.residualValency + 1) := by
  apply twoProfile_totals_eq_commonAway_add_one
    M.closingFibers_ne.symm
    M.leftCenter_rightClosingFiber_eq_one
    M.leftCenter_leftClosingFiber_eq_zero
    M.rightCenter_rightClosingFiber_eq_zero
    M.rightCenter_leftClosingFiber_eq_one
  intro delta hright hleft
  exact M.centerCoordinate_eq_of_ne delta (Ne.symm hleft)
    (Ne.symm hright)

/-- Every left vertex in either mixed profile class has degree `κ+1`. -/
theorem left_degree_eq_residualValency_add_one
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    {u : X}
    (hu : starProfile G (LinePartitionG G H) u =
          starProfile G (LinePartitionG G H) wG.center ∨
        starProfile G (LinePartitionG G H) u =
          transportedStarProfileQ G H (LinePartitionG G H)
            (LinePartitionH G H)
            (lineBasisBridge G H Ctxt.lineEquivalent) wH.center) :
    G.degree u = M.residualValency + 1 := by
  have hsum := sum_starProfile_eq_degree G (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP u
  rcases hu with hx | hy
  · rw [hx] at hsum
    exact hsum.symm.trans M.centerProfileTotals.1
  · rw [hy] at hsum
    exact hsum.symm.trans M.centerProfileTotals.2

end CrossMixedClosedWedgeProfiles

end ILGProof.BackwardTransfer
