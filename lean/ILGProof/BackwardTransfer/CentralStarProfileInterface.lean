import ILGProof.BackwardTransfer.ClosedWedgeStarBalance

/-!
# Central star-profile bridge interface

The open-wedge part of central star-profile recovery is already direct from
(A.6).  The only remaining case is equality of the center profiles of
closed representatives of a stable adjacent relation.  This file isolates
that exact obligation and proves that discharging it yields the complete
same-root and cross-root central-profile bridge.

The hard matching/`K₄` contradiction in the closed-wedge branch will construct the
closed bridge.  Keeping the premise explicit lets later dart recovery depend
on a precise interface rather than on an informal proof stage.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- The three closed-representative obligations left by the closed-wedge branch. -/
structure ClosedCentralStarProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_closed : ∀ (w₁ w₂ : RootWedge G),
    w₁.IsClosed → w₂.IsClosed →
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    starProfile G (LinePartitionG G H) w₁.center =
      starProfile G (LinePartitionG G H) w₂.center
  right_closed : ∀ (w₁ w₂ : RootWedge H),
    w₁.IsClosed → w₂.IsClosed →
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    starProfile H (LinePartitionH G H) w₁.center =
      starProfile H (LinePartitionH G H) w₂.center
  transport_closed : ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsClosed → wH.IsClosed →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    starProfile G (LinePartitionG G H) wG.center =
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center

/-- Complete central star-profile recovery on stable adjacent relations. -/
structure CentralStarProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_const : ∀ (w₁ w₂ : RootWedge G),
    (LinePartitionG G H).color w₁.source w₁.target =
      (LinePartitionG G H).color w₂.source w₂.target →
    starProfile G (LinePartitionG G H) w₁.center =
      starProfile G (LinePartitionG G H) w₂.center
  right_const : ∀ (w₁ w₂ : RootWedge H),
    (LinePartitionH G H).color w₁.source w₁.target =
      (LinePartitionH G H).color w₂.source w₂.target →
    starProfile H (LinePartitionH G H) w₁.center =
      starProfile H (LinePartitionH G H) w₂.center
  transport : ∀ (wG : RootWedge G) (wH : RootWedge H),
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    starProfile G (LinePartitionG G H) wG.center =
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center

/-- The single hard obligation needed from the closed-wedge branch: corresponding
closed wedges in the two roots have equal transported center profiles. -/
def CrossClosedCentralStarProfileTransport
    (Ctxt : ResidualContext G H) : Prop :=
  ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsClosed → wH.IsClosed →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    starProfile G (LinePartitionG G H) wG.center =
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center

/-- Cross-root closed-profile transport implies both same-root constancy
statements by comparing to a representative of the corresponding stable
relation on the other side. -/
theorem closedCentralStarProfileBridgeData_of_cross
    (Ctxt : ResidualContext G H)
    (hCross : CrossClosedCentralStarProfileTransport G H Ctxt) :
    ClosedCentralStarProfileBridgeData G H Ctxt := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  refine
    { left_closed := ?_
      right_closed := ?_
      transport_closed := hCross }
  · intro w₁ w₂ hclosed₁ hclosed₂ hcolor
    let gamma := PG.color w₁.source w₁.target
    have hGammaAdjG : IsAdjacentLineColor G PG gamma := by
      apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mp w₁.adjacent
      exact (PG.color_representative gamma).symm
    have hGammaAdjH : IsAdjacentLineColor H PH (e gamma) :=
      (B.adjacencyRepresentative_iff gamma).mp hGammaAdjG
    let wH := coloredRootWedge H PH B.adjacencyCompatibleQ
      (e gamma) hGammaAdjH
      (PH.representative (e gamma)).1 (PH.representative (e gamma)).2
      (PH.color_representative (e gamma))
    have hcolorH₁ : PH.color wH.source wH.target =
        e (PG.color w₁.source w₁.target) := by
      exact PH.color_representative (e gamma)
    have hcolorH₂ : PH.color wH.source wH.target =
        e (PG.color w₂.source w₂.target) := by
      calc
        PH.color wH.source wH.target =
            e (PG.color w₁.source w₁.target) := hcolorH₁
        _ = e (PG.color w₂.source w₂.target) := congrArg e hcolor
    have hclosedH : wH.IsClosed := by
      by_contra hnot
      have hopenH : wH.IsOpen := hnot
      have hopenG := (Ctxt.crossWedgeOpennessCompatible G H w₁ wH
        hcolorH₁).mpr hopenH
      exact hopenG hclosed₁
    have h₁ := hCross w₁ wH hclosed₁ hclosedH hcolorH₁
    have h₂ := hCross w₂ wH hclosed₂ hclosedH hcolorH₂
    exact h₁.trans h₂.symm
  · intro w₁ w₂ hclosed₁ hclosed₂ hcolor
    let gammaH := PH.color w₁.source w₁.target
    let gammaG := e.symm gammaH
    have hGammaAdjH : IsAdjacentLineColor H PH gammaH := by
      apply (B.adjacencyCompatibleQ.iff_of_color_eq ?_).mp w₁.adjacent
      exact (PH.color_representative gammaH).symm
    have hGammaAdjH' : IsAdjacentLineColor H PH (e gammaG) := by
      simpa only [gammaG, Equiv.apply_symm_apply] using hGammaAdjH
    have hGammaAdjG : IsAdjacentLineColor G PG gammaG :=
      (B.adjacencyRepresentative_iff gammaG).mpr hGammaAdjH'
    let wG := coloredRootWedge G PG B.adjacencyCompatibleP
      gammaG hGammaAdjG
      (PG.representative gammaG).1 (PG.representative gammaG).2
      (PG.color_representative gammaG)
    have hcolor₁ : PH.color w₁.source w₁.target =
        e (PG.color wG.source wG.target) := by
      calc
        PH.color w₁.source w₁.target = gammaH := rfl
        _ = e gammaG := by
          simp only [gammaG, Equiv.apply_symm_apply]
        _ = e (PG.color wG.source wG.target) := by
          apply congrArg e
          exact (PG.color_representative gammaG).symm
    have hcolor₂ : PH.color w₂.source w₂.target =
        e (PG.color wG.source wG.target) := by
      calc
        PH.color w₂.source w₂.target =
            PH.color w₁.source w₁.target := hcolor.symm
        _ = e (PG.color wG.source wG.target) := hcolor₁
    have hclosedG : wG.IsClosed := by
      by_contra hnot
      have hopenG : wG.IsOpen := hnot
      have hopenH := (Ctxt.crossWedgeOpennessCompatible G H wG w₁
        hcolor₁).mp hopenG
      exact hopenH hclosed₁
    have h₁ := hCross wG w₁ hclosedG hclosed₁ hcolor₁
    have h₂ := hCross wG w₂ hclosedG hclosed₂ hcolor₂
    have htransported :
        transportedStarProfileQ G H PG PH B w₁.center =
          transportedStarProfileQ G H PG PH B w₂.center :=
      h₁.symm.trans h₂
    funext deltaH
    have hcoordinate := congrFun htransported (B.fiberColorEquiv.symm deltaH)
    simpa only [transportedStarProfileQ, Equiv.apply_symm_apply] using
      hcoordinate

/-- Wedge visibility and the direct open-wedge formula reduce complete
central-profile recovery exactly to the closed-representative bridge. -/
theorem ClosedCentralStarProfileBridgeData.toCentralStarProfileBridgeData
    (Ctxt : ResidualContext G H)
    (closedData : ClosedCentralStarProfileBridgeData G H Ctxt) :
    CentralStarProfileBridgeData G H Ctxt := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  refine
    { left_const := ?_
      right_const := ?_
      transport := ?_ }
  · intro w₁ w₂ hcolor
    by_cases hclosed₁ : w₁.IsClosed
    · have hclosed₂ : w₂.IsClosed := by
        by_contra hnot
        have hopen₂ : w₂.IsOpen := hnot
        have hopen₁ := (Ctxt.wedgeOpennessCompatibleG G H w₁ w₂ hcolor).mpr
          hopen₂
        exact hopen₁ hclosed₁
      exact closedData.left_closed w₁ w₂ hclosed₁ hclosed₂ hcolor
    · have hopen₁ : w₁.IsOpen := hclosed₁
      have hopen₂ : w₂.IsOpen :=
        (Ctxt.wedgeOpennessCompatibleG G H w₁ w₂ hcolor).mp hopen₁
      exact openWedge_centerStarProfile_eq_of_color_eq G PG
        B.equalityCompatibleP B.adjacencyCompatibleP w₁ w₂
        hopen₁ hopen₂ rfl hcolor.symm
  · intro w₁ w₂ hcolor
    by_cases hclosed₁ : w₁.IsClosed
    · have hclosed₂ : w₂.IsClosed := by
        by_contra hnot
        have hopen₂ : w₂.IsOpen := hnot
        have hopen₁ := (Ctxt.wedgeOpennessCompatibleH G H w₁ w₂ hcolor).mpr
          hopen₂
        exact hopen₁ hclosed₁
      exact closedData.right_closed w₁ w₂ hclosed₁ hclosed₂ hcolor
    · have hopen₁ : w₁.IsOpen := hclosed₁
      have hopen₂ : w₂.IsOpen :=
        (Ctxt.wedgeOpennessCompatibleH G H w₁ w₂ hcolor).mp hopen₁
      exact openWedge_centerStarProfile_eq_of_color_eq H PH
        B.equalityCompatibleQ B.adjacencyCompatibleQ w₁ w₂
        hopen₁ hopen₂ rfl hcolor.symm
  · intro wG wH hcolor
    by_cases hclosedG : wG.IsClosed
    · have hclosedH : wH.IsClosed := by
        by_contra hnot
        have hopenH : wH.IsOpen := hnot
        have hopenG := (Ctxt.crossWedgeOpennessCompatible G H wG wH
          hcolor).mpr hopenH
        exact hopenG hclosedG
      exact closedData.transport_closed wG wH hclosedG hclosedH hcolor
    · have hopenG : wG.IsOpen := hclosedG
      have hopenH : wH.IsOpen :=
        (Ctxt.crossWedgeOpennessCompatible G H wG wH hcolor).mp hopenG
      exact openWedge_centerStarProfile_transport G H PG PH B
        (PG.color wG.source wG.target) wG wH hopenG hopenH rfl hcolor

end ILGProof.BackwardTransfer
