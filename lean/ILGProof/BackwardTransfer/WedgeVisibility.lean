import ILGProof.BackwardTransfer.MixedWedgeTwoStep
import ILGProof.BackwardTransfer.WedgeDiagonalCounts

/-!
# Stable visibility and transport of root-wedge type

This file completes the mixed-wedge exclusion in the wedge-type lemma of
Appendix A.2.  A hypothetical
closed/open mismatch first produces the transported low--high degree patterns.
The high--high Gram stage gives one high neighbor at the three relevant
vertices, pair entries of `T²` force the low degree to be two, and diagonal
entries force the two missing outer adjacencies.  The open root is therefore
an exhausted diamond, contradicting the residual hypothesis.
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
variable (Ctxt : ResidualContext G H)

/-- A closed left wedge and corresponding open right wedge force the right
root to be the directly resolved diamond, a contradiction. -/
theorem ResidualContext.closedG_openH_false
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hclosed : wG.IsClosed) (hopen : wH.IsOpen) : False := by
  let data := Ctxt.endpointDegreeBridgeData G H
  let two := Ctxt.closedG_openH_twoStepData G H
    wG wH hcolor hclosed hopen
  have hsourceColor :
      (LinePartitionH G H).color wH.source wH.source =
        lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).color wG.source wG.source) := by
    change (LinePartitionH G H).vertexColor wH.source =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor wG.source)
    exact (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor).symm
  have htargetColor :
      (LinePartitionH G H).color wH.target wH.target =
        lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).color wG.target wG.target) := by
    change (LinePartitionH G H).vertexColor wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor wG.target)
    exact (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor).symm
  have hclosedSource :
      uniqueHighHighTwoStepCount G 3 wG.source wG.source = 2 :=
    two.closedPattern.uniqueHighHighTwoStepCount_source_self_eq_two G
      two.gram.closedSourceOuter_card_eq_one
  have hclosedTarget :
      uniqueHighHighTwoStepCount G 3 wG.target wG.target = 2 :=
    two.closedPattern.uniqueHighHighTwoStepCount_target_self_eq_two G
      two.gram.closedTargetOuter_card_eq_one
  have hopenSource :
      uniqueHighHighTwoStepCount H 3 wH.source wH.source = 2 :=
    (data.uniqueHighHighTwoStepCount_transport G H Ctxt 3
      hsourceColor).trans hclosedSource
  have hopenTarget :
      uniqueHighHighTwoStepCount H 3 wH.target wH.target = 2 :=
    (data.uniqueHighHighTwoStepCount_transport G H Ctxt 3
      htargetColor).trans hclosedTarget
  obtain ⟨r, hsingleton, hcenterR, hrDegree⟩ :=
    exists_unique_highNeighbor_of_card_eq_one H
      two.gram.openCenter_card_eq_one
  have hsourceR : H.Adj wH.sourceOuter r :=
    two.openPattern.sourceOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
      H hsingleton hcenterR hrDegree hopenSource
  have htargetR : H.Adj wH.targetOuter r :=
    two.openPattern.targetOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
      H hsingleton hcenterR hrDegree hopenTarget
  have hiso := two.openPattern.iso_diamond_of_commonDegreeThree H
    Ctxt.connectedH r hrDegree hcenterR.symm hsourceR.symm htargetR.symm
  exact Ctxt.notDirectH (Or.inr (Or.inr (Or.inr hiso)))

/-- Symmetric mixed orientation: an open left and closed right realization
would force the left root to be the diamond. -/
theorem ResidualContext.openG_closedH_false
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hopen : wG.IsOpen) (hclosed : wH.IsClosed) : False := by
  let data := Ctxt.endpointDegreeBridgeData G H
  let two := Ctxt.openG_closedH_twoStepData G H
    wG wH hcolor hopen hclosed
  have hsourceColor :
      (LinePartitionH G H).color wH.source wH.source =
        lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).color wG.source wG.source) := by
    change (LinePartitionH G H).vertexColor wH.source =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor wG.source)
    exact (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor).symm
  have htargetColor :
      (LinePartitionH G H).color wH.target wH.target =
        lineColorEquiv G H Ctxt.lineEquivalent
          ((LinePartitionG G H).color wG.target wG.target) := by
    change (LinePartitionH G H).vertexColor wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor wG.target)
    exact (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor).symm
  have hclosedSource :
      uniqueHighHighTwoStepCount H 3 wH.source wH.source = 2 :=
    two.closedPattern.uniqueHighHighTwoStepCount_source_self_eq_two H
      two.gram.closedSourceOuter_card_eq_one
  have hclosedTarget :
      uniqueHighHighTwoStepCount H 3 wH.target wH.target = 2 :=
    two.closedPattern.uniqueHighHighTwoStepCount_target_self_eq_two H
      two.gram.closedTargetOuter_card_eq_one
  have hopenSource :
      uniqueHighHighTwoStepCount G 3 wG.source wG.source = 2 :=
    (data.uniqueHighHighTwoStepCount_transport G H Ctxt 3
      hsourceColor).symm.trans hclosedSource
  have hopenTarget :
      uniqueHighHighTwoStepCount G 3 wG.target wG.target = 2 :=
    (data.uniqueHighHighTwoStepCount_transport G H Ctxt 3
      htargetColor).symm.trans hclosedTarget
  obtain ⟨r, hsingleton, hcenterR, hrDegree⟩ :=
    exists_unique_highNeighbor_of_card_eq_one G
      two.gram.openCenter_card_eq_one
  have hsourceR : G.Adj wG.sourceOuter r :=
    two.openPattern.sourceOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
      G hsingleton hcenterR hrDegree hopenSource
  have htargetR : G.Adj wG.targetOuter r :=
    two.openPattern.targetOuter_adj_uniqueHighNeighbor_of_twoStepCount_eq_two
      G hsingleton hcenterR hrDegree hopenTarget
  have hiso := two.openPattern.iso_diamond_of_commonDegreeThree G
    Ctxt.connectedG r hrDegree hcenterR.symm hsourceR.symm htargetR.symm
  exact Ctxt.notDirectG (Or.inr (Or.inr (Or.inr hiso)))

/-- **Endpoint degrees and wedge type, wedge-type part.**
Corresponding stable adjacent line colors have the same open/closed root
wedge type. -/
theorem ResidualContext.wedgeOpenness_transport
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target)) :
    wG.IsOpen ↔ wH.IsOpen := by
  classical
  constructor
  · intro hopenG
    by_contra hnotOpenH
    have hclosedH : wH.IsClosed := Classical.not_not.mp hnotOpenH
    exact Ctxt.openG_closedH_false G H wG wH hcolor hopenG hclosedH
  · intro hopenH
    by_contra hnotOpenG
    have hclosedG : wG.IsClosed := Classical.not_not.mp hnotOpenG
    exact Ctxt.closedG_openH_false G H wG wH hcolor hclosedG hopenH

/-- The cross-root wedge-openness interface consumed by transported
star-profile recovery. -/
theorem ResidualContext.crossWedgeOpennessCompatible :
    CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := LinePartitionG G H) (Q := LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent) := by
  intro wG wH hcolor
  exact Ctxt.wedgeOpenness_transport G H wG wH hcolor

/-- Once wedge type is transported, equation (A.4) transports the central
root degree of every corresponding adjacent relation. -/
theorem ResidualContext.wedgeCenterDegree_transport
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target)) :
    G.degree wG.center = H.degree wH.center := by
  have hopen := Ctxt.wedgeOpenness_transport G H wG wH hcolor
  have hclosed : wG.IsClosed ↔ wH.IsClosed := by
    constructor
    · intro hG
      by_contra hHopen
      exact (hopen.mpr hHopen) hG
    · intro hH
      by_contra hGopen
      exact (hopen.mp hGopen) hH
  exact wedgeCenterDegree_transport_of_closed_iff G H Ctxt.lineEquivalent
    wG wH ((LinePartitionG G H).color wG.source wG.target)
      rfl hcolor hclosed

end ILGProof.BackwardTransfer
