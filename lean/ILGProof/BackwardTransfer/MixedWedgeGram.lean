import ILGProof.BackwardTransfer.MixedWedgePatterns
import ILGProof.BackwardTransfer.HighHighProjector

/-!
# The Gram stage of mixed-wedge exclusion

For corresponding root wedges of different open/closed type, the transported
high--high Gram matrix has equal entries on the two wedge pairs and on both
diagonal leg pairs.  The exact root geometry then forces three cardinality-one
statements: the high center of the open wedge has one high-degree neighbor,
and both high outer vertices of the closed wedge have one high-degree
neighbor.

This module stops at those Gram consequences.  It does not use the square of
the unique-high--high relation or the small-graph classification.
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

/-! ## From transported Gram entries to transported counts -/

variable (Ctxt : ResidualContext G H)

/-- The high--high common-neighbor count is the natural-number value of the
transported high--high Gram entry. -/
theorem EndpointDegreeBridgeData.highHighCommonNeighborCount_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    highHighCommonNeighborCount H high edge' other' =
      highHighCommonNeighborCount G high edge other := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hentry :=
    EndpointDegreeBridgeData.highHighGram_entry_transport
      (G := G) (H := H) (Ctxt := Ctxt) data high hcolor
  rw [highHighGram_apply B.adjacencyCompatibleQ
        (data.highHighDiagonalCompatible_H G H Ctxt high)
        B.swapCompatibleQ,
      highHighGram_apply B.adjacencyCompatibleP
        (data.highHighDiagonalCompatible_G G H Ctxt high)
        B.swapCompatibleP] at hentry
  exact_mod_cast hentry

/-! ## Pure consequences of the three transported Gram entries -/

/-- The complete output of the Gram stage for a closed low--high wedge and
an open high--low wedge.  The first three fields retain the exact transported
pair/self count equalities; the last three fields are their geometric
cardinality-one consequences. -/
structure MixedWedgeGramData
    (closedWedge : RootWedge G) (openWedge : RootWedge H) (low : Nat) : Prop
    where
  pairCount_eq :
    highHighCommonNeighborCount H (low + 1)
        openWedge.source openWedge.target =
      highHighCommonNeighborCount G (low + 1)
        closedWedge.source closedWedge.target
  sourceSelfCount_eq :
    highHighCommonNeighborCount H (low + 1)
        openWedge.source openWedge.source =
      highHighCommonNeighborCount G (low + 1)
        closedWedge.source closedWedge.source
  targetSelfCount_eq :
    highHighCommonNeighborCount H (low + 1)
        openWedge.target openWedge.target =
      highHighCommonNeighborCount G (low + 1)
        closedWedge.target closedWedge.target
  openCenter_card_eq_one :
    (highNeighborFinset H (low + 1) openWedge.center).card = 1
  closedSourceOuter_card_eq_one :
    (highNeighborFinset G (low + 1) closedWedge.sourceOuter).card = 1
  closedTargetOuter_card_eq_one :
    (highNeighborFinset G (low + 1) closedWedge.targetOuter).card = 1

/-- The three exact Gram-count equalities, together with the two pure degree
patterns, imply all three one-high-neighbor conclusions. -/
theorem MixedWedgeGramData.of_patterns
    {closedWedge : RootWedge G} {openWedge : RootWedge H} {low : Nat}
    (closedPattern : ClosedLowHighPattern G closedWedge low)
    (openPattern : OpenHighLowPattern H openWedge low)
    (hpair :
      highHighCommonNeighborCount H (low + 1)
          openWedge.source openWedge.target =
        highHighCommonNeighborCount G (low + 1)
          closedWedge.source closedWedge.target)
    (hsourceSelf :
      highHighCommonNeighborCount H (low + 1)
          openWedge.source openWedge.source =
        highHighCommonNeighborCount G (low + 1)
          closedWedge.source closedWedge.source)
    (htargetSelf :
      highHighCommonNeighborCount H (low + 1)
          openWedge.target openWedge.target =
        highHighCommonNeighborCount G (low + 1)
          closedWedge.target closedWedge.target) :
    MixedWedgeGramData G H closedWedge openWedge low := by
  have hopenPair :
      highHighCommonNeighborCount H (low + 1)
          openWedge.source openWedge.target = 1 :=
    hpair.trans (closedPattern.highHighCommonNeighborCount_eq_one G)
  have hopenCenter :
      (highNeighborFinset H (low + 1) openWedge.center).card = 1 := by
    rw [← openPattern.highHighCommonNeighborCount_eq_highNeighbors H]
    exact hopenPair
  have hopenSourceSelf :
      highHighCommonNeighborCount H (low + 1)
          openWedge.source openWedge.source = 1 := by
    calc
      highHighCommonNeighborCount H (low + 1)
          openWedge.source openWedge.source =
          highHighCommonNeighborCount H (low + 1)
            openWedge.source openWedge.target := by
        unfold highHighCommonNeighborCount
        rw [openPattern.highHighCommonNeighborFinset_eq_source_self H]
      _ = 1 := hopenPair
  have hclosedSourceSelf :
      highHighCommonNeighborCount G (low + 1)
          closedWedge.source closedWedge.source = 1 :=
    hsourceSelf.symm.trans hopenSourceSelf
  have hclosedSource :
      (highNeighborFinset G (low + 1) closedWedge.sourceOuter).card = 1 := by
    rw [← closedPattern.highHighCommonNeighborCount_source_self G]
    exact hclosedSourceSelf
  have hopenTargetSelf :
      highHighCommonNeighborCount H (low + 1)
          openWedge.target openWedge.target = 1 := by
    rw [openPattern.highHighCommonNeighborCount_target_self H]
    exact hopenCenter
  have hclosedTargetSelf :
      highHighCommonNeighborCount G (low + 1)
          closedWedge.target closedWedge.target = 1 :=
    htargetSelf.symm.trans hopenTargetSelf
  have hclosedTarget :
      (highNeighborFinset G (low + 1) closedWedge.targetOuter).card = 1 := by
    rw [← closedPattern.highHighCommonNeighborCount_target_self G]
    exact hclosedTargetSelf
  exact
    { pairCount_eq := hpair
      sourceSelfCount_eq := hsourceSelf
      targetSelfCount_eq := htargetSelf
      openCenter_card_eq_one := hopenCenter
      closedSourceOuter_card_eq_one := hclosedSource
      closedTargetOuter_card_eq_one := hclosedTarget }

/-! ## The two transported mixed orientations -/

/-- If the left root wedge is closed and the corresponding right root wedge
is open, Gram transport forces the open center and both closed outer
endpoints to have exactly one neighbor of degree `low + 1`. -/
theorem ResidualContext.closedG_openH_gramData
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hclosed : wG.IsClosed) (hopen : wH.IsOpen) :
    MixedWedgeGramData G H wG wH (G.degree wG.center) := by
  let data := Ctxt.endpointDegreeBridgeData G H
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  obtain ⟨closedPattern, openPattern⟩ :=
    Ctxt.closedG_openH_degreePatterns G H wG wH hcolor hclosed hopen
  have hsourceColor :
      QH.color wH.source wH.source =
        lineColorEquiv G H Ctxt.lineEquivalent
          (PG.color wG.source wG.source) := by
    change QH.vertexColor wH.source =
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor wG.source)
    exact (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor).symm
  have htargetColor :
      QH.color wH.target wH.target =
        lineColorEquiv G H Ctxt.lineEquivalent
          (PG.color wG.target wG.target) := by
    change QH.vertexColor wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor wG.target)
    exact (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor).symm
  exact MixedWedgeGramData.of_patterns G H closedPattern openPattern
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (G.degree wG.center + 1) hcolor)
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (G.degree wG.center + 1) hsourceColor)
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (G.degree wG.center + 1) htargetColor)

/-- The symmetric mixed orientation: if the left root wedge is open and the
right root wedge is closed, the same three one-high-neighbor conclusions hold
with the right center degree as `low`. -/
theorem ResidualContext.openG_closedH_gramData
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hopen : wG.IsOpen) (hclosed : wH.IsClosed) :
    MixedWedgeGramData H G wH wG (H.degree wH.center) := by
  let data := Ctxt.endpointDegreeBridgeData G H
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  obtain ⟨openPattern, closedPattern⟩ :=
    Ctxt.openG_closedH_degreePatterns G H wG wH hcolor hopen hclosed
  have hsourceColor :
      QH.color wH.source wH.source =
        lineColorEquiv G H Ctxt.lineEquivalent
          (PG.color wG.source wG.source) := by
    change QH.vertexColor wH.source =
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor wG.source)
    exact (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor).symm
  have htargetColor :
      QH.color wH.target wH.target =
        lineColorEquiv G H Ctxt.lineEquivalent
          (PG.color wG.target wG.target) := by
    change QH.vertexColor wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent (PG.vertexColor wG.target)
    exact (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor).symm
  exact MixedWedgeGramData.of_patterns H G closedPattern openPattern
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (H.degree wH.center + 1) hcolor).symm
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (H.degree wH.center + 1) hsourceColor).symm
    (data.highHighCommonNeighborCount_transport G H Ctxt
      (H.degree wH.center + 1) htargetColor).symm

end ILGProof.BackwardTransfer
