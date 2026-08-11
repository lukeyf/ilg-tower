import ILGProof.BackwardTransfer.MixedWedgeGram

/-!
# The pair-entry `T²` stage of mixed-wedge exclusion

The high--high Gram stage leaves one high-degree neighbor at the open center
and at both closed outer endpoints.  The pure wedge count then gives zero on
the closed pair and `openCount + 2 = low` on the open pair.  Transport of the
coherent square `T²` forces the common low degree to be exactly two.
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

/-- The natural-number two-step count is the entry of the transported
coherent square of the unique-high--high relation. -/
theorem EndpointDegreeBridgeData.uniqueHighHighTwoStepCount_transport
    (data : EndpointDegreeBridgeData G H Ctxt) (high : Nat)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    uniqueHighHighTwoStepCount H high edge' other' =
      uniqueHighHighTwoStepCount G high edge other := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hentry :=
    EndpointDegreeBridgeData.uniqueHighHighTwoStep_entry_transport
      (H := H) (Ctxt := Ctxt) data high hcolor
  rw [uniqueHighHighTwoStep_apply B.adjacencyCompatibleQ
        (data.highHighDiagonalCompatible_H G H Ctxt high)
        B.swapCompatibleQ,
      uniqueHighHighTwoStep_apply B.adjacencyCompatibleP
        (data.highHighDiagonalCompatible_G G H Ctxt high)
        B.swapCompatibleP] at hentry
  exact_mod_cast hentry

/-- Complete output of the pair-entry `T²` calculation.  Reindexing the two
patterns at `2` makes the result immediately usable by the diagonal stage. -/
structure MixedWedgeTwoStepData
    (closedWedge : RootWedge G) (openWedge : RootWedge H) : Prop where
  closedPattern : ClosedLowHighPattern G closedWedge 2
  openPattern : OpenHighLowPattern H openWedge 2
  gram : MixedWedgeGramData G H closedWedge openWedge 2
  pairCount_eq :
    uniqueHighHighTwoStepCount H 3
        openWedge.source openWedge.target =
      uniqueHighHighTwoStepCount G 3
        closedWedge.source closedWedge.target
  closedPairCount_eq_zero :
    uniqueHighHighTwoStepCount G 3
      closedWedge.source closedWedge.target = 0
  openPairCount_eq_zero :
    uniqueHighHighTwoStepCount H 3
      openWedge.source openWedge.target = 0

/-- The transported pair-entry equality forces `low = 2`. -/
theorem MixedWedgeGramData.toTwoStepData
    {closedWedge : RootWedge G} {openWedge : RootWedge H} {low : Nat}
    (gram : MixedWedgeGramData G H closedWedge openWedge low)
    (closedPattern : ClosedLowHighPattern G closedWedge low)
    (openPattern : OpenHighLowPattern H openWedge low)
    (hpair :
      uniqueHighHighTwoStepCount H (low + 1)
          openWedge.source openWedge.target =
        uniqueHighHighTwoStepCount G (low + 1)
          closedWedge.source closedWedge.target) :
    MixedWedgeTwoStepData G H closedWedge openWedge := by
  have hclosed := closedPattern.uniqueHighHighTwoStepCount_eq_zero G
    gram.closedSourceOuter_card_eq_one
  have hopen := openPattern.uniqueHighHighTwoStepCount_add_two H
    gram.openCenter_card_eq_one
  have hlow : low = 2 := by omega
  subst low
  have hclosedZero :
      uniqueHighHighTwoStepCount G 3
        closedWedge.source closedWedge.target = 0 := by
    simpa using hclosed
  have hopenZero :
      uniqueHighHighTwoStepCount H 3
        openWedge.source openWedge.target = 0 := by
    exact hpair.trans hclosedZero
  exact
    { closedPattern := closedPattern
      openPattern := openPattern
      gram := gram
      pairCount_eq := by simpa using hpair
      closedPairCount_eq_zero := hclosedZero
      openPairCount_eq_zero := hopenZero }

/-- Pair-entry `T²` data for a closed left and open right realization. -/
theorem ResidualContext.closedG_openH_twoStepData
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hclosed : wG.IsClosed) (hopen : wH.IsOpen) :
    MixedWedgeTwoStepData G H wG wH := by
  let data := Ctxt.endpointDegreeBridgeData G H
  obtain ⟨closedPattern, openPattern⟩ :=
    Ctxt.closedG_openH_degreePatterns G H wG wH hcolor hclosed hopen
  let gram := Ctxt.closedG_openH_gramData G H wG wH hcolor hclosed hopen
  apply gram.toTwoStepData G H closedPattern openPattern
  exact data.uniqueHighHighTwoStepCount_transport G H Ctxt
    (G.degree wG.center + 1) hcolor

/-- Pair-entry `T²` data for an open left and closed right realization. -/
theorem ResidualContext.openG_closedH_twoStepData
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hopen : wG.IsOpen) (hclosed : wH.IsClosed) :
    MixedWedgeTwoStepData H G wH wG := by
  let data := Ctxt.endpointDegreeBridgeData G H
  obtain ⟨openPattern, closedPattern⟩ :=
    Ctxt.openG_closedH_degreePatterns G H wG wH hcolor hopen hclosed
  let gram := Ctxt.openG_closedH_gramData G H wG wH hcolor hopen hclosed
  apply gram.toTwoStepData H G closedPattern openPattern
  exact (data.uniqueHighHighTwoStepCount_transport G H Ctxt
    (H.degree wH.center + 1) hcolor).symm

end ILGProof.BackwardTransfer
