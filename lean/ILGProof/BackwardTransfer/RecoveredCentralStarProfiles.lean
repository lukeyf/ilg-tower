import ILGProof.BackwardTransfer.CentralStarProfileInterface
import ILGProof.BackwardTransfer.ForcedK4Witness
import ILGProof.BackwardTransfer.MixedClosedWedgeK4Exhaustion

/-!
# Recovered central star profiles

This file closes the exceptional closed-wedge branch of the star-profile
recovery lemma.
If corresponding closed wedges had different transported center profiles,
the matching/intersection-number argument would construct a fourth vertex
adjacent to all three displayed vertices.  The recovered residual valency
then makes these four vertices an exhausted `K₄`; its vertex-swap
automorphism identifies the two profiles that were assumed different.

Combining that contradiction with the direct open-wedge formula yields the
complete central star-profile bridge used in the later dart argument.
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

/-- **Closed central-profile transport.**  Corresponding
closed root wedges have the same center star profile after transporting
the right-root fiber coordinates back to the left root. -/
theorem crossClosedCentralStarProfileTransport
    (Ctxt : ResidualContext G H) :
    CrossClosedCentralStarProfileTransport G H Ctxt := by
  intro wG wH hclosedG hclosedH hcolor
  by_contra hprofiles
  let M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH :=
    { closedG := hclosedG
      closedH := hclosedH
      color := hcolor
      centerProfiles_ne := hprofiles }
  let K := M.forcedK4Witness
  exact M.false_of_forcedK4Partner K.partner K.partner_profile
    K.center_partner K.sourceOuter_partner K.targetOuter_partner

/-- The closed part of the central star-profile bridge, including
same-root constancy on both roots. -/
theorem recoveredClosedCentralStarProfiles
    (Ctxt : ResidualContext G H) :
    ClosedCentralStarProfileBridgeData G H Ctxt :=
  closedCentralStarProfileBridgeData_of_cross G H Ctxt
    (crossClosedCentralStarProfileTransport G H Ctxt)

/-- **Complete central star-profile recovery.**  A stable
adjacent line-graph relation determines the profile of the shared root
vertex, and this profile is preserved by the line-algebra bridge. -/
theorem recoveredCentralStarProfiles
    (Ctxt : ResidualContext G H) :
    CentralStarProfileBridgeData G H Ctxt :=
  ClosedCentralStarProfileBridgeData.toCentralStarProfileBridgeData
    G H Ctxt (recoveredClosedCentralStarProfiles G H Ctxt)

end ILGProof.BackwardTransfer
