import ILGProof.BackwardTransfer.WedgeVisibility
import ILGProof.BackwardTransfer.TransportedStarProfileRecovery

/-!
# Unconditional residual star-profile endpoint recovery

The preceding mixed-wedge theorem supplies the last explicit hypothesis of
the open/all-closed star-profile argument.  This module records the resulting
canonical compatibility and endpoint-profile bridge without retaining a
conditional wedge-visibility assumption.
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
variable (Ctxt : ResidualContext G H)

/-- Openness is constant on every stable adjacent relation of `L(G)`. -/
theorem ResidualContext.wedgeOpennessCompatibleG
    (Ctxt : ResidualContext G H) :
    WedgeOpennessCompatible G (LinePartitionG G H) :=
  wedgeOpennessCompatible_left_of_cross G H
    (LinePartitionG G H) (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent)
    Ctxt.crossWedgeOpennessCompatible

/-- Openness is constant on every stable adjacent relation of `L(H)`. -/
theorem ResidualContext.wedgeOpennessCompatibleH
    (Ctxt : ResidualContext G H) :
    WedgeOpennessCompatible H (LinePartitionH G H) :=
  wedgeOpennessCompatible_right_of_cross G H
    (LinePartitionG G H) (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent)
    Ctxt.crossWedgeOpennessCompatible

/-- The fully discharged endpoint star-profile bridge used by the remaining
central-star and dart-profile recovery arguments. -/
theorem ResidualContext.recoveredEndpointStarProfiles :
    EndpointStarProfileBridgeData G H Ctxt :=
  Ctxt.endpointStarProfileBridgeData G H
    Ctxt.crossWedgeOpennessCompatible

end ILGProof.BackwardTransfer
