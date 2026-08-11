import ILGProof.BackwardTransfer.LineBridge
import ILGProof.BackwardTransfer.RootProfiles

/-!
# Root profiles normalized across the line-color transport

Profiles on `H` naturally use the stable colors of `L(H)`.  This module
pulls their coordinates back along the canonical stable-color and
diagonal-fiber equivalences, so profiles in the two roots have literally
the same Lean types.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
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

/-- The star profile of an `H` vertex, with its diagonal-fiber coordinates
pulled back to the `G` line-color labels. -/
def normalizedStarProfileH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (v : Y) : FiberColor (LinePartitionG G H) → Nat :=
  fun alpha =>
    starProfile H (LinePartitionH G H) v
      ((lineBasisBridge G H hLine).fiberColorEquiv alpha)

/-- The dart profile of an `H` dart, with relation coordinates pulled back
to the `G` stable line-color labels. -/
def normalizedDartProfileH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (v : Y) (edge : H.edgeSet) : LineColorG G H → Nat :=
  fun rho =>
    dartProfile H (LinePartitionH G H) v edge
      (lineColorEquiv G H hLine rho)

/-- The canonical line bridge transports the sizes of all diagonal edge
fibers. -/
theorem edgeFiber_card_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H)) :
    (edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha)).card =
      (edgeFiber G (LinePartitionG G H) alpha).card := by
  simpa [edgeFiber, diagonalFiberFinset] using
    (lineBasisBridge G H hLine).diagonalFiberFinset_card_eq alpha

/-- The canonical line bridge transports the common row valency of every
stable line relation. -/
theorem outValency_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (rho : LineColorG G H) :
    (LinePartitionH G H).outValency (lineColorEquiv G H hLine rho) =
      (LinePartitionG G H).outValency rho :=
  (lineBasisBridge G H hLine).map_outValency rho

end ILGProof.BackwardTransfer
