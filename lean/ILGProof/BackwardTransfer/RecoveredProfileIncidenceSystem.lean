import ILGProof.BackwardTransfer.ProfileOrientedMixedGram
import ILGProof.BackwardTransfer.RecoveredEndpointDartProfiles

/-!
# The recovered finite profile-incidence system

This file removes the abstract incidence-index choice from the synchronized
incidence construction.  For every
diagonal line-graph fiber, inspect the unordered pair of endpoint dart
profiles on a fixed representative edge.  Exactly the fibers with two
different profiles receive a synchronized signed orientation; the unsigned
incidence matrix remains the distinguished `none` choice.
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

namespace RecoveredProfileIncidenceSystem

/-- A canonical edge representative of a diagonal stable line color. -/
def representativeEdge
    (fiber : FiberColor (LinePartitionG G H)) : G.edgeSet :=
  ((LinePartitionG G H).representative fiber.1).1

/-- The representative edge really belongs to the selected diagonal fiber. -/
theorem representativeEdge_vertexColor
    (fiber : FiberColor (LinePartitionG G H)) :
    (LinePartitionG G H).vertexColor (representativeEdge G H fiber) =
      fiber.1 := by
  let PG := LinePartitionG G H
  have hdiag : (PG.representative fiber.1).1 =
      (PG.representative fiber.1).2 := fiber.2
  calc
    PG.vertexColor (representativeEdge G H fiber) =
        PG.color (PG.representative fiber.1).1
          (PG.representative fiber.1).1 := rfl
    _ = PG.color (PG.representative fiber.1).1
          (PG.representative fiber.1).2 := congrArg _ hdiag
    _ = fiber.1 := PG.color_representative fiber.1

/-- The unordered endpoint-dart pair attached to a diagonal line fiber. -/
def endpointPair (fiber : FiberColor (LinePartitionG G H)) :
    Sym2 (DartProfile (C := LineColorG G H)) :=
  endpointDartProfiles G (LinePartitionG G H)
    (representativeEdge G H fiber)

/-- The finite set of precisely those fibers whose endpoint dart profiles
are unequal and hence admit a signed orientation. -/
abbrev OrientableFiber :=
  {fiber : FiberColor (LinePartitionG G H) //
    ¬(endpointPair G H fiber).IsDiag}

noncomputable instance orientableFiberFintype :
    Fintype (OrientableFiber G H) :=
  Fintype.ofFinite _

noncomputable instance orientableFiberDecidableEq :
    DecidableEq (OrientableFiber G H) :=
  Classical.decEq _

/-- The two entries selected by `Sym2.out` from an orientable endpoint pair
are necessarily distinct. -/
theorem endpointPair_out_ne (fiber : OrientableFiber G H) :
    (endpointPair G H fiber.1).out.1 ≠
      (endpointPair G H fiber.1).out.2 := by
  intro heq
  apply fiber.2
  rw [← (endpointPair G H fiber.1).out_eq]
  exact heq

/-- The synchronized signed orientation recovered from one unequal fiber. -/
def orientation (fiber : OrientableFiber G H) :
    TransportedDartFiberOrientation G H Ctxt where
  fiber := fiber.1
  positiveProfile := (endpointPair G H fiber.1).out.1
  negativeProfile := (endpointPair G H fiber.1).out.2
  profiles_ne := endpointPair_out_ne G H fiber
  left_endpoint_pair := by
    intro edge hedge
    have hedgeColor : (LinePartitionG G H).vertexColor edge = fiber.1.1 :=
      (mem_edgeFiber_iff G (LinePartitionG G H) fiber.1 edge).mp hedge
    calc
      endpointDartProfiles G (LinePartitionG G H) edge =
          endpointDartProfiles G (LinePartitionG G H)
            (representativeEdge G H fiber.1) :=
        Ctxt.endpointDartProfileBridgeData.left_const
          (hedgeColor.trans
            (representativeEdge_vertexColor G H fiber.1).symm)
      _ = endpointPair G H fiber.1 := rfl
      _ = s((endpointPair G H fiber.1).out.1,
          (endpointPair G H fiber.1).out.2) :=
        (endpointPair G H fiber.1).out_eq.symm
  right_endpoint_pair := by
    intro edge hedge
    let PG := LinePartitionG G H
    let QH := LinePartitionH G H
    let B := lineBasisBridge G H Ctxt.lineEquivalent
    let e := lineColorEquiv G H Ctxt.lineEquivalent
    have hedgeColor : QH.vertexColor edge = (B.fiberColorEquiv fiber.1).1 :=
      (mem_edgeFiber_iff H QH (B.fiberColorEquiv fiber.1) edge).mp hedge
    have htransportColor :
        e (PG.vertexColor (representativeEdge G H fiber.1)) =
          QH.vertexColor edge := by
      calc
        e (PG.vertexColor (representativeEdge G H fiber.1)) =
            e fiber.1.1 := congrArg e
              (representativeEdge_vertexColor G H fiber.1)
        _ = (B.fiberColorEquiv fiber.1).1 :=
          (B.fiberColorEquiv_val fiber.1).symm
        _ = QH.vertexColor edge := hedgeColor.symm
    calc
      transportedEndpointDartProfiles H QH e edge =
          endpointDartProfiles G PG (representativeEdge G H fiber.1) :=
        (Ctxt.endpointDartProfileBridgeData.transport htransportColor).symm
      _ = endpointPair G H fiber.1 := rfl
      _ = s((endpointPair G H fiber.1).out.1,
          (endpointPair G H fiber.1).out.2) :=
        (endpointPair G H fiber.1).out_eq.symm

/-- The canonical finite profile-incidence system used by the root-algebra construction. -/
def system : ProfileIncidenceSystem G H Ctxt where
  Index := OrientableFiber G H
  orientation := orientation G H Ctxt

end RecoveredProfileIncidenceSystem

end ILGProof.BackwardTransfer
