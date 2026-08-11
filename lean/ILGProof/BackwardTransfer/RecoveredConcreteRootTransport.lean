import ILGProof.BackwardTransfer.RecoveredProfileIncidenceSystem
import ILGProof.BackwardTransfer.RecoveredSignedMixedGram

/-!
# The concrete profile-oriented root algebra transport

This file specializes the generic root-algebra construction of Appendix A.3 to the canonical
finite incidence system recovered from the two root graphs.  It exposes the
actual presentation-independent algebra equivalence `Omega` used by the
remaining root-cell argument.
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

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The canonical incidence system: unsigned incidence together with every
unequal endpoint-dart fiber orientation. -/
abbrev incidenceSystem : ProfileIncidenceSystem G H Ctxt :=
  RecoveredProfileIncidenceSystem.system G H Ctxt

noncomputable instance incidenceSystemIndexFintype :
    Fintype (incidenceSystem G H Ctxt).Index := by
  change Fintype (RecoveredProfileIncidenceSystem.OrientableFiber G H)
  infer_instance

noncomputable instance incidenceSystemIndexDecidableEq :
    DecidableEq (incidenceSystem G H Ctxt).Index := by
  change DecidableEq (RecoveredProfileIncidenceSystem.OrientableFiber G H)
  infer_instance

/-- The concrete left root frame. -/
abbrev leftFrame := ConcreteProfileOrientedRootFrames.leftFrame G H Ctxt
  (incidenceSystem G H Ctxt)

/-- The concrete right root frame. -/
abbrev rightFrame := ConcreteProfileOrientedRootFrames.rightFrame G H Ctxt
  (incidenceSystem G H Ctxt)

/-- The transported stable line-algebra equivalence. -/
abbrev lineEquiv := ConcreteProfileOrientedRootFrames.lineAlgebraEquiv
  G H Ctxt (incidenceSystem G H Ctxt)

/-- The stable relation matrices form the finite line basis used to build
the root algebra equivalence. -/
def lineBasis : Module.Basis (LineColorG G H) Real
    (leftFrame G H Ctxt).lineAlgebra :=
  stableCoherentSubalgebraBasis (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP

/-- All concrete root-algebra transport hypotheses. -/
theorem transportHypothesis :
    ProfileOrientedRootTransportHypothesis
      (leftFrame G H Ctxt) (rightFrame G H Ctxt)
      (lineEquiv G H Ctxt) :=
  ConcreteProfileOrientedRootFrames.rootTransportHypothesis G H Ctxt
    (incidenceSystem G H Ctxt)
    (recoveredCompleteSignedMixedGramBridgeData G H Ctxt
      (incidenceSystem G H Ctxt))

/-- The concrete, presentation-independent root algebra equivalence
`Omega` from the root-algebra transport lemma. -/
def Omega :
    (leftFrame G H Ctxt).rootAlgebra
        (transportHypothesis G H Ctxt).leftClosure ≃ₐ[Real]
      (rightFrame G H Ctxt).rootAlgebra
        (transportHypothesis G H Ctxt).rightClosure :=
  ProfileRootAtomIndex.rootAlgebraEquiv (lineEquiv G H Ctxt)
    (transportHypothesis G H Ctxt) (lineBasis G H Ctxt)

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
