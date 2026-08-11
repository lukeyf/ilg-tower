import ILGProof.BackwardTransfer.LineCoherentSubalgebra
import ILGProof.BackwardTransfer.ProfileOrientedMixedGram
import ILGProof.BackwardTransfer.ProfileOrientedRootTransport
import ILGProof.BackwardTransfer.TransportedRealizedStarProfiles

/-!
# Concrete profile-oriented root frames

This file instantiates the generic root-algebra machinery from Appendix A.3 with the
actual roots, stable line algebras, realized profile projectors, and a fixed
synchronized incidence system.  The only remaining local premise is the
signed mixed-Gram compatibility isolated by the mixed-Gram lemma;
unsigned/unsigned
compatibility is already unconditional in `ProfileOrientedMixedGram`.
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
variable {Ctxt : ResidualContext G H}

/-- A complete choice of the local signed mixed-Gram compatibility statements
for one synchronized incidence system. -/
structure CompleteSignedMixedGramBridgeData
    (Ctxt : ResidualContext G H)
    (Sys : ProfileIncidenceSystem G H Ctxt) : Prop where
  bridge : ∀ (profile : RealizedStarProfileLabelG G H)
    (S T : Sys.Choice),
    SignedMixedGramLocalBridgeData G H Ctxt Sys profile.1 S T

namespace ConcreteProfileOrientedRootFrames

variable (Ctxt : ResidualContext G H)
variable (Sys : ProfileIncidenceSystem G H Ctxt)
variable [Fintype Sys.Index] [DecidableEq Sys.Index]

abbrev ProfileLabel := RealizedStarProfileLabelG G H

/-- The concrete `G`-side profile projector equals the generic realized-class
projector definitionally. -/
theorem leftProjector_eq_realized
    (profile : ProfileLabel G H) :
    starProfileProjectorG G H profile.1 =
      RealizedStarProfileLabel.projector G (LinePartitionG G H) profile :=
  rfl

/-- The normalized `H` projector is the realized `H` projector indexed by
the transported finite profile label. -/
theorem rightProjector_eq_realized
    (profile : ProfileLabel G H) :
    normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1 =
      RealizedStarProfileLabel.projector H (LinePartitionH G H)
        (realizedStarProfileLabelEquiv G H Ctxt profile) := by
  unfold normalizedStarProfileProjectorH
  unfold RealizedStarProfileLabel.projector
  rw [transported_realizedStarProfile_vertexClass G H Ctxt profile]

/-- Concrete left root frame. -/
def leftFrame : ProfileOrientedRootFrame
    X G.edgeSet (ProfileLabel G H) Sys.Choice where
  projector := fun profile => starProfileProjectorG G H profile.1
  incidence := Sys.leftMatrix
  lineAlgebra := stableCoherentSubalgebra
    (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
  projector_transpose := by
    intro profile
    rw [leftProjector_eq_realized G H profile]
    exact RealizedStarProfileLabel.projector_transpose
      G (LinePartitionG G H) profile
  projector_mul := by
    intro profile other
    simpa only [leftProjector_eq_realized] using
      RealizedStarProfileLabel.projector_mul
        G (LinePartitionG G H) profile other
  projector_sum := by
    simpa only [leftProjector_eq_realized] using
      RealizedStarProfileLabel.projector_sum
        G (LinePartitionG G H)
  line_transpose_mem := by
    intro M
    exact (LinePartitionG G H).coherentAlgebra_transpose_mem
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleP M.property

/-- Concrete right root frame, using the same left profile labels after
normalization. -/
def rightFrame : ProfileOrientedRootFrame
    Y H.edgeSet (ProfileLabel G H) Sys.Choice where
  projector := fun profile =>
    normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1
  incidence := Sys.rightMatrix
  lineAlgebra := stableCoherentSubalgebra
    (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
  projector_transpose := by
    intro profile
    rw [rightProjector_eq_realized G H Ctxt profile]
    exact RealizedStarProfileLabel.projector_transpose
      H (LinePartitionH G H)
        (realizedStarProfileLabelEquiv G H Ctxt profile)
  projector_mul := by
    intro profile other
    rw [rightProjector_eq_realized G H Ctxt profile,
      rightProjector_eq_realized G H Ctxt other]
    rw [RealizedStarProfileLabel.projector_mul]
    by_cases hprofiles : profile = other
    · subst other
      rw [if_pos rfl, if_pos rfl]
    · have htransported :
          realizedStarProfileLabelEquiv G H Ctxt profile ≠
            realizedStarProfileLabelEquiv G H Ctxt other :=
        (realizedStarProfileLabelEquiv G H Ctxt).injective.ne hprofiles
      rw [if_neg htransported, if_neg hprofiles]
  projector_sum := by
    rw [show (∑ profile : ProfileLabel G H,
        normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1) =
        ∑ profile : ProfileLabel G H,
          RealizedStarProfileLabel.projector H (LinePartitionH G H)
            (realizedStarProfileLabelEquiv G H Ctxt profile) by
      apply Finset.sum_congr rfl
      intro profile _
      exact rightProjector_eq_realized G H Ctxt profile]
    rw [Equiv.sum_comp (realizedStarProfileLabelEquiv G H Ctxt)]
    exact RealizedStarProfileLabel.projector_sum H (LinePartitionH G H)
  line_transpose_mem := by
    intro M
    exact (LinePartitionH G H).coherentAlgebra_transpose_mem
      (lineBasisBridge G H Ctxt.lineEquivalent).swapCompatibleQ M.property

/-- The actual stable line-algebra equivalence used by the concrete
frames. -/
noncomputable def lineAlgebraEquiv :
    (leftFrame G H Ctxt Sys).lineAlgebra ≃ₐ[Real]
      (rightFrame G H Ctxt Sys).lineAlgebra :=
  stableCoherentSubalgebraEquiv
    (lineBasisBridge G H Ctxt.lineEquivalent)

/-- The supplied local data gives mixed-Gram closure and exact
transport for the concrete pair of frames. -/
theorem mixedGramTransport
    (D : CompleteSignedMixedGramBridgeData G H Ctxt Sys) :
    MixedGramTransportHypothesis
      (leftFrame G H Ctxt Sys) (rightFrame G H Ctxt Sys)
      (lineAlgebraEquiv G H Ctxt Sys) := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  refine
    { leftClosure := ?_
      rightClosure := ?_
      map_mixedGram := ?_ }
  · intro S T profile
    change Sys.profileMixedGramG profile.1 S T ∈ PG.coherentAlgebra
    exact profileMixedGram_mem_coherentAlgebra G H (D.bridge profile S T)
  · intro S T profile
    change Sys.profileMixedGramH profile.1 S T ∈ QH.coherentAlgebra
    exact
      (D.bridge profile S T).toCorrespondingLineMatrixEntries.rightCoherent.property
  · intro S T profile
    apply Subtype.ext
    change
      ((basisLinearEquiv PG QH
          (lineColorEquiv G H Ctxt.lineEquivalent)
          (D.bridge profile S T).toCorrespondingLineMatrixEntries.leftCoherent :
            QH.coherentAlgebra) :
        Matrix H.edgeSet H.edgeSet Real) =
      ((D.bridge profile S T).toCorrespondingLineMatrixEntries.rightCoherent :
        Matrix H.edgeSet H.edgeSet Real)
    exact congrArg Subtype.val
      (map_profileMixedGram G H (D.bridge profile S T))

/-- All hypotheses of the generic root-algebra transport theorem for the
concrete root frames. -/
theorem rootTransportHypothesis
    (D : CompleteSignedMixedGramBridgeData G H Ctxt Sys) :
    ProfileOrientedRootTransportHypothesis
      (leftFrame G H Ctxt Sys) (rightFrame G H Ctxt Sys)
      (lineAlgebraEquiv G H Ctxt Sys) := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let hMixed := mixedGramTransport G H Ctxt Sys D
  refine
    { leftClosure := hMixed.leftClosure
      rightClosure := hMixed.rightClosure
      map_mixedGram := hMixed.map_mixedGram
      map_line_transpose := ?_
      map_line_trace := ?_
      projector_trace := ?_ }
  · intro M
    exact stableCoherentSubalgebraEquiv_map_transpose B M
  · intro M
    exact stableCoherentSubalgebraEquiv_map_trace B M
  · intro profile
    rw [show (rightFrame G H Ctxt Sys).projector profile =
        RealizedStarProfileLabel.projector H (LinePartitionH G H)
          (realizedStarProfileLabelEquiv G H Ctxt profile) by
      exact rightProjector_eq_realized G H Ctxt profile]
    rw [show (leftFrame G H Ctxt Sys).projector profile =
        RealizedStarProfileLabel.projector G (LinePartitionG G H) profile by
      exact leftProjector_eq_realized G H profile]
    exact transported_realizedStarProfile_projector_trace G H Ctxt profile

end ConcreteProfileOrientedRootFrames

end ILGProof.BackwardTransfer
