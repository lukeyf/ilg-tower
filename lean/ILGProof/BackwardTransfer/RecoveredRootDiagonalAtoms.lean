import ILGProof.BackwardTransfer.RecoveredFiberImbalance
import ILGProof.BackwardTransfer.RootDiagonalOperator

/-!
# Easy diagonal cases for the concrete root atoms

This file discharges the projector atoms and the normal atoms with different
outer profile projectors in the diagonal-extraction lemma.  The only remaining local case is a
normal atom with the same outer profile on both sides.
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

/-- A matrix sandwiched between disjoint diagonal class projectors has zero
coordinate diagonal. -/
theorem coordinateDiagonal_vertexClassSandwich_eq_zero_of_disjoint
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (U V : Finset Z) (hUV : Disjoint U V)
    (M : Matrix Z Z Real) :
    coordinateDiagonal (vertexClassProjector U * M *
      vertexClassProjector V) = 0 := by
  classical
  ext u w
  by_cases huw : u = w
  · subst w
    rw [coordinateDiagonal_apply_same]
    unfold vertexClassProjector
    rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
    by_cases hU : u ∈ U
    · have hV : u ∉ V := fun huV =>
        Finset.disjoint_left.mp hUV hU huV
      simp [hU, hV]
    · simp [hU]
  · rw [coordinateDiagonal_apply_of_ne _ huw]
    rfl

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Concrete canonical right-frame projector in realized-label form. -/
theorem rightFrame_projector_eq_realized
    (profile : RealizedStarProfileLabelG G H) :
    (rightFrame G H Ctxt).projector profile =
      RealizedStarProfileLabel.projector H (LinePartitionH G H)
        (realizedStarProfileLabelEquiv G H Ctxt profile) := by
  calc
    (rightFrame G H Ctxt).projector profile =
        normalizedStarProfileProjectorH G H Ctxt.lineEquivalent profile.1 :=
      rightFrame_projector_eq G H Ctxt profile
    _ = RealizedStarProfileLabel.projector H (LinePartitionH G H)
          (realizedStarProfileLabelEquiv G H Ctxt profile) :=
      ConcreteProfileOrientedRootFrames.rightProjector_eq_realized
        G H Ctxt profile

theorem coordinateDiagonal_leftProjectorAtom
    (C : RealizedStarProfileLabelG G H) :
    coordinateDiagonal ((leftFrame G H Ctxt).projectorAtom C) =
      (leftFrame G H Ctxt).projectorAtom C := by
  apply (leftFrame G H Ctxt).coordinateDiagonal_projectorAtom
  intro profile u w huw
  rw [leftFrame_projector_eq G H Ctxt profile]
  exact RealizedStarProfileLabel.projector_apply_of_ne G
    (LinePartitionG G H) profile huw

theorem coordinateDiagonal_rightProjectorAtom
    (C : RealizedStarProfileLabelG G H) :
    coordinateDiagonal ((rightFrame G H Ctxt).projectorAtom C) =
      (rightFrame G H Ctxt).projectorAtom C := by
  apply (rightFrame G H Ctxt).coordinateDiagonal_projectorAtom
  intro profile y z hyz
  rw [rightFrame_projector_eq_realized G H Ctxt profile]
  exact RealizedStarProfileLabel.projector_apply_of_ne H
    (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt profile) hyz

/-- Different outer profile projectors make a left normal atom's diagonal
identically zero. -/
theorem coordinateDiagonal_leftNormalAtom_eq_zero_of_ne
    (C D : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) (hCD : C ≠ D) :
    coordinateDiagonal ((leftFrame G H Ctxt).normalAtom C D S T M) = 0 := by
  rw [show (leftFrame G H Ctxt).normalAtom C D S T M =
      ((leftFrame G H Ctxt).projector C *
          ((leftFrame G H Ctxt).incidence S *
            (M : Matrix G.edgeSet G.edgeSet Real) *
            Matrix.transpose ((leftFrame G H Ctxt).incidence T))) *
        (leftFrame G H Ctxt).projector D by
    simp only [ProfileOrientedRootFrame.normalAtom, Matrix.mul_assoc]]
  rw [leftFrame_projector_eq G H Ctxt C,
    leftFrame_projector_eq G H Ctxt D]
  exact coordinateDiagonal_vertexClassSandwich_eq_zero_of_disjoint
    (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H) C)
    (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H) D)
    (RealizedStarProfileLabel.disjoint_vertexClass_of_ne
      G (LinePartitionG G H) hCD) _

/-- The same zero-diagonal fact for the transported right normal atom. -/
theorem coordinateDiagonal_rightNormalAtom_eq_zero_of_ne
    (C D : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (rightFrame G H Ctxt).lineAlgebra) (hCD : C ≠ D) :
    coordinateDiagonal ((rightFrame G H Ctxt).normalAtom C D S T M) = 0 := by
  rw [show (rightFrame G H Ctxt).normalAtom C D S T M =
      ((rightFrame G H Ctxt).projector C *
          ((rightFrame G H Ctxt).incidence S *
            (M : Matrix H.edgeSet H.edgeSet Real) *
            Matrix.transpose ((rightFrame G H Ctxt).incidence T))) *
        (rightFrame G H Ctxt).projector D by
    simp only [ProfileOrientedRootFrame.normalAtom, Matrix.mul_assoc]]
  rw [rightFrame_projector_eq_realized G H Ctxt C,
    rightFrame_projector_eq_realized G H Ctxt D]
  have htransported :
      realizedStarProfileLabelEquiv G H Ctxt C ≠
        realizedStarProfileLabelEquiv G H Ctxt D :=
    (realizedStarProfileLabelEquiv G H Ctxt).injective.ne hCD
  exact coordinateDiagonal_vertexClassSandwich_eq_zero_of_disjoint
    (RealizedStarProfileLabel.vertexClass H (LinePartitionH G H)
      (realizedStarProfileLabelEquiv G H Ctxt C))
    (RealizedStarProfileLabel.vertexClass H (LinePartitionH G H)
      (realizedStarProfileLabelEquiv G H Ctxt D))
    (RealizedStarProfileLabel.disjoint_vertexClass_of_ne
      H (LinePartitionH G H) htransported) _

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
