import ILGProof.BackwardTransfer.RecoveredRootDiagonalFormula

/-!
# Normal-atom diagonal entries grouped by line fiber

This file lifts the one-fiber `Delta/Sigma` formula to a complete diagonal
entry of a profile-blocked incidence sandwich.  The only matrix calculation
used is recorded explicitly below; the remaining step is a finite partition
of all line-graph vertices by their diagonal fiber color.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe uV uE u v

/-- The diagonal entry of an incidence sandwich is its corresponding weighted
row sum.  Writing this elementary multiplication out makes the later fiber
partition transparent. -/
theorem incidenceSandwich_apply_same
    {Vertex : Type uV} {Edge : Type uE}
    [Fintype Vertex] [Fintype Edge]
    (S T : Matrix Vertex Edge Real) (M : Matrix Edge Edge Real)
    (u : Vertex) :
    (S * M * Matrix.transpose T) u u =
      ∑ edge : Edge, S u edge *
        ∑ other : Edge, M edge other * T u other := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul,
    Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro edge _
  apply Finset.sum_congr rfl
  intro other _
  ring

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

include Ctxt

/-- A left normal atom with equal outer profile projectors has, at a root in
that profile class, the sum of its row contributions over all edge fibers.
Outside the class its diagonal entry is zero. -/
theorem leftNormalAtom_apply_same_eq_sum_fibers
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) (u : X) :
    ((leftFrame G H Ctxt).normalAtom C C S T M) u u =
      if u ∈ RealizedStarProfileLabel.vertexClass G
          (LinePartitionG G H) C then
        ∑ fiber : FiberColor (LinePartitionG G H),
          leftFiberRowSum G H Ctxt S T M u fiber
      else 0 := by
  classical
  rw [show (leftFrame G H Ctxt).normalAtom C C S T M =
      (leftFrame G H Ctxt).projector C *
        ((leftFrame G H Ctxt).incidence S *
          (M : Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose ((leftFrame G H Ctxt).incidence T)) *
        (leftFrame G H Ctxt).projector C by
    simp only [ProfileOrientedRootFrame.normalAtom, Matrix.mul_assoc]]
  rw [leftFrame_projector_eq G H Ctxt C]
  simp only [RealizedStarProfileLabel.projector, vertexClassProjector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]
  by_cases hu : u ∈ RealizedStarProfileLabel.vertexClass G
      (LinePartitionG G H) C
  · rw [if_pos hu]
    simp only [hu, if_true, one_mul, mul_one]
    rw [incidenceSandwich_apply_same]
    change (∑ edge, leftDartRowWeight G H Ctxt S T M u edge) = _
    rw [← Finset.sum_fiberwise Finset.univ
      (fun edge => (LinePartitionG G H).diagonalFiberColor
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP edge)
      (fun edge => leftDartRowWeight G H Ctxt S T M u edge)]
    apply Finset.sum_congr rfl
    intro fiber _
    unfold leftFiberRowSum
    apply Finset.sum_congr
    · ext edge
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        mem_edgeFiber_iff_diagonalFiberColor G (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP]
    · intro edge _
      rfl
  · rw [if_neg hu]
    simp only [hu, if_false, zero_mul, mul_zero]

/-- The transported right normal atom has the same fiber decomposition,
indexed by the common left fiber-color type. -/
theorem rightNormalAtom_apply_same_eq_sum_fibers
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) (y : Y) :
    ((rightFrame G H Ctxt).normalAtom C C S T
        (lineEquiv G H Ctxt M)) y y =
      if y ∈ RealizedStarProfileLabel.vertexClass H
          (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) then
        ∑ fiber : FiberColor (LinePartitionG G H),
          rightFiberRowSum G H Ctxt S T M y fiber
      else 0 := by
  classical
  rw [show (rightFrame G H Ctxt).normalAtom C C S T
        (lineEquiv G H Ctxt M) =
      (rightFrame G H Ctxt).projector C *
        ((rightFrame G H Ctxt).incidence S *
          (lineEquiv G H Ctxt M : Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose ((rightFrame G H Ctxt).incidence T)) *
        (rightFrame G H Ctxt).projector C by
    simp only [ProfileOrientedRootFrame.normalAtom, Matrix.mul_assoc]]
  rw [rightFrame_projector_eq_realized G H Ctxt C]
  simp only [RealizedStarProfileLabel.projector, vertexClassProjector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]
  by_cases hy : y ∈ RealizedStarProfileLabel.vertexClass H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C)
  · rw [if_pos hy]
    simp only [hy, if_true, one_mul, mul_one]
    rw [incidenceSandwich_apply_same]
    change (∑ edge, rightDartRowWeight G H Ctxt S T M y edge) = _
    rw [← Finset.sum_fiberwise Finset.univ
      (normalizedEdgeFiberH G H Ctxt)
      (fun edge => rightDartRowWeight G H Ctxt S T M y edge)]
    apply Finset.sum_congr rfl
    intro fiber _
    unfold rightFiberRowSum
    apply Finset.sum_congr
    · ext edge
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [mem_edgeFiber_iff_diagonalFiberColor H (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
        edge]
      simp only [normalizedEdgeFiberH, Equiv.symm_apply_eq]
    · intro edge _
      rfl
  · rw [if_neg hy]
    simp only [hy, if_false, zero_mul, mul_zero]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
