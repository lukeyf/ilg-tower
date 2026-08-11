import ILGProof.BackwardTransfer.RecoveredRootDiagonalNormalAtom

/-!
# Transported normal-atom coordinate diagonals

This file completes the equal-outer-profile case of the diagonal-extraction
lemma.  On each
diagonal line fiber, the two endpoint coefficients split into their average
and half-difference.  These multiply the recovered unsigned degree diagonal
`Delta` and, for an unequal endpoint pair, the signed imbalance diagonal
`Sigma`.  The resulting root-algebra element is exactly the coordinate
diagonal of the normal atom and is transported term by term by `Omega`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

include Ctxt

/-- `Omega` carries a realized-profile projector to the matching normalized
profile projector. -/
theorem Omega_leftProjectorElement
    (C : RealizedStarProfileLabelG G H) :
    Omega G H Ctxt (leftProjectorElement G H Ctxt C) =
      rightProjectorElement G H Ctxt C := by
  exact ProfileRootAtomIndex.rootAlgebraEquiv_projectorAtom
    (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
      (lineBasis G H Ctxt) C

private theorem subalgebra_sum_apply
    {Z I : Type*} [Fintype Z] [DecidableEq Z] [Fintype I]
    (A : Subalgebra Real (Matrix Z Z Real)) (f : I → A) (u w : Z) :
    ((∑ i, f i : A) : Matrix Z Z Real) u w =
      ∑ i, (f i : Matrix Z Z Real) u w := by
  change (Subalgebra.val A (∑ i, f i)) u w = _
  rw [map_sum, Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro i _
  rfl

/-- The contribution of one line fiber to the left `Delta/Sigma` normal
diagonal formula. -/
def leftNormalDiagonalFiberElement
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (fiber : FiberColor (LinePartitionG G H)) :
    LeftRootAlgebra G H Ctxt :=
  if hdiag :
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
    leftDartRowCoefficient G H Ctxt S T M fiber
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 •
      (leftProjectorElement G H Ctxt C *
        leftFiberDegree G H Ctxt fiber)
  else
    ((leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 +
        leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2) /
        2) •
      (leftProjectorElement G H Ctxt C *
        leftFiberDegree G H Ctxt fiber) +
    ((leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 -
        leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2) /
        2) •
      (leftProjectorElement G H Ctxt C *
        leftFiberImbalance G H Ctxt ⟨fiber, hdiag⟩)

/-- The synchronized contribution of one line fiber on the right root. -/
def rightNormalDiagonalFiberElement
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    (fiber : FiberColor (LinePartitionG G H)) :
    RightRootAlgebra G H Ctxt :=
  if hdiag :
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
    leftDartRowCoefficient G H Ctxt S T M fiber
        (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 •
      (rightProjectorElement G H Ctxt C *
        rightFiberDegree G H Ctxt fiber)
  else
    ((leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 +
        leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2) /
        2) •
      (rightProjectorElement G H Ctxt C *
        rightFiberDegree G H Ctxt fiber) +
    ((leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.1 -
        leftDartRowCoefficient G H Ctxt S T M fiber
          (RecoveredProfileIncidenceSystem.endpointPair G H fiber).out.2) /
        2) •
      (rightProjectorElement G H Ctxt C *
        rightFiberImbalance G H Ctxt ⟨fiber, hdiag⟩)

/-- The left root-algebra element given by the fiberwise `Delta/Sigma`
formula for the coordinate diagonal of a normal atom. -/
def leftNormalDiagonalElement
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    LeftRootAlgebra G H Ctxt :=
  ∑ fiber, leftNormalDiagonalFiberElement G H Ctxt C S T M fiber

/-- The synchronized right root-algebra element, with the same endpoint
coefficients and the transported `Delta/Sigma` diagonals. -/
def rightNormalDiagonalElement
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    RightRootAlgebra G H Ctxt :=
  ∑ fiber, rightNormalDiagonalFiberElement G H Ctxt C S T M fiber

/-- The explicit normal-diagonal element is transported term by term by
`Omega`. -/
theorem Omega_leftNormalDiagonalElement
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    Omega G H Ctxt (leftNormalDiagonalElement G H Ctxt C S T M) =
      rightNormalDiagonalElement G H Ctxt C S T M := by
  classical
  unfold leftNormalDiagonalElement rightNormalDiagonalElement
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro fiber _
  unfold leftNormalDiagonalFiberElement rightNormalDiagonalFiberElement
  split_ifs with hdiag
  · rw [map_smul, map_mul, Omega_leftProjectorElement G H Ctxt,
      Omega_leftFiberDegree G H Ctxt]
  · rw [map_add, map_smul, map_mul, map_smul, map_mul,
      Omega_leftProjectorElement G H Ctxt,
      Omega_leftFiberDegree G H Ctxt,
      Omega_leftFiberImbalance G H Ctxt]

private theorem leftProjector_mul_fiberDegree_apply_same
    (C : RealizedStarProfileLabelG G H)
    (fiber : FiberColor (LinePartitionG G H)) (u : X) :
    ((leftProjectorElement G H Ctxt C : Matrix X X Real) *
      (leftFiberDegree G H Ctxt fiber : Matrix X X Real)) u u =
      if u ∈ RealizedStarProfileLabel.vertexClass G
          (LinePartitionG G H) C then
        (starProfile G (LinePartitionG G H) u fiber : Real)
      else 0 := by
  change ((leftFrame G H Ctxt).projector C *
      (leftFiberDegree G H Ctxt fiber : Matrix X X Real)) u u = _
  rw [leftFiberDegree_coe G H Ctxt, Matrix.mul_diagonal,
    leftFrame_projector_eq G H Ctxt,
    RealizedStarProfileLabel.projector_apply_same]
  by_cases hu : u ∈ RealizedStarProfileLabel.vertexClass G
      (LinePartitionG G H) C <;> simp [hu]

private theorem leftProjector_mul_fiberImbalance_apply_same
    (C : RealizedStarProfileLabelG G H)
    (index : (incidenceSystem G H Ctxt).Index) (u : X) :
    ((leftProjectorElement G H Ctxt C : Matrix X X Real) *
      (leftFiberImbalance G H Ctxt index : Matrix X X Real)) u u =
      if u ∈ RealizedStarProfileLabel.vertexClass G
          (LinePartitionG G H) C then
        (leftFiberImbalance G H Ctxt index : Matrix X X Real) u u
      else 0 := by
  change ((leftFrame G H Ctxt).projector C *
      (leftFiberImbalance G H Ctxt index : Matrix X X Real)) u u = _
  rw [leftFiberImbalance_eq_diagonal G H Ctxt, Matrix.mul_diagonal,
    leftFrame_projector_eq G H Ctxt,
    RealizedStarProfileLabel.projector_apply_same]
  by_cases hu : u ∈ RealizedStarProfileLabel.vertexClass G
      (LinePartitionG G H) C <;> simp [hu]

private theorem rightProjector_mul_fiberDegree_apply_same
    (C : RealizedStarProfileLabelG G H)
    (fiber : FiberColor (LinePartitionG G H)) (y : Y) :
    ((rightProjectorElement G H Ctxt C : Matrix Y Y Real) *
      (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real)) y y =
      if y ∈ RealizedStarProfileLabel.vertexClass H
          (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) then
        (normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real)
      else 0 := by
  change ((rightFrame G H Ctxt).projector C *
      (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real)) y y = _
  rw [rightFiberDegree_coe G H Ctxt, Matrix.mul_diagonal,
    rightFrame_projector_eq_realized G H Ctxt,
    RealizedStarProfileLabel.projector_apply_same]
  by_cases hy : y ∈ RealizedStarProfileLabel.vertexClass H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) <;>
    simp [hy]

private theorem rightProjector_mul_fiberImbalance_apply_same
    (C : RealizedStarProfileLabelG G H)
    (index : (incidenceSystem G H Ctxt).Index) (y : Y) :
    ((rightProjectorElement G H Ctxt C : Matrix Y Y Real) *
      (rightFiberImbalance G H Ctxt index : Matrix Y Y Real)) y y =
      if y ∈ RealizedStarProfileLabel.vertexClass H
          (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) then
        (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) y y
      else 0 := by
  change ((rightFrame G H Ctxt).projector C *
      (rightFiberImbalance G H Ctxt index : Matrix Y Y Real)) y y = _
  rw [rightFiberImbalance_eq_diagonal G H Ctxt, Matrix.mul_diagonal,
    rightFrame_projector_eq_realized G H Ctxt,
    RealizedStarProfileLabel.projector_apply_same]
  by_cases hy : y ∈ RealizedStarProfileLabel.vertexClass H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) <;>
    simp [hy]

private theorem leftProjector_mul_fiberDegree_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (fiber : FiberColor (LinePartitionG G H))
    {u w : X} (huw : u ≠ w) :
    ((leftProjectorElement G H Ctxt C : Matrix X X Real) *
      (leftFiberDegree G H Ctxt fiber : Matrix X X Real)) u w = 0 := by
  change ((leftFrame G H Ctxt).projector C *
      (leftFiberDegree G H Ctxt fiber : Matrix X X Real)) u w = 0
  rw [leftFiberDegree_coe G H Ctxt, Matrix.mul_diagonal,
    leftFrame_projector_eq G H Ctxt,
    RealizedStarProfileLabel.projector_apply_of_ne G
      (LinePartitionG G H) C huw]
  simp

private theorem leftProjector_mul_fiberImbalance_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (index : (incidenceSystem G H Ctxt).Index)
    {u w : X} (huw : u ≠ w) :
    ((leftProjectorElement G H Ctxt C : Matrix X X Real) *
      (leftFiberImbalance G H Ctxt index : Matrix X X Real)) u w = 0 := by
  change ((leftFrame G H Ctxt).projector C *
      (leftFiberImbalance G H Ctxt index : Matrix X X Real)) u w = 0
  rw [leftFiberImbalance_eq_diagonal G H Ctxt, Matrix.mul_diagonal,
    leftFrame_projector_eq G H Ctxt,
    RealizedStarProfileLabel.projector_apply_of_ne G
      (LinePartitionG G H) C huw]
  simp

private theorem rightProjector_mul_fiberDegree_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (fiber : FiberColor (LinePartitionG G H))
    {y z : Y} (hyz : y ≠ z) :
    ((rightProjectorElement G H Ctxt C : Matrix Y Y Real) *
      (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real)) y z = 0 := by
  change ((rightFrame G H Ctxt).projector C *
      (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real)) y z = 0
  rw [rightFiberDegree_coe G H Ctxt, Matrix.mul_diagonal,
    rightFrame_projector_eq_realized G H Ctxt,
    RealizedStarProfileLabel.projector_apply_of_ne H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) hyz]
  simp

private theorem rightProjector_mul_fiberImbalance_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (index : (incidenceSystem G H Ctxt).Index)
    {y z : Y} (hyz : y ≠ z) :
    ((rightProjectorElement G H Ctxt C : Matrix Y Y Real) *
      (rightFiberImbalance G H Ctxt index : Matrix Y Y Real)) y z = 0 := by
  change ((rightFrame G H Ctxt).projector C *
      (rightFiberImbalance G H Ctxt index : Matrix Y Y Real)) y z = 0
  rw [rightFiberImbalance_eq_diagonal G H Ctxt, Matrix.mul_diagonal,
    rightFrame_projector_eq_realized G H Ctxt,
    RealizedStarProfileLabel.projector_apply_of_ne H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) hyz]
  simp

/-- The explicit left normal-diagonal element vanishes off the coordinate
diagonal. -/
theorem leftNormalDiagonalElement_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {u w : X} (huw : u ≠ w) :
    (leftNormalDiagonalElement G H Ctxt C S T M :
      Matrix X X Real) u w = 0 := by
  classical
  unfold leftNormalDiagonalElement
  rw [subalgebra_sum_apply G H Ctxt (LeftRootAlgebra G H Ctxt)
    (fun fiber => leftNormalDiagonalFiberElement G H Ctxt C S T M fiber)
    u w]
  apply Finset.sum_eq_zero
  intro fiber _
  unfold leftNormalDiagonalFiberElement
  split_ifs with hdiag
  · simp [leftProjector_mul_fiberDegree_apply_of_ne G H Ctxt C fiber huw]
  · simp [leftProjector_mul_fiberDegree_apply_of_ne G H Ctxt C fiber huw,
      leftProjector_mul_fiberImbalance_apply_of_ne G H Ctxt C
        ⟨fiber, hdiag⟩ huw]

/-- The explicit right normal-diagonal element vanishes off the coordinate
diagonal. -/
theorem rightNormalDiagonalElement_apply_of_ne
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra)
    {y z : Y} (hyz : y ≠ z) :
    (rightNormalDiagonalElement G H Ctxt C S T M :
      Matrix Y Y Real) y z = 0 := by
  classical
  unfold rightNormalDiagonalElement
  rw [subalgebra_sum_apply G H Ctxt (RightRootAlgebra G H Ctxt)
    (fun fiber => rightNormalDiagonalFiberElement G H Ctxt C S T M fiber)
    y z]
  apply Finset.sum_eq_zero
  intro fiber _
  unfold rightNormalDiagonalFiberElement
  split_ifs with hdiag
  · simp [rightProjector_mul_fiberDegree_apply_of_ne G H Ctxt C fiber hyz]
  · simp [rightProjector_mul_fiberDegree_apply_of_ne G H Ctxt C fiber hyz,
      rightProjector_mul_fiberImbalance_apply_of_ne G H Ctxt C
        ⟨fiber, hdiag⟩ hyz]

/-- On the coordinate diagonal, the explicit left element is the sum of
the normal atom's fiberwise row contributions. -/
theorem leftNormalDiagonalElement_apply_same
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) (u : X) :
    (leftNormalDiagonalElement G H Ctxt C S T M :
      Matrix X X Real) u u =
      if u ∈ RealizedStarProfileLabel.vertexClass G
          (LinePartitionG G H) C then
        ∑ fiber, leftFiberRowSum G H Ctxt S T M u fiber
      else 0 := by
  classical
  unfold leftNormalDiagonalElement
  rw [subalgebra_sum_apply G H Ctxt (LeftRootAlgebra G H Ctxt)
    (fun fiber => leftNormalDiagonalFiberElement G H Ctxt C S T M fiber)
    u u]
  by_cases hu : u ∈ RealizedStarProfileLabel.vertexClass G
      (LinePartitionG G H) C
  · rw [if_pos hu]
    apply Finset.sum_congr rfl
    intro fiber _
    rw [leftFiberRowSum_formula G H Ctxt]
    unfold leftNormalDiagonalFiberElement
    split_ifs with hdiag
    · simp only [Subalgebra.coe_smul, Subalgebra.coe_mul,
        Matrix.smul_apply, smul_eq_mul]
      rw [leftProjector_mul_fiberDegree_apply_same G H Ctxt C fiber u,
        if_pos hu]
      ring
    · simp only [Subalgebra.coe_add, Subalgebra.coe_smul,
        Subalgebra.coe_mul, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
      rw [leftProjector_mul_fiberDegree_apply_same G H Ctxt C fiber u,
        leftProjector_mul_fiberImbalance_apply_same G H Ctxt C
          ⟨fiber, hdiag⟩ u, if_pos hu]
      simp only [if_pos hu]
      ring
  · rw [if_neg hu]
    apply Finset.sum_eq_zero
    intro fiber _
    unfold leftNormalDiagonalFiberElement
    split_ifs with hdiag
    · simp [leftProjector_mul_fiberDegree_apply_same G H Ctxt C fiber u,
        hu]
    · simp [leftProjector_mul_fiberDegree_apply_same G H Ctxt C fiber u,
        leftProjector_mul_fiberImbalance_apply_same G H Ctxt C
          ⟨fiber, hdiag⟩ u, hu]

/-- On the coordinate diagonal, the explicit right element is the sum of
the transported normal atom's fiberwise row contributions. -/
theorem rightNormalDiagonalElement_apply_same
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) (y : Y) :
    (rightNormalDiagonalElement G H Ctxt C S T M :
      Matrix Y Y Real) y y =
      if y ∈ RealizedStarProfileLabel.vertexClass H
          (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C) then
        ∑ fiber, rightFiberRowSum G H Ctxt S T M y fiber
      else 0 := by
  classical
  unfold rightNormalDiagonalElement
  rw [subalgebra_sum_apply G H Ctxt (RightRootAlgebra G H Ctxt)
    (fun fiber => rightNormalDiagonalFiberElement G H Ctxt C S T M fiber)
    y y]
  by_cases hy : y ∈ RealizedStarProfileLabel.vertexClass H
      (LinePartitionH G H) (realizedStarProfileLabelEquiv G H Ctxt C)
  · rw [if_pos hy]
    apply Finset.sum_congr rfl
    intro fiber _
    rw [rightFiberRowSum_formula G H Ctxt]
    unfold rightNormalDiagonalFiberElement
    split_ifs with hdiag
    · simp only [Subalgebra.coe_smul, Subalgebra.coe_mul,
        Matrix.smul_apply, smul_eq_mul]
      rw [rightProjector_mul_fiberDegree_apply_same G H Ctxt C fiber y,
        if_pos hy]
      ring
    · simp only [Subalgebra.coe_add, Subalgebra.coe_smul,
        Subalgebra.coe_mul, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
      rw [rightProjector_mul_fiberDegree_apply_same G H Ctxt C fiber y,
        rightProjector_mul_fiberImbalance_apply_same G H Ctxt C
          ⟨fiber, hdiag⟩ y, if_pos hy]
      simp only [if_pos hy]
      ring
  · rw [if_neg hy]
    apply Finset.sum_eq_zero
    intro fiber _
    unfold rightNormalDiagonalFiberElement
    split_ifs with hdiag
    · simp [rightProjector_mul_fiberDegree_apply_same G H Ctxt C fiber y,
        hy]
    · simp [rightProjector_mul_fiberDegree_apply_same G H Ctxt C fiber y,
        rightProjector_mul_fiberImbalance_apply_same G H Ctxt C
          ⟨fiber, hdiag⟩ y, hy]

/-- The concrete left `Delta/Sigma` expression is exactly the coordinate
diagonal of the equal-profile normal atom. -/
theorem leftNormalDiagonalElement_eq_coordinateDiagonal
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    (leftNormalDiagonalElement G H Ctxt C S T M : Matrix X X Real) =
      coordinateDiagonal ((leftFrame G H Ctxt).normalAtom C C S T M) := by
  ext u w
  by_cases huw : u = w
  · subst w
    rw [coordinateDiagonal_apply_same,
      leftNormalDiagonalElement_apply_same G H Ctxt,
      leftNormalAtom_apply_same_eq_sum_fibers G H Ctxt]
  · rw [coordinateDiagonal_apply_of_ne _ huw,
      leftNormalDiagonalElement_apply_of_ne G H Ctxt C S T M huw]

/-- The synchronized right expression is exactly the coordinate diagonal
of the transported equal-profile normal atom. -/
theorem rightNormalDiagonalElement_eq_coordinateDiagonal
    (C : RealizedStarProfileLabelG G H)
    (S T : (incidenceSystem G H Ctxt).Choice)
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    (rightNormalDiagonalElement G H Ctxt C S T M : Matrix Y Y Real) =
      coordinateDiagonal ((rightFrame G H Ctxt).normalAtom C C S T
        (lineEquiv G H Ctxt M)) := by
  ext y z
  by_cases hyz : y = z
  · subst z
    rw [coordinateDiagonal_apply_same,
      rightNormalDiagonalElement_apply_same G H Ctxt,
      rightNormalAtom_apply_same_eq_sum_fibers G H Ctxt]
  · rw [coordinateDiagonal_apply_of_ne _ hyz,
      rightNormalDiagonalElement_apply_of_ne G H Ctxt C S T M hyz]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
