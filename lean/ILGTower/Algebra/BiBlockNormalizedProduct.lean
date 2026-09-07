import ILGTower.Algebra.BiBlockQuotient
import ILGTower.Algebra.BlockQuotient

/-!
# Normalized composition of rectangular block inflations

This file proves the rectangular counterpart of normalized block-quotient
multiplication.  When two rectangular matrices are inflated through a common
surjective middle class map, the intrinsic reciprocal fibre-size diagonal
cancels the repeated middle representatives exactly.
-/

set_option autoImplicit false

namespace ILGTower.Algebra.BiBlockNormalizedProduct

open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockQuotient

variable {X Y Z A B C : Type*}
variable [Fintype Y] [Fintype B]
variable [DecidableEq Y] [DecidableEq B]

/-- Transpose exchanges the two class maps of a rectangular inflation. -/
@[simp]
theorem inflate_transpose
    (rowClass : X → A) (columnClass : Z → C)
    (M : Matrix A C ℝ) :
    (inflate rowClass columnClass M).transpose =
      inflate columnClass rowClass M.transpose :=
  rfl

/-- Normalized composition commutes with two-sided block inflation. -/
theorem inflate_mul_normalizer_mul_inflate
    (rowClass : X → A) (middleClass : Y → B)
    (hMiddleSurjective : Function.Surjective middleClass)
    (columnClass : Z → C)
    (M : Matrix A B ℝ) (N : Matrix B C ℝ) :
    inflate rowClass middleClass M * normalizer middleClass *
        inflate middleClass columnClass N =
      inflate rowClass columnClass (M * N) := by
  ext x z
  have hLeft (y : Y) :
      (inflate rowClass middleClass M * normalizer middleClass) x y =
        M (rowClass x) (middleClass y) *
          (fiberSize middleClass (middleClass y) : ℝ)⁻¹ := by
    simp [Matrix.mul_apply, normalizer]
  rw [Matrix.mul_apply, inflate_apply]
  simp_rw [hLeft, inflate_apply]
  simpa only [Matrix.mul_apply, mul_assoc, mul_left_comm, mul_comm] using
    (sum_normalized_pullback middleClass hMiddleSurjective
      (fun b ↦ M (rowClass x) b * N b (columnClass z)))

/-- A normalized inflated rectangular Gram is the inflation of the literal
quotient-level Gram. -/
theorem inflate_sandwich_normalized
    (rowClass : X → A) (middleClass : Y → B)
    (hMiddleSurjective : Function.Surjective middleClass)
    (U : Matrix A B ℝ) (S : Matrix B B ℝ) :
    inflate rowClass middleClass U * normalizer middleClass *
          ILGTower.Algebra.BlockQuotient.inflate middleClass S *
        normalizer middleClass *
          (inflate rowClass middleClass U).transpose =
      ILGTower.Algebra.BlockQuotient.inflate rowClass
        (U * S * U.transpose) := by
  change inflate rowClass middleClass U * normalizer middleClass *
          inflate middleClass middleClass S * normalizer middleClass *
          (inflate rowClass middleClass U).transpose = _
  rw [inflate_mul_normalizer_mul_inflate
    rowClass middleClass hMiddleSurjective middleClass U S]
  rw [inflate_transpose]
  exact inflate_mul_normalizer_mul_inflate
    rowClass middleClass hMiddleSurjective rowClass
      (U * S) U.transpose

end ILGTower.Algebra.BiBlockNormalizedProduct
