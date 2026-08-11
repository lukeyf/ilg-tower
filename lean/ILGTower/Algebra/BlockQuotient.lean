import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Hadamard
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Finite block inflation and its intrinsic quotient normalizer

Let `classOf : X → A` be a surjection between finite types.  Inflating an
`A × A` matrix makes it constant on the corresponding blocks of `X × X`.
Ordinary matrix multiplication is not preserved by this inflation: an
intermediate class is counted once for every element in its fibre.  The
diagonal matrix whose `x`-entry is the reciprocal of the size of the class of
`x` cancels this multiplicity.

The central result is

`inflate (M * N) = inflate M * normalizer * inflate N`.

Thus block inflation preserves multiplication when the inflated side is
equipped with the intrinsic, normalized product.  The development below is
pure finite matrix algebra and deliberately makes no claim about membership
in a coherent algebra.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

namespace ILGTower.Algebra.BlockQuotient

open scoped BigOperators

variable {X A : Type*}
variable [Fintype X] [Fintype A]
variable [DecidableEq X] [DecidableEq A]

/-- The fibre over one quotient class. -/
abbrev Fiber (classOf : X → A) (a : A) := {x : X // classOf x = a}

/-- The finite size of one quotient class. -/
def fiberSize (classOf : X → A) (a : A) : ℕ :=
  Fintype.card (Fiber classOf a)

/-- Inflate a quotient matrix to a block-constant matrix. -/
def inflate (classOf : X → A) (M : Matrix A A ℝ) : Matrix X X ℝ :=
  fun x y ↦ M (classOf x) (classOf y)

@[simp]
theorem inflate_apply (classOf : X → A) (M : Matrix A A ℝ) (x y : X) :
    inflate classOf M x y = M (classOf x) (classOf y) :=
  rfl

/-- The intrinsic diagonal normalizer.  Its diagonal entry at `x` is the
reciprocal of the size of the class containing `x`. -/
noncomputable def normalizer (classOf : X → A) : Matrix X X ℝ :=
  fun x y ↦ if x = y then (fiberSize classOf (classOf x) : ℝ)⁻¹ else 0

@[simp]
theorem normalizer_apply (classOf : X → A) (x y : X) :
    normalizer classOf x y =
      if x = y then (fiberSize classOf (classOf x) : ℝ)⁻¹ else 0 :=
  rfl

@[simp]
theorem inflate_zero (classOf : X → A) :
    inflate classOf (0 : Matrix A A ℝ) = 0 :=
  rfl

@[simp]
theorem inflate_add (classOf : X → A) (M N : Matrix A A ℝ) :
    inflate classOf (M + N) = inflate classOf M + inflate classOf N :=
  rfl

@[simp]
theorem inflate_smul (classOf : X → A) (r : ℝ) (M : Matrix A A ℝ) :
    inflate classOf (r • M) = r • inflate classOf M :=
  rfl

@[simp]
theorem inflate_transpose (classOf : X → A) (M : Matrix A A ℝ) :
    inflate classOf M.transpose = (inflate classOf M).transpose :=
  rfl

@[simp]
theorem inflate_hadamard (classOf : X → A) (M N : Matrix A A ℝ) :
    inflate classOf (M.hadamard N) =
      (inflate classOf M).hadamard (inflate classOf N) :=
  rfl

/-- The inflated quotient identity is the `0`--`1` matrix of the relation
"lies in the same class". -/
@[simp]
theorem inflate_one_apply (classOf : X → A) (x y : X) :
    inflate classOf (1 : Matrix A A ℝ) x y =
      if classOf x = classOf y then 1 else 0 := by
  change (1 : Matrix A A ℝ) (classOf x) (classOf y) = _
  rw [Matrix.one_apply]

/-- Every fibre of a surjection is nonempty. -/
theorem fiber_nonempty (classOf : X → A) (hsurj : Function.Surjective classOf) (a : A) :
    Nonempty (Fiber classOf a) := by
  obtain ⟨x, hx⟩ := hsurj a
  exact ⟨⟨x, hx⟩⟩

/-- Consequently, every fibre size is nonzero. -/
theorem fiberSize_ne_zero (classOf : X → A)
    (hsurj : Function.Surjective classOf) (a : A) :
    fiberSize classOf a ≠ 0 := by
  letI : Nonempty (Fiber classOf a) := fiber_nonempty classOf hsurj a
  exact Fintype.card_ne_zero

/-- The reciprocal weights over any nonempty class sum to one. -/
theorem sum_fiber_reciprocal (classOf : X → A)
    (hsurj : Function.Surjective classOf) (a : A) :
    (∑ _x : Fiber classOf a, (fiberSize classOf a : ℝ)⁻¹) = 1 := by
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr (fiberSize_ne_zero classOf hsurj a))

/-- Multiplying an inflated matrix by the normalizer on the right only
rescales its `y`-column by the reciprocal size of `y`'s class. -/
theorem mul_normalizer_apply (classOf : X → A) (M : Matrix A A ℝ) (x y : X) :
    (inflate classOf M * normalizer classOf) x y =
      M (classOf x) (classOf y) * (fiberSize classOf (classOf y) : ℝ)⁻¹ := by
  simp [Matrix.mul_apply, normalizer]

/-- Dually, multiplication on the left rescales the `x`-row. -/
theorem normalizer_mul_apply (classOf : X → A) (M : Matrix A A ℝ) (x y : X) :
    (normalizer classOf * inflate classOf M) x y =
      (fiberSize classOf (classOf x) : ℝ)⁻¹ * M (classOf x) (classOf y) := by
  simp [Matrix.mul_apply, normalizer]

/-- Pulling a function back along the class map and weighting each point by
the reciprocal size of its fibre preserves its total sum. -/
theorem sum_normalized_pullback (classOf : X → A)
    (hsurj : Function.Surjective classOf) (f : A → ℝ) :
    (∑ x : X, (fiberSize classOf (classOf x) : ℝ)⁻¹ * f (classOf x)) =
      ∑ a : A, f a := by
  rw [← Fintype.sum_fiberwise classOf]
  congr 1 with a
  have hclass : ∀ x : Fiber classOf a, classOf x.1 = a := fun x ↦ x.2
  simp_rw [hclass]
  rw [← Finset.sum_mul]
  rw [sum_fiber_reciprocal classOf hsurj a, one_mul]

/-- **Block quotient multiplication.**  Reciprocal class-size normalization
cancels the multiplicity introduced by summing over inflated fibres. -/
theorem inflate_mul_normalized (classOf : X → A)
    (hsurj : Function.Surjective classOf) (M N : Matrix A A ℝ) :
    inflate classOf (M * N) =
      inflate classOf M * normalizer classOf * inflate classOf N := by
  ext x y
  calc
    inflate classOf (M * N) x y =
        ∑ a : A, M (classOf x) a * N a (classOf y) := by
      rw [inflate_apply, Matrix.mul_apply]
    _ = ∑ z : X,
        (M (classOf x) (classOf z) *
          (fiberSize classOf (classOf z) : ℝ)⁻¹) *
          N (classOf z) (classOf y) := by
      simpa only [mul_assoc, mul_left_comm, mul_comm] using
        (sum_normalized_pullback classOf hsurj
          (fun a ↦ M (classOf x) a * N a (classOf y))).symm
    _ = (inflate classOf M * normalizer classOf * inflate classOf N) x y := by
      rw [Matrix.mul_apply]
      simp only [mul_normalizer_apply, inflate_apply]

/-- The inflated quotient identity is a left identity for the normalized
product on block-constant matrices. -/
theorem inflate_one_mul_normalized (classOf : X → A)
    (hsurj : Function.Surjective classOf) (M : Matrix A A ℝ) :
    inflate classOf (1 : Matrix A A ℝ) * normalizer classOf * inflate classOf M =
      inflate classOf M := by
  simpa using
    (inflate_mul_normalized classOf hsurj (1 : Matrix A A ℝ) M).symm

/-- The inflated quotient identity is a right identity for the normalized
product on block-constant matrices. -/
theorem inflate_mul_one_normalized (classOf : X → A)
    (hsurj : Function.Surjective classOf) (M : Matrix A A ℝ) :
    inflate classOf M * normalizer classOf * inflate classOf (1 : Matrix A A ℝ) =
      inflate classOf M := by
  simpa using
    (inflate_mul_normalized classOf hsurj M (1 : Matrix A A ℝ)).symm

/-- Recover a quotient matrix by restricting an ambient matrix to one chosen
representative of each class. -/
def recover (representative : A → X) (P : Matrix X X ℝ) : Matrix A A ℝ :=
  fun a b ↦ P (representative a) (representative b)

@[simp]
theorem recover_apply (representative : A → X) (P : Matrix X X ℝ) (a b : A) :
    recover representative P a b = P (representative a) (representative b) :=
  rfl

/-- Any section of `classOf` recovers the quotient matrix exactly after
inflation. -/
@[simp]
theorem recover_inflate (classOf : X → A) (representative : A → X)
    (hsection : Function.RightInverse representative classOf) (M : Matrix A A ℝ) :
    recover representative (inflate classOf M) = M := by
  ext a b
  simp [recover, inflate, hsection a, hsection b]

/-- A canonical (choice-based) recovery map for a surjective class map. -/
noncomputable def quotientRecover (classOf : X → A)
    (hsurj : Function.Surjective classOf) (P : Matrix X X ℝ) : Matrix A A ℝ :=
  recover (Function.surjInv hsurj) P

@[simp]
theorem quotientRecover_inflate (classOf : X → A)
    (hsurj : Function.Surjective classOf) (M : Matrix A A ℝ) :
    quotientRecover classOf hsurj (inflate classOf M) = M := by
  exact recover_inflate classOf (Function.surjInv hsurj)
    (Function.rightInverse_surjInv hsurj) M

/-- Block inflation along a surjection loses no quotient information. -/
theorem inflate_injective (classOf : X → A)
    (hsurj : Function.Surjective classOf) :
    Function.Injective (inflate classOf) := by
  intro M N hMN
  have h := congrArg (quotientRecover classOf hsurj) hMN
  simpa using h

end ILGTower.Algebra.BlockQuotient
