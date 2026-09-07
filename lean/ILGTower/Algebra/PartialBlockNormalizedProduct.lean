import ILGTower.Algebra.BiBlockNormalizedProduct

/-!
# Normalized products on selected ambient blocks

The middle classes occupy only a selected part of a finite ambient carrier.
All matrices below are literal ambient matrices and vanish outside their
declared supports. Reciprocal class weights cancel selected representatives
exactly; unselected points never contribute to a matrix product.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PartialBlockNormalizedProduct

open scoped BigOperators
open ILGTower.Algebra.BlockQuotient

variable {F V R : Type*}
variable [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
variable (Selected : F → Prop) [DecidablePred Selected]

/-- Convert an ambient supported sum to its actual selected subtype. -/
theorem sum_selected (f : F → ℝ) :
    (∑ x : F, if Selected x then f x else 0) =
      ∑ x : {x : F // Selected x}, f x.1 := by
  rw [← Finset.sum_filter]
  exact Finset.sum_subtype _ (by intro x; simp) f

/-- The number of selected representatives of a root class. -/
def selectedFiberSize (classOf : F → V) (v : V) : Nat :=
  fiberSize (fun x : {x : F // Selected x} ↦ classOf x.1) v

/-- The partial same-class relation, represented on the entire ambient set. -/
def partialEquivalence (classOf : F → V) : Matrix F F ℝ :=
  fun f g ↦ if Selected f ∧ Selected g ∧ classOf f = classOf g then 1 else 0

/-- Intrinsic reciprocal weights, including zero off the selected domain. -/
def partialNormalizer (classOf : F → V) : Matrix F F ℝ :=
  Matrix.diagonal fun f ↦
    if Selected f then (selectedFiberSize Selected classOf (classOf f) : ℝ)⁻¹ else 0

/-- The diagonal of the squared partial equivalence counts the selected fibre. -/
theorem partialEquivalence_sq_diagonal (classOf : F → V) (f : F) :
    (partialEquivalence Selected classOf * partialEquivalence Selected classOf) f f =
      if Selected f then (selectedFiberSize Selected classOf (classOf f) : ℝ) else 0 := by
  classical
  rw [Matrix.mul_apply]
  by_cases hf : Selected f
  · rw [if_pos hf]
    have hterm (g : F) :
        partialEquivalence Selected classOf f g *
            partialEquivalence Selected classOf g f =
          if Selected g then (if classOf g = classOf f then (1 : ℝ) else 0) else 0 := by
      by_cases hg : Selected g <;> by_cases heq : classOf g = classOf f <;>
        simp [partialEquivalence, hf, hg, heq]
    simp_rw [hterm]
    rw [sum_selected]
    simp [selectedFiberSize, fiberSize, Fintype.card_subtype]
  · simp [partialEquivalence, hf]

/-- The reciprocal is exactly the intrinsic diagonal `(I ∘ E²)†`.
Real inversion already fixes zero. -/
theorem partialNormalizer_eq_intrinsic (classOf : F → V) :
    partialNormalizer Selected classOf =
      Matrix.diagonal (fun f ↦
        ((partialEquivalence Selected classOf *
          partialEquivalence Selected classOf) f f)⁻¹) := by
  unfold partialNormalizer
  congr 1
  funext f
  rw [partialEquivalence_sq_diagonal]
  by_cases hf : Selected f <;> simp [hf]

/-- Inflate only the column coordinate, with a literal ambient support mask. -/
def rowLift (classOf : F → V) (U : Matrix R V ℝ) : Matrix R F ℝ :=
  fun r f ↦ if Selected f then U r (classOf f) else 0

/-- Inflate a square root matrix on the selected ambient classes. -/
def matrixLift (classOf : F → V) (M : Matrix V V ℝ) : Matrix F F ℝ :=
  fun f g ↦ if Selected f ∧ Selected g then M (classOf f) (classOf g) else 0

/-- The only surjectivity required is over selected representatives. -/
theorem selectedClass_surjective (classOf : F → V)
    (hCover : ∀ v, ∃ f, Selected f ∧ classOf f = v) :
    Function.Surjective (fun f : {f : F // Selected f} ↦ classOf f.1) := by
  intro v
  obtain ⟨f, hf, hclass⟩ := hCover v
  exact ⟨⟨f, hf⟩, hclass⟩

/-- Selected reciprocal weights preserve sums over the root classes. -/
theorem sum_selected_normalized (classOf : F → V)
    (hCover : ∀ v, ∃ f, Selected f ∧ classOf f = v) (f : V → ℝ) :
    (∑ x : F, if Selected x then
      (selectedFiberSize Selected classOf (classOf x) : ℝ)⁻¹ * f (classOf x)
      else 0) = ∑ v : V, f v := by
  rw [sum_selected]
  exact sum_normalized_pullback _ (selectedClass_surjective Selected classOf hCover) f

/-- Ambient normalization equals literal root matrix multiplication.
No surjectivity outside the selected domain is assumed. -/
theorem rowLift_mul_normalizer_mul_matrixLift (classOf : F → V)
    (hCover : ∀ v, ∃ f, Selected f ∧ classOf f = v)
    (U : Matrix R V ℝ) (M : Matrix V V ℝ) :
    rowLift Selected classOf U * partialNormalizer Selected classOf *
        matrixLift Selected classOf M = rowLift Selected classOf (U * M) := by
  ext r g
  rw [Matrix.mul_apply]
  by_cases hg : Selected g
  · have hterm (f : F) :
        (rowLift Selected classOf U * partialNormalizer Selected classOf) r f *
            matrixLift Selected classOf M f g =
          if Selected f then
            (selectedFiberSize Selected classOf (classOf f) : ℝ)⁻¹ *
              (U r (classOf f) * M (classOf f) (classOf g)) else 0 := by
      rw [partialNormalizer, Matrix.mul_diagonal]
      by_cases hf : Selected f <;>
        simp [rowLift, matrixLift, hf, hg, mul_assoc, mul_comm, mul_left_comm]
    simp_rw [hterm]
    have hsum := sum_selected_normalized Selected classOf hCover
      (fun v ↦ U r v * M v (classOf g))
    simpa only [rowLift, if_pos hg, Matrix.mul_apply] using hsum
  · simp [matrixLift, rowLift, hg]

/-- The right target can be any ambient carrier. Only the middle representatives
are normalized; no coverage or multiplicity condition is imposed on the target. -/
theorem rowLift_mul_normalizer_mul_targetLift {Z T : Type*}
    (classOf : F → V) (targetClass : Z → T)
    (hCover : ∀ v, ∃ f, Selected f ∧ classOf f = v)
    (U : Matrix R V ℝ) (N : Matrix V T ℝ) :
    rowLift Selected classOf U * partialNormalizer Selected classOf *
        Matrix.of (fun f z ↦ if Selected f then N (classOf f) (targetClass z) else 0) =
      Matrix.of (fun r z ↦ (U * N) r (targetClass z)) := by
  ext r z
  rw [Matrix.mul_apply]
  change (∑ f : F, (rowLift Selected classOf U * partialNormalizer Selected classOf) r f *
    (if Selected f then N (classOf f) (targetClass z) else 0)) =
      (U * N) r (targetClass z)
  have hterm (f : F) :
      (rowLift Selected classOf U * partialNormalizer Selected classOf) r f *
          (if Selected f then N (classOf f) (targetClass z) else 0) =
        if Selected f then
          (selectedFiberSize Selected classOf (classOf f) : ℝ)⁻¹ *
            (U r (classOf f) * N (classOf f) (targetClass z)) else 0 := by
    rw [partialNormalizer, Matrix.mul_diagonal]
    by_cases hf : Selected f <;>
      simp [rowLift, hf, mul_assoc, mul_comm, mul_left_comm]
  simp_rw [hterm]
  exact sum_selected_normalized Selected classOf hCover
    (fun v ↦ U r v * N v (targetClass z))

end ILGTower.Algebra.PartialBlockNormalizedProduct
