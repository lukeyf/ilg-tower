import ILGTower.Algebra.PartialCoordinateFrame
import ILGTower.Algebra.PartialBlockNormalizedProduct

/-!
# Intrinsic normalized products of optional-label matrices

The middle sort represents every root label, with arbitrary multiplicities.
Other ambient vertices have label `none` and contribute zero. The normalizer
is derived from the partial equality matrix itself; it is not extra data in
a coordinate frame.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OptionMatrixProduct

open scoped BigOperators
open ILGTower.Algebra.PartialCoordinateFrame
open ILGTower.Algebra.PartialBlockNormalizedProduct

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

variable {A B Z C V T : Type*}
variable [Fintype B] [Fintype V] [DecidableEq B] [DecidableEq V] [Nonempty V]

/-- The actual selected middle sort. -/
def Selected (label : B → Option V) (b : B) : Prop := (label b).isSome = true

/-- Labels away from the selected sort are unused. -/
def labelValue (label : B → Option V) (b : B) : V :=
  (label b).getD (Classical.choice inferInstance)

/-- The intrinsic partial equality relation. -/
def equalityMatrix (label : B → Option V) : Matrix B B ℝ :=
  optionMatrix label label (fun x y ↦ if x = y then 1 else 0)

/-- Reciprocal weights on selected representatives and zero elsewhere. -/
def optionNormalizer (label : B → Option V) : Matrix B B ℝ :=
  partialNormalizer (Selected label) (labelValue label)

/-- Every root label has a selected representative. -/
theorem selected_cover (label : B → Option V)
    (hCover : ∀ v, ∃ b, label b = some v) :
    ∀ v, ∃ b, Selected label b ∧ labelValue label b = v := by
  intro v
  obtain ⟨b, hb⟩ := hCover v
  exact ⟨b, by simp [Selected, hb], by simp [labelValue, hb]⟩

theorem equalityMatrix_eq_partialEquivalence (label : B → Option V) :
    equalityMatrix label = partialEquivalence (Selected label) (labelValue label) := by
  ext b c
  cases hb : label b <;> cases hc : label c <;>
    simp [equalityMatrix, optionMatrix, partialEquivalence, Selected, labelValue, hb, hc]

/-- The normalizer is precisely `(I ∘ E²)†`, including unselected points. -/
theorem optionNormalizer_eq_intrinsic (label : B → Option V) :
    optionNormalizer label = Matrix.diagonal (fun b ↦
      ((equalityMatrix label * equalityMatrix label) b b)⁻¹) := by
  rw [equalityMatrix_eq_partialEquivalence]
  exact partialNormalizer_eq_intrinsic (Selected label) (labelValue label)

/-- Normalized composition of whole ambient optional-label matrices. -/
theorem optionMatrix_mul_normalizer_mul
    (left : A → Option C) (middle : B → Option V) (right : Z → Option T)
    (hCover : ∀ v, ∃ b, middle b = some v)
    (M : Matrix C V ℝ) (N : Matrix V T ℝ) :
    optionMatrix left middle M * optionNormalizer middle * optionMatrix middle right N =
      optionMatrix left right (M * N) := by
  ext a z
  rw [Matrix.mul_apply]
  cases hl : left a with
  | none =>
      simp [optionNormalizer, partialNormalizer, Matrix.mul_diagonal, optionMatrix, hl]
  | some c =>
      cases hr : right z with
      | none => simp [optionMatrix, hr]
      | some t =>
          have hterm (b : B) :
              (optionMatrix left middle M * optionNormalizer middle) a b *
                  optionMatrix middle right N b z =
                if Selected middle b then
                  (selectedFiberSize (Selected middle) (labelValue middle)
                    (labelValue middle b) : ℝ)⁻¹ *
                    (M c (labelValue middle b) * N (labelValue middle b) t) else 0 := by
            rw [optionNormalizer, partialNormalizer, Matrix.mul_diagonal]
            cases hb : middle b <;>
              simp [optionMatrix, hl, hr, Selected, labelValue, hb,
                mul_assoc, mul_comm, mul_left_comm]
          simp_rw [hterm]
          have hsum := sum_selected_normalized (Selected middle) (labelValue middle)
            (selected_cover middle hCover) (fun v ↦ M c v * N v t)
          simpa only [optionMatrix, hl, hr, Matrix.mul_apply] using hsum

@[simp]
theorem optionMatrix_transpose (left : A → Option C) (right : Z → Option T)
    (M : Matrix C T ℝ) :
    (optionMatrix left right M).transpose = optionMatrix right left M.transpose := by
  ext z a
  simp only [Matrix.transpose_apply, optionMatrix]
  cases left a <;> cases right z <;> rfl

/-- Two normalizations recover the root coordinate cylinder. -/
theorem optionMatrix_sandwich
    (left : A → Option C) (middle : B → Option V) (right : Z → Option T)
    (hCover : ∀ v, ∃ b, middle b = some v)
    (U : Matrix C V ℝ) (M : Matrix V V ℝ) (W : Matrix T V ℝ) :
    optionMatrix left middle U * optionNormalizer middle *
        optionMatrix middle middle M * optionNormalizer middle *
        (optionMatrix right middle W).transpose =
      optionMatrix left right (U * M * W.transpose) := by
  rw [optionMatrix_mul_normalizer_mul left middle middle hCover]
  rw [optionMatrix_transpose]
  exact optionMatrix_mul_normalizer_mul left middle right hCover (U * M) W.transpose

end ILGTower.Algebra.OptionMatrixProduct
