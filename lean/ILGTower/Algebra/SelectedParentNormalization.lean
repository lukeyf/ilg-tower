import ILGTower.Algebra.CommonRootCoordinateSuccessor
import ILGTower.Algebra.PartialBlockNormalizedProduct

/-!
# Ambient cancellation through a realized partial parent class

The parent class map need not be onto its label type. Only an actual
selected parent is needed. This is the supported ambient form of the
subtype parent-class identity, used to inherit old coordinate incidences.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.SelectedParentNormalization

open scoped BigOperators
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.Algebra.CommonRootCoordinateSuccessor

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

variable {W C P B : Type*}
variable [Fintype W] [Fintype C] [DecidableEq W] [DecidableEq C]

/-- Complete incidence into the selected class of the actual parent. -/
def selectedParentIncidence (SelectedA : W → Prop) (SelectedP : P → Prop)
    (classOf : W → C) (parent : P → W) : Matrix P W ℝ :=
  fun p a ↦ if SelectedP p ∧ SelectedA a ∧ classOf (parent p) = classOf a
    then 1 else 0

/-- The ambient normalizer counts only selected members of a realized class.
Neither global class surjectivity nor any off-domain row hypothesis is used. -/
theorem selectedParentIncidence_mul_normalizer_mul
    (SelectedA : W → Prop) (SelectedP : P → Prop)
    (classOf : W → C) (parent : P → W)
    (hParent : ∀ p, SelectedP p → SelectedA (parent p))
    (M : Matrix W B ℝ)
    (hConstant : ∀ a a', SelectedA a → SelectedA a' →
      classOf a = classOf a' → ∀ b, M a b = M a' b) :
    selectedParentIncidence SelectedA SelectedP classOf parent *
        partialNormalizer SelectedA classOf * M =
      Matrix.of (fun p b ↦ if SelectedP p then M (parent p) b else 0) := by
  ext p b
  by_cases hp : SelectedP p
  · rw [Matrix.mul_apply]
    have hterm (a : W) :
        (selectedParentIncidence SelectedA SelectedP classOf parent *
          partialNormalizer SelectedA classOf) p a * M a b =
        if SelectedA a then
          (if classOf (parent p) = classOf a then 1 else 0) *
            (selectedFiberSize SelectedA classOf (classOf a) : ℝ)⁻¹ * M a b else 0 := by
      rw [partialNormalizer, Matrix.mul_diagonal]
      by_cases ha : SelectedA a <;> simp [selectedParentIncidence, hp, ha]
    simp_rw [hterm]
    rw [sum_selected]
    let a : {a // SelectedA a} := ⟨parent p, hParent p hp⟩
    have hSub := parentClassIncidence_mul_normalizer_mul
      (fun x : {a // SelectedA a} ↦ classOf x.1) (fun _ : Unit ↦ a)
      (Matrix.of (fun x : {a // SelectedA a} ↦ M x.1))
      (fun x y hxy b ↦ hConstant x.1 y.1 x.2 y.2 hxy b)
    have hEntry := congrFun (congrFun hSub ()) b
    simpa [Matrix.mul_apply, parentClassIncidence, normalizer, selectedFiberSize,
      a, hp] using hEntry
  · simp [Matrix.mul_apply, selectedParentIncidence, hp]

end ILGTower.Algebra.SelectedParentNormalization
