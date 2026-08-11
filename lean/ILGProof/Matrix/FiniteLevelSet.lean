import Mathlib.Algebra.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Hadamard

/-!
# Finite Hadamard interpolation

This file formalizes the finite Lagrange-interpolation argument at the end of
Appendix A.1.  It is stated for an arbitrary finite square real matrix and a
Hadamard-closed real submodule.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

open scoped BigOperators

variable {X I : Type*}

/-- The all-ones matrix, which is the identity for Hadamard multiplication.
-/
def allOnes : Matrix X X Real := Matrix.of fun _ _ => 1

@[simp]
theorem allOnes_apply (x y : X) : (allOnes : Matrix X X Real) x y = 1 := rfl

/-- The finite set of values attained by a finite matrix.
-/
noncomputable def valueSet [Fintype X] (M : Matrix X X Real) : Finset Real :=
  Finset.univ.image fun p : X × X => M p.1 p.2

theorem value_mem_valueSet [Fintype X] (M : Matrix X X Real) (x y : X) :
    M x y ∈ valueSet M := by
  classical
  exact Finset.mem_image.mpr ⟨(x, y), Finset.mem_univ _, rfl⟩

/-- The `0`--`1` indicator of one matrix level set.
-/
noncomputable def levelIndicator (M : Matrix X X Real) (a : Real) : Matrix X X Real :=
  Matrix.of fun x y => if M x y = a then 1 else 0

@[simp]
theorem levelIndicator_apply (M : Matrix X X Real) (a : Real) (x y : X) :
    levelIndicator M a x y = if M x y = a then 1 else 0 := rfl

/-- The entrywise product of a finite family of matrices.
-/
def hadamardProduct (s : Finset I) (F : I -> Matrix X X Real) : Matrix X X Real :=
  Matrix.of fun x y => ∏ i ∈ s, F i x y

@[simp]
theorem hadamardProduct_empty (F : I -> Matrix X X Real) :
    hadamardProduct ∅ F = (allOnes : Matrix X X Real) := by
  ext x y
  simp [hadamardProduct, allOnes]

theorem hadamardProduct_insert
    [DecidableEq I] (F : I -> Matrix X X Real) (s : Finset I)
    {i : I} (hi : i ∉ s) :
    hadamardProduct (insert i s) F =
      (F i).hadamard (hadamardProduct s F) := by
  ext x y
  simp [hadamardProduct, Matrix.hadamard_apply, Finset.prod_insert, hi]

/-- Hadamard closure for a real matrix submodule.
-/
def IsHadamardClosed (W : Submodule Real (Matrix X X Real)) : Prop :=
  ∀ A ∈ W, ∀ B ∈ W, A.hadamard B ∈ W

theorem hadamardProduct_mem
    (W : Submodule Real (Matrix X X Real))
    (hJ : (allOnes : Matrix X X Real) ∈ W)
    (hHad : IsHadamardClosed W)
    (s : Finset I) (F : I -> Matrix X X Real)
    (hF : ∀ i ∈ s, F i ∈ W) :
    hadamardProduct s F ∈ W := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using hJ
  | @insert i s hi ih =>
      rw [hadamardProduct_insert F s hi]
      exact hHad (F i) (hF i (Finset.mem_insert_self i s))
        (hadamardProduct s F)
        (ih fun j hj => hF j (Finset.mem_insert_of_mem hj))

/-- The entrywise Lagrange polynomial that selects the value `a`.
-/
noncomputable def lagrangeLevelMatrix
    [Fintype X] (M : Matrix X X Real) (a : Real) : Matrix X X Real :=
  hadamardProduct (valueSet M |>.erase a) fun b =>
    (a - b)⁻¹ • (M - b • (allOnes : Matrix X X Real))

/-- Finite Lagrange interpolation is exactly the level-set indicator.
-/
theorem lagrangeLevelMatrix_eq_indicator
    [Fintype X] (M : Matrix X X Real) (a : Real) :
    lagrangeLevelMatrix M a = levelIndicator M a := by
  classical
  ext x y
  by_cases hxy : M x y = a
  · simp only [lagrangeLevelMatrix, hadamardProduct, Matrix.of_apply,
      levelIndicator_apply, hxy, if_pos]
    apply Finset.prod_eq_one
    intro b hb
    have hba : b ≠ a := (Finset.mem_erase.mp hb).1
    simp [allOnes, hxy, sub_ne_zero.mpr hba.symm]
  · simp only [lagrangeLevelMatrix, hadamardProduct, Matrix.of_apply,
      levelIndicator_apply, hxy]
    apply Finset.prod_eq_zero (Finset.mem_erase.mpr
      ⟨hxy, value_mem_valueSet M x y⟩)
    simp [allOnes]

/-- In a Hadamard-closed submodule containing the all-ones matrix, every
attained level-set indicator of a member belongs to the submodule.
-/
theorem levelIndicator_mem
    [Finite X]
    (W : Submodule Real (Matrix X X Real))
    (hJ : (allOnes : Matrix X X Real) ∈ W)
    (hHad : IsHadamardClosed W)
    {M : Matrix X X Real} (hM : M ∈ W) (a : Real) :
    levelIndicator M a ∈ W := by
  letI := Fintype.ofFinite X
  rw [← lagrangeLevelMatrix_eq_indicator M a]
  apply hadamardProduct_mem W hJ hHad
  intro b _
  exact W.smul_mem _ (W.sub_mem hM (W.smul_mem b hJ))

/-- A joint level-set indicator is the Hadamard product of its coordinate
level-set indicators.
-/
noncomputable def jointLevelIndicator
    (s : Finset I) (M : I -> Matrix X X Real) (a : I -> Real) :
    Matrix X X Real :=
  hadamardProduct s fun i => levelIndicator (M i) (a i)

@[simp]
theorem jointLevelIndicator_univ_apply
    [Fintype I] (M : I -> Matrix X X Real) (a : I -> Real) (x y : X) :
    jointLevelIndicator Finset.univ M a x y =
      if ∀ i, M i x y = a i then 1 else 0 := by
  classical
  simp only [jointLevelIndicator, hadamardProduct, levelIndicator_apply,
    Matrix.of_apply]
  by_cases h : ∀ i, M i x y = a i
  · rw [if_pos h]
    exact Finset.prod_eq_one fun i _ => if_pos (h i)
  · rw [if_neg h]
    push Not at h
    obtain ⟨i, hi⟩ := h
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    exact if_neg hi

theorem jointLevelIndicator_mem
    [Finite X]
    (W : Submodule Real (Matrix X X Real))
    (hJ : (allOnes : Matrix X X Real) ∈ W)
    (hHad : IsHadamardClosed W)
    (s : Finset I) (M : I -> Matrix X X Real) (a : I -> Real)
    (hM : ∀ i ∈ s, M i ∈ W) :
    jointLevelIndicator s M a ∈ W := by
  letI := Fintype.ofFinite X
  apply hadamardProduct_mem W hJ hHad
  intro i hi
  exact levelIndicator_mem W hJ hHad (hM i hi) (a i)

end ILGProof.Matrix
