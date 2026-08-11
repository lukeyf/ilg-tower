import Mathlib.Algebra.BigOperators.Ring.List
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.IsDiag

/-!
# Ordinary interpolation on matrix diagonals

This file constructs the diagonal `0`--`1` projector selecting a prescribed
diagonal value of a finite real matrix.  Unlike Hadamard interpolation, the
construction uses only ordinary matrix multiplication and the identity
matrix.  Consequently it applies to a unital, multiplication-closed real
matrix submodule before Hadamard closure has been established.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

variable {X : Type*} [Fintype X] [DecidableEq X]

/-- The finite set of values attained on the coordinate diagonal of `M`. -/
noncomputable def diagonalValueSet (M : Matrix X X Real) : Finset Real :=
  Finset.univ.image fun x => M x x

omit [DecidableEq X] in
theorem diagonal_value_mem_diagonalValueSet
    (M : Matrix X X Real) (x : X) :
    M x x ∈ diagonalValueSet M := by
  classical
  exact Finset.mem_image.mpr ⟨x, Finset.mem_univ _, rfl⟩

/-- A deterministic list of the diagonal values other than `a`.

The order is irrelevant mathematically because all factors used below are
diagonal, but using a list lets the definition use ordinary multiplication
without requiring a commutative multiplication instance on all matrices.
-/
noncomputable def otherDiagonalValues
    (M : Matrix X X Real) (a : Real) : List Real :=
  ((diagonalValueSet M).erase a).toList

omit [DecidableEq X] in
theorem mem_otherDiagonalValues_iff
    (M : Matrix X X Real) (a b : Real) :
    b ∈ otherDiagonalValues M a ↔
      b ∈ diagonalValueSet M ∧ b ≠ a := by
  classical
  simp [otherDiagonalValues, and_comm]

/-- One ordinary Lagrange factor for selection of the diagonal value `a`. -/
noncomputable def diagonalLagrangeFactor
    (M : Matrix X X Real) (a b : Real) : Matrix X X Real :=
  (a - b)⁻¹ • (M - b • (1 : Matrix X X Real))

/-- Ordinary Lagrange interpolation evaluated in the matrix algebra.

The product is a list product because matrix multiplication is not
commutative.  If `M` is diagonal, every factor is diagonal and hence the
chosen enumeration order has no effect on the resulting matrix.
-/
noncomputable def diagonalLagrangeLevelMatrix
    (M : Matrix X X Real) (a : Real) : Matrix X X Real :=
  ((otherDiagonalValues M a).map (diagonalLagrangeFactor M a)).prod

/-- The diagonal `0`--`1` matrix selecting precisely the coordinates where
the diagonal value of `M` is `a`. -/
noncomputable def diagonalLevelIndicator
    (M : Matrix X X Real) (a : Real) : Matrix X X Real :=
  Matrix.diagonal fun x => if M x x = a then 1 else 0

omit [Fintype X] in
@[simp]
theorem diagonalLevelIndicator_apply_same
    (M : Matrix X X Real) (a : Real) (x : X) :
    diagonalLevelIndicator M a x x = if M x x = a then 1 else 0 := by
  simp [diagonalLevelIndicator]

omit [Fintype X] in
theorem diagonalLevelIndicator_apply_of_ne
    (M : Matrix X X Real) (a : Real) {x y : X} (hxy : x ≠ y) :
    diagonalLevelIndicator M a x y = 0 := by
  simp [diagonalLevelIndicator, Matrix.diagonal_apply_ne _ hxy]

private theorem list_prod_diagonal
    {I : Type*} (l : List I) (f : I → X → Real) :
    (l.map fun i => Matrix.diagonal (f i)).prod =
      Matrix.diagonal fun x => (l.map fun i => f i x).prod := by
  induction l with
  | nil => simp
  | cons i l ih =>
      simp [ih, Matrix.diagonal_mul_diagonal]

omit [Fintype X] in
theorem diagonalLagrangeFactor_eq_diagonal
    {M : Matrix X X Real} (hM : M.IsDiag) (a b : Real) :
    diagonalLagrangeFactor M a b =
      Matrix.diagonal fun x => (a - b)⁻¹ * (M x x - b) := by
  rw [← hM.diagonal_diag]
  ext x y
  by_cases hxy : x = y
  · subst y
    simp [diagonalLagrangeFactor]
  · simp [diagonalLagrangeFactor, hxy]

omit [DecidableEq X] in
private theorem diagonal_lagrange_scalar_product
    (M : Matrix X X Real) (a : Real) (x : X) :
    ((otherDiagonalValues M a).map
        fun b => (a - b)⁻¹ * (M x x - b)).prod =
      if M x x = a then 1 else 0 := by
  classical
  by_cases hxa : M x x = a
  · rw [if_pos hxa]
    apply List.prod_eq_one
    intro r hr
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hr
    have hba : b ≠ a :=
      (mem_otherDiagonalValues_iff M a b).mp hb |>.2
    rw [hxa]
    simp [sub_ne_zero.mpr hba.symm]
  · rw [if_neg hxa]
    apply List.prod_eq_zero
    apply List.mem_map.mpr
    refine ⟨M x x, ?_, by simp⟩
    exact (mem_otherDiagonalValues_iff M a (M x x)).mpr
      ⟨diagonal_value_mem_diagonalValueSet M x, hxa⟩

/-- For a diagonal matrix, ordinary Lagrange interpolation is exactly the
diagonal level-set indicator. -/
theorem diagonalLagrangeLevelMatrix_eq_indicator
    {M : Matrix X X Real} (hM : M.IsDiag) (a : Real) :
    diagonalLagrangeLevelMatrix M a = diagonalLevelIndicator M a := by
  classical
  unfold diagonalLagrangeLevelMatrix
  have hmap :
      (otherDiagonalValues M a).map (diagonalLagrangeFactor M a) =
        (otherDiagonalValues M a).map
          (fun b => Matrix.diagonal fun x =>
            (a - b)⁻¹ * (M x x - b)) := by
    apply List.map_congr_left
    intro b _
    exact diagonalLagrangeFactor_eq_diagonal hM a b
  rw [hmap]
  rw [list_prod_diagonal]
  ext x y
  by_cases hxy : x = y
  · subst y
    simp only [Matrix.diagonal_apply_eq]
    rw [diagonal_lagrange_scalar_product]
    exact (diagonalLevelIndicator_apply_same M a x).symm
  · rw [Matrix.diagonal_apply_ne _ hxy,
      diagonalLevelIndicator_apply_of_ne M a hxy]

private theorem list_prod_mem_of_one_mem_of_mul_mem
    (W : Submodule Real (Matrix X X Real))
    (hOne : (1 : Matrix X X Real) ∈ W)
    (hMul : ∀ {A B : Matrix X X Real}, A ∈ W → B ∈ W → A * B ∈ W)
    (l : List (Matrix X X Real)) (hl : ∀ A ∈ l, A ∈ W) :
    l.prod ∈ W := by
  induction l with
  | nil => simpa using hOne
  | cons A l ih =>
      rw [List.prod_cons]
      exact hMul (hl A (List.mem_cons_self))
        (ih fun B hB => hl B (List.mem_cons_of_mem A hB))

/-- The ordinary Lagrange expression belongs to any real matrix submodule
that contains the identity, is closed under ordinary multiplication, and
contains `M`.  Diagonality is not needed for this membership statement. -/
theorem diagonalLagrangeLevelMatrix_mem
    (W : Submodule Real (Matrix X X Real))
    (hOne : (1 : Matrix X X Real) ∈ W)
    (hMul : ∀ {A B : Matrix X X Real}, A ∈ W → B ∈ W → A * B ∈ W)
    {M : Matrix X X Real} (hM : M ∈ W) (a : Real) :
    diagonalLagrangeLevelMatrix M a ∈ W := by
  classical
  apply list_prod_mem_of_one_mem_of_mul_mem W hOne hMul
  intro A hA
  obtain ⟨b, _, rfl⟩ := List.mem_map.mp hA
  exact W.smul_mem (a - b)⁻¹
    (W.sub_mem hM (W.smul_mem b hOne))

/-- A unital, multiplication-closed real matrix submodule contains the
diagonal `0`--`1` projector selecting any prescribed diagonal value of each
diagonal member. -/
theorem diagonalLevelIndicator_mem
    (W : Submodule Real (Matrix X X Real))
    (hOne : (1 : Matrix X X Real) ∈ W)
    (hMul : ∀ {A B : Matrix X X Real}, A ∈ W → B ∈ W → A * B ∈ W)
    {M : Matrix X X Real} (hM : M ∈ W) (hDiag : M.IsDiag)
    (a : Real) :
    diagonalLevelIndicator M a ∈ W := by
  rw [← diagonalLagrangeLevelMatrix_eq_indicator hDiag a]
  exact diagonalLagrangeLevelMatrix_mem W hOne hMul hM a

end ILGProof.Matrix
