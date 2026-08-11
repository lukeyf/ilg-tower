import ILGProof.Matrix.FiniteLevelSet

/-!
# Hadamard closure from a cell span

The final step of the backward-transfer proof uses a family of pairwise
disjoint `0`--`1` profile cells.  Their Hadamard products are again cells or
zero.  This module isolates the elementary linear-algebra consequence: if
the Hadamard product of every two generators lies in their linear span, then
the whole span is Hadamard closed.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

variable {X : Type*}

/-- Bilinearity extends Hadamard closure from a generating set to its real
linear span. -/
theorem isHadamardClosed_span_of_generators
    (S : Set (Matrix X X Real))
    (hgenerators : ∀ A ∈ S, ∀ B ∈ S,
      A.hadamard B ∈ Submodule.span Real S) :
    IsHadamardClosed (Submodule.span Real S) := by
  intro A hA B hB
  induction hA, hB using Submodule.span_induction₂ with
  | mem_mem U V hUS hVS => exact hgenerators U hUS V hVS
  | zero_left V hV => simp
  | zero_right U hU => simp
  | add_left U₁ U₂ V hU₁ hU₂ hV h₁ h₂ =>
      rw [Matrix.add_hadamard]
      exact Submodule.add_mem _ h₁ h₂
  | add_right U V₁ V₂ hU hV₁ hV₂ h₁ h₂ =>
      rw [Matrix.hadamard_add]
      exact Submodule.add_mem _ h₁ h₂
  | smul_left r U V hU hV h =>
      rw [Matrix.smul_hadamard]
      exact Submodule.smul_mem _ r h
  | smul_right r U V hU hV h =>
      rw [Matrix.hadamard_smul]
      exact Submodule.smul_mem _ r h

/-- Finite-family form of generator closure. -/
theorem isHadamardClosed_span_range
    {I : Type*} (cell : I → Matrix X X Real)
    (hcell : ∀ i j,
      (cell i).hadamard (cell j) ∈
        Submodule.span Real (Set.range cell)) :
    IsHadamardClosed (Submodule.span Real (Set.range cell)) := by
  apply isHadamardClosed_span_of_generators (Set.range cell)
  rintro _ ⟨i, rfl⟩ _ ⟨j, rfl⟩
  exact hcell i j

/-- In particular, an orthogonal idempotent cell family spans a
Hadamard-closed space. -/
theorem isHadamardClosed_span_orthogonalCells
    {I : Type*} [DecidableEq I]
    (cell : I → Matrix X X Real)
    (hcell : ∀ i j,
      (cell i).hadamard (cell j) = if i = j then cell i else 0) :
    IsHadamardClosed (Submodule.span Real (Set.range cell)) := by
  apply isHadamardClosed_span_range cell
  intro i j
  rw [hcell]
  by_cases hij : i = j
  · rw [if_pos hij]
    exact Submodule.subset_span ⟨i, rfl⟩
  · rw [if_neg hij]
    exact Submodule.zero_mem _

/-- Entrywise-disjoint `0`--`1` matrices satisfy the orthogonal-cell
Hadamard formula. -/
theorem hadamard_eq_ite_of_disjoint_zeroOne
    {I : Type*} [DecidableEq I]
    (cell : I → Matrix X X Real)
    (hzeroOne : ∀ i x y, cell i x y = 0 ∨ cell i x y = 1)
    (hdisjoint : ∀ {i j}, i ≠ j → ∀ x y,
      cell i x y = 0 ∨ cell j x y = 0)
    (i j : I) :
    (cell i).hadamard (cell j) = if i = j then cell i else 0 := by
  ext x y
  by_cases hij : i = j
  · subst j
    rw [if_pos rfl]
    rcases hzeroOne i x y with hzero | hone
    · simp [Matrix.hadamard_apply, hzero]
    · simp [Matrix.hadamard_apply, hone]
  · rw [if_neg hij]
    rcases hdisjoint hij x y with hzero | hzero <;>
      simp [Matrix.hadamard_apply, hzero]

/-- Pairwise-disjoint `0`--`1` cells therefore span a Hadamard-closed
matrix space. -/
theorem isHadamardClosed_span_disjointZeroOne
    {I : Type*}
    (cell : I → Matrix X X Real)
    (hzeroOne : ∀ i x y, cell i x y = 0 ∨ cell i x y = 1)
    (hdisjoint : ∀ {i j}, i ≠ j → ∀ x y,
      cell i x y = 0 ∨ cell j x y = 0) :
    IsHadamardClosed (Submodule.span Real (Set.range cell)) := by
  classical
  exact isHadamardClosed_span_orthogonalCells cell
    (hadamard_eq_ite_of_disjoint_zeroOne cell hzeroOne hdisjoint)

end ILGProof.Matrix
