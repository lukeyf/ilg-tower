import ILGProof.BackwardTransfer.ProfileOrientedRootSpace

/-!
# Coordinate-diagonal extraction on root matrices

This file isolates the linear bookkeeping behind the diagonal-extraction
lemma.  The substantive
local task is to prove closure for each root atom; once that is available,
the result for the whole root space follows formally by span induction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

universe uV uE uP uI

variable {Vertex : Type uV} {Edge : Type uE}
variable {Profile : Type uP} {IncidenceLabel : Type uI}
variable [Fintype Vertex] [Fintype Edge] [Fintype Profile]
variable [DecidableEq Vertex] [DecidableEq Edge] [DecidableEq Profile]

/-- Keep only the coordinate diagonal of a square matrix. -/
def coordinateDiagonal (M : Matrix Vertex Vertex Real) :
    Matrix Vertex Vertex Real :=
  Matrix.diagonal fun u => M u u

@[simp]
theorem coordinateDiagonal_apply_same
    (M : Matrix Vertex Vertex Real) (u : Vertex) :
    coordinateDiagonal M u u = M u u := by
  simp [coordinateDiagonal]

theorem coordinateDiagonal_apply_of_ne
    (M : Matrix Vertex Vertex Real) {u v : Vertex} (huv : u ≠ v) :
    coordinateDiagonal M u v = 0 := by
  simp [coordinateDiagonal, Matrix.diagonal_apply_ne _ huv]

@[simp]
theorem coordinateDiagonal_zero :
    coordinateDiagonal (0 : Matrix Vertex Vertex Real) = 0 := by
  ext u v
  by_cases huv : u = v
  · subst v
    simp
  · rw [coordinateDiagonal_apply_of_ne _ huv]
    rfl

@[simp]
theorem coordinateDiagonal_add
    (A B : Matrix Vertex Vertex Real) :
    coordinateDiagonal (A + B) =
      coordinateDiagonal A + coordinateDiagonal B := by
  ext u v
  by_cases huv : u = v
  · subst v
    simp
  · simp [coordinateDiagonal, Matrix.diagonal_apply_ne _ huv]

@[simp]
theorem coordinateDiagonal_smul
    (r : Real) (A : Matrix Vertex Vertex Real) :
    coordinateDiagonal (r • A) = r • coordinateDiagonal A := by
  ext u v
  by_cases huv : u = v
  · subst v
    simp
  · simp [coordinateDiagonal, Matrix.diagonal_apply_ne _ huv]

/-- Diagonal extraction as a real-linear map. -/
def coordinateDiagonalLinearMap :
    Matrix Vertex Vertex Real →ₗ[Real] Matrix Vertex Vertex Real where
  toFun := coordinateDiagonal
  map_add' := coordinateDiagonal_add
  map_smul' := coordinateDiagonal_smul

namespace ProfileOrientedRootFrame

variable (F : ProfileOrientedRootFrame
  Vertex Edge Profile IncidenceLabel)

/-- To prove diagonal closure of the root space, it suffices to prove it on
the projector and normal-atom generators. -/
theorem coordinateDiagonal_mem_rootSpace_of_atoms
    (hProjector : ∀ C : Profile,
      coordinateDiagonal (F.projectorAtom C) ∈ F.rootSpace)
    (hNormal : ∀ (C D : Profile) (S T : IncidenceLabel)
      (M : F.lineAlgebra),
      coordinateDiagonal (F.normalAtom C D S T M) ∈ F.rootSpace)
    {Z : Matrix Vertex Vertex Real} (hZ : Z ∈ F.rootSpace) :
    coordinateDiagonal Z ∈ F.rootSpace := by
  induction hZ using Submodule.span_induction with
  | mem Z hAtom =>
      rcases hAtom with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
      · exact hProjector C
      · exact hNormal C D S T M
  | zero =>
      rw [coordinateDiagonal_zero]
      exact F.rootSpace.zero_mem
  | add A B _ _ hA hB =>
      rw [coordinateDiagonal_add]
      exact F.rootSpace.add_mem hA hB
  | smul r A _ hA =>
      rw [coordinateDiagonal_smul]
      exact F.rootSpace.smul_mem r hA

/-- Projector atoms are already diagonal. -/
theorem coordinateDiagonal_projectorAtom
    (hProjectorDiag : ∀ (C : Profile) {u v : Vertex},
      u ≠ v → F.projector C u v = 0)
    (C : Profile) :
    coordinateDiagonal (F.projectorAtom C) = F.projectorAtom C := by
  unfold ProfileOrientedRootFrame.projectorAtom
  ext u v
  by_cases huv : u = v
  · subst v
    simp
  · rw [coordinateDiagonal_apply_of_ne _ huv,
      hProjectorDiag C huv]

end ProfileOrientedRootFrame

end ILGProof.BackwardTransfer
