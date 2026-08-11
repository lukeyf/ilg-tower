import ILGProof.Matrix.FiniteSynthesisAlgebra
import Mathlib.Algebra.Algebra.Subalgebra.Basic

/-!
# Generic profile-oriented root spaces

This file isolates the ordinary-algebra part of Appendix A.3 from
the graph-specific recovery argument.  A frame consists of

* a complete family of pairwise orthogonal profile projectors on a vertex
  space;
* a synchronized family of vertex--edge incidence matrices;
* a transpose-closed algebra of edge--edge matrices.

The only interaction hypothesis is mixed-Gram closure:

`Sᵀ P_C T` belongs to the edge algebra.

From it we define the projector and normal atoms used by the recovered root
space, prove their span is a unital transpose-closed matrix algebra, prove
the normal-atom product formula, and derive the root-to-line compression
statement.

The paired `MixedGramTransportHypothesis` records the additional equality
needed later to synchronize two such constructions.  The present file does
not assert that the atomwise transport prescription is well defined; that
step additionally needs the trace/Frobenius argument implemented by the
finite-synthesis infrastructure.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe uV uE uP uI uW uF

variable {Vertex : Type uV} {Edge : Type uE}
variable {Profile : Type uP} {IncidenceLabel : Type uI}
variable [Fintype Vertex] [Fintype Edge] [Fintype Profile]
variable [DecidableEq Vertex] [DecidableEq Edge] [DecidableEq Profile]

/-- The profile projectors, incidence matrices, and edge algebra used in
the generic recovered-root-space construction. -/
structure ProfileOrientedRootFrame
    (Vertex : Type uV) (Edge : Type uE)
    (Profile : Type uP) (IncidenceLabel : Type uI)
    [Fintype Vertex] [Fintype Edge] [Fintype Profile]
    [DecidableEq Vertex] [DecidableEq Edge] [DecidableEq Profile] where
  projector : Profile → Matrix Vertex Vertex Real
  incidence : IncidenceLabel → Matrix Vertex Edge Real
  lineAlgebra : Subalgebra Real (Matrix Edge Edge Real)
  projector_transpose : ∀ C,
    Matrix.transpose (projector C) = projector C
  projector_mul : ∀ C D,
    projector C * projector D = if C = D then projector C else 0
  projector_sum : (∑ C, projector C) = 1
  line_transpose_mem : ∀ M : lineAlgebra,
    Matrix.transpose (M : Matrix Edge Edge Real) ∈ lineAlgebra

namespace ProfileOrientedRootFrame

variable (F : ProfileOrientedRootFrame
  Vertex Edge Profile IncidenceLabel)

/-- The sole one-root interaction hypothesis: every profile-blocked mixed
Gram belongs to the line-side algebra. -/
def MixedGramClosureHypothesis : Prop :=
  ∀ S T : IncidenceLabel, ∀ C : Profile,
    Matrix.transpose (F.incidence S) * F.projector C * F.incidence T ∈
      F.lineAlgebra

/-- A mixed Gram bundled as an element of the line algebra. -/
def mixedGramElement
    (hMixed : F.MixedGramClosureHypothesis)
    (S T : IncidenceLabel) (C : Profile) : F.lineAlgebra :=
  ⟨Matrix.transpose (F.incidence S) * F.projector C * F.incidence T,
    hMixed S T C⟩

@[simp]
theorem mixedGramElement_coe
    (hMixed : F.MixedGramClosureHypothesis)
    (S T : IncidenceLabel) (C : Profile) :
    (F.mixedGramElement hMixed S T C : Matrix Edge Edge Real) =
      Matrix.transpose (F.incidence S) * F.projector C * F.incidence T :=
  rfl

/-- A profile projector, called a projector atom in the root-space construction. -/
def projectorAtom (C : Profile) : Matrix Vertex Vertex Real :=
  F.projector C

/-- A profile-blocked incidence sandwich, called a normal atom in the
root-space construction. -/
def normalAtom
    (C D : Profile) (S T : IncidenceLabel)
    (M : F.lineAlgebra) : Matrix Vertex Vertex Real :=
  F.projector C * F.incidence S * (M : Matrix Edge Edge Real) *
    Matrix.transpose (F.incidence T) * F.projector D

/-- The generating set for the recovered root space. -/
def IsRootAtom (Z : Matrix Vertex Vertex Real) : Prop :=
  (∃ C : Profile, Z = F.projectorAtom C) ∨
    ∃ C D : Profile, ∃ S T : IncidenceLabel, ∃ M : F.lineAlgebra,
      Z = F.normalAtom C D S T M

/-- The recovered root-side vector space `W`. -/
def rootSpace : Submodule Real (Matrix Vertex Vertex Real) :=
  Submodule.span Real {Z | F.IsRootAtom Z}

theorem projectorAtom_mem_rootSpace (C : Profile) :
    F.projectorAtom C ∈ F.rootSpace :=
  Submodule.subset_span (Or.inl ⟨C, rfl⟩)

theorem normalAtom_mem_rootSpace
    (C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    F.normalAtom C D S T M ∈ F.rootSpace :=
  Submodule.subset_span (Or.inr ⟨C, D, S, T, M, rfl⟩)

/-! ## Exact atom identities -/

@[simp]
theorem transpose_projectorAtom (C : Profile) :
    Matrix.transpose (F.projectorAtom C) = F.projectorAtom C :=
  F.projector_transpose C

/-- The transpose of a normal atom is the oppositely blocked normal atom
with the incidence labels exchanged and the line element transposed. -/
theorem transpose_normalAtom
    (C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    Matrix.transpose (F.normalAtom C D S T M) =
      F.normalAtom D C T S
        ⟨Matrix.transpose (M : Matrix Edge Edge Real),
          F.line_transpose_mem M⟩ := by
  simp only [normalAtom, Matrix.transpose_mul, Matrix.transpose_transpose,
    F.projector_transpose, Matrix.mul_assoc]

/-- Left multiplication by a projector either selects the matching outer
block or annihilates the normal atom. -/
theorem projectorAtom_mul_normalAtom
    (A C D : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    F.projectorAtom A * F.normalAtom C D S T M =
      if A = C then F.normalAtom C D S T M else 0 := by
  by_cases hAC : A = C
  · rw [if_pos hAC]
    have hprojector : F.projector A * F.projector C = F.projector C := by
      simpa only [hAC, if_pos] using F.projector_mul A C
    have hcollapse (X : Matrix Vertex Vertex Real) :
        F.projector A * (F.projector C * X) = F.projector C * X := by
      rw [← Matrix.mul_assoc, hprojector]
    unfold projectorAtom normalAtom
    simp only [Matrix.mul_assoc]
    rw [hcollapse]
  · rw [if_neg hAC]
    have hprojector : F.projector A * F.projector C = 0 := by
      simpa only [if_neg hAC] using F.projector_mul A C
    have hcollapse (X : Matrix Vertex Vertex Real) :
        F.projector A * (F.projector C * X) = 0 := by
      rw [← Matrix.mul_assoc, hprojector, Matrix.zero_mul]
    unfold projectorAtom normalAtom
    simp only [Matrix.mul_assoc]
    rw [hcollapse]

/-- Right multiplication by a projector either selects the matching outer
block or annihilates the normal atom. -/
theorem normalAtom_mul_projectorAtom
    (C D A : Profile) (S T : IncidenceLabel) (M : F.lineAlgebra) :
    F.normalAtom C D S T M * F.projectorAtom A =
      if D = A then F.normalAtom C D S T M else 0 := by
  by_cases hDA : D = A
  · rw [if_pos hDA]
    have hprojector : F.projector D * F.projector A = F.projector D := by
      simpa only [hDA, if_pos] using F.projector_mul D A
    unfold projectorAtom normalAtom
    simp only [Matrix.mul_assoc]
    rw [hprojector]
  · rw [if_neg hDA]
    have hprojector : F.projector D * F.projector A = 0 := by
      simpa only [if_neg hDA] using F.projector_mul D A
    unfold projectorAtom normalAtom
    simp only [Matrix.mul_assoc]
    rw [hprojector]
    simp

/-- Two normal atoms with the same middle profile
block multiply by inserting the corresponding mixed Gram into the line
element. -/
theorem normalAtom_mul_normalAtom
    (hMixed : F.MixedGramClosureHypothesis)
    (C D K : Profile) (S T U V : IncidenceLabel)
    (M Q : F.lineAlgebra) :
    F.normalAtom C D S T M * F.normalAtom D K U V Q =
      F.normalAtom C K S V
        (M * F.mixedGramElement hMixed T U D * Q) := by
  have hprojector : F.projector D * F.projector D = F.projector D := by
    simpa only [if_pos] using F.projector_mul D D
  have hcollapse (X : Matrix Vertex Vertex Real) :
      F.projector D * (F.projector D * X) = F.projector D * X := by
    rw [← Matrix.mul_assoc, hprojector]
  simp only [normalAtom, mixedGramElement_coe, Subalgebra.coe_mul]
  simp only [Matrix.mul_assoc]
  rw [hcollapse]

/-- Normal atoms with different middle profile blocks have zero product. -/
theorem normalAtom_mul_normalAtom_of_ne
    {C D A K : Profile} (hDA : D ≠ A)
    (S T U V : IncidenceLabel) (M Q : F.lineAlgebra) :
    F.normalAtom C D S T M * F.normalAtom A K U V Q = 0 := by
  have hprojector : F.projector D * F.projector A = 0 := by
    simpa only [if_neg hDA] using F.projector_mul D A
  have hcollapse (X : Matrix Vertex Vertex Real) :
      F.projector D * (F.projector A * X) = 0 := by
    rw [← Matrix.mul_assoc, hprojector, Matrix.zero_mul]
  unfold normalAtom
  simp only [Matrix.mul_assoc]
  rw [hcollapse]
  simp

/-! ## Span closure -/

theorem transpose_rootAtom_mem
    {Z : Matrix Vertex Vertex Real} (hZ : F.IsRootAtom Z) :
    Matrix.transpose Z ∈ F.rootSpace := by
  rcases hZ with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
  · rw [F.transpose_projectorAtom]
    exact F.projectorAtom_mem_rootSpace C
  · rw [F.transpose_normalAtom]
    exact F.normalAtom_mem_rootSpace D C T S _

/-- The root space is closed under matrix transpose. -/
theorem transpose_mem_rootSpace
    {Z : Matrix Vertex Vertex Real} (hZ : Z ∈ F.rootSpace) :
    Matrix.transpose Z ∈ F.rootSpace := by
  induction hZ using Submodule.span_induction with
  | mem Z hZ => exact F.transpose_rootAtom_mem hZ
  | zero => simp
  | add A B _ _ hA hB =>
      rw [Matrix.transpose_add]
      exact F.rootSpace.add_mem hA hB
  | smul r A _ hA =>
      rw [Matrix.transpose_smul]
      exact F.rootSpace.smul_mem r hA

private theorem rootAtom_mul_rootAtom_mem
    (hMixed : F.MixedGramClosureHypothesis)
    {A B : Matrix Vertex Vertex Real}
    (hA : F.IsRootAtom A) (hB : F.IsRootAtom B) :
    A * B ∈ F.rootSpace := by
  rcases hA with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
  · rcases hB with ⟨K, rfl⟩ | ⟨K, L, U, V, Q, rfl⟩
    · rw [projectorAtom, projectorAtom, F.projector_mul]
      by_cases hCK : C = K
      · rw [if_pos hCK]
        exact F.projectorAtom_mem_rootSpace C
      · rw [if_neg hCK]
        exact F.rootSpace.zero_mem
    · rw [F.projectorAtom_mul_normalAtom]
      by_cases hCK : C = K
      · rw [if_pos hCK]
        exact F.normalAtom_mem_rootSpace K L U V Q
      · rw [if_neg hCK]
        exact F.rootSpace.zero_mem
  · rcases hB with ⟨K, rfl⟩ | ⟨K, L, U, V, Q, rfl⟩
    · rw [F.normalAtom_mul_projectorAtom]
      by_cases hDK : D = K
      · rw [if_pos hDK]
        exact F.normalAtom_mem_rootSpace C D S T M
      · rw [if_neg hDK]
        exact F.rootSpace.zero_mem
    · by_cases hDK : D = K
      · subst K
        rw [F.normalAtom_mul_normalAtom hMixed]
        exact F.normalAtom_mem_rootSpace C L S V _
      · rw [F.normalAtom_mul_normalAtom_of_ne hDK]
        exact F.rootSpace.zero_mem

/-- The root space is closed under ordinary matrix multiplication. -/
theorem mul_mem_rootSpace
    (hMixed : F.MixedGramClosureHypothesis)
    {A B : Matrix Vertex Vertex Real}
    (hA : A ∈ F.rootSpace) (hB : B ∈ F.rootSpace) :
    A * B ∈ F.rootSpace := by
  induction hA, hB using Submodule.span_induction₂ with
  | mem_mem A B hA hB => exact F.rootAtom_mul_rootAtom_mem hMixed hA hB
  | zero_left B hB => simp
  | zero_right A hA => simp
  | add_left A B K _ _ _ hAK hBK =>
      rw [Matrix.add_mul]
      exact F.rootSpace.add_mem hAK hBK
  | add_right A B K _ _ _ hAB hAK =>
      rw [Matrix.mul_add]
      exact F.rootSpace.add_mem hAB hAK
  | smul_left r A B _ _ hAB =>
      rw [Matrix.smul_mul]
      exact F.rootSpace.smul_mem r hAB
  | smul_right r A B _ _ hAB =>
      rw [Matrix.mul_smul]
      exact F.rootSpace.smul_mem r hAB

/-- Completeness of the profile projectors puts the identity in the root
space. -/
theorem one_mem_rootSpace :
    (1 : Matrix Vertex Vertex Real) ∈ F.rootSpace := by
  rw [← F.projector_sum]
  exact Submodule.sum_mem F.rootSpace fun C _ =>
    F.projectorAtom_mem_rootSpace C

/-- The unital ordinary matrix algebra underlying the recovered root space. -/
def rootAlgebra
    (hMixed : F.MixedGramClosureHypothesis) :
    Subalgebra Real (Matrix Vertex Vertex Real) :=
  F.rootSpace.toSubalgebra F.one_mem_rootSpace
    (fun _ _ => F.mul_mem_rootSpace hMixed)

@[simp]
theorem mem_rootAlgebra_iff
    (hMixed : F.MixedGramClosureHypothesis)
    (Z : Matrix Vertex Vertex Real) :
    Z ∈ F.rootAlgebra hMixed ↔ Z ∈ F.rootSpace :=
  Iff.rfl

/-- The root algebra remains closed under transpose. -/
theorem transpose_mem_rootAlgebra
    (hMixed : F.MixedGramClosureHypothesis)
    {Z : Matrix Vertex Vertex Real}
    (hZ : Z ∈ F.rootAlgebra hMixed) :
    Matrix.transpose Z ∈ F.rootAlgebra hMixed :=
  F.transpose_mem_rootSpace hZ

/-! ## Root-to-line compression -/

/-- The exact reassociation used when compressing one normal atom. -/
theorem compress_normalAtom_identity
    (U V S T : IncidenceLabel) (C D : Profile)
    (M : F.lineAlgebra) :
    Matrix.transpose (F.incidence U) * F.normalAtom C D S T M *
        F.incidence V =
      (Matrix.transpose (F.incidence U) * F.projector C * F.incidence S) *
        (M : Matrix Edge Edge Real) *
        (Matrix.transpose (F.incidence T) * F.projector D * F.incidence V) := by
  simp only [normalAtom, Matrix.mul_assoc]

private theorem compress_rootAtom_mem
    (hMixed : F.MixedGramClosureHypothesis)
    (U V : IncidenceLabel) {Z : Matrix Vertex Vertex Real}
    (hZ : F.IsRootAtom Z) :
    Matrix.transpose (F.incidence U) * Z * F.incidence V ∈
      F.lineAlgebra := by
  rcases hZ with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
  · exact hMixed U V C
  · rw [F.compress_normalAtom_identity]
    exact F.lineAlgebra.mul_mem
      (F.lineAlgebra.mul_mem (hMixed U S C) M.property)
      (hMixed T V D)

/-- Compressing any root-space element between two
incidence matrices returns an element of the line algebra. -/
theorem compress_mem_lineAlgebra
    (hMixed : F.MixedGramClosureHypothesis)
    (U V : IncidenceLabel) {Z : Matrix Vertex Vertex Real}
    (hZ : Z ∈ F.rootSpace) :
    Matrix.transpose (F.incidence U) * Z * F.incidence V ∈
      F.lineAlgebra := by
  induction hZ using Submodule.span_induction with
  | mem Z hZ => exact F.compress_rootAtom_mem hMixed U V hZ
  | zero => simp
  | add A B _ _ hA hB =>
      rw [Matrix.mul_add, Matrix.add_mul]
      exact F.lineAlgebra.add_mem hA hB
  | smul r A _ hA =>
      rw [Matrix.mul_smul, Matrix.smul_mul]
      exact F.lineAlgebra.smul_mem hA r

theorem compress_rootAlgebra_mem_lineAlgebra
    (hMixed : F.MixedGramClosureHypothesis)
    (U V : IncidenceLabel) {Z : Matrix Vertex Vertex Real}
    (hZ : Z ∈ F.rootAlgebra hMixed) :
    Matrix.transpose (F.incidence U) * Z * F.incidence V ∈
      F.lineAlgebra :=
  F.compress_mem_lineAlgebra hMixed U V hZ

end ProfileOrientedRootFrame

/-! ## Paired mixed-Gram transport interface -/

variable {Vertex₁ : Type uV} {Edge₁ : Type uE}
variable {Vertex₂ : Type uW} {Edge₂ : Type uF}
variable [Fintype Vertex₁] [Fintype Edge₁]
variable [Fintype Vertex₂] [Fintype Edge₂]
variable [DecidableEq Vertex₁] [DecidableEq Edge₁]
variable [DecidableEq Vertex₂] [DecidableEq Edge₂]

/-- The paired hypothesis supplied by the graph-specific mixed-Gram lemma.
It includes one-root closure on both sides and exact transport of each
bundled mixed Gram through the line-algebra equivalence. -/
structure MixedGramTransportHypothesis
    (F₁ : ProfileOrientedRootFrame
      Vertex₁ Edge₁ Profile IncidenceLabel)
    (F₂ : ProfileOrientedRootFrame
      Vertex₂ Edge₂ Profile IncidenceLabel)
    (lineEquiv : F₁.lineAlgebra ≃ₐ[Real] F₂.lineAlgebra) : Prop where
  leftClosure : F₁.MixedGramClosureHypothesis
  rightClosure : F₂.MixedGramClosureHypothesis
  map_mixedGram : ∀ S T : IncidenceLabel, ∀ C : Profile,
    lineEquiv (F₁.mixedGramElement leftClosure S T C) =
      F₂.mixedGramElement rightClosure S T C

end ILGProof.BackwardTransfer
