import ILGProof.Matrix.DiagonalInterpolation
import Mathlib.Algebra.Algebra.Operations

/-!
# Common ordinary interpolation on two matrix diagonals

This file evaluates one and the same ordinary Lagrange polynomial on
matrices of possibly different finite sizes.  A common finite set `S`
contains the diagonal spectra on both sides.  Removing the selected value
`a` from `S` gives a coefficient list independent of either matrix, so any
unital multiplicative linear transport carries the resulting expression to
the corresponding expression on the other side.

The construction is deliberately based only on addition, scalar
multiplication, the identity, and ordinary multiplication.  In particular,
it is available before Hadamard closure has been established.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

open scoped BigOperators

variable {A B X Y : Type*}

/-! ## A common polynomial in an arbitrary real algebra -/

/-- The common list of interpolation nodes other than the selected value.

The deterministic `Finset.toList` order makes this definition meaningful in
a noncommutative algebra.  For the diagonal matrix applications below all
factors commute, so the order has no mathematical significance. -/
noncomputable def commonOtherValues (S : Finset Real) (a : Real) : List Real :=
  (S.erase a).toList

theorem mem_commonOtherValues_iff (S : Finset Real) (a b : Real) :
    b ∈ commonOtherValues S a ↔ b ∈ S ∧ b ≠ a := by
  classical
  simp [commonOtherValues, and_comm]

/-- One factor of the ordinary Lagrange polynomial with common node set
`S`. -/
noncomputable def commonLagrangeFactor
    [Ring A] [Algebra Real A] (M : A) (a b : Real) : A :=
  (a - b)⁻¹ • (M - b • (1 : A))

/-- The ordinary Lagrange polynomial selecting `a`, evaluated at `M` with
the common finite node set `S`. -/
noncomputable def commonLagrangeLevelPolynomial
    [Ring A] [Algebra Real A] (S : Finset Real) (M : A) (a : Real) : A :=
  ((commonOtherValues S a).map (commonLagrangeFactor M a)).prod

private theorem list_prod_mem_of_one_mem_of_mul_mem
    [Ring A] [Algebra Real A]
    (W : Submodule Real A)
    (hOne : (1 : A) ∈ W)
    (hMul : ∀ {P Q : A}, P ∈ W → Q ∈ W → P * Q ∈ W)
    (l : List A) (hl : ∀ P ∈ l, P ∈ W) :
    l.prod ∈ W := by
  induction l with
  | nil => simpa using hOne
  | cons P l ih =>
      rw [List.prod_cons]
      exact hMul (hl P (List.mem_cons_self))
        (ih fun Q hQ => hl Q (List.mem_cons_of_mem P hQ))

/-- The common polynomial belongs to every real submodule containing `1`
and `M` and closed under ordinary multiplication. -/
theorem commonLagrangeLevelPolynomial_mem
    [Ring A] [Algebra Real A]
    (W : Submodule Real A)
    (hOne : (1 : A) ∈ W)
    (hMul : ∀ {P Q : A}, P ∈ W → Q ∈ W → P * Q ∈ W)
    (S : Finset Real) {M : A} (hM : M ∈ W) (a : Real) :
    commonLagrangeLevelPolynomial S M a ∈ W := by
  classical
  apply list_prod_mem_of_one_mem_of_mul_mem W hOne hMul
  intro P hP
  obtain ⟨b, _, rfl⟩ := List.mem_map.mp hP
  exact W.smul_mem (a - b)⁻¹
    (W.sub_mem hM (W.smul_mem b hOne))

private theorem map_list_prod
    [Ring A] [Ring B] [Algebra Real A] [Algebra Real B]
    (f : A →ₗ[Real] B) (hOne : f 1 = 1)
    (hMul : ∀ P Q : A, f (P * Q) = f P * f Q)
    (l : List A) :
    f l.prod = (l.map f).prod := by
  induction l with
  | nil => simpa using hOne
  | cons P l ih =>
      simp only [List.prod_cons, List.map_cons]
      rw [hMul, ih]

/-- A unital multiplicative real-linear map transports the common
polynomial.  The source and target may be arbitrary real algebras. -/
theorem LinearMap.map_commonLagrangeLevelPolynomial
    [Ring A] [Ring B] [Algebra Real A] [Algebra Real B]
    (f : A →ₗ[Real] B) (hOne : f 1 = 1)
    (hMul : ∀ P Q : A, f (P * Q) = f P * f Q)
    (S : Finset Real) {M : A} {N : B} (hMN : f M = N) (a : Real) :
    f (commonLagrangeLevelPolynomial S M a) =
      commonLagrangeLevelPolynomial S N a := by
  classical
  unfold commonLagrangeLevelPolynomial
  rw [map_list_prod f hOne hMul]
  congr 1
  simp only [List.map_map]
  apply List.map_congr_left
  intro b _
  simp only [Function.comp_apply, commonLagrangeFactor]
  rw [map_smul, map_sub, hMN, map_smul, hOne]

/-- The algebra-homomorphism form of common-polynomial compatibility. -/
@[simp]
theorem AlgHom.map_commonLagrangeLevelPolynomial
    [Ring A] [Ring B] [Algebra Real A] [Algebra Real B]
    (f : A →ₐ[Real] B) (S : Finset Real) (M : A) (a : Real) :
    f (commonLagrangeLevelPolynomial S M a) =
      commonLagrangeLevelPolynomial S (f M) a := by
  exact LinearMap.map_commonLagrangeLevelPolynomial
    f.toLinearMap f.map_one (fun P Q => f.map_mul P Q) S rfl a

/-! ## Exact diagonal selectors -/

variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]

/-- Matrix-specialized notation for the common ordinary polynomial. -/
noncomputable def commonDiagonalLagrangeLevelMatrix
    (S : Finset Real) (M : Matrix X X Real) (a : Real) :
    Matrix X X Real :=
  commonLagrangeLevelPolynomial S M a

private theorem list_prod_diagonal
    {I : Type*} (l : List I) (g : I → X → Real) :
    (l.map fun i => Matrix.diagonal (g i)).prod =
      Matrix.diagonal fun x => (l.map fun i => g i x).prod := by
  induction l with
  | nil => simp
  | cons i l ih =>
      simp [ih, Matrix.diagonal_mul_diagonal]

omit [Fintype X] [DecidableEq X] in
private theorem common_diagonal_lagrange_scalar_product
    (S : Finset Real) (M : Matrix X X Real)
    (hSpectrum : ∀ x, M x x ∈ S) (a : Real) (x : X) :
    ((commonOtherValues S a).map
        fun b => (a - b)⁻¹ * (M x x - b)).prod =
      if M x x = a then 1 else 0 := by
  classical
  by_cases hxa : M x x = a
  · rw [if_pos hxa]
    apply List.prod_eq_one
    intro r hr
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hr
    have hba : b ≠ a := (mem_commonOtherValues_iff S a b).mp hb |>.2
    rw [hxa]
    simp [sub_ne_zero.mpr hba.symm]
  · rw [if_neg hxa]
    apply List.prod_eq_zero
    apply List.mem_map.mpr
    refine ⟨M x x, ?_, by simp⟩
    exact (mem_commonOtherValues_iff S a (M x x)).mpr
      ⟨hSpectrum x, hxa⟩

/-- If `S` contains the diagonal spectrum of a diagonal matrix, the common
ordinary polynomial is exactly its diagonal `a`-indicator. -/
theorem commonDiagonalLagrangeLevelMatrix_eq_indicator
    (S : Finset Real) {M : Matrix X X Real} (hDiag : M.IsDiag)
    (hSpectrum : ∀ x, M x x ∈ S) (a : Real) :
    commonDiagonalLagrangeLevelMatrix S M a =
      diagonalLevelIndicator M a := by
  classical
  unfold commonDiagonalLagrangeLevelMatrix commonLagrangeLevelPolynomial
  have hmap :
      (commonOtherValues S a).map (commonLagrangeFactor M a) =
        (commonOtherValues S a).map
          (fun b => Matrix.diagonal fun x =>
            (a - b)⁻¹ * (M x x - b)) := by
    apply List.map_congr_left
    intro b _
    exact diagonalLagrangeFactor_eq_diagonal hDiag a b
  rw [hmap, list_prod_diagonal]
  ext x y
  by_cases hxy : x = y
  · subst y
    simp only [Matrix.diagonal_apply_eq]
    rw [common_diagonal_lagrange_scalar_product S M hSpectrum a x]
    exact (diagonalLevelIndicator_apply_same M a x).symm
  · rw [Matrix.diagonal_apply_ne _ hxy,
      diagonalLevelIndicator_apply_of_ne M a hxy]

/-- One common node set yields the exact matching level indicators on two
diagonal matrices of possibly different sizes. -/
theorem commonDiagonalLagrangeLevelMatrix_eq_indicators
    (S : Finset Real)
    {M : Matrix X X Real} {N : Matrix Y Y Real}
    (hM : M.IsDiag) (hN : N.IsDiag)
    (hSpectrumM : ∀ x, M x x ∈ S)
    (hSpectrumN : ∀ y, N y y ∈ S) (a : Real) :
    commonDiagonalLagrangeLevelMatrix S M a =
        diagonalLevelIndicator M a ∧
      commonDiagonalLagrangeLevelMatrix S N a =
        diagonalLevelIndicator N a :=
  ⟨commonDiagonalLagrangeLevelMatrix_eq_indicator
      S hM hSpectrumM a,
    commonDiagonalLagrangeLevelMatrix_eq_indicator
      S hN hSpectrumN a⟩

/-- Matrix-specialized membership in a unital, multiplication-closed real
submodule. -/
theorem commonDiagonalLagrangeLevelMatrix_mem
    (W : Submodule Real (Matrix X X Real))
    (hOne : (1 : Matrix X X Real) ∈ W)
    (hMul : ∀ {P Q : Matrix X X Real}, P ∈ W → Q ∈ W → P * Q ∈ W)
    (S : Finset Real) {M : Matrix X X Real} (hM : M ∈ W) (a : Real) :
    commonDiagonalLagrangeLevelMatrix S M a ∈ W :=
  commonLagrangeLevelPolynomial_mem W hOne hMul S hM a

/-- Consequently, every exact common-spectrum diagonal level indicator
belongs to the same unital multiplication-closed submodule. -/
theorem commonDiagonalLevelIndicator_mem
    (W : Submodule Real (Matrix X X Real))
    (hOne : (1 : Matrix X X Real) ∈ W)
    (hMul : ∀ {P Q : Matrix X X Real}, P ∈ W → Q ∈ W → P * Q ∈ W)
    (S : Finset Real) {M : Matrix X X Real} (hM : M ∈ W)
    (hDiag : M.IsDiag) (hSpectrum : ∀ x, M x x ∈ S) (a : Real) :
    diagonalLevelIndicator M a ∈ W := by
  rw [← commonDiagonalLagrangeLevelMatrix_eq_indicator
    S hDiag hSpectrum a]
  exact commonDiagonalLagrangeLevelMatrix_mem W hOne hMul S hM a

/-- Raw matrix form of compatibility under a unital multiplicative linear
map sending `M` to `N`. -/
theorem LinearMap.map_commonDiagonalLagrangeLevelMatrix
    (f : Matrix X X Real →ₗ[Real] Matrix Y Y Real)
    (hOne : f 1 = 1)
    (hMul : ∀ P Q, f (P * Q) = f P * f Q)
    (S : Finset Real) {M : Matrix X X Real} {N : Matrix Y Y Real}
    (hMN : f M = N) (a : Real) :
    f (commonDiagonalLagrangeLevelMatrix S M a) =
      commonDiagonalLagrangeLevelMatrix S N a :=
  LinearMap.map_commonLagrangeLevelPolynomial f hOne hMul S hMN a

/-- Combining transport with exactness shows that a unital multiplicative
linear map carries matching diagonal level indicators to one another. -/
theorem LinearMap.map_diagonalLevelIndicator_of_commonSpectrum
    (f : Matrix X X Real →ₗ[Real] Matrix Y Y Real)
    (hOne : f 1 = 1)
    (hMul : ∀ P Q, f (P * Q) = f P * f Q)
    (S : Finset Real) {M : Matrix X X Real} {N : Matrix Y Y Real}
    (hMN : f M = N) (hDiagM : M.IsDiag) (hDiagN : N.IsDiag)
    (hSpectrumM : ∀ x, M x x ∈ S)
    (hSpectrumN : ∀ y, N y y ∈ S) (a : Real) :
    f (diagonalLevelIndicator M a) = diagonalLevelIndicator N a := by
  rw [← commonDiagonalLagrangeLevelMatrix_eq_indicator
      S hDiagM hSpectrumM a,
    LinearMap.map_commonDiagonalLagrangeLevelMatrix
      f hOne hMul S hMN a,
    commonDiagonalLagrangeLevelMatrix_eq_indicator
      S hDiagN hSpectrumN a]

end ILGProof.Matrix
