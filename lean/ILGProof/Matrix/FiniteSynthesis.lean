import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Finsupp.LinearCombination
import Mathlib.LinearAlgebra.Isomorphisms
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.StdBasis

/-!
# Transport of finite matrix syntheses

This file isolates the kernel/range construction used to transport a finite
family of matrices.  If two matrix families have the same Frobenius Gram
matrix, their coefficient-synthesis maps have the same kernel.  The first
isomorphism theorem then gives a canonical linear equivalence between their
ranges, independent of any choice of bases or representatives.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

open scoped BigOperators

variable {I X Y : Type*}
variable [Fintype I] [Fintype X] [Fintype Y]

/-- The linear map which sends a coefficient function to the corresponding
finite linear combination of a matrix family. -/
def finiteSynthesis (eval : I → Matrix X X Real) :
    (I → Real) →ₗ[Real] Matrix X X Real :=
  Fintype.linearCombination Real eval

omit [Fintype X] in
@[simp]
theorem finiteSynthesis_apply (eval : I → Matrix X X Real)
    (a : I → Real) :
    finiteSynthesis eval a = ∑ i, a i • eval i :=
  rfl

omit [Fintype X] in
@[simp]
theorem finiteSynthesis_single [DecidableEq I]
    (eval : I → Matrix X X Real) (i : I) :
    finiteSynthesis eval (Pi.single i 1) = eval i := by
  simp [finiteSynthesis]

/-- The matrix subspace synthesized by a finite family. -/
abbrev finiteSynthesisRange (eval : I → Matrix X X Real) :
    Submodule Real (Matrix X X Real) :=
  LinearMap.range (finiteSynthesis eval)

/-- A synthesized combination, bundled as an element of the synthesis
range. -/
def synthesizedElement (eval : I → Matrix X X Real) (a : I → Real) :
    finiteSynthesisRange eval :=
  ⟨finiteSynthesis eval a, ⟨a, rfl⟩⟩

omit [Fintype X] in
@[simp]
theorem synthesizedElement_coe (eval : I → Matrix X X Real)
    (a : I → Real) :
    (synthesizedElement eval a : Matrix X X Real) = finiteSynthesis eval a :=
  rfl

/-- An atom of the family, bundled as an element of the synthesis range. -/
noncomputable def atomElement (eval : I → Matrix X X Real) (i : I) :
    finiteSynthesisRange eval := by
  classical
  exact synthesizedElement eval (Pi.single i 1)

omit [Fintype X] in
@[simp]
theorem atomElement_coe (eval : I → Matrix X X Real) (i : I) :
    (atomElement eval i : Matrix X X Real) = eval i := by
  classical
  simp [atomElement]

/-- The real Frobenius product, written in the trace form used in the paper. -/
def frobeniusProduct (A B : Matrix X X Real) : Real :=
  Matrix.trace (Matrix.transpose A * B)

/-- The Frobenius product as a bilinear map. -/
def frobeniusBilinear (X : Type*) [Fintype X] :
    Matrix X X Real →ₗ[Real] Matrix X X Real →ₗ[Real] Real where
  toFun A :=
    { toFun := fun B => frobeniusProduct A B
      map_add' := by
        intro B C
        simp [frobeniusProduct, Matrix.mul_add]
      map_smul' := by
        intro r B
        simp [frobeniusProduct, Matrix.mul_smul] }
  map_add' := by
    intro A B
    apply LinearMap.ext
    intro C
    simp [frobeniusProduct, Matrix.transpose_add, Matrix.add_mul]
  map_smul' := by
    intro r A
    apply LinearMap.ext
    intro B
    simp [frobeniusProduct, Matrix.transpose_smul, Matrix.smul_mul]

@[simp]
theorem frobeniusBilinear_apply (A B : Matrix X X Real) :
    frobeniusBilinear X A B = frobeniusProduct A B :=
  rfl

/-- Pull the Frobenius product back along a finite synthesis map. -/
def finiteSynthesisGram (eval : I → Matrix X X Real) :
    (I → Real) →ₗ[Real] (I → Real) →ₗ[Real] Real :=
  (frobeniusBilinear X).compl₁₂ (finiteSynthesis eval) (finiteSynthesis eval)

@[simp]
theorem finiteSynthesisGram_apply (eval : I → Matrix X X Real)
    (a b : I → Real) :
    finiteSynthesisGram eval a b =
      frobeniusProduct (finiteSynthesis eval a) (finiteSynthesis eval b) :=
  rfl

/-- Equality of the Frobenius products of all pairs of atoms extends to all
synthesized linear combinations. -/
theorem finiteSynthesisGram_eq_of_pairwise
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    finiteSynthesisGram evalX = finiteSynthesisGram evalY := by
  classical
  apply (Pi.basisFun Real I).ext
  intro i
  apply (Pi.basisFun Real I).ext
  intro j
  simpa using hGram i j

/-- The Frobenius square vanishes exactly for the zero matrix. -/
theorem frobeniusProduct_self_eq_zero_iff (A : Matrix X X Real) :
    frobeniusProduct A A = 0 ↔ A = 0 := by
  simp only [frobeniusProduct, Matrix.trace, Matrix.diag,
    Matrix.mul_apply, Matrix.transpose_apply]
  constructor
  · intro h
    ext y x
    have hColumns : (fun x => ∑ z, A z x * A z x) = 0 :=
      (Fintype.sum_eq_zero_iff_of_nonneg
        (fun x => Fintype.sum_nonneg fun z => mul_self_nonneg (A z x))).mp h
    have hColumn : ∑ z, A z x * A z x = 0 :=
      congrFun hColumns x
    have hEntries : (fun z => A z x * A z x) = 0 :=
      (Fintype.sum_eq_zero_iff_of_nonneg
        (fun z => mul_self_nonneg (A z x))).mp hColumn
    have hEntry : A y x * A y x = 0 := congrFun hEntries y
    exact mul_self_eq_zero.mp hEntry
  · rintro rfl
    simp

/-- Equal atom Gram matrices imply equal synthesis kernels. -/
theorem finiteSynthesis_ker_eq_of_pairwise
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    LinearMap.ker (finiteSynthesis evalX) =
      LinearMap.ker (finiteSynthesis evalY) := by
  have hAll := finiteSynthesisGram_eq_of_pairwise evalX evalY hGram
  ext a
  simp only [LinearMap.mem_ker]
  constructor
  · intro ha
    apply (frobeniusProduct_self_eq_zero_iff
      (finiteSynthesis evalY a)).mp
    rw [← finiteSynthesisGram_apply]
    rw [← hAll]
    simp [frobeniusProduct, ha]
  · intro ha
    apply (frobeniusProduct_self_eq_zero_iff
      (finiteSynthesis evalX a)).mp
    rw [← finiteSynthesisGram_apply]
    rw [hAll]
    simp [frobeniusProduct, ha]

/-- The canonical equivalence between two synthesis ranges with equal atom
Gram matrices.  It is the quotient-by-the-common-kernel equivalence followed
by the two first-isomorphism-theorem equivalences. -/
noncomputable def finiteSynthesisRangeEquiv
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    finiteSynthesisRange evalX ≃ₗ[Real] finiteSynthesisRange evalY :=
  (finiteSynthesis evalX).quotKerEquivRange.symm |>.trans
    ((LinearMap.ker (finiteSynthesis evalX)).quotEquivOfEq
      (LinearMap.ker (finiteSynthesis evalY))
      (finiteSynthesis_ker_eq_of_pairwise evalX evalY hGram)) |>.trans
    (finiteSynthesis evalY).quotKerEquivRange

/-- The canonical range equivalence transports every synthesized
combination with its coefficient function unchanged. -/
@[simp]
theorem finiteSynthesisRangeEquiv_synthesizedElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) (a : I → Real) :
    finiteSynthesisRangeEquiv evalX evalY hGram
        (synthesizedElement evalX a) =
      synthesizedElement evalY a := by
  unfold finiteSynthesisRangeEquiv synthesizedElement
  simp only [LinearEquiv.trans_apply]
  apply Subtype.ext
  rw [LinearMap.quotKerEquivRange_symm_apply_image]
  rw [Submodule.mkQ_apply]
  rw [Submodule.quotEquivOfEq_mk]
  rfl

/-- In particular, the canonical range equivalence maps every atom of the
first family to the corresponding atom of the second family. -/
@[simp]
theorem finiteSynthesisRangeEquiv_atomElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) (i : I) :
    finiteSynthesisRangeEquiv evalX evalY hGram (atomElement evalX i) =
      atomElement evalY i := by
  classical
  change finiteSynthesisRangeEquiv evalX evalY hGram
      (synthesizedElement evalX (Pi.single i 1)) =
    synthesizedElement evalY (Pi.single i 1)
  exact finiteSynthesisRangeEquiv_synthesizedElement evalX evalY hGram
    (Pi.single i 1)

end ILGProof.Matrix
