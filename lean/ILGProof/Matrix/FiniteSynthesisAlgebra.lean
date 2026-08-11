import ILGProof.Matrix.FiniteSynthesis
import Mathlib.Algebra.Algebra.Subalgebra.Basic

/-!
# Synchronized transport of finite matrix algebras

This file upgrades the finite-synthesis range transport to an algebra
transport.  A common coefficient table specifies the identity, transpose,
and every product of two atoms.  If two finite matrix families realize the
same tables and have the same Frobenius Gram matrix, their synthesized
subalgebras are canonically algebra-equivalent.

The coefficient laws are deliberately separated from graph-specific profile
data.  This is the smallest useful interface for the synchronized algebra
step: atom laws extend by linearity and bilinearity to the entire spans.
-/

set_option autoImplicit false

namespace ILGProof.Matrix

open scoped BigOperators

variable {I X Y : Type*}
variable [Fintype I] [Fintype X] [Fintype Y]
variable [DecidableEq X] [DecidableEq Y]

/-- Coefficients of the transpose of an arbitrary synthesized combination,
obtained by extending the atom transpose table linearly. -/
def transposeCoefficients
    (transposeCoeff : I → I → Real) (a : I → Real) : I → Real :=
  ∑ i, a i • transposeCoeff i

/-- Coefficients of the product of two arbitrary synthesized combinations,
obtained by extending the atom product table bilinearly. -/
def productCoefficients
    (productCoeff : I → I → I → Real)
    (a b : I → Real) : I → Real :=
  ∑ i, ∑ j, (a i * b j) • productCoeff i j

/-- A finite matrix family realizes prescribed coefficient formulas for the
identity, atom transposes, and pairwise atom products. -/
structure FiniteSynthesisAlgebraLaws
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real) : Prop where
  synthesis_one : finiteSynthesis eval oneCoeff = 1
  synthesis_transpose : ∀ i,
    finiteSynthesis eval (transposeCoeff i) = Matrix.transpose (eval i)
  synthesis_product : ∀ i j,
    finiteSynthesis eval (productCoeff i j) = eval i * eval j

namespace FiniteSynthesisAlgebraLaws

variable {eval : I → Matrix X X Real}
variable {oneCoeff : I → Real}
variable {transposeCoeff : I → I → Real}
variable {productCoeff : I → I → I → Real}

/-- The atom transpose formulas extend to every coefficient vector. -/
theorem synthesis_transposeCoefficients
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (a : I → Real) :
    finiteSynthesis eval (transposeCoefficients transposeCoeff a) =
      Matrix.transpose (finiteSynthesis eval a) := by
  classical
  simp only [transposeCoefficients, map_sum, map_smul,
    laws.synthesis_transpose, finiteSynthesis_apply,
    Matrix.transpose_sum, Matrix.transpose_smul]

/-- The atom multiplication formulas extend to every pair of coefficient
vectors. -/
theorem synthesis_productCoefficients
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (a b : I → Real) :
    finiteSynthesis eval (productCoefficients productCoeff a b) =
      finiteSynthesis eval a * finiteSynthesis eval b := by
  classical
  simp only [productCoefficients, map_sum, map_smul,
    laws.synthesis_product, finiteSynthesis_apply]
  simp_rw [Matrix.sum_mul, Matrix.mul_sum, Matrix.smul_mul,
    Matrix.mul_smul, smul_smul]

/-- The identity matrix belongs to the synthesized range. -/
theorem one_mem_range
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff) :
    (1 : Matrix X X Real) ∈ finiteSynthesisRange eval := by
  exact ⟨oneCoeff, laws.synthesis_one⟩

/-- The synthesized range is closed under ordinary matrix multiplication. -/
theorem mul_mem_range
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    {A B : Matrix X X Real} (hA : A ∈ finiteSynthesisRange eval)
    (hB : B ∈ finiteSynthesisRange eval) :
    A * B ∈ finiteSynthesisRange eval := by
  obtain ⟨a, rfl⟩ := hA
  obtain ⟨b, rfl⟩ := hB
  exact ⟨productCoefficients productCoeff a b,
    laws.synthesis_productCoefficients a b⟩

/-- The synthesized range is closed under matrix transpose. -/
theorem transpose_mem_range
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    {A : Matrix X X Real} (hA : A ∈ finiteSynthesisRange eval) :
    Matrix.transpose A ∈ finiteSynthesisRange eval := by
  obtain ⟨a, rfl⟩ := hA
  exact ⟨transposeCoefficients transposeCoeff a,
    laws.synthesis_transposeCoefficients a⟩

end FiniteSynthesisAlgebraLaws

/-- The unital matrix subalgebra synthesized by a finite family satisfying
the coefficient laws. -/
def finiteSynthesisSubalgebra
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff) :
    Subalgebra Real (Matrix X X Real) :=
  (finiteSynthesisRange eval).toSubalgebra laws.one_mem_range
    (fun _ _ => laws.mul_mem_range)

@[simp]
theorem finiteSynthesisSubalgebra_mem_iff
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (A : Matrix X X Real) :
    A ∈ finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws ↔
      A ∈ finiteSynthesisRange eval :=
  Iff.rfl

@[simp]
theorem finiteSynthesisSubalgebra_toSubmodule
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff) :
    Subalgebra.toSubmodule
        (finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws) =
      finiteSynthesisRange eval := by
  simp [finiteSynthesisSubalgebra]

/-- Thus the carrier of the synthesized subalgebra is literally the linear
span of the atom family. -/
theorem finiteSynthesisSubalgebra_toSubmodule_eq_span
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff) :
    Subalgebra.toSubmodule
        (finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws) =
      Submodule.span Real (Set.range eval) := by
  rw [finiteSynthesisSubalgebra_toSubmodule]
  change LinearMap.range (Fintype.linearCombination Real eval) =
    Submodule.span Real (Set.range eval)
  exact Fintype.range_linearCombination Real eval

/-- The synthesized subalgebra is closed under matrix transpose. -/
theorem finiteSynthesisSubalgebra_transpose_mem
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    {A : Matrix X X Real}
    (hA : A ∈ finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws) :
    Matrix.transpose A ∈
      finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws :=
  laws.transpose_mem_range hA

/-- A synthesized coefficient vector, bundled in the synthesized
subalgebra. -/
def synthesizedAlgebraElement
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (a : I → Real) :
    finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws :=
  ⟨finiteSynthesis eval a, ⟨a, rfl⟩⟩

@[simp]
theorem synthesizedAlgebraElement_coe
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (a : I → Real) :
    (synthesizedAlgebraElement eval oneCoeff transposeCoeff productCoeff laws a :
      Matrix X X Real) = finiteSynthesis eval a :=
  rfl

/-- The common-kernel linear equivalence, presented on the two synthesized
subalgebra subtypes. -/
noncomputable def finiteSynthesisSubalgebraLinearEquiv
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    finiteSynthesisSubalgebra evalX oneCoeff transposeCoeff productCoeff lawsX
        ≃ₗ[Real]
      finiteSynthesisSubalgebra evalY oneCoeff transposeCoeff productCoeff lawsY :=
  let SX := finiteSynthesisSubalgebra
    evalX oneCoeff transposeCoeff productCoeff lawsX
  let SY := finiteSynthesisSubalgebra
    evalY oneCoeff transposeCoeff productCoeff lawsY
  SX.toSubmoduleEquiv.symm |>.trans
    (LinearEquiv.ofEq _ _
      (finiteSynthesisSubalgebra_toSubmodule
        evalX oneCoeff transposeCoeff productCoeff lawsX)) |>.trans
    (finiteSynthesisRangeEquiv evalX evalY hGram) |>.trans
    (LinearEquiv.ofEq _ _
      (finiteSynthesisSubalgebra_toSubmodule
        evalY oneCoeff transposeCoeff productCoeff lawsY).symm) |>.trans
    SY.toSubmoduleEquiv

/-- The subalgebra linear equivalence retains every coefficient vector. -/
@[simp]
theorem finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (a : I → Real) :
    finiteSynthesisSubalgebraLinearEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
        (synthesizedAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX a) =
      synthesizedAlgebraElement
        evalY oneCoeff transposeCoeff productCoeff lawsY a := by
  apply Subtype.ext
  change ((finiteSynthesisRangeEquiv evalX evalY hGram)
      (synthesizedElement evalX a) : Matrix Y Y Real) =
    finiteSynthesis evalY a
  rw [finiteSynthesisRangeEquiv_synthesizedElement]
  rfl

/-- The synchronized linear equivalence maps the identity to the identity. -/
theorem finiteSynthesisSubalgebraLinearEquiv_map_one
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    finiteSynthesisSubalgebraLinearEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram 1 = 1 := by
  have hOneX :
      (1 : finiteSynthesisSubalgebra
        evalX oneCoeff transposeCoeff productCoeff lawsX) =
        synthesizedAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX oneCoeff := by
    apply Subtype.ext
    exact lawsX.synthesis_one.symm
  rw [hOneX]
  rw [finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement]
  apply Subtype.ext
  exact lawsY.synthesis_one

/-- The synchronized linear equivalence preserves multiplication. -/
theorem finiteSynthesisSubalgebraLinearEquiv_map_mul
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (A B : finiteSynthesisSubalgebra
      evalX oneCoeff transposeCoeff productCoeff lawsX) :
    finiteSynthesisSubalgebraLinearEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram (A * B) =
      finiteSynthesisSubalgebraLinearEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram A *
        finiteSynthesisSubalgebraLinearEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram B := by
  obtain ⟨a, ha⟩ := A.property
  obtain ⟨b, hb⟩ := B.property
  have hA : A = synthesizedAlgebraElement
      evalX oneCoeff transposeCoeff productCoeff lawsX a := by
    apply Subtype.ext
    exact ha.symm
  have hB : B = synthesizedAlgebraElement
      evalX oneCoeff transposeCoeff productCoeff lawsX b := by
    apply Subtype.ext
    exact hb.symm
  rw [hA, hB]
  have hProductX :
      synthesizedAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX a *
        synthesizedAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX b =
      synthesizedAlgebraElement evalX oneCoeff transposeCoeff productCoeff lawsX
        (productCoefficients productCoeff a b) := by
    apply Subtype.ext
    exact (lawsX.synthesis_productCoefficients a b).symm
  rw [hProductX]
  rw [finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement]
  rw [finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement]
  rw [finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement]
  apply Subtype.ext
  exact lawsY.synthesis_productCoefficients a b

/-- The canonical common-kernel equivalence upgraded to an algebra
equivalence by the synchronized identity and product tables. -/
noncomputable def finiteSynthesisAlgEquiv
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    finiteSynthesisSubalgebra evalX oneCoeff transposeCoeff productCoeff lawsX
        ≃ₐ[Real]
      finiteSynthesisSubalgebra evalY oneCoeff transposeCoeff productCoeff lawsY :=
  AlgEquiv.ofLinearEquiv
    (finiteSynthesisSubalgebraLinearEquiv
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram)
    (finiteSynthesisSubalgebraLinearEquiv_map_one
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram)
    (finiteSynthesisSubalgebraLinearEquiv_map_mul
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram)

@[simp]
theorem finiteSynthesisAlgEquiv_toLinearEquiv
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j)) :
    (finiteSynthesisAlgEquiv
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram).toLinearEquiv =
      finiteSynthesisSubalgebraLinearEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram :=
  rfl

@[simp]
theorem finiteSynthesisAlgEquiv_synthesizedAlgebraElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (a : I → Real) :
    finiteSynthesisAlgEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
        (synthesizedAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX a) =
      synthesizedAlgebraElement
        evalY oneCoeff transposeCoeff productCoeff lawsY a :=
  finiteSynthesisSubalgebraLinearEquiv_synthesizedAlgebraElement
    evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram a

/-- An atom, bundled in the synthesized subalgebra. -/
noncomputable def atomAlgebraElement
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (i : I) :
    finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws := by
  classical
  exact synthesizedAlgebraElement
    eval oneCoeff transposeCoeff productCoeff laws (Pi.single i 1)

@[simp]
theorem atomAlgebraElement_coe
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (i : I) :
    (atomAlgebraElement eval oneCoeff transposeCoeff productCoeff laws i :
      Matrix X X Real) = eval i := by
  classical
  simp [atomAlgebraElement]

/-- The algebra equivalence maps each atom to the corresponding atom. -/
@[simp]
theorem finiteSynthesisAlgEquiv_atomAlgebraElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (i : I) :
    finiteSynthesisAlgEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
        (atomAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX i) =
      atomAlgebraElement
        evalY oneCoeff transposeCoeff productCoeff lawsY i := by
  classical
  change finiteSynthesisAlgEquiv
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
      (synthesizedAlgebraElement evalX oneCoeff transposeCoeff productCoeff lawsX
        (Pi.single i 1)) =
    synthesizedAlgebraElement evalY oneCoeff transposeCoeff productCoeff lawsY
      (Pi.single i 1)
  exact finiteSynthesisAlgEquiv_synthesizedAlgebraElement
    evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
    (Pi.single i 1)

/-- Matrix transpose, bundled as an endomorphism of a transpose-closed
synthesized subalgebra. -/
def transposeAlgebraElement
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (A : finiteSynthesisSubalgebra
      eval oneCoeff transposeCoeff productCoeff laws) :
    finiteSynthesisSubalgebra eval oneCoeff transposeCoeff productCoeff laws :=
  ⟨Matrix.transpose (A : Matrix X X Real), laws.transpose_mem_range A.property⟩

@[simp]
theorem transposeAlgebraElement_coe
    (eval : I → Matrix X X Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (laws : FiniteSynthesisAlgebraLaws eval oneCoeff transposeCoeff productCoeff)
    (A : finiteSynthesisSubalgebra
      eval oneCoeff transposeCoeff productCoeff laws) :
    (transposeAlgebraElement
        eval oneCoeff transposeCoeff productCoeff laws A : Matrix X X Real) =
      Matrix.transpose (A : Matrix X X Real) :=
  rfl

/-- The synchronized algebra equivalence commutes with matrix transpose. -/
theorem finiteSynthesisAlgEquiv_transposeAlgebraElement
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (A : finiteSynthesisSubalgebra
      evalX oneCoeff transposeCoeff productCoeff lawsX) :
    finiteSynthesisAlgEquiv
        evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
        (transposeAlgebraElement
          evalX oneCoeff transposeCoeff productCoeff lawsX A) =
      transposeAlgebraElement evalY oneCoeff transposeCoeff productCoeff lawsY
        (finiteSynthesisAlgEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram A) := by
  obtain ⟨a, ha⟩ := A.property
  have hA : A = synthesizedAlgebraElement
      evalX oneCoeff transposeCoeff productCoeff lawsX a := by
    apply Subtype.ext
    exact ha.symm
  rw [hA]
  have hTransposeX :
      transposeAlgebraElement evalX oneCoeff transposeCoeff productCoeff lawsX
          (synthesizedAlgebraElement
            evalX oneCoeff transposeCoeff productCoeff lawsX a) =
        synthesizedAlgebraElement evalX oneCoeff transposeCoeff productCoeff lawsX
          (transposeCoefficients transposeCoeff a) := by
    apply Subtype.ext
    exact (lawsX.synthesis_transposeCoefficients a).symm
  rw [hTransposeX]
  rw [finiteSynthesisAlgEquiv_synthesizedAlgebraElement]
  rw [finiteSynthesisAlgEquiv_synthesizedAlgebraElement]
  apply Subtype.ext
  exact lawsY.synthesis_transposeCoefficients a

/-- The synchronized algebra equivalence preserves the Frobenius product on
the whole synthesized subalgebra. -/
theorem finiteSynthesisAlgEquiv_frobeniusProduct
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (A B : finiteSynthesisSubalgebra
      evalX oneCoeff transposeCoeff productCoeff lawsX) :
    frobeniusProduct
        ((finiteSynthesisAlgEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram A :
            finiteSynthesisSubalgebra
              evalY oneCoeff transposeCoeff productCoeff lawsY) : Matrix Y Y Real)
        ((finiteSynthesisAlgEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram B :
            finiteSynthesisSubalgebra
              evalY oneCoeff transposeCoeff productCoeff lawsY) : Matrix Y Y Real) =
      frobeniusProduct (A : Matrix X X Real) (B : Matrix X X Real) := by
  obtain ⟨a, ha⟩ := A.property
  obtain ⟨b, hb⟩ := B.property
  have hA : A = synthesizedAlgebraElement
      evalX oneCoeff transposeCoeff productCoeff lawsX a := by
    apply Subtype.ext
    exact ha.symm
  have hB : B = synthesizedAlgebraElement
      evalX oneCoeff transposeCoeff productCoeff lawsX b := by
    apply Subtype.ext
    exact hb.symm
  rw [hA, hB]
  rw [finiteSynthesisAlgEquiv_synthesizedAlgebraElement]
  rw [finiteSynthesisAlgEquiv_synthesizedAlgebraElement]
  exact (congrArg (fun gram => gram a b)
    (finiteSynthesisGram_eq_of_pairwise evalX evalY hGram)).symm

/-- Consequently, the synchronized algebra equivalence preserves matrix
trace. -/
theorem finiteSynthesisAlgEquiv_trace
    (evalX : I → Matrix X X Real) (evalY : I → Matrix Y Y Real)
    (oneCoeff : I → Real)
    (transposeCoeff : I → I → Real)
    (productCoeff : I → I → I → Real)
    (lawsX : FiniteSynthesisAlgebraLaws
      evalX oneCoeff transposeCoeff productCoeff)
    (lawsY : FiniteSynthesisAlgebraLaws
      evalY oneCoeff transposeCoeff productCoeff)
    (hGram : ∀ i j, frobeniusProduct (evalX i) (evalX j) =
      frobeniusProduct (evalY i) (evalY j))
    (A : finiteSynthesisSubalgebra
      evalX oneCoeff transposeCoeff productCoeff lawsX) :
    Matrix.trace
        ((finiteSynthesisAlgEquiv
          evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram A :
            finiteSynthesisSubalgebra
              evalY oneCoeff transposeCoeff productCoeff lawsY) : Matrix Y Y Real) =
      Matrix.trace (A : Matrix X X Real) := by
  simpa [frobeniusProduct] using
    (finiteSynthesisAlgEquiv_frobeniusProduct
      evalX evalY oneCoeff transposeCoeff productCoeff lawsX lawsY hGram
      (1 : finiteSynthesisSubalgebra
        evalX oneCoeff transposeCoeff productCoeff lawsX) A)

end ILGProof.Matrix
