import ILGTower.Algebra.CoherentFunctionalCalculus

/-!
# A transport-by-syntax calculus for coherent matrices

This file packages the finite expressions used in the algebraic part of the
Tower argument.  A term starts from the three distinguished coherent
matrices (identity, all-ones, and adjacency) and is closed under real
constants, scalar multiplication, addition, subtraction, ordinary matrix
multiplication, Hadamard multiplication, transpose, and arbitrary entrywise
real functions.

The main theorem, `BasisAlgebraBridge.map_eval`, says that interpreting the
same finite-depth expression tree on the two sides of a basis-algebra bridge
commutes with the bridge.  Thus every matrix obtained by such a coherent-
algebra expression is transported without repeating an operation-by-operation
argument.  The `entrywise` node carries an arbitrary semantic function
`ℝ → ℝ`; consequently this is an oracle-enriched, noncomputable language,
not a claim that every term has a finite effective encoding.

The equality, adjacency, and coordinate-swap assumptions are not hidden:
they are the three fields of `EvaluationContext`, and the source and target
contexts used by the transport theorem are projected directly from the
corresponding fields of `BasisAlgebraBridge`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentFunctionalCalculus

/-! ## Finite coherent terms -/

/-- A finite-depth real coherent-algebra expression tree.

`constant a` denotes the constant-entry matrix `aJ`, whereas `scalar a t`
multiplies the value of an arbitrary term by `a`.  The `entrywise` constructor
is intentionally allowed to carry an arbitrary real function.  Hence the tree
has finitely many constructors, but its semantic payload need not be computable
or finitely encodable. -/
inductive CoherentTerm where
  | identity : CoherentTerm
  | allOnes : CoherentTerm
  | adjacency : CoherentTerm
  | constant (a : ℝ) : CoherentTerm
  | scalar (a : ℝ) (t : CoherentTerm) : CoherentTerm
  | add (s t : CoherentTerm) : CoherentTerm
  | sub (s t : CoherentTerm) : CoherentTerm
  | mul (s t : CoherentTerm) : CoherentTerm
  | hadamard (s t : CoherentTerm) : CoherentTerm
  | transpose (t : CoherentTerm) : CoherentTerm
  | entrywise (f : ℝ → ℝ) (t : CoherentTerm) : CoherentTerm

namespace CoherentTerm

/-- The three compatibility conditions needed to interpret coherent terms.
They are kept as explicit data rather than inferred from an informal use of
the words "coherent algebra". -/
structure EvaluationContext
    {X C : Type*} [Fintype X] [Fintype C] [DecidableEq C]
    (P : StablePairPartition X C) (adj : X → X → Prop) : Type where
  equalityCompatible : EqualityCompatible P
  adjacencyCompatible : AdjacencyCompatible P adj
  swapCompatible : SwapCompatible P

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {adjX : X → X → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Interpret a coherent term inside a stable coherent algebra. -/
def eval
    (K : EvaluationContext P adjX) :
    CoherentTerm → P.coherentAlgebra
  | .identity => P.coherentPredicate (fun x y ↦ x = y)
  | .allOnes => P.coherentAllOnes
  | .adjacency => P.coherentPredicate adjX
  | .constant a => a • P.coherentAllOnes
  | .scalar a t => a • eval K t
  | .add s t => eval K s + eval K t
  | .sub s t => eval K s - eval K t
  | .mul s t => P.coherentMultiplication (eval K s) (eval K t)
  | .hadamard s t => P.coherentHadamard (eval K s) (eval K t)
  | .transpose t => P.coherentTranspose K.swapCompatible (eval K t)
  | .entrywise f t => entrywiseMap P f (eval K t)

/-! ## Exact underlying-matrix semantics -/

/-- Matrix semantics of a coherent term, independent of a stable-color
presentation.  Equality is written as a predicate matrix so that no ambient
`DecidableEq X` instance is required. -/
def matrixEval (adj : X → X → Prop) : CoherentTerm → Matrix X X ℝ
  | .identity => predicateMatrix (fun x y ↦ x = y)
  | .allOnes => allOnesMatrix
  | .adjacency => predicateMatrix adj
  | .constant a => a • allOnesMatrix
  | .scalar a t => a • matrixEval adj t
  | .add s t => matrixEval adj s + matrixEval adj t
  | .sub s t => matrixEval adj s - matrixEval adj t
  | .mul s t => matrixEval adj s * matrixEval adj t
  | .hadamard s t => Matrix.hadamard (matrixEval adj s) (matrixEval adj t)
  | .transpose t => Matrix.transpose (matrixEval adj t)
  | .entrywise f t => fun x y ↦ f (matrixEval adj t x y)

/-- Coercion of internal ordinary multiplication is literal matrix
multiplication. -/
@[simp]
theorem coherentMultiplication_coe
    (M N : P.coherentAlgebra) :
    (P.coherentMultiplication M N : Matrix X X ℝ) =
      (M : Matrix X X ℝ) * (N : Matrix X X ℝ) :=
  rfl

/-- Coercion of internal Hadamard multiplication is literal entrywise
multiplication. -/
@[simp]
theorem coherentHadamard_coe
    (M N : P.coherentAlgebra) :
    (P.coherentHadamard M N : Matrix X X ℝ) =
      Matrix.hadamard (M : Matrix X X ℝ) (N : Matrix X X ℝ) :=
  rfl

/-- Coercion of internal transpose is literal matrix transpose. -/
@[simp]
theorem coherentTranspose_coe
    (hSwap : SwapCompatible P) (M : P.coherentAlgebra) :
    (P.coherentTranspose hSwap M : Matrix X X ℝ) =
      Matrix.transpose (M : Matrix X X ℝ) :=
  rfl

/-- The bundled coherent interpretation has exactly the advertised matrix
semantics.  In particular, the compatibility assumptions certify that the
identity and adjacency base terms have their intended entries. -/
theorem eval_coe
    (K : EvaluationContext P adjX) (t : CoherentTerm) :
    (eval K t : Matrix X X ℝ) = matrixEval adjX t := by
  induction t with
  | identity =>
      exact P.coherentPredicate_coe
        (fun x y ↦ x = y) K.equalityCompatible
  | allOnes =>
      exact P.coherentAllOnes_coe
  | adjacency =>
      exact P.coherentPredicate_coe adjX K.adjacencyCompatible
  | constant a =>
      simp [eval, matrixEval, P.coherentAllOnes_coe]
  | scalar a t ih =>
      simp [eval, matrixEval, ih]
  | add s t ihs iht =>
      simp [eval, matrixEval, ihs, iht]
  | sub s t ihs iht =>
      simp [eval, matrixEval, ihs, iht]
  | mul s t ihs iht =>
      simp [eval, matrixEval, ihs, iht]
  | hadamard s t ihs iht =>
      simp [eval, matrixEval, ihs, iht]
  | transpose t ih =>
      simp [eval, matrixEval, ih]
  | entrywise f t ih =>
      rw [eval, matrixEval, entrywiseMap_coe, ih]

/-- With a decidable equality instance, the equality-predicate base term is
the usual identity matrix. -/
theorem matrixEval_identity_eq_one
    [DecidableEq X] :
    matrixEval (X := X) adjX .identity = (1 : Matrix X X ℝ) := by
  ext x y
  by_cases h : x = y <;>
    simp [matrixEval, predicateMatrix, Matrix.one_apply, h]

/-! ## Contexts supplied by an operation bridge -/

/-- The source compatibility context carried by a basis-algebra bridge. -/
def sourceEvaluationContext
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    EvaluationContext P adjX where
  equalityCompatible := B.equalityCompatibleP
  adjacencyCompatible := B.adjacencyCompatibleP
  swapCompatible := B.swapCompatibleP

/-- The target compatibility context carried by a basis-algebra bridge. -/
def targetEvaluationContext
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    EvaluationContext Q adjY where
  equalityCompatible := B.equalityCompatibleQ
  adjacencyCompatible := B.adjacencyCompatibleQ
  swapCompatible := B.swapCompatibleQ

/-! ## Structural transport -/

/-- Every finite coherent term is transported by a basis-algebra bridge.

This is the transport-by-syntax theorem: the proof is a single structural
induction, with the bridge operation laws used exactly at the corresponding
constructors. -/
theorem BasisAlgebraBridge.map_eval
    (B : BasisAlgebraBridge P Q adjX adjY e) (t : CoherentTerm) :
    basisLinearEquiv P Q e (eval (sourceEvaluationContext B) t) =
      eval (targetEvaluationContext B) t := by
  induction t with
  | identity =>
      simpa [eval, sourceEvaluationContext, targetEvaluationContext] using
        B.map_identity
  | allOnes =>
      simpa [eval, sourceEvaluationContext, targetEvaluationContext] using
        B.map_allOnes
  | adjacency =>
      simpa [eval, sourceEvaluationContext, targetEvaluationContext] using
        B.map_adjacency
  | constant a =>
      simp only [eval, map_smul]
      rw [B.map_allOnes]
  | scalar a t ih =>
      simp only [eval, map_smul]
      rw [ih]
  | add s t ihs iht =>
      simp only [eval, map_add]
      rw [ihs, iht]
  | sub s t ihs iht =>
      simp only [eval, map_sub]
      rw [ihs, iht]
  | mul s t ihs iht =>
      rw [eval, B.map_mul, ihs, iht, eval]
  | hadamard s t ihs iht =>
      rw [eval, B.map_hadamard, ihs, iht, eval]
  | transpose t ih =>
      rw [eval, B.map_transpose, ih, eval]
  | entrywise f t ih =>
      rw [eval, basisLinearEquiv_entrywiseMap, ih, eval]

/-! ## Named entrywise constructors used in the Tower argument -/

/-- Select the nonzero support of a term. -/
def nonzero (t : CoherentTerm) : CoherentTerm :=
  .entrywise nonzeroIndicatorValue t

/-- Take entrywise reciprocal, using the field convention `0⁻¹ = 0`. -/
def reciprocalWithZero (t : CoherentTerm) : CoherentTerm :=
  .entrywise reciprocalWithZeroValue t

/-- Select exactly the entries having value `a`. -/
def valueSelector (a : ℝ) (t : CoherentTerm) : CoherentTerm :=
  .entrywise (fun z ↦ if z = a then 1 else 0) t

@[simp]
theorem eval_nonzero
    (K : EvaluationContext P adjX) (t : CoherentTerm) :
    eval K (nonzero t) =
      CoherentFunctionalCalculus.nonzeroIndicator P (eval K t) :=
  rfl

@[simp]
theorem eval_reciprocalWithZero
    (K : EvaluationContext P adjX) (t : CoherentTerm) :
    eval K (reciprocalWithZero t) =
      CoherentFunctionalCalculus.reciprocalWithZero P (eval K t) :=
  rfl

/-- The value-selector term is exactly the existing stable-relation level
set construction. -/
theorem eval_valueSelector
    (K : EvaluationContext P adjX) (a : ℝ) (t : CoherentTerm) :
    eval K (valueSelector a t) = P.levelRelationSum (eval K t) a := by
  apply Subtype.ext
  rw [P.levelRelationSum_coe]
  ext x y
  simp [eval, valueSelector, entrywiseMap_apply,
    ILGProof.Matrix.levelIndicator]

end CoherentTerm
end ILGTower.Algebra
