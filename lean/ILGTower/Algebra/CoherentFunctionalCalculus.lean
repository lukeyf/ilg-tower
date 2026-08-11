import ILGProof.PairRefinement.LevelSetTransport
import ILGProof.PairRefinement.BridgeOperations

/-!
# Entrywise functional calculus in a stable coherent algebra

A matrix in the coherent algebra of a stable pair partition is constant on
each stable color.  Therefore an arbitrary scalar function can be applied
entrywise without leaving the coherent algebra: attach the transformed value
of a color representative to that color's relation matrix.

The canonical relation-basis equivalence preserves representative values, so
it commutes with this entire functional calculus.  In particular, it
transports exact nonzero-support selectors and entrywise reciprocals (with the
field convention `0⁻¹ = 0`).
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CoherentFunctionalCalculus

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-! ## Arbitrary entrywise scalar functions -/

/-- Apply an arbitrary real function to the value carried by every stable
color.  The result is bundled directly in the same coherent algebra. -/
def entrywiseMap
    (P : StablePairPartition X C) (f : ℝ → ℝ)
    (M : P.coherentAlgebra) : P.coherentAlgebra :=
  ∑ rho : C,
    f ((M : Matrix X X ℝ)
        (P.representative rho).1 (P.representative rho).2) •
      P.relationMatrixBasis rho

/-- The bundled construction really is the pointwise application of `f` to
the underlying matrix. -/
@[simp]
theorem entrywiseMap_apply
    (P : StablePairPartition X C) (f : ℝ → ℝ)
    (M : P.coherentAlgebra) (x y : X) :
    (entrywiseMap P f M : Matrix X X ℝ) x y =
      f ((M : Matrix X X ℝ) x y) := by
  classical
  simp only [entrywiseMap, Submodule.coe_sum,
    Submodule.coe_smul_of_tower, relationMatrixBasis_apply_coe]
  rw [P.weightedRelationMatricesReal_sum_apply]
  congr 1
  exact P.coherentAlgebra_entry_eq_of_color_eq M.property
    (P.color_representative (P.color x y))

/-- Matrix-level form of the entrywise functional calculus. -/
theorem entrywiseMap_coe
    (P : StablePairPartition X C) (f : ℝ → ℝ)
    (M : P.coherentAlgebra) :
    (entrywiseMap P f M : Matrix X X ℝ) =
      fun x y ↦ f ((M : Matrix X X ℝ) x y) := by
  ext x y
  exact entrywiseMap_apply P f M x y

/-- Applying any scalar function entrywise to a coherent matrix remains in
the stable coherent algebra. -/
theorem entrywiseMap_mem
    (P : StablePairPartition X C) (f : ℝ → ℝ)
    (M : P.coherentAlgebra) :
    (entrywiseMap P f M : Matrix X X ℝ) ∈ P.coherentAlgebra :=
  (entrywiseMap P f M).property

/-- A relation-basis reindexing commutes with every entrywise scalar
function.  No multiplicative bridge law is needed: preservation of the
relation basis already preserves the value attached to each color. -/
theorem basisLinearEquiv_entrywiseMap
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (f : ℝ → ℝ) (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (entrywiseMap P f M) =
      entrywiseMap Q f (basisLinearEquiv P Q e M) := by
  classical
  unfold entrywiseMap
  rw [map_sum]
  apply Fintype.sum_equiv e
  intro rho
  rw [map_smul, basisLinearEquiv_relationMatrixBasis]
  congr 1
  exact congrArg f
    (P.basisLinearEquiv_representative_value Q e M rho).symm

/-- Operation-bridge spelling of `basisLinearEquiv_entrywiseMap`. -/
theorem BasisAlgebraBridge.map_entrywiseMap
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    {adjX : X → X → Prop} {adjY : Y → Y → Prop}
    {e : C ≃ D}
    (_B : BasisAlgebraBridge P Q adjX adjY e)
    (f : ℝ → ℝ) (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (entrywiseMap P f M) =
      entrywiseMap Q f (basisLinearEquiv P Q e M) :=
  basisLinearEquiv_entrywiseMap P Q e f M

/-! ## Exact support selectors -/

/-- The scalar nonzero indicator, written with value zero at zero and one
everywhere else. -/
def nonzeroIndicatorValue (a : ℝ) : ℝ :=
  if a = 0 then 0 else 1

/-- The canonical `0`–`1` support selector of a coherent matrix. -/
def nonzeroIndicator
    (P : StablePairPartition X C) (M : P.coherentAlgebra) :
    P.coherentAlgebra :=
  entrywiseMap P nonzeroIndicatorValue M

@[simp]
theorem nonzeroIndicator_apply
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (x y : X) :
    (nonzeroIndicator P M : Matrix X X ℝ) x y =
      if (M : Matrix X X ℝ) x y = 0 then 0 else 1 := by
  simp [nonzeroIndicator, nonzeroIndicatorValue]

/-- The support selector agrees with the existing `0`–`1 predicate-matrix
convention. -/
theorem nonzeroIndicator_coe
    (P : StablePairPartition X C) (M : P.coherentAlgebra) :
    (nonzeroIndicator P M : Matrix X X ℝ) =
      predicateMatrix
        (fun x y ↦ (M : Matrix X X ℝ) x y ≠ 0) := by
  ext x y
  by_cases h : (M : Matrix X X ℝ) x y = 0 <;>
    simp [nonzeroIndicator_apply, predicateMatrix, h]

theorem basisLinearEquiv_nonzeroIndicator
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (nonzeroIndicator P M) =
      nonzeroIndicator Q (basisLinearEquiv P Q e M) :=
  basisLinearEquiv_entrywiseMap P Q e nonzeroIndicatorValue M

theorem BasisAlgebraBridge.map_nonzeroIndicator
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    {adjX : X → X → Prop} {adjY : Y → Y → Prop}
    {e : C ≃ D}
    (_B : BasisAlgebraBridge P Q adjX adjY e)
    (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (nonzeroIndicator P M) =
      nonzeroIndicator Q (basisLinearEquiv P Q e M) :=
  basisLinearEquiv_nonzeroIndicator P Q e M

/-! ## Reciprocal with zero fixed -/

/-- The scalar reciprocal used throughout the normalization arguments.  In
`ℝ`, inversion is total and has the canonical value `0⁻¹ = 0`. -/
def reciprocalWithZeroValue (a : ℝ) : ℝ := a⁻¹

/-- Entrywise reciprocal of a coherent matrix, retaining zero entries. -/
def reciprocalWithZero
    (P : StablePairPartition X C) (M : P.coherentAlgebra) :
    P.coherentAlgebra :=
  entrywiseMap P reciprocalWithZeroValue M

@[simp]
theorem reciprocalWithZero_apply
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (x y : X) :
    (reciprocalWithZero P M : Matrix X X ℝ) x y =
      ((M : Matrix X X ℝ) x y)⁻¹ := by
  simp [reciprocalWithZero, reciprocalWithZeroValue]

theorem reciprocalWithZero_coe
    (P : StablePairPartition X C) (M : P.coherentAlgebra) :
    (reciprocalWithZero P M : Matrix X X ℝ) =
      fun x y ↦ ((M : Matrix X X ℝ) x y)⁻¹ := by
  ext x y
  exact reciprocalWithZero_apply P M x y

/-- If the coherent input is diagonal, its coherent reciprocal is the
canonical reciprocal diagonal. -/
theorem reciprocalWithZero_eq_diagonal
    [DecidableEq X]
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (d : X → ℝ)
    (hM : (M : Matrix X X ℝ) = Matrix.diagonal d) :
    (reciprocalWithZero P M : Matrix X X ℝ) =
      Matrix.diagonal (fun x ↦ (d x)⁻¹) := by
  ext x y
  by_cases hxy : x = y
  · subst y
    simp [hM]
  · simp [hM, Matrix.diagonal_apply_ne _ hxy]

theorem basisLinearEquiv_reciprocalWithZero
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (reciprocalWithZero P M) =
      reciprocalWithZero Q (basisLinearEquiv P Q e M) :=
  basisLinearEquiv_entrywiseMap P Q e reciprocalWithZeroValue M

/-- Every basis-algebra bridge transports the canonical reciprocal function,
including reciprocal diagonal normalizers. -/
theorem BasisAlgebraBridge.map_reciprocalWithZero
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    {adjX : X → X → Prop} {adjY : Y → Y → Prop}
    {e : C ≃ D}
    (_B : BasisAlgebraBridge P Q adjX adjY e)
    (M : P.coherentAlgebra) :
    basisLinearEquiv P Q e (reciprocalWithZero P M) =
      reciprocalWithZero Q (basisLinearEquiv P Q e M) :=
  basisLinearEquiv_reciprocalWithZero P Q e M

end ILGTower.Algebra.CoherentFunctionalCalculus
