import ILGTower.Algebra.PartialBlockNormalizedProduct
import ILGTower.Algebra.CoherentTerm

/-!
# Coherent intrinsic normalization of full and partial equivalences

The same finite expression computes reciprocal class sizes from an equality
relation. It needs no supplied fibre cardinalities or class-surjectivity
hypothesis, and it vanishes outside a partial equivalence's domain.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.IntrinsicNormalizerTerm

open scoped BigOperators
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.CoherentFunctionalCalculus

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

variable {F V : Type*}
variable [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]

/-- Reciprocal of the diagonal of the squared equivalence. -/
def normalizerTerm (qE : CoherentTerm) : CoherentTerm :=
  .reciprocalWithZero (.hadamard .identity (.mul qE qE))

theorem fullEquivalence_sq_diagonal (classOf : F → V) (p : F) :
    (inflate classOf (1 : Matrix V V ℝ) * inflate classOf (1 : Matrix V V ℝ)) p p =
      (fiberSize classOf (classOf p) : ℝ) := by
  rw [Matrix.mul_apply]
  have hterm (q : F) :
      inflate classOf (1 : Matrix V V ℝ) p q *
        inflate classOf (1 : Matrix V V ℝ) q p =
      if classOf q = classOf p then 1 else 0 := by
    simp only [inflate_one_apply]
    by_cases h : classOf q = classOf p <;> simp [h]
  simp_rw [hterm]
  simp [fiberSize, Fintype.card_subtype]

/-- Full anchor classes: all reciprocal weights come from the shared term. -/
theorem normalizerTerm_fullMatrix (Adj : F → F → Prop)
    (qE : CoherentTerm) (classOf : F → V)
    (hE : matrixEval Adj qE = inflate classOf (1 : Matrix V V ℝ)) :
    matrixEval Adj (normalizerTerm qE) = normalizer classOf := by
  ext p q
  unfold normalizerTerm CoherentTerm.reciprocalWithZero
  simp only [matrixEval, Matrix.hadamard_apply, hE]
  by_cases hpq : p = q
  · subst q
    rw [fullEquivalence_sq_diagonal]
    simp [predicateMatrix, reciprocalWithZeroValue, normalizer]
  · simp [predicateMatrix, reciprocalWithZeroValue, normalizer, hpq]

/-- Partial classes: off-domain representatives have intrinsic weight zero. -/
theorem normalizerTerm_partialMatrix (Adj : F → F → Prop)
    (qE : CoherentTerm) (Selected : F → Prop) (classOf : F → V)
    (hE : matrixEval Adj qE = partialEquivalence Selected classOf) :
    matrixEval Adj (normalizerTerm qE) = partialNormalizer Selected classOf := by
  rw [partialNormalizer_eq_intrinsic]
  ext p q
  unfold normalizerTerm CoherentTerm.reciprocalWithZero
  simp only [matrixEval, Matrix.hadamard_apply, hE]
  by_cases hpq : p = q
  · subst q
    simp [predicateMatrix, reciprocalWithZeroValue]
  · simp [predicateMatrix, reciprocalWithZeroValue, hpq]

end ILGTower.Algebra.IntrinsicNormalizerTerm
