import ILGProof.PairRefinement.CoherentAlgebra
import ILGProof.PairRefinement.Trace

/-!
# Recovering stable-relation sizes from the all-ones matrix

For a stable relation matrix `R`, the sandwich `J * R * J` is its support
size times `J`.  This gives an algebraic recovery of relation sizes without
assuming trace preservation.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- Sandwiching a stable relation matrix by the all-ones matrix records the
cardinality of its support in every entry. -/
theorem allOnes_mul_relationMatrixReal_mul_allOnes
    (P : StablePairPartition X C) (rho : C) :
    (allOnesMatrix : Matrix X X Real) * P.relationMatrixReal rho *
        (allOnesMatrix : Matrix X X Real) =
      (P.relationSize rho : Real) •
        (allOnesMatrix : Matrix X X Real) := by
  classical
  ext x y
  unfold relationSize
  simp only [Matrix.mul_apply, allOnesMatrix, relationMatrixReal_apply,
    one_mul, mul_one, Matrix.smul_apply, smul_eq_mul]
  rw [Finset.card_eq_sum_ones]
  simp only [Nat.cast_sum, Nat.cast_one]
  rw [Finset.sum_filter]
  rw [Fintype.sum_prod_type]
  rw [Finset.sum_comm]

end StablePairPartition
end ILGProof.PairRefinement
