import ILGProof.PairRefinement.RelationMatrix
import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# Sizes and traces of stable pair relations

This file formalizes the trace calculation used in the converse direction of
the stable-pair algebra bridge.  For a `0`--`1` relation matrix `R`, the trace
of `R * Rᵀ` is exactly the number of ordered pairs in the relation.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- The number of ordered pairs carrying the stable color `rho`. -/
def relationSize (P : StablePairPartition X C) (rho : C) : Nat :=
  ((Finset.univ : Finset (X × X)).filter fun xy =>
    P.color xy.1 xy.2 = rho).card

/-- A stable relation matrix has as many nonzero entries as its support has
ordered pairs.  The matrix identity is written in the trace form used in
Appendix A.1. -/
theorem trace_relationMatrixReal_mul_transpose
    (P : StablePairPartition X C) (rho : C) :
    Matrix.trace
        (P.relationMatrixReal rho *
          Matrix.transpose (P.relationMatrixReal rho)) =
      (P.relationSize rho : Real) := by
  classical
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply,
    Matrix.transpose_apply, relationMatrixReal_apply, relationSize]
  rw [Finset.card_eq_sum_ones]
  rw [Finset.sum_filter]
  simp_rw [Nat.cast_sum]
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro x _
  apply Finset.sum_congr rfl
  intro y _
  by_cases h : P.color x y = rho <;> simp [h]

end StablePairPartition
end ILGProof.PairRefinement
