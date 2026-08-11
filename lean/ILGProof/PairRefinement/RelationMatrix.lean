import ILGProof.PairRefinement.Stable
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Hadamard

/-!
# Relation matrices of a stable pair partition
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

private theorem matrix_sum_apply {I X A : Type*} [AddCommMonoid A]
    (s : Finset I) (f : I -> Matrix X X A) (x y : X) :
    (∑ i ∈ s, f i) x y = ∑ i ∈ s, f i x y := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih => simp [ha, ih, Matrix.add_apply]

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- The `0`--`1` matrix of the stable color `rho`, over the natural numbers.
-/
def relationMatrixNat (P : StablePairPartition X C) (rho : C) : Matrix X X Nat :=
  Matrix.of fun x y => if P.color x y = rho then 1 else 0

@[simp]
theorem relationMatrixNat_apply (P : StablePairPartition X C) (rho : C) (x y : X) :
    P.relationMatrixNat rho x y = if P.color x y = rho then 1 else 0 := rfl

/-- Entrywise matrix multiplication counts the intermediate points in the two
specified stable relations.
-/
theorem relationMatrixNat_mul_apply
    (P : StablePairPartition X C) (rho sigma : C) (x y : X) :
    (P.relationMatrixNat rho * P.relationMatrixNat sigma) x y =
      intersectionCount P.color rho sigma x y := by
  classical
  rw [Matrix.mul_apply]
  simp only [relationMatrixNat_apply, intersectionCount]
  rw [Finset.card_eq_sum_ones]
  simp only [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro z _
  by_cases hrho : P.color x z = rho <;>
    by_cases hsigma : P.color z y = sigma <;>
    simp [hrho, hsigma]

/-- The relation matrices partition all ordered pairs in `X × X`.
-/
theorem relationMatricesNat_sum
    [Fintype C] (P : StablePairPartition X C) :
    (∑ rho : C, P.relationMatrixNat rho) = (fun _ _ => 1) := by
  classical
  ext x y
  rw [matrix_sum_apply]
  simp [relationMatrixNat]

/-- A weighted sum of relation matrices evaluates to the coefficient indexed
by the color of the current ordered pair.
-/
theorem weightedRelationMatricesNat_sum_apply
    [Fintype C] (P : StablePairPartition X C) (a : C -> Nat) (x y : X) :
    (∑ tau : C, a tau • P.relationMatrixNat tau) x y =
      a (P.color x y) := by
  classical
  rw [matrix_sum_apply]
  simp [Matrix.smul_apply, relationMatrixNat]

/-- The complete intersection-number expansion over `Nat` matrices.
-/
theorem relationMatrixNat_mul
    [Fintype C] (P : StablePairPartition X C) (rho sigma : C) :
    P.relationMatrixNat rho * P.relationMatrixNat sigma =
      ∑ tau : C,
        P.intersectionNumber rho sigma tau • P.relationMatrixNat tau := by
  ext x y
  calc
    (P.relationMatrixNat rho * P.relationMatrixNat sigma) x y =
        intersectionCount P.color rho sigma x y :=
      P.relationMatrixNat_mul_apply rho sigma x y
    _ = P.intersectionNumber rho sigma (P.color x y) :=
      P.count_eq_intersectionNumber_color rho sigma x y
    _ = (∑ tau : C,
        P.intersectionNumber rho sigma tau • P.relationMatrixNat tau) x y :=
      (P.weightedRelationMatricesNat_sum_apply
        (fun tau => P.intersectionNumber rho sigma tau) x y).symm

/-- The paper's real-valued `0`--`1` relation matrix.
-/
def relationMatrixReal (P : StablePairPartition X C) (rho : C) : Matrix X X Real :=
  Matrix.of fun x y => if P.color x y = rho then 1 else 0

@[simp]
theorem relationMatrixReal_apply
    (P : StablePairPartition X C) (rho : C) (x y : X) :
    P.relationMatrixReal rho x y =
      if P.color x y = rho then 1 else 0 := rfl

/-- The real relation matrices partition `X × X`; equivalently, they sum to
the all-ones matrix.
-/
theorem relationMatricesReal_sum
    [Fintype C] (P : StablePairPartition X C) :
    (∑ rho : C, P.relationMatrixReal rho) = (fun _ _ => 1) := by
  classical
  ext x y
  rw [matrix_sum_apply]
  simp [relationMatrixReal]

/-- Hadamard multiplication records that two stable relation matrices have
disjoint support unless their colors coincide.
-/
theorem relationMatrixReal_hadamard
    (P : StablePairPartition X C) (rho sigma : C) :
    (P.relationMatrixReal rho).hadamard (P.relationMatrixReal sigma) =
      if rho = sigma then P.relationMatrixReal rho else 0 := by
  classical
  ext x y
  by_cases h : rho = sigma
  · subst sigma
    simp [Matrix.hadamard_apply, relationMatrixReal]
  · by_cases hrho : P.color x y = rho
    · simp [Matrix.hadamard_apply, relationMatrixReal, h, hrho]
    · simp [Matrix.hadamard_apply, relationMatrixReal, h, hrho]

/-- Distinct stable colors have disjoint matrix supports.
-/
theorem relationMatrixReal_hadamard_eq_zero
    (P : StablePairPartition X C) {rho sigma : C} (h : rho ≠ sigma) :
    (P.relationMatrixReal rho).hadamard (P.relationMatrixReal sigma) = 0 := by
  rw [P.relationMatrixReal_hadamard]
  simp [h]

/-- Entrywise multiplication of the real relation matrices is the real cast of
the cardinality appearing in the intersection-number definition.
-/
theorem relationMatrixReal_mul_apply
    (P : StablePairPartition X C) (rho sigma : C) (x y : X) :
    (P.relationMatrixReal rho * P.relationMatrixReal sigma) x y =
      (intersectionCount P.color rho sigma x y : Real) := by
  classical
  rw [Matrix.mul_apply]
  unfold intersectionCount
  calc
    (∑ z : X, P.relationMatrixReal rho x z *
        P.relationMatrixReal sigma z y) =
        ∑ z : X,
          if P.color x z = rho ∧ P.color z y = sigma
          then (1 : Real) else 0 := by
      apply Finset.sum_congr rfl
      intro z _
      by_cases hrho : P.color x z = rho <;>
        by_cases hsigma : P.color z y = sigma <;>
        simp [relationMatrixReal, hrho, hsigma]
    _ = (((Finset.univ : Finset X).filter
        (fun z => P.color x z = rho ∧ P.color z y = sigma)).card : Real) := by
      exact Finset.sum_boole (R := Real)
        (fun z : X => P.color x z = rho ∧ P.color z y = sigma)
        (Finset.univ : Finset X)

/-- A real weighted sum of relation matrices evaluates to the coefficient
indexed by the color of the current ordered pair.
-/
theorem weightedRelationMatricesReal_sum_apply
    [Fintype C] (P : StablePairPartition X C) (a : C -> Real) (x y : X) :
    (∑ tau : C, a tau • P.relationMatrixReal tau) x y =
      a (P.color x y) := by
  classical
  rw [matrix_sum_apply]
  simp [Matrix.smul_apply, relationMatrixReal]

/-- The exact real-matrix intersection-number identity displayed in
Appendix A.1.
-/
theorem relationMatrixReal_mul
    [Fintype C] (P : StablePairPartition X C) (rho sigma : C) :
    P.relationMatrixReal rho * P.relationMatrixReal sigma =
      ∑ tau : C,
        (P.intersectionNumber rho sigma tau : Real) •
          P.relationMatrixReal tau := by
  ext x y
  calc
    (P.relationMatrixReal rho * P.relationMatrixReal sigma) x y =
        (intersectionCount P.color rho sigma x y : Real) :=
      P.relationMatrixReal_mul_apply rho sigma x y
    _ = (P.intersectionNumber rho sigma (P.color x y) : Real) :=
      congrArg (fun n : Nat => (n : Real))
        (P.count_eq_intersectionNumber_color rho sigma x y)
    _ = (∑ tau : C,
        (P.intersectionNumber rho sigma tau : Real) •
          P.relationMatrixReal tau) x y :=
      (P.weightedRelationMatricesReal_sum_apply
        (fun tau => (P.intersectionNumber rho sigma tau : Real)) x y).symm

end StablePairPartition
end ILGProof.PairRefinement
