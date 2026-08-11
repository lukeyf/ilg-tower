import ILGProof.BackwardTransfer.Incidence
import ILGProof.PairRefinement.CoherentAlgebra

/-!
# Incidence transport of the all-ones matrix

The root-algebra construction uses the identity

`B J_E Bᵀ = D J_V D`,

where `B` is unsigned incidence and `D` is the root degree diagonal.  This
file proves the identity entrywise and records the reciprocal-degree
diagonal needed to recover `J_V` when all root degrees are positive.
-/

set_option autoImplicit false
set_option linter.unusedSimpArgs false

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
open ILGProof.PairRefinement.StablePairPartition

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- The all-ones square matrix on an arbitrary coordinate type. -/
def squareAllOnes (Z : Type*) : Matrix Z Z Real := fun _ _ => 1

omit [Fintype X] [DecidableEq X] [DecidableRel G.Adj] in
@[simp]
theorem squareAllOnes_apply {Z : Type*} (x y : Z) :
    squareAllOnes Z x y = 1 := rfl

/-- The incidence sandwich with an edge all-ones matrix has entry equal to
the product of the two root degrees. -/
theorem unsignedIncidence_mul_allOnes_mul_transpose_apply
    (u v : X) :
    (unsignedIncidenceMatrix G * squareAllOnes G.edgeSet *
        (unsignedIncidenceMatrix G)ᵀ) u v =
      (G.degree u : Real) * (G.degree v : Real) := by
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply]
  have hBJ : ∀ edge : G.edgeSet,
      (unsignedIncidenceMatrix G * squareAllOnes G.edgeSet) u edge =
        (G.degree u : Real) := by
    intro edge
    rw [Matrix.mul_apply]
    simp only [squareAllOnes_apply, mul_one]
    exact sum_unsignedIncidenceMatrix_row G u
  simp_rw [hBJ]
  rw [← Finset.mul_sum]
  rw [sum_unsignedIncidenceMatrix_row G v]

/-- The diagonal-degree sandwich with a vertex all-ones matrix has the same
entrywise degree product. -/
theorem degMatrix_mul_allOnes_mul_degMatrix_apply (u v : X) :
    (G.degMatrix Real * squareAllOnes X * G.degMatrix Real) u v =
      (G.degree u : Real) * (G.degree v : Real) := by
  classical
  change
    ((Matrix.diagonal (fun x => (G.degree x : Real)) * squareAllOnes X) *
        Matrix.diagonal (fun x => (G.degree x : Real))) u v = _
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
  simp [squareAllOnes]

/-- The incidence all-ones identity `B J_E Bᵀ = D J_V D`. -/
theorem unsignedIncidence_mul_allOnes_mul_transpose :
    unsignedIncidenceMatrix G * squareAllOnes G.edgeSet *
        (unsignedIncidenceMatrix G)ᵀ =
      G.degMatrix Real * squareAllOnes X * G.degMatrix Real := by
  ext u v
  rw [unsignedIncidence_mul_allOnes_mul_transpose_apply,
    degMatrix_mul_allOnes_mul_degMatrix_apply]

/-- The diagonal matrix of reciprocal real root degrees. -/
noncomputable def reciprocalDegreeMatrix : Matrix X X Real :=
  Matrix.diagonal fun u => (G.degree u : Real)⁻¹

/-- Positive root degrees make the reciprocal-degree matrix a left inverse
of the degree diagonal. -/
theorem reciprocalDegreeMatrix_mul_degMatrix
    (hpos : ∀ u : X, 0 < G.degree u) :
    reciprocalDegreeMatrix G * G.degMatrix Real = 1 := by
  classical
  ext u v
  by_cases huv : u = v
  · subst v
    simp [reciprocalDegreeMatrix, SimpleGraph.degMatrix,
      Matrix.one_apply, Nat.ne_of_gt (hpos u)]
  · simp [reciprocalDegreeMatrix, SimpleGraph.degMatrix,
      Matrix.one_apply, huv]

/-- Positive root degrees also make it a right inverse. -/
theorem degMatrix_mul_reciprocalDegreeMatrix
    (hpos : ∀ u : X, 0 < G.degree u) :
    G.degMatrix Real * reciprocalDegreeMatrix G = 1 := by
  classical
  ext u v
  by_cases huv : u = v
  · subst v
    simp [reciprocalDegreeMatrix, SimpleGraph.degMatrix,
      Matrix.one_apply, Nat.ne_of_gt (hpos u)]
  · simp [reciprocalDegreeMatrix, SimpleGraph.degMatrix,
      Matrix.one_apply, huv]

/-- Recovering the vertex all-ones matrix by reciprocal-degree
normalization. -/
theorem reciprocal_normalizes_degree_allOnes
    (hpos : ∀ u : X, 0 < G.degree u) :
    reciprocalDegreeMatrix G *
        (G.degMatrix Real * squareAllOnes X * G.degMatrix Real) *
        reciprocalDegreeMatrix G =
      squareAllOnes X := by
  rw [show reciprocalDegreeMatrix G *
          (G.degMatrix Real * squareAllOnes X * G.degMatrix Real) *
          reciprocalDegreeMatrix G =
        (reciprocalDegreeMatrix G * G.degMatrix Real) *
          squareAllOnes X *
          (G.degMatrix Real * reciprocalDegreeMatrix G) by
      simp only [Matrix.mul_assoc]]
  rw [reciprocalDegreeMatrix_mul_degMatrix G hpos,
    degMatrix_mul_reciprocalDegreeMatrix G hpos,
    Matrix.one_mul, Matrix.mul_one]

end ILGProof.BackwardTransfer
