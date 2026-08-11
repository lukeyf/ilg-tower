import ILGProof.BackwardTransfer.RootCompressionTransport
import ILGProof.BackwardTransfer.RootDistanceMatrices

/-!
# Incidence compression of root-distance matrices

Unsigned incidence compression sums a root matrix over the four ordered
endpoint pairs of two root edges. Consequently, compressing a distance
matrix gives the exact endpoint-pair count used by the carrier induction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- An unsigned-incidence column restricts a weighted vertex sum to the two
endpoints of its root edge. -/
theorem sum_unsignedIncidence_mul
    (edge : G.edgeSet) (weight : X → Real) :
    (∑ u : X, unsignedIncidenceMatrix G u edge * weight u) =
      ∑ u ∈ edge.1.toFinset, weight u := by
  classical
  have hset :
      edge.1.toFinset =
        Finset.univ.filter (fun u : X => u ∈ edge.1) := by
    ext u
    simp only [Sym2.mem_toFinset, Finset.mem_filter, Finset.mem_univ,
      true_and]
  rw [hset, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro u _
  rw [unsignedIncidenceMatrix_apply]
  by_cases hu : u ∈ edge.1 <;> simp [hu]

/-- The same endpoint restriction when the unsigned-incidence entry is the
right factor of each scalar summand. -/
theorem sum_mul_unsignedIncidence
    (edge : G.edgeSet) (weight : X → Real) :
    (∑ u : X, weight u * unsignedIncidenceMatrix G u edge) =
      ∑ u ∈ edge.1.toFinset, weight u := by
  calc
    (∑ u : X, weight u * unsignedIncidenceMatrix G u edge) =
        ∑ u : X, unsignedIncidenceMatrix G u edge * weight u := by
      apply Finset.sum_congr rfl
      intro u _
      ring
    _ = ∑ u ∈ edge.1.toFinset, weight u :=
      sum_unsignedIncidence_mul G edge weight

/-- Entrywise form of unsigned incidence compression: sum the displayed
root matrix over all ordered endpoint pairs. -/
theorem unsignedIncidence_compression_apply
    (M : Matrix X X Real) (edge other : G.edgeSet) :
    (Matrix.transpose (unsignedIncidenceMatrix G) * M *
        unsignedIncidenceMatrix G) edge other =
      ∑ p ∈ edgeEndpointPairs G edge other, M p.1 p.2 := by
  classical
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  simp only [Matrix.transpose_apply]
  rw [sum_unsignedIncidence_mul G edge
    (fun u => (M * unsignedIncidenceMatrix G) u other)]
  calc
    (∑ u ∈ edge.1.toFinset,
        (M * unsignedIncidenceMatrix G) u other) =
        ∑ u ∈ edge.1.toFinset,
          ∑ v ∈ other.1.toFinset, M u v := by
      apply Finset.sum_congr rfl
      intro u _
      rw [Matrix.mul_apply]
      exact sum_mul_unsignedIncidence G other (fun v => M u v)
    _ = ∑ p ∈ edgeEndpointPairs G edge other, M p.1 p.2 := by
      unfold edgeEndpointPairs
      rw [Finset.sum_product]

/-- Compressing the exact-distance matrix counts endpoint pairs at that
distance. -/
theorem rootDistanceMatrix_compression_apply
    (d : Nat) (edge other : G.edgeSet) :
    (Matrix.transpose (unsignedIncidenceMatrix G) *
        rootDistanceMatrix G d * unsignedIncidenceMatrix G) edge other =
      (endpointDistanceCount G edge other d : Real) := by
  rw [unsignedIncidence_compression_apply]
  unfold rootDistanceMatrix endpointDistanceCount
  simpa only using
    (Finset.sum_boole (R := Real)
      (fun p : X × X => G.dist p.1 p.2 = d)
      (edgeEndpointPairs G edge other))

/-- Compressing the at-least-distance matrix counts endpoint pairs whose
distance is at least the threshold. -/
theorem rootDistanceAtLeastMatrix_compression_apply
    (d : Nat) (edge other : G.edgeSet) :
    (Matrix.transpose (unsignedIncidenceMatrix G) *
        rootDistanceAtLeastMatrix G d * unsignedIncidenceMatrix G)
        edge other =
      (endpointDistanceAtLeastCount G edge other d : Real) := by
  rw [unsignedIncidence_compression_apply]
  unfold rootDistanceAtLeastMatrix endpointDistanceAtLeastCount
  simpa only using
    (Finset.sum_boole (R := Real)
      (fun p : X × X => d ≤ G.dist p.1 p.2)
      (edgeEndpointPairs G edge other))

end ILGProof.BackwardTransfer
