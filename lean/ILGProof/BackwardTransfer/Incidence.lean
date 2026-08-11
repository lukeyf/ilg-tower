import Mathlib.Combinatorics.SimpleGraph.IncMatrix
import Mathlib.Combinatorics.SimpleGraph.LapMatrix
import Mathlib.Combinatorics.SimpleGraph.LineGraph
import Mathlib.Data.Real.Basic

/-!
# Root incidence matrices indexed by actual edges

Mathlib's `SimpleGraph.incMatrix` has one column for every unordered vertex
pair.  The backward-transfer argument instead uses one column for every
actual root edge.  This file restricts the Mathlib matrix to `G.edgeSet` and
proves the two resulting Gram identities over the reals.
-/

set_option autoImplicit false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false
set_option linter.unnecessarySimpa false
set_option linter.unusedSimpArgs false

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

noncomputable local instance incidenceLineGraphAdjDecidable :
    DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

/-- The unsigned root incidence matrix with rows indexed by root vertices
and columns indexed only by actual root edges. -/
def unsignedIncidenceMatrix : Matrix X G.edgeSet Real :=
  fun vertex edge => G.incMatrix Real vertex edge.1

/-- Entrywise description of the edge-indexed unsigned incidence matrix. -/
@[simp]
theorem unsignedIncidenceMatrix_apply (vertex : X) (edge : G.edgeSet) :
    unsignedIncidenceMatrix G vertex edge =
      if vertex ∈ (edge.1 : Sym2 X) then 1 else 0 := by
  simp [unsignedIncidenceMatrix, SimpleGraph.incMatrix_apply',
    SimpleGraph.edge_mem_incidenceSet_iff]

/-- An incidence entry is one exactly on its support. -/
@[simp]
theorem unsignedIncidenceMatrix_eq_one_iff
    (vertex : X) (edge : G.edgeSet) :
    unsignedIncidenceMatrix G vertex edge = 1 ↔
      vertex ∈ (edge.1 : Sym2 X) := by
  simp

/-- An incidence entry is zero exactly off its support. -/
@[simp]
theorem unsignedIncidenceMatrix_eq_zero_iff
    (vertex : X) (edge : G.edgeSet) :
    unsignedIncidenceMatrix G vertex edge = 0 ↔
      vertex ∉ (edge.1 : Sym2 X) := by
  simp

/-- Nonzero incidence entries are precisely the incident vertex-edge pairs. -/
@[simp]
theorem unsignedIncidenceMatrix_ne_zero_iff
    (vertex : X) (edge : G.edgeSet) :
    unsignedIncidenceMatrix G vertex edge ≠ 0 ↔
      vertex ∈ (edge.1 : Sym2 X) := by
  simp

/-- Actual edges incident with `vertex`, packaged as edge-subtype elements,
are equivalent to Mathlib's incidence-set subtype. -/
def incidentEdgeEquiv (vertex : X) :
    {edge : G.edgeSet // vertex ∈ (edge.1 : Sym2 X)} ≃
      G.incidenceSet vertex where
  toFun edge := ⟨edge.1.1, edge.1.2, edge.2⟩
  invFun edge := ⟨⟨edge.1, edge.2.1⟩, edge.2.2⟩
  left_inv edge := by rfl
  right_inv edge := by rfl

/-- Each incidence-matrix row sums to the degree of its root vertex. -/
theorem sum_unsignedIncidenceMatrix_row (vertex : X) :
    ∑ edge : G.edgeSet, unsignedIncidenceMatrix G vertex edge =
      (G.degree vertex : Real) := by
  classical
  calc
    ∑ edge : G.edgeSet, unsignedIncidenceMatrix G vertex edge =
        ((Finset.univ.filter fun edge : G.edgeSet =>
          vertex ∈ (edge.1 : Sym2 X)).card : Real) := by
      simp only [unsignedIncidenceMatrix_apply]
      simpa using
        (Finset.sum_boole (R := Real)
          (fun edge : G.edgeSet => vertex ∈ (edge.1 : Sym2 X))
          (Finset.univ : Finset G.edgeSet))
    _ = (Fintype.card
          {edge : G.edgeSet // vertex ∈ (edge.1 : Sym2 X)} : Real) := by
      norm_cast
      apply (Fintype.card_subtype
        (fun edge : G.edgeSet => vertex ∈ (edge.1 : Sym2 X))).symm
    _ = (Fintype.card (G.incidenceSet vertex) : Real) := by
      norm_cast
      exact Fintype.card_congr (incidentEdgeEquiv G vertex)
    _ = (G.degree vertex : Real) := by
      norm_cast
      exact G.card_incidenceSet_eq_degree vertex

/-- Every actual root edge has exactly two incident vertices. -/
theorem sum_unsignedIncidenceMatrix_column (edge : G.edgeSet) :
    ∑ vertex : X, unsignedIncidenceMatrix G vertex edge = (2 : Real) := by
  simpa only [unsignedIncidenceMatrix] using
    (G.sum_incMatrix_apply_of_mem_edgeSet (R := Real) edge.2)

private theorem incidence_entry_sq
    (vertex : X) (edge : G.edgeSet) :
    unsignedIncidenceMatrix G vertex edge *
        unsignedIncidenceMatrix G vertex edge =
      unsignedIncidenceMatrix G vertex edge := by
  by_cases h : vertex ∈ (edge.1 : Sym2 X) <;> simp [h]

/-- The diagonal entries of `B Bᵀ` are root degrees. -/
theorem unsignedIncidenceMatrix_mul_transpose_apply_same (vertex : X) :
    (unsignedIncidenceMatrix G * (unsignedIncidenceMatrix G)ᵀ)
        vertex vertex = (G.degree vertex : Real) := by
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply]
  calc
    ∑ edge : G.edgeSet,
        unsignedIncidenceMatrix G vertex edge *
          unsignedIncidenceMatrix G vertex edge =
        ∑ edge : G.edgeSet, unsignedIncidenceMatrix G vertex edge := by
      apply Finset.sum_congr rfl
      intro edge _
      exact incidence_entry_sq G vertex edge
    _ = (G.degree vertex : Real) :=
      sum_unsignedIncidenceMatrix_row G vertex

/-- Adjacent distinct root vertices share exactly one actual root edge. -/
theorem unsignedIncidenceMatrix_mul_transpose_apply_of_adj
    {u v : X} (huv : G.Adj u v) :
    (unsignedIncidenceMatrix G * (unsignedIncidenceMatrix G)ᵀ) u v = 1 := by
  classical
  let edgeUV : G.edgeSet := ⟨s(u, v), huv⟩
  have hfilter :
      (Finset.univ.filter fun edge : G.edgeSet =>
        u ∈ (edge.1 : Sym2 X) ∧ v ∈ (edge.1 : Sym2 X)) = {edgeUV} := by
    ext edge
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hu, hv⟩
      apply Subtype.ext
      exact (Sym2.mem_and_mem_iff huv.ne).mp ⟨hu, hv⟩
    · rintro rfl
      simp [edgeUV]
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply, unsignedIncidenceMatrix_apply]
  calc
    ∑ edge : G.edgeSet,
        (if u ∈ (edge.1 : Sym2 X) then 1 else 0) *
          (if v ∈ (edge.1 : Sym2 X) then 1 else 0) =
        ∑ edge : G.edgeSet,
          if u ∈ (edge.1 : Sym2 X) ∧ v ∈ (edge.1 : Sym2 X)
          then (1 : Real) else 0 := by
      apply Finset.sum_congr rfl
      intro edge _
      by_cases hu : u ∈ (edge.1 : Sym2 X) <;>
        by_cases hv : v ∈ (edge.1 : Sym2 X) <;> simp [hu, hv]
    _ = ((Finset.univ.filter fun edge : G.edgeSet =>
          u ∈ (edge.1 : Sym2 X) ∧ v ∈ (edge.1 : Sym2 X)).card : Real) := by
      simpa using
        (Finset.sum_boole (R := Real)
          (fun edge : G.edgeSet =>
            u ∈ (edge.1 : Sym2 X) ∧ v ∈ (edge.1 : Sym2 X))
          (Finset.univ : Finset G.edgeSet))
    _ = 1 := by simp [hfilter]

/-- Distinct nonadjacent root vertices share no root edge. -/
theorem unsignedIncidenceMatrix_mul_transpose_apply_of_not_adj
    {u v : X} (huv : u ≠ v) (hnadj : ¬G.Adj u v) :
    (unsignedIncidenceMatrix G * (unsignedIncidenceMatrix G)ᵀ) u v = 0 := by
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro edge _
  simp only [Matrix.transpose_apply]
  by_cases hu : u ∈ (edge.1 : Sym2 X)
  · by_cases hv : v ∈ (edge.1 : Sym2 X)
    · exact (hnadj (G.adj_of_mem_incidenceSet huv
        ⟨edge.2, hu⟩ ⟨edge.2, hv⟩)).elim
    · simp [hv]
  · simp [hu]

/-- The root-side incidence Gram identity `B Bᵀ = D + A`. -/
theorem unsignedIncidenceMatrix_mul_transpose :
    unsignedIncidenceMatrix G * (unsignedIncidenceMatrix G)ᵀ =
      G.degMatrix Real + G.adjMatrix Real := by
  ext u v
  by_cases huv : u = v
  · subst v
    rw [unsignedIncidenceMatrix_mul_transpose_apply_same]
    simp [SimpleGraph.degMatrix, SimpleGraph.adjMatrix_apply]
  · by_cases hadj : G.Adj u v
    · rw [unsignedIncidenceMatrix_mul_transpose_apply_of_adj G hadj]
      simp [SimpleGraph.degMatrix, Matrix.diagonal_apply_ne _ huv,
        SimpleGraph.adjMatrix_apply, hadj]
    · rw [unsignedIncidenceMatrix_mul_transpose_apply_of_not_adj G huv hadj]
      simp [SimpleGraph.degMatrix, Matrix.diagonal_apply_ne _ huv,
        SimpleGraph.adjMatrix_apply, hadj]

/-- The diagonal entries of `Bᵀ B` equal two. -/
theorem transpose_unsignedIncidenceMatrix_mul_apply_same (edge : G.edgeSet) :
    ((unsignedIncidenceMatrix G)ᵀ * unsignedIncidenceMatrix G)
        edge edge = 2 := by
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply]
  calc
    ∑ vertex : X,
        unsignedIncidenceMatrix G vertex edge *
          unsignedIncidenceMatrix G vertex edge =
        ∑ vertex : X, unsignedIncidenceMatrix G vertex edge := by
      apply Finset.sum_congr rfl
      intro vertex _
      exact incidence_entry_sq G vertex edge
    _ = 2 := sum_unsignedIncidenceMatrix_column G edge

/-- Distinct adjacent line vertices, equivalently incident distinct root
edges, share exactly one endpoint. -/
theorem transpose_unsignedIncidenceMatrix_mul_apply_of_line_adj
    {edge other : G.edgeSet} (hadj : G.lineGraph.Adj edge other) :
    ((unsignedIncidenceMatrix G)ᵀ * unsignedIncidenceMatrix G)
        edge other = 1 := by
  classical
  obtain ⟨hne, shared, hsharedEdge, hsharedOther⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hadj
  have hfilter :
      (Finset.univ.filter fun vertex : X =>
        vertex ∈ (edge.1 : Sym2 X) ∧
          vertex ∈ (other.1 : Sym2 X)) = {shared} := by
    ext vertex
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hvertexEdge, hvertexOther⟩
      by_contra hvertex
      have hedgeEq : edge.1 = s(vertex, shared) :=
        (Sym2.mem_and_mem_iff hvertex).mp ⟨hvertexEdge, hsharedEdge⟩
      have hotherEq : other.1 = s(vertex, shared) :=
        (Sym2.mem_and_mem_iff hvertex).mp ⟨hvertexOther, hsharedOther⟩
      exact hne (Subtype.ext (hedgeEq.trans hotherEq.symm))
    · rintro rfl
      exact ⟨hsharedEdge, hsharedOther⟩
  rw [Matrix.mul_apply]
  simp only [Matrix.transpose_apply, unsignedIncidenceMatrix_apply]
  calc
    ∑ vertex : X,
        (if vertex ∈ (edge.1 : Sym2 X) then 1 else 0) *
          (if vertex ∈ (other.1 : Sym2 X) then 1 else 0) =
        ∑ vertex : X,
          if vertex ∈ (edge.1 : Sym2 X) ∧
              vertex ∈ (other.1 : Sym2 X)
          then (1 : Real) else 0 := by
      apply Finset.sum_congr rfl
      intro vertex _
      by_cases he : vertex ∈ (edge.1 : Sym2 X) <;>
        by_cases ho : vertex ∈ (other.1 : Sym2 X) <;> simp [he, ho]
    _ = ((Finset.univ.filter fun vertex : X =>
          vertex ∈ (edge.1 : Sym2 X) ∧
            vertex ∈ (other.1 : Sym2 X)).card : Real) := by
      simpa using
        (Finset.sum_boole (R := Real)
          (fun vertex : X =>
            vertex ∈ (edge.1 : Sym2 X) ∧
              vertex ∈ (other.1 : Sym2 X))
          (Finset.univ : Finset X))
    _ = 1 := by simp [hfilter]

/-- Distinct nonadjacent line vertices share no root endpoint. -/
theorem transpose_unsignedIncidenceMatrix_mul_apply_of_not_line_adj
    {edge other : G.edgeSet} (hne : edge ≠ other)
    (hnadj : ¬G.lineGraph.Adj edge other) :
    ((unsignedIncidenceMatrix G)ᵀ * unsignedIncidenceMatrix G)
        edge other = 0 := by
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro vertex _
  simp only [Matrix.transpose_apply]
  by_cases he : vertex ∈ (edge.1 : Sym2 X)
  · by_cases ho : vertex ∈ (other.1 : Sym2 X)
    · exact (hnadj (SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hne, ⟨vertex, he, ho⟩⟩)).elim
    · simp [ho]
  · simp [he]

/-- The line-side incidence Gram identity `Bᵀ B = 2I + A_{L(G)}`. -/
theorem transpose_unsignedIncidenceMatrix_mul :
    (unsignedIncidenceMatrix G)ᵀ * unsignedIncidenceMatrix G =
      (2 : Real) • (1 : Matrix G.edgeSet G.edgeSet Real) +
        G.lineGraph.adjMatrix Real := by
  ext edge other
  by_cases heq : edge = other
  · subst other
    rw [transpose_unsignedIncidenceMatrix_mul_apply_same]
    simp [SimpleGraph.adjMatrix_apply]
  · by_cases hadj : G.lineGraph.Adj edge other
    · rw [transpose_unsignedIncidenceMatrix_mul_apply_of_line_adj G hadj]
      simp [Matrix.one_apply, heq, SimpleGraph.adjMatrix_apply, hadj]
    · rw [transpose_unsignedIncidenceMatrix_mul_apply_of_not_line_adj
        G heq hadj]
      simp [Matrix.one_apply, heq, SimpleGraph.adjMatrix_apply, hadj]

end ILGProof.BackwardTransfer
