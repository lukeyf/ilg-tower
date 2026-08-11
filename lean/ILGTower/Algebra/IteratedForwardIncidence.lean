import ILGTower.Algebra.ForwardIncidence
import ILGTower.Graph.IteratedLineGraph

/-!
# Iterated forward incidence on the actual line-graph carriers

For a packaged finite simple graph `G`, let `B_r` be the unsigned incidence
matrix from `L^r(G)` to `L^(r+1)(G)`.  This file defines the dependent product

`C_r = B_0 B_1 ... B_(r-1)`

as a matrix from root vertices to the literal carrier of `L^r(G)`.  It then
defines the iterated forward lift

`M ↦ C_rᵀ M C_r`

and proves its exact one-step recurrence through `B_r`.  These are genuine
line-graph matrices; no artificial carrier or adjacency is introduced.

This file is deliberately algebraic.  It does not yet identify which
columns are shortest-path histories, nor assert coherent membership or
transport of the iterated lift.  Those are the next provenance-sensitive
steps.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.IteratedForwardIncidence

open scoped BigOperators Matrix
open ILGProof.BackwardTransfer
open ILGTower.Algebra.ForwardIncidence

universe u

/-! ## Dependent line levels and their incidence matrices -/

/-- Vertex carrier at line depth `r`. -/
abbrev LevelVertex (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  (G.iteratedLineGraph r).Vertex

/-- Simple graph at line depth `r`. -/
abbrev levelGraph (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  (G.iteratedLineGraph r).graph

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex :=
  Classical.decEq _

local instance levelAdjDecidable
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    DecidableRel (levelGraph G r).Adj :=
  Classical.decRel _

/-- Unsigned incidence from line depth `r` to line depth `r+1`. -/
noncomputable def levelIncidence
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    Matrix (LevelVertex G r) (LevelVertex G (r + 1)) ℝ :=
  unsignedIncidenceMatrix (levelGraph G r)

@[simp]
theorem levelIncidence_apply
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (x : LevelVertex G r) (e : LevelVertex G (r + 1)) :
    levelIncidence G r x e =
      if x ∈ (e.1 : Sym2 (LevelVertex G r)) then 1 else 0 := by
  exact unsignedIncidenceMatrix_apply (levelGraph G r) x e

/-! ## Root ancestry matrix -/

/-- The dependent product of all unsigned incidence matrices from the root
to line depth `r`. -/
noncomputable def ancestryMatrix
    (G : FiniteSimpleGraph.{u}) :
    (r : Nat) → Matrix G.Vertex (LevelVertex G r) ℝ
  | 0 => fun x y ↦ if x = y then 1 else 0
  | r + 1 => ancestryMatrix G r * levelIncidence G r

@[simp]
theorem ancestryMatrix_zero (G : FiniteSimpleGraph.{u}) :
    ancestryMatrix G 0 = (1 : Matrix G.Vertex G.Vertex ℝ) :=
  by
    classical
    ext x y
    simp [ancestryMatrix, Matrix.one_apply]

@[simp]
theorem ancestryMatrix_succ
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    ancestryMatrix G (r + 1) =
      ancestryMatrix G r * levelIncidence G r :=
  rfl

/-- Entrywise ancestry recurrence: the weight of a root vertex in a new
line vertex is the sum of its weights in the two parent histories. -/
theorem ancestryMatrix_succ_apply
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (x : G.Vertex) (e : LevelVertex G (r + 1)) :
    ancestryMatrix G (r + 1) x e =
      ∑ y : LevelVertex G r,
        ancestryMatrix G r x y * levelIncidence G r y e := by
  rw [ancestryMatrix_succ, Matrix.mul_apply]

/-- Incidence weights are nonnegative. -/
theorem levelIncidence_nonneg
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (x : LevelVertex G r) (e : LevelVertex G (r + 1)) :
    0 ≤ levelIncidence G r x e := by
  rw [levelIncidence_apply]
  split <;> norm_num

/-- Every ancestry weight is nonnegative. -/
theorem ancestryMatrix_nonneg
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (x : G.Vertex) (h : LevelVertex G r) :
    0 ≤ ancestryMatrix G r x h := by
  induction r with
  | zero =>
      by_cases hx : x = h <;> simp [ancestryMatrix, hx]
  | succ r ih =>
      rw [ancestryMatrix_succ_apply]
      apply Finset.sum_nonneg
      intro y _
      exact mul_nonneg (ih y) (levelIncidence_nonneg G r y h)

/-- Every line vertex has exactly two parents at the preceding level. -/
theorem sum_levelIncidence_column
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (e : LevelVertex G (r + 1)) :
    ∑ x : LevelVertex G r, levelIncidence G r x e = (2 : ℝ) := by
  simpa only [levelIncidence] using
    sum_unsignedIncidenceMatrix_column (levelGraph G r) e

/-- The total root-ancestry weight of every depth-`r` history is `2^r`.
This is the mass form of the Pascal recurrence. -/
theorem sum_ancestryMatrix_column
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) :
    ∑ x : G.Vertex, ancestryMatrix G r x h = (2 : ℝ) ^ r := by
  induction r with
  | zero =>
      simp [ancestryMatrix]
  | succ r ih =>
      simp only [ancestryMatrix_succ_apply]
      rw [Finset.sum_comm]
      calc
        (∑ y : LevelVertex G r, ∑ x : G.Vertex,
            ancestryMatrix G r x y * levelIncidence G r y h) =
            ∑ y : LevelVertex G r,
              (∑ x : G.Vertex, ancestryMatrix G r x y) *
                levelIncidence G r y h := by
          apply Finset.sum_congr rfl
          intro y _
          rw [Finset.sum_mul]
        _ = ∑ y : LevelVertex G r,
              (2 : ℝ) ^ r * levelIncidence G r y h := by
          apply Finset.sum_congr rfl
          intro y _
          rw [ih y]
        _ = (2 : ℝ) ^ r *
              ∑ y : LevelVertex G r, levelIncidence G r y h := by
          rw [Finset.mul_sum]
        _ = (2 : ℝ) ^ (r + 1) := by
          rw [sum_levelIncidence_column]
          ring

/-! ## Iterated forward lift -/

/-- Lift a root matrix to the actual pair carrier at line depth `r`. -/
noncomputable def iteratedForwardLift
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    Matrix (LevelVertex G r) (LevelVertex G r) ℝ :=
  (ancestryMatrix G r)ᵀ * M * ancestryMatrix G r

@[simp]
theorem iteratedForwardLift_zero
    (G : FiniteSimpleGraph.{u}) (M : Matrix G.Vertex G.Vertex ℝ) :
    iteratedForwardLift G 0 M = M := by
  classical
  ext a b
  simp [iteratedForwardLift, ancestryMatrix, Matrix.mul_apply]

/-- Exact entry expansion against the two root ancestry columns. -/
theorem iteratedForwardLift_apply
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ)
    (a b : LevelVertex G r) :
    iteratedForwardLift G r M a b =
      ∑ x : G.Vertex, ∑ y : G.Vertex,
        ancestryMatrix G r x a * M x y * ancestryMatrix G r y b := by
  classical
  rw [iteratedForwardLift, Matrix.mul_apply]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
  rw [Finset.sum_comm]

/-- **Actual-line recurrence.**  Advancing one line level is precisely one
application of the one-step forward-incidence lift to the matrix already
present at the previous level. -/
theorem iteratedForwardLift_succ
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    iteratedForwardLift G (r + 1) M =
      forwardIncidenceLift (levelGraph G r)
        (iteratedForwardLift G r M) := by
  classical
  have hIncidence : levelIncidence G r =
      unsignedIncidenceMatrix (levelGraph G r) := by
    ext x e
    simp only [levelIncidence_apply, unsignedIncidenceMatrix_apply]
  unfold iteratedForwardLift forwardIncidenceLift
  rw [ancestryMatrix_succ, Matrix.transpose_mul, hIncidence]
  simp only [Matrix.mul_assoc]
  ext e f
  rfl

/-! ## Linear and transpose structure -/

@[simp]
theorem iteratedForwardLift_zeroMatrix
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    iteratedForwardLift G r (0 : Matrix G.Vertex G.Vertex ℝ) = 0 := by
  simp [iteratedForwardLift]

@[simp]
theorem iteratedForwardLift_add
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (M N : Matrix G.Vertex G.Vertex ℝ) :
    iteratedForwardLift G r (M + N) =
      iteratedForwardLift G r M + iteratedForwardLift G r N := by
  simp [iteratedForwardLift, Matrix.mul_add, Matrix.add_mul]

@[simp]
theorem iteratedForwardLift_smul
    (G : FiniteSimpleGraph.{u}) (r : Nat) (c : ℝ)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    iteratedForwardLift G r (c • M) =
      c • iteratedForwardLift G r M := by
  simp [iteratedForwardLift, Matrix.mul_smul, Matrix.smul_mul]

@[simp]
theorem iteratedForwardLift_transpose
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    iteratedForwardLift G r M.transpose =
      (iteratedForwardLift G r M).transpose := by
  simp [iteratedForwardLift, Matrix.transpose_mul, Matrix.mul_assoc]

end ILGTower.Algebra.IteratedForwardIncidence
