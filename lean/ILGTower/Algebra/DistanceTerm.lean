import Mathlib.Combinatorics.SimpleGraph.Metric
import ILGProof.BackwardTransfer.RootDistanceMatrices
import ILGTower.Algebra.CoherentTerm

/-!
# Coherent terms for finite graph-distance layers

This file builds the relation "joined by a walk of length at most `r`" from
identity and adjacency by a finite square-matrix recurrence.  Taking the
difference of consecutive layers gives an exact-distance relation.  The
construction is a `CoherentTerm`, so every fixed layer is transported by an
ordinary basis-algebra bridge without rectangular incidence provenance.

The semantic relation records reachability explicitly.  This avoids the
`SimpleGraph.dist = 0` convention for unreachable pairs; on a connected graph
it is exactly the ordinary natural-valued distance layer.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.DistanceTerm

open scoped BigOperators Matrix

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-! ## Semantic finite-distance relations -/

/-- There is a root walk of length at most `r` from `x` to `y`. -/
def Within (r : Nat) (x y : X) : Prop :=
  ∃ p : G.Walk x y, p.length ≤ r

/-- Exact reachable distance, expressed without the junk value of natural
distance on disconnected pairs. -/
def Exact : Nat → X → X → Prop
  | 0, x, y => x = y
  | r + 1, x, y => Within G (r + 1) x y ∧ ¬Within G r x y

theorem within_zero_iff (x y : X) :
    Within G 0 x y ↔ x = y := by
  constructor
  · rintro ⟨p, hp⟩
    exact p.eq_of_length_eq_zero (by omega)
  · rintro rfl
    exact ⟨.nil, by simp⟩

/-- A bounded walk either was already short enough, or is obtained by
appending one last edge to a bounded walk. -/
theorem within_succ_iff (r : Nat) (x y : X) :
    Within G (r + 1) x y ↔
      Within G r x y ∨
        ∃ z : X, Within G r x z ∧ G.Adj z y := by
  constructor
  · rintro ⟨p, hp⟩
    by_cases hshort : p.length ≤ r
    · exact Or.inl ⟨p, hshort⟩
    · have hpLength : p.length = r + 1 := by omega
      have hpNonNil : ¬p.Nil := by
        rw [SimpleGraph.Walk.not_nil_iff_lt_length]
        omega
      refine Or.inr ⟨p.penultimate, ⟨p.dropLast, ?_⟩,
        p.adj_penultimate hpNonNil⟩
      rw [p.length_dropLast]
      omega
  · rintro (⟨p, hp⟩ | ⟨z, ⟨p, hp⟩, hzy⟩)
    · exact ⟨p, hp.trans (Nat.le_succ r)⟩
    · refine ⟨p.concat hzy, ?_⟩
      rw [p.length_concat]
      omega

/-! ## Finite coherent syntax -/

/-- Indicator of the distance-at-most-`r` relation. -/
def withinTerm : Nat → CoherentTerm
  | 0 => .identity
  | r + 1 =>
      CoherentTerm.nonzero
        (.add (withinTerm r) (.mul (withinTerm r) .adjacency))

/-- Indicator of the exact reachable-distance-`r` relation. -/
def exactTerm : Nat → CoherentTerm
  | 0 => .identity
  | r + 1 => .sub (withinTerm (r + 1)) (withinTerm r)

private theorem predicateMatrix_nonneg
    (R : X → X → Prop) (x y : X) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases hR : R x y <;> simp [predicateMatrix, hR]

private theorem predicateMatrix_mul_nonneg
    (R S : X → X → Prop) (x y : X) :
    0 ≤ (predicateMatrix R * predicateMatrix S) x y := by
  rw [Matrix.mul_apply]
  exact Finset.sum_nonneg fun z _ ↦
    mul_nonneg (predicateMatrix_nonneg R x z)
      (predicateMatrix_nonneg S z y)

private theorem predicateMatrix_mul_pos_iff
    (R S : X → X → Prop) (x y : X) :
    0 < (predicateMatrix R * predicateMatrix S) x y ↔
      ∃ z : X, R x z ∧ S z y := by
  classical
  rw [Matrix.mul_apply]
  rw [Finset.sum_pos_iff_of_nonneg]
  · simp only [Finset.mem_univ, true_and]
    constructor
    · rintro ⟨z, hz⟩
      by_cases hR : R x z
      · by_cases hS : S z y
        · exact ⟨z, hR, hS⟩
        · simp [predicateMatrix, hS] at hz
      · simp [predicateMatrix, hR] at hz
    · rintro ⟨z, hR, hS⟩
      exact ⟨z, by simp [predicateMatrix, hR, hS]⟩
  · intro z _
    exact mul_nonneg (predicateMatrix_nonneg R x z)
      (predicateMatrix_nonneg S z y)

private theorem relationStep_nonneg
    (R S : X → X → Prop) (x y : X) :
    0 ≤ predicateMatrix R x y +
      (predicateMatrix R * predicateMatrix S) x y :=
  add_nonneg (predicateMatrix_nonneg R x y)
    (predicateMatrix_mul_nonneg R S x y)

private theorem relationStep_pos_iff
    (R S : X → X → Prop) (x y : X) :
    0 < predicateMatrix R x y +
        (predicateMatrix R * predicateMatrix S) x y ↔
      R x y ∨ ∃ z : X, R x z ∧ S z y := by
  constructor
  · intro hpos
    by_cases hR : R x y
    · exact Or.inl hR
    · right
      have hfirst : predicateMatrix R x y = 0 := by
        simp [predicateMatrix, hR]
      rw [hfirst, zero_add] at hpos
      exact (predicateMatrix_mul_pos_iff R S x y).mp hpos
  · rintro (hR | hRS)
    · have hfirst : 0 < predicateMatrix R x y := by
        simp [predicateMatrix, hR]
      exact add_pos_of_pos_of_nonneg hfirst
        (predicateMatrix_mul_nonneg R S x y)
    · have hsecond :
          0 < (predicateMatrix R * predicateMatrix S) x y :=
        (predicateMatrix_mul_pos_iff R S x y).mpr hRS
      exact add_pos_of_nonneg_of_pos (predicateMatrix_nonneg R x y) hsecond

/-! ## Exact matrix semantics -/

/-- The finite recurrence evaluates to the `0`--`1` relation of walks of
length at most `r`. -/
theorem withinTerm_matrix (r : Nat) :
    CoherentTerm.matrixEval G.Adj (withinTerm r) =
      predicateMatrix (Within G r) := by
  induction r with
  | zero =>
      classical
      ext x y
      simp only [withinTerm, CoherentTerm.matrixEval]
      by_cases hxy : x = y
      · subst y
        simp [predicateMatrix, within_zero_iff]
      · simp [predicateMatrix, within_zero_iff, hxy]
  | succ r ih =>
      ext x y
      simp only [withinTerm, CoherentTerm.nonzero,
        CoherentTerm.matrixEval]
      rw [ih]
      simp only [Matrix.add_apply]
      have hnonneg := relationStep_nonneg
        (Within G r) G.Adj x y
      have hpos := relationStep_pos_iff
        (Within G r) G.Adj x y
      rw [← within_succ_iff G r x y] at hpos
      by_cases hWithin : Within G (r + 1) x y
      · have hValuePos :
            0 < predicateMatrix (Within G r) x y +
              (predicateMatrix (Within G r) * predicateMatrix G.Adj) x y :=
          hpos.mpr hWithin
        rw [show nonzeroIndicatorValue
            (predicateMatrix (Within G r) x y +
              (predicateMatrix (Within G r) * predicateMatrix G.Adj) x y) =
              1 by
            simp only [nonzeroIndicatorValue,
              if_neg (ne_of_gt hValuePos)]]
        simp [predicateMatrix, hWithin]
      · have hValueNotPos :
            ¬0 < predicateMatrix (Within G r) x y +
              (predicateMatrix (Within G r) * predicateMatrix G.Adj) x y :=
          fun h ↦ hWithin (hpos.mp h)
        have hValueZero :
            predicateMatrix (Within G r) x y +
              (predicateMatrix (Within G r) * predicateMatrix G.Adj) x y = 0 :=
          le_antisymm (le_of_not_gt hValueNotPos) hnonneg
        rw [show nonzeroIndicatorValue
            (predicateMatrix (Within G r) x y +
              (predicateMatrix (Within G r) * predicateMatrix G.Adj) x y) =
              0 by
            simp only [nonzeroIndicatorValue, if_pos hValueZero]]
        simp [predicateMatrix, hWithin]

/-- Consecutive finite-distance indicators differ exactly on the new layer. -/
theorem exactTerm_matrix (r : Nat) :
    CoherentTerm.matrixEval G.Adj (exactTerm r) =
      predicateMatrix (Exact G r) := by
  cases r with
  | zero =>
      ext x y
      simp [exactTerm, Exact, CoherentTerm.matrixEval, predicateMatrix]
  | succ r =>
      rw [exactTerm]
      simp only [CoherentTerm.matrixEval,
        withinTerm_matrix G (r + 1), withinTerm_matrix G r]
      ext x y
      by_cases hNew : Within G (r + 1) x y
      · by_cases hOld : Within G r x y <;>
          simp [Exact, predicateMatrix, hNew, hOld]
      · have hOld : ¬Within G r x y := by
          rintro ⟨p, hp⟩
          exact hNew ⟨p, hp.trans (Nat.le_succ r)⟩
        simp [Exact, predicateMatrix, hNew, hOld]

/-! ## Relation to natural graph distance -/

/-- Every exact reachable-distance pair has the advertised natural distance. -/
theorem exact_implies_dist
    (r : Nat) {x y : X} (hExact : Exact G r x y) :
    G.dist x y = r := by
  cases r with
  | zero =>
      simp only [Exact] at hExact
      subst y
      simp
  | succ r =>
      rcases hExact with ⟨⟨p, hp⟩, hnotOld⟩
      have hReach : G.Reachable x y := p.reachable
      have hUpper : G.dist x y ≤ r + 1 :=
        (SimpleGraph.dist_le p).trans hp
      have hLower : r + 1 ≤ G.dist x y := by
        by_contra hnot
        have hlt : G.dist x y < r + 1 := by omega
        obtain ⟨q, hq⟩ := hReach.exists_walk_length_eq_dist
        apply hnotOld
        exact ⟨q, by omega⟩
      exact Nat.le_antisymm hUpper hLower

/-- On a connected graph the exact coherent term is literally the ordinary
natural-valued distance matrix. -/
theorem exactTerm_matrix_eq_rootDistanceMatrix
    (hConnected : G.Connected) (r : Nat) :
    CoherentTerm.matrixEval G.Adj (exactTerm r) =
      ILGProof.BackwardTransfer.rootDistanceMatrix G r := by
  rw [exactTerm_matrix G r]
  ext x y
  by_cases hExact : Exact G r x y
  · have hDist := exact_implies_dist G r hExact
    simp [predicateMatrix, hExact,
      ILGProof.BackwardTransfer.rootDistanceMatrix, hDist]
  · have hDistNe : G.dist x y ≠ r := by
      intro hDist
      apply hExact
      cases r with
      | zero =>
          exact (hConnected x y).dist_eq_zero_iff.mp hDist
      | succ r =>
          obtain ⟨p, hp⟩ := (hConnected x y).exists_walk_length_eq_dist
          refine ⟨⟨p, by omega⟩, ?_⟩
          rintro ⟨q, hq⟩
          have hqLower := SimpleGraph.dist_le q
          omega
    simp [predicateMatrix, hExact,
      ILGProof.BackwardTransfer.rootDistanceMatrix, hDistNe]

/-! ## Bridge transport -/

universe v

variable {Y C D : Type*}
variable [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : ILGProof.PairRefinement.StablePairPartition X C}
variable {Q : ILGProof.PairRefinement.StablePairPartition Y D}
variable {adjY : Y → Y → Prop} {e : C ≃ D}

/-- Every fixed finite exact-distance expression is transported by the
ordinary square basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_exactTerm
    (B : BasisAlgebraBridge P Q G.Adj adjY e)
    (r : Nat) :
    ILGProof.PairRefinement.StablePairPartition.basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (exactTerm r)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (exactTerm r) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (exactTerm r)

end ILGTower.Algebra.DistanceTerm
