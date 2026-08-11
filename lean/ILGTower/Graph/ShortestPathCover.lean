import ILGTower.Graph.ShortestPathHistory

/-!
# A semantic shortest-path cover from an ancestry Gram

Let `R` be a root relation and let `C_r` be the unsigned ancestry matrix
from root vertices to the actual carrier of `L^r(G)`.  The diagonal entry

`(C_rᵀ · 1_R · C_r)(h,h)`

is positive exactly when the root support of `h` contains an `R`-related
ordered pair.  If every pair in `R` has root distance `r`, compactness of a
line history forces such an `h` to be a saturated shortest-path history.

For a directed `R`, the full matrix `C_rᵀ · 1_R · C_r` need not be symmetric
or positive semidefinite; only its nonnegative diagonal ancestry sandwich is
used here.

This module proves that exact matrix semantics and packages the resulting
zero-one diagonal selector.  It deliberately does **not** claim that the
rectangular ancestry Gram belongs to, or is transported by, the stable
coherent algebra.  That provenance statement is a separate remaining
compiler obligation.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.ShortestPathCover

open scoped BigOperators Matrix

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.LineHistorySupport

universe u

local instance shortestPathCoverVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance shortestPathCoverAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The diagonal ancestry score -/

/-- Diagonal entry of the forward ancestry sandwich of a root relation. -/
noncomputable def relationScore
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) : ℝ :=
  iteratedForwardLift G r (predicateMatrix R) h h

/-- A history is selected when its ancestry Gram score is positive. -/
def Selected
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) : Prop :=
  0 < relationScore G r R h

local instance selectedDecidable
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) : Decidable (Selected G r R h) :=
  Classical.propDecidable _

/-- The `0`--`1` diagonal matrix selecting histories with positive score. -/
noncomputable def selectorMatrix
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop) :
    Matrix (LevelVertex G r) (LevelVertex G r) ℝ :=
  predicateMatrix fun h k ↦ h = k ∧ Selected G r R h

private theorem predicateMatrix_nonneg
    {X : Type*} (R : X → X → Prop) (x y : X) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases hR : R x y <;> simp [predicateMatrix, hR]

private theorem ancestryRelationTerm_nonneg
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) (x y : G.Vertex) :
    0 ≤ ancestryMatrix G r x h * predicateMatrix R x y *
      ancestryMatrix G r y h :=
  mul_nonneg
    (mul_nonneg (ancestryMatrix_nonneg G r x h)
      (predicateMatrix_nonneg R x y))
    (ancestryMatrix_nonneg G r y h)

/-- Every diagonal ancestry-relation score is nonnegative. -/
theorem relationScore_nonneg
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) :
    0 ≤ relationScore G r R h := by
  rw [relationScore, iteratedForwardLift_apply]
  exact Finset.sum_nonneg fun x _ ↦
    Finset.sum_nonneg fun y _ ↦
      ancestryRelationTerm_nonneg G r R h x y

/-! ## Exact positive-support semantics -/

/-- The diagonal score is positive exactly when the root support contains
an ordered pair belonging to `R`. -/
theorem relationScore_pos_iff
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) :
    0 < relationScore G r R h ↔
      ∃ x ∈ rootSupport G r h,
        ∃ y ∈ rootSupport G r h, R x y := by
  classical
  rw [relationScore, iteratedForwardLift_apply]
  constructor
  · intro hpos
    obtain ⟨x, _hxMem, hxPos⟩ :=
      (Finset.sum_pos_iff_of_nonneg
        (fun x _ ↦ Finset.sum_nonneg fun y _ ↦
          ancestryRelationTerm_nonneg G r R h x y)).mp hpos
    obtain ⟨y, _hyMem, hxyPos⟩ :=
      (Finset.sum_pos_iff_of_nonneg
        (fun y _ ↦ ancestryRelationTerm_nonneg G r R h x y)).mp hxPos
    have hR : R x y := by
      by_contra hnot
      simp [predicateMatrix, hnot] at hxyPos
    have hproduct :
        0 < ancestryMatrix G r x h * ancestryMatrix G r y h := by
      simpa [predicateMatrix, hR] using hxyPos
    rcases (mul_pos_iff.mp hproduct) with hpositive | hnegative
    · exact ⟨x, (mem_rootSupport_iff G r h x).mpr hpositive.1,
        y, (mem_rootSupport_iff G r h y).mpr hpositive.2, hR⟩
    · exact False.elim
        ((not_lt_of_ge (ancestryMatrix_nonneg G r x h)) hnegative.1)
  · rintro ⟨x, hx, y, hy, hR⟩
    apply (Finset.sum_pos_iff_of_nonneg
      (fun x _ ↦ Finset.sum_nonneg fun y _ ↦
        ancestryRelationTerm_nonneg G r R h x y)).mpr
    refine ⟨x, Finset.mem_univ x, ?_⟩
    apply (Finset.sum_pos_iff_of_nonneg
      (fun y _ ↦ ancestryRelationTerm_nonneg G r R h x y)).mpr
    refine ⟨y, Finset.mem_univ y, ?_⟩
    have hxPos := (mem_rootSupport_iff G r h x).mp hx
    have hyPos := (mem_rootSupport_iff G r h y).mp hy
    simpa [predicateMatrix, hR] using mul_pos hxPos hyPos

/-- Selected histories are exactly histories whose support contains an
`R`-related ordered pair. -/
theorem selected_iff_exists_support_pair
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) :
    Selected G r R h ↔
      ∃ x ∈ rootSupport G r h,
        ∃ y ∈ rootSupport G r h, R x y :=
  relationScore_pos_iff G r R h

/-! ## Shortest-path consequence -/

/-- A relation is concentrated at the natural-valued root distance `r`.
At `r = 0`, `SimpleGraph.dist` also assigns zero to unreachable pairs; the
later co-support hypothesis supplies the path needed by the theorem. -/
def AtDistance
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop) : Prop :=
  ∀ ⦃x y⦄, R x y → G.graph.dist x y = r

/-- If `R` is concentrated at distance `r`, every selected history is
exactly supported on a shortest path joining an `R`-pair. -/
theorem selected_iff_exists_shortestPath
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (hDistance : AtDistance G r R)
    (h : LevelVertex G r) :
    Selected G r R h ↔
      ∃ x y : G.Vertex, R x y ∧
        ∃ p : G.graph.Walk x y,
          p.IsPath ∧ p.length = r ∧
            p.length = G.graph.dist x y ∧
            p.support.toFinset = rootSupport G r h := by
  rw [selected_iff_exists_support_pair]
  constructor
  · rintro ⟨x, hx, y, hy, hR⟩
    obtain ⟨p, hpPath, hpLength, hpSupport⟩ :=
      exists_shortestPath_support_eq_rootSupport G r h hx hy
        (hDistance hR)
    exact ⟨x, y, hR, p, hpPath, hpLength,
      hpLength.trans (hDistance hR).symm, hpSupport⟩
  · rintro ⟨x, y, hR, p, _hpPath, _hpLength, _hpShortest, hpSupport⟩
    refine ⟨x, ?_, y, ?_, hR⟩
    · rw [← hpSupport, List.mem_toFinset]
      exact p.start_mem_support
    · rw [← hpSupport, List.mem_toFinset]
      exact p.end_mem_support

/-! ## The zero-one diagonal matrix -/

@[simp]
theorem selectorMatrix_apply
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h k : LevelVertex G r) :
    selectorMatrix G r R h k =
      if h = k ∧ Selected G r R h then 1 else 0 :=
  by
    classical
    simp [selectorMatrix, predicateMatrix]

@[simp]
theorem selectorMatrix_diag
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h : LevelVertex G r) :
    selectorMatrix G r R h h =
      if Selected G r R h then 1 else 0 := by
  simp [selectorMatrix_apply]

theorem selectorMatrix_apply_eq_one_iff
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (h k : LevelVertex G r) :
    selectorMatrix G r R h k = 1 ↔
      h = k ∧ Selected G r R h := by
  by_cases hsel : h = k ∧ Selected G r R h <;>
    simp [selectorMatrix_apply, hsel]

theorem selectorMatrix_apply_eq_one_iff_shortestPath
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (R : G.Vertex → G.Vertex → Prop)
    (hDistance : AtDistance G r R)
    (h k : LevelVertex G r) :
    selectorMatrix G r R h k = 1 ↔
      h = k ∧
        ∃ x y : G.Vertex, R x y ∧
          ∃ p : G.graph.Walk x y,
            p.IsPath ∧ p.length = r ∧
              p.length = G.graph.dist x y ∧
              p.support.toFinset = rootSupport G r h := by
  rw [selectorMatrix_apply_eq_one_iff]
  exact and_congr_right fun _ ↦
    selected_iff_exists_shortestPath G r R hDistance h

end ILGTower.ShortestPathCover
