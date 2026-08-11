import ILGTower.Algebra.DistanceTerm
import ILGTower.Algebra.EvenForwardAncestryTerm
import ILGTower.Graph.ShortestPathCover

/-!
# A square coherent selector for saturated even histories

At virtual depth `m`, evaluate the exact root-distance-`2m` relation and
apply the genuine square even-ancestry compiler.  Its diagonal entry at a
history `h` is

`sum_{x,y} C_{2m}(x,h) 1[dist(x,y)=2m] C_{2m}(y,h)`.

The summands are nonnegative.  Consequently the diagonal is positive
exactly when the root support of `h` contains a pair at distance `2m`.
Compactness and connectedness of line-history supports then say exactly
that the whole support is the vertex set of a shortest path of length
`2m`.  Hadamard multiplication by identity followed by the nonzero
indicator therefore gives an honest diagonal zero--one saturation selector.

The construction uses only square `CoherentTerm` syntax.  In particular,
its transport is the ordinary structural basis-algebra transport; no
rectangular ancestry provenance is assumed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenShortestPathSelector

open scoped BigOperators Matrix

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.DistanceTerm
open ILGTower.Algebra.EvenForwardAncestryTerm
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.EvenHistoryWindows
open ILGTower.LineHistorySupport
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u

local instance evenSelectorVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance evenSelectorAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Semantic saturation -/

/-- The transported root support contains a pair attaining the maximum
possible distance `2m`. -/
def HasGeodesicDiameterPair
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) : Prop :=
  ∃ x ∈ evenRootSupport G m h,
    ∃ y ∈ evenRootSupport G m h, G.graph.dist x y = 2 * m

/-- A saturated even history: its entire transported root support is the
vertex set of a shortest path whose length is the literal depth `2m`. -/
def IsSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) : Prop :=
  ∃ x y : G.Vertex, ∃ p : G.graph.Walk x y,
    p.IsPath ∧ p.length = 2 * m ∧ G.graph.dist x y = 2 * m ∧
      p.support.toFinset = evenRootSupport G m h

local instance isSaturatedDecidable
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : EvenVertex G m) :
    Decidable (IsSaturated G m h) :=
  Classical.propDecidable _

/-- The diameter-pair and full shortest-path-support definitions of
saturation agree.  This is where compactness and connectedness of a line
history's root support enter. -/
theorem hasGeodesicDiameterPair_iff_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : EvenVertex G m) :
    HasGeodesicDiameterPair G m h ↔ IsSaturated G m h := by
  simpa only [HasGeodesicDiameterPair, IsSaturated, evenRootSupport] using
    exists_support_pair_dist_eq_depth_iff_exists_shortestPath
      G (2 * m) (evenHistoryEquiv G m h)

/-- Virtual depth zero is handled uniformly: its singleton root support is
the support of the length-zero path. -/
theorem isSaturated_zero
    (G : FiniteSimpleGraph.{u}) (h : EvenVertex G 0) :
    IsSaturated G 0 h := by
  rw [← hasGeodesicDiameterPair_iff_isSaturated]
  refine ⟨h, ?_, h, ?_, by simp⟩
  · unfold evenRootSupport
    rw [mem_rootSupport_zero_iff, evenHistoryEquiv_zero_apply]
  · unfold evenRootSupport
    rw [mem_rootSupport_zero_iff, evenHistoryEquiv_zero_apply]

/-! ## The square score and selector terms -/

/-- Square coherent ancestry lift of the exact root-distance-`2m` layer. -/
def evenSaturationScoreTerm (m : Nat) : CoherentTerm :=
  evenAncestryLiftTerm m (exactTerm (2 * m))

/-- Diagonal zero--one selector of saturated virtual-depth-`m` histories.
The Hadamard product with identity deletes every off-diagonal score before
the nonzero indicator is applied. -/
def evenSaturationSelectorTerm (m : Nat) : CoherentTerm :=
  CoherentTerm.nonzero
    (.hadamard .identity (evenSaturationScoreTerm m))

/-! ## Exact score semantics -/

/-- Matrix semantics of the square score before taking its diagonal. -/
theorem evenSaturationScoreTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) =
      evenIteratedForwardLift G m
        (predicateMatrix (Exact G.graph (2 * m))) := by
  rw [evenSaturationScoreTerm,
    evenAncestryLiftTerm_matrix G m P,
    exactTerm_matrix G.graph (2 * m)]

/-- Pointwise score semantics in the literal depth-`2m` ancestry spelling. -/
theorem evenSaturationScoreTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h k =
      iteratedForwardLift G (2 * m)
        (predicateMatrix (Exact G.graph (2 * m)))
        (evenHistoryEquiv G m h) (evenHistoryEquiv G m k) := by
  rw [evenSaturationScoreTerm,
    evenAncestryLiftTerm_matrix_apply G m P,
    exactTerm_matrix G.graph (2 * m)]

/-- A score diagonal is exactly the semantic ancestry-relation score from
`ShortestPathCover`, reindexed to the recursive even carrier. -/
theorem evenSaturationScoreTerm_diag
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h h =
      relationScore G (2 * m) (Exact G.graph (2 * m))
        (evenHistoryEquiv G m h) := by
  rw [evenSaturationScoreTerm_apply G m P]
  rfl

/-- Every score diagonal is nonnegative, including at virtual depth zero. -/
theorem evenSaturationScoreTerm_diag_nonneg
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    0 ≤ CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h h := by
  rw [evenSaturationScoreTerm_diag G m P]
  exact relationScore_nonneg G (2 * m) (Exact G.graph (2 * m))
    (evenHistoryEquiv G m h)

/-- Exact-distance and natural-distance agree for two vertices in one line
history support.  The reverse implication uses the shortest path supplied by
support compactness; no connectedness assumption on the whole root graph is
needed. -/
private theorem exact_iff_dist_of_mem_rootSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat) (h : LevelVertex G r)
    {x y : G.Vertex}
    (hx : x ∈ rootSupport G r h) (hy : y ∈ rootSupport G r h) :
    Exact G.graph r x y ↔ G.graph.dist x y = r := by
  constructor
  · exact exact_implies_dist G.graph r
  · intro hDist
    obtain ⟨p, _hpPath, hpLength, _hpSupport⟩ :=
      exists_shortestPath_support_eq_rootSupport G r h hx hy hDist
    cases r with
    | zero =>
        simp only [Exact]
        exact p.eq_of_length_eq_zero hpLength
    | succ r =>
        refine ⟨⟨p, hpLength.le⟩, ?_⟩
        rintro ⟨q, hqLength⟩
        have hqLower : G.graph.dist x y ≤ q.length :=
          SimpleGraph.dist_le q
        omega

/-- **Positive-diagonal semantics.**  The score is positive exactly when
the transported root support contains two vertices at distance `2m`. -/
theorem evenSaturationScoreTerm_diag_pos_iff_geodesicDiameterPair
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    0 < CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h h ↔
      HasGeodesicDiameterPair G m h := by
  rw [evenSaturationScoreTerm_diag G m P,
    relationScore_pos_iff]
  constructor
  · rintro ⟨x, hx, y, hy, hExact⟩
    refine ⟨x, hx, y, hy, ?_⟩
    exact exact_implies_dist G.graph (2 * m) hExact
  · rintro ⟨x, hx, y, hy, hDist⟩
    refine ⟨x, hx, y, hy, ?_⟩
    exact (exact_iff_dist_of_mem_rootSupport G (2 * m)
      (evenHistoryEquiv G m h) hx hy).2 hDist

/-- Equivalently, positivity says that the whole history is saturated by a
shortest path. -/
theorem evenSaturationScoreTerm_diag_pos_iff_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    0 < CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h h ↔
      IsSaturated G m h := by
  rw [evenSaturationScoreTerm_diag_pos_iff_geodesicDiameterPair G m P,
    hasGeodesicDiameterPair_iff_isSaturated]

/-- Nonvanishing of a score diagonal is also exactly saturation.  This uses
the global nonnegativity theorem and justifies applying the nonzero selector. -/
theorem evenSaturationScoreTerm_diag_ne_zero_iff_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationScoreTerm m) h h ≠ 0 ↔
      IsSaturated G m h := by
  constructor
  · intro hne
    apply (evenSaturationScoreTerm_diag_pos_iff_isSaturated G m P h).1
    exact lt_of_le_of_ne
      (evenSaturationScoreTerm_diag_nonneg G m P h) (Ne.symm hne)
  · intro hSat
    exact ne_of_gt
      ((evenSaturationScoreTerm_diag_pos_iff_isSaturated G m P h).2 hSat)

/-! ## Exact zero--one selector semantics -/

/-- The coherent selector is the diagonal predicate matrix of saturated
histories.  In particular, every off-diagonal entry is zero. -/
theorem evenSaturationSelectorTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationSelectorTerm m) h k =
      if h = k ∧ IsSaturated G m h then 1 else 0 := by
  classical
  unfold evenSaturationSelectorTerm CoherentTerm.nonzero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply]
  by_cases hhk : h = k
  · subst k
    simp only [predicateMatrix]
    by_cases hSat : IsSaturated G m h
    · have hne :=
        (evenSaturationScoreTerm_diag_ne_zero_iff_isSaturated
          G m P h).2 hSat
      simp [nonzeroIndicatorValue, hne, hSat]
    · have hzero :
          CoherentTerm.matrixEval (evenGraph G m).Adj
              (evenSaturationScoreTerm m) h h = 0 := by
        apply not_ne_iff.mp
        intro hne
        exact hSat
          ((evenSaturationScoreTerm_diag_ne_zero_iff_isSaturated
            G m P h).1 hne)
      simp [nonzeroIndicatorValue, hzero, hSat]
  · simp [predicateMatrix, hhk, nonzeroIndicatorValue]

/-- Matrix-level form of the saturation selector semantics. -/
theorem evenSaturationSelectorTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (evenSaturationSelectorTerm m) =
      predicateMatrix
        (fun h k : EvenVertex G m ↦ h = k ∧ IsSaturated G m h) := by
  ext h k
  rw [evenSaturationSelectorTerm_apply G m P]
  simp [predicateMatrix]

/-- At virtual depth zero every history is saturated, so the selector is
exactly identity rather than a special multiplicity-dependent value. -/
theorem evenSaturationSelectorTerm_zero_matrix
    (G : FiniteSimpleGraph.{u}) :
    CoherentTerm.matrixEval G.graph.Adj
        (evenSaturationSelectorTerm 0) =
      (1 : Matrix G.Vertex G.Vertex ℝ) := by
  classical
  ext h k
  change
    nonzeroIndicatorValue
        (predicateMatrix (fun x y : G.Vertex ↦ x = y) h k *
          predicateMatrix (fun x y : G.Vertex ↦ x = y) h k) =
      (1 : Matrix G.Vertex G.Vertex ℝ) h k
  by_cases hhk : h = k <;>
    simp [predicateMatrix, nonzeroIndicatorValue, Matrix.one_apply, hhk]

/-! ## Structural bridge transport -/

universe v w

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {S : StablePairPartition V C} {T : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every fixed even saturation selector is transported structurally by an
ordinary square basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_evenSaturationSelectorTerm
    (B : BasisAlgebraBridge S T adjV adjY e) (m : Nat) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (evenSaturationSelectorTerm m)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (evenSaturationSelectorTerm m) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B
    (evenSaturationSelectorTerm m)

end ILGTower.EvenShortestPathSelector
