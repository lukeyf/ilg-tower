import ILGTower.Algebra.DistanceTerm
import ILGTower.Algebra.OddForwardAncestry
import ILGTower.Graph.ShortestPathCover

/-!
# A supplied-term shortest-path selector for odd histories

At odd line depth `2m+1`, let `q` be a supplied square coherent term on
`L(G)` whose matrix semantics is

`B_Gᵀ · 1[exact root distance 2m+1] · B_G`.

Applying the verified even ancestry compiler rooted at `L(G)` realizes the
genuine odd ancestry sandwich.  Its diagonal is nonnegative and nonzero
exactly when the literal root support of the odd history contains a pair at
root distance `2m+1`.  The compact connected-support theorem then identifies
this with the whole support being a shortest root path of that length.

The construction deliberately treats `q` and its exact matrix equation as
inputs.  It neither constructs `q` nor claims that it is shared or transported
by a bridge.  All distances below are distances in the root graph `G`; no
line-graph distance is used.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddShortestPathSelector

open scoped BigOperators Matrix

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.DistanceTerm
open ILGTower.Algebra.EvenForwardAncestryTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.LineHistorySupport
open ILGTower.NestedCenterBlocks
open ILGTower.ShortestPathCover

universe u

local instance oddSelectorVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddSelectorAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Semantic odd saturation -/

/-- Literal root support of a recursive odd history. -/
noncomputable def oddRootSupport
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (h : OddVertex G m) : Finset G.Vertex :=
  rootSupport G (2 * m + 1) (oddHistoryEquiv G m h)

/-- Membership in odd root support is positivity of the reindexed genuine
odd ancestry column. -/
@[simp]
theorem mem_oddRootSupport_iff
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (h : OddVertex G m) (x : G.Vertex) :
    x ∈ oddRootSupport G m h ↔ 0 < oddAncestryMatrix G m x h := by
  unfold oddRootSupport oddAncestryMatrix
  exact mem_rootSupport_iff G (2 * m + 1) (oddHistoryEquiv G m h) x

/-- The root support contains a pair attaining the maximum possible odd
history distance `2m+1`. -/
def HasOddGeodesicDiameterPair
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (h : OddVertex G m) : Prop :=
  ∃ x ∈ oddRootSupport G m h,
    ∃ y ∈ oddRootSupport G m h, G.graph.dist x y = 2 * m + 1

/-- A saturated odd history: its whole literal root support is the vertex
set of a shortest path of length `2m+1`. -/
def IsOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (h : OddVertex G m) : Prop :=
  ∃ x y : G.Vertex, ∃ p : G.graph.Walk x y,
    p.IsPath ∧ p.length = 2 * m + 1 ∧
      G.graph.dist x y = 2 * m + 1 ∧
        p.support.toFinset = oddRootSupport G m h

local instance isOddSaturatedDecidable
    (G : FiniteSimpleGraph.{u}) (m : ℕ) (h : OddVertex G m) :
    Decidable (IsOddSaturated G m h) :=
  Classical.propDecidable _

/-- Diameter-pair and full shortest-path-support saturation agree for odd
histories.  No whole-graph connectedness hypothesis is required. -/
theorem hasOddGeodesicDiameterPair_iff_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : ℕ) (h : OddVertex G m) :
    HasOddGeodesicDiameterPair G m h ↔ IsOddSaturated G m h := by
  simpa only [HasOddGeodesicDiameterPair, IsOddSaturated, oddRootSupport] using
    exists_support_pair_dist_eq_depth_iff_exists_shortestPath
      G (2 * m + 1) (oddHistoryEquiv G m h)

/-- Every actual root edge, viewed as an odd history at `m=0`, is saturated
by the length-one path between its two distinct endpoints. -/
theorem isOddSaturated_zero
    (G : FiniteSimpleGraph.{u}) (h : OddVertex G 0) :
    IsOddSaturated G 0 h := by
  rw [← hasOddGeodesicDiameterPair_iff_isOddSaturated]
  let e : G.graph.edgeSet := h
  let x : G.Vertex := e.1.out.1
  have hxEdge : x ∈ (e.1 : Sym2 G.Vertex) :=
    Sym2.out_fst_mem e.1
  rcases Sym2.mem_iff_exists.mp hxEdge with ⟨y, hpair⟩
  have hyEdge : y ∈ (e.1 : Sym2 G.Vertex) := by
    rw [hpair]
    simp
  have hxy : G.graph.Adj x y := by
    rw [← SimpleGraph.mem_edgeSet]
    rw [← hpair]
    exact e.2
  refine ⟨x, ?_, y, ?_, ?_⟩
  · rw [mem_oddRootSupport_iff, oddAncestryMatrix_zero_apply,
      unsignedIncidenceMatrix_apply]
    simp [e, hxEdge]
  · rw [mem_oddRootSupport_iff, oddAncestryMatrix_zero_apply,
      unsignedIncidenceMatrix_apply]
    simp [e, hyEdge]
  · simpa using SimpleGraph.dist_eq_one_iff_adj.mpr hxy

/-! ## Supplied square score and selector terms -/

/-- Apply the even ancestry compiler rooted at `L(G)` to a supplied square
base term. -/
def oddSaturationScoreTerm (m : ℕ) (q : CoherentTerm) : CoherentTerm :=
  evenAncestryLiftTerm m q

/-- Diagonal zero-one selector obtained from the supplied odd ancestry score.
The identity Hadamard factor deletes every off-diagonal score first. -/
def oddSaturationSelectorTerm (m : ℕ) (q : CoherentTerm) : CoherentTerm :=
  CoherentTerm.nonzero
    (.hadamard .identity (oddSaturationScoreTerm m q))

/-! ## Exact score semantics under the supplied base equation -/

/-- Matrix semantics of the supplied odd score. -/
theorem oddSaturationScoreTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1)))) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) =
      oddIteratedForwardLift G m
        (predicateMatrix (Exact G.graph (2 * m + 1))) := by
  simpa only [oddSaturationScoreTerm] using
    evenAncestryLiftTerm_realizes_oddIteratedForwardLift
      G m P (predicateMatrix (Exact G.graph (2 * m + 1))) q hq

/-- Pointwise score semantics on the literal depth-`2m+1` carrier. -/
theorem oddSaturationScoreTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h k =
      iteratedForwardLift G (2 * m + 1)
        (predicateMatrix (Exact G.graph (2 * m + 1)))
        (oddHistoryEquiv G m h) (oddHistoryEquiv G m k) := by
  simpa only [oddSaturationScoreTerm] using
    evenAncestryLiftTerm_realizes_oddIteratedForwardLift_apply
      G m P (predicateMatrix (Exact G.graph (2 * m + 1))) q hq h k

/-- A score diagonal is the generic root-relation ancestry score at literal
odd depth. -/
theorem oddSaturationScoreTerm_diag
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h h =
      relationScore G (2 * m + 1) (Exact G.graph (2 * m + 1))
        (oddHistoryEquiv G m h) := by
  rw [oddSaturationScoreTerm_apply G m P q hq]
  rfl

/-- Every supplied exact-distance score diagonal is nonnegative. -/
theorem oddSaturationScoreTerm_diag_nonneg
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h : OddVertex G m) :
    0 ≤ CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h h := by
  rw [oddSaturationScoreTerm_diag G m P q hq]
  exact relationScore_nonneg G (2 * m + 1)
    (Exact G.graph (2 * m + 1)) (oddHistoryEquiv G m h)

/-- Exact reachable distance agrees with natural root distance for two
vertices in one literal line-history support. -/
private theorem exact_iff_dist_of_mem_rootSupport
    (G : FiniteSimpleGraph.{u}) (r : ℕ) (h : LevelVertex G r)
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
        rintro ⟨walk, hwalkLength⟩
        have hwalkLower : G.graph.dist x y ≤ walk.length :=
          SimpleGraph.dist_le walk
        omega

/-- Positive diagonal is equivalent to a root-support pair at the maximum
odd history distance. -/
theorem oddSaturationScoreTerm_diag_pos_iff_geodesicDiameterPair
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h : OddVertex G m) :
    0 < CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h h ↔
      HasOddGeodesicDiameterPair G m h := by
  rw [oddSaturationScoreTerm_diag G m P q hq,
    relationScore_pos_iff]
  constructor
  · rintro ⟨x, hx, y, hy, hExact⟩
    exact ⟨x, hx, y, hy,
      exact_implies_dist G.graph (2 * m + 1) hExact⟩
  · rintro ⟨x, hx, y, hy, hDist⟩
    exact ⟨x, hx, y, hy,
      (exact_iff_dist_of_mem_rootSupport G (2 * m + 1)
        (oddHistoryEquiv G m h) hx hy).2 hDist⟩

/-- Positive diagonal is equivalently full odd shortest-path saturation. -/
theorem oddSaturationScoreTerm_diag_pos_iff_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h : OddVertex G m) :
    0 < CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h h ↔
      IsOddSaturated G m h := by
  rw [oddSaturationScoreTerm_diag_pos_iff_geodesicDiameterPair
      G m P q hq,
    hasOddGeodesicDiameterPair_iff_isOddSaturated]

/-- Nonvanishing of the supplied score diagonal is exactly odd saturation. -/
theorem oddSaturationScoreTerm_diag_ne_zero_iff_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationScoreTerm m q) h h ≠ 0 ↔
      IsOddSaturated G m h := by
  constructor
  · intro hne
    apply (oddSaturationScoreTerm_diag_pos_iff_isOddSaturated
      G m P q hq h).1
    exact lt_of_le_of_ne
      (oddSaturationScoreTerm_diag_nonneg G m P q hq h) (Ne.symm hne)
  · intro hSat
    exact ne_of_gt
      ((oddSaturationScoreTerm_diag_pos_iff_isOddSaturated
        G m P q hq h).2 hSat)

/-! ## Exact diagonal zero-one selector -/

/-- The supplied coherent selector is exactly the diagonal predicate matrix
of odd-saturated histories. -/
theorem oddSaturationSelectorTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationSelectorTerm m q) h k =
      if h = k ∧ IsOddSaturated G m h then 1 else 0 := by
  classical
  unfold oddSaturationSelectorTerm CoherentTerm.nonzero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply]
  by_cases hhk : h = k
  · subst k
    simp only [predicateMatrix]
    by_cases hSat : IsOddSaturated G m h
    · have hne :=
        (oddSaturationScoreTerm_diag_ne_zero_iff_isOddSaturated
          G m P q hq h).2 hSat
      simp [nonzeroIndicatorValue, hne, hSat]
    · have hzero :
          CoherentTerm.matrixEval (oddGraph G m).Adj
              (oddSaturationScoreTerm m q) h h = 0 := by
        apply not_ne_iff.mp
        intro hne
        exact hSat
          ((oddSaturationScoreTerm_diag_ne_zero_iff_isOddSaturated
            G m P q hq h).1 hne)
      simp [nonzeroIndicatorValue, hzero, hSat]
  · simp [predicateMatrix, hhk, nonzeroIndicatorValue]

/-- Matrix-level form of the supplied odd saturation selector. -/
theorem oddSaturationSelectorTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1)))) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddSaturationSelectorTerm m q) =
      predicateMatrix
        (fun h k : OddVertex G m ↦ h = k ∧ IsOddSaturated G m h) := by
  ext h k
  rw [oddSaturationSelectorTerm_apply G m P q hq]
  simp [predicateMatrix]

/-- At `m=0` the prefix condition is vacuous and every actual root edge is
saturated, so the supplied selector is exactly identity. -/
theorem oddSaturationSelectorTerm_zero_matrix
    (G : FiniteSimpleGraph.{u}) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph 1))) :
    CoherentTerm.matrixEval (oddGraph G 0).Adj
        (oddSaturationSelectorTerm 0 q) =
      (1 : Matrix (OddVertex G 0) (OddVertex G 0) ℝ) := by
  let P0 : Prefix G.lineGraph 0 5 := ⟨by
    intro i hi
    omega⟩
  rw [oddSaturationSelectorTerm_matrix G 0 P0 q]
  · ext h k
    by_cases hhk : h = k
    · subst k
      simp [predicateMatrix, isOddSaturated_zero]
    · simp [predicateMatrix, hhk]
  · simpa using hq

end ILGTower.OddShortestPathSelector
