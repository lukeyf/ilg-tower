import ILGTower.Combinatorics.OddPathStencil
import ILGTower.Graph.OddHistoryWindows
import ILGTower.WL.EvenEndpointGram

/-!
# Normalized endpoint Gram semantics for saturated odd histories

At odd line depth `2m+1`, a history is an edge between two literal
depth-`2m` parents.  Reindexing those parents onto the recursive even
carrier gives an explicit unsigned incidence matrix `B`.  If `V` denotes
the checked even alternating matrix, the concrete odd endpoint row is

`Bᵀ V`.

The two parent rows telescope by the odd path-stencil identity.  On a
saturated odd history this leaves exactly the two outer endpoint indicators
of its shortest root path.  Inserting the checked root-fibre normalizer then
gives the normalized odd Gram

`Bᵀ (V D Vᵀ) B`.

All odd depths are positive, including `m = 0`, where the history is an
actual root edge and the two endpoint indicators are distinct.  Thus Gram
value two always means equality of the unordered endpoint pairs.

The even-level term `V D Vᵀ` is constructed and verified here.  Any
coherent term on the odd carrier remains an explicit input together with
its exact matrix equation; no existence, bridge transport, mask, or global
parabolic is asserted.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddEndpointGram

open scoped BigOperators Matrix Sym2

open ILGProof.BackwardTransfer
open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RootTermInflation
open ILGTower.EndpointStencil
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.EvenEndpointGram
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenEndpointTerms
open ILGTower.EvenHistoryWindows
open ILGTower.LineHistorySupport
open ILGTower.NestedCenterBlocks
open ILGTower.OddHistoryWindows
open ILGTower.OddPathStencil
open ILGTower.OddShortestPathSelector
open ILGTower.PathStencilEvaluator
open ILGTower.SaturatedWindowAlignment

universe u

local instance oddEndpointVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddEndpointAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The checked even alternating Gram -/

/-- The coherent normalized Gram of the even alternating-state matrix. -/
def alternatingGramTerm (m : Nat) : CoherentTerm :=
  .mul
    (.mul (EvenEndpointTerms.state m).alternating
      (rootNormalizerTerm m))
    (.transpose (EvenEndpointTerms.state m).alternating)

/-- Concrete normalized alternating Gram on the recursive even carrier. -/
noncomputable def alternatingGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  alternatingMatrix G m * rootNormalizer G m *
    (alternatingMatrix G m).transpose

/-- Exact even-level matrix semantics of the alternating Gram term. -/
theorem alternatingGramTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (alternatingGramTerm m) =
      alternatingGramMatrix G m := by
  unfold alternatingGramTerm alternatingGramMatrix alternatingMatrix
  simp only [CoherentTerm.matrixEval]
  rw [rootNormalizerTerm_matrix G m P.minDegree]

/-! ## Reindexed literal parent incidence -/

/-- The chosen first literal parent, transported back to the recursive
even carrier on which the alternating term is evaluated. -/
noncomputable def oddFirstEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    EvenVertex G m :=
  (evenHistoryEquiv G m).symm (oddFirstParent G m h)

/-- The chosen second literal parent, transported back to the recursive
even carrier on which the alternating term is evaluated. -/
noncomputable def oddSecondEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    EvenVertex G m :=
  (evenHistoryEquiv G m).symm (oddSecondParent G m h)

@[simp]
theorem evenHistoryEquiv_oddFirstEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    evenHistoryEquiv G m (oddFirstEvenParent G m h) =
      oddFirstParent G m h := by
  simp [oddFirstEvenParent]

@[simp]
theorem evenHistoryEquiv_oddSecondEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    evenHistoryEquiv G m (oddSecondEvenParent G m h) =
      oddSecondParent G m h := by
  simp [oddSecondEvenParent]

@[simp]
theorem evenRootSupport_oddFirstEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    evenRootSupport G m (oddFirstEvenParent G m h) =
      oddFirstParentSupport G m h := by
  unfold evenRootSupport oddFirstParentSupport
  rw [evenHistoryEquiv_oddFirstEvenParent]

@[simp]
theorem evenRootSupport_oddSecondEvenParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    evenRootSupport G m (oddSecondEvenParent G m h) =
      oddSecondParentSupport G m h := by
  unfold evenRootSupport oddSecondParentSupport
  rw [evenHistoryEquiv_oddSecondEvenParent]

/-- Literal depth-`2m`--to--depth-`2m+1` incidence, with its row and column
carriers reindexed to the recursive even and odd presentations. -/
noncomputable def oddParentIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (OddVertex G m) ℝ :=
  fun q h ↦ levelIncidence G (2 * m)
    (evenHistoryEquiv G m q) (oddHistoryEquiv G m h)

@[simp]
theorem oddParentIncidenceMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (q : EvenVertex G m) (h : OddVertex G m) :
    oddParentIncidenceMatrix G m q h =
      levelIncidence G (2 * m)
        (evenHistoryEquiv G m q) (oddHistoryEquiv G m h) :=
  rfl

/-! ## Concrete odd endpoint row and its incidence factorization -/

/-- The concrete odd endpoint row is the transpose parent-incidence pullback
of the checked even alternating matrix. -/
noncomputable def oddEndpointRowMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (OddVertex G m) (EvenVertex G m) ℝ :=
  (oddParentIncidenceMatrix G m).transpose * alternatingMatrix G m

/-- Pointwise, the incidence pullback is exactly the sum of the two chosen
parent rows.  This statement also records that no ancestry multiplicity or
unproved carrier identification is hidden in the definition. -/
theorem oddEndpointRowMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : OddVertex G m) (z : EvenVertex G m) :
    oddEndpointRowMatrix G m h z =
      alternatingMatrix G m (oddFirstEvenParent G m h) z +
        alternatingMatrix G m (oddSecondEvenParent G m h) z := by
  rw [oddEndpointRowMatrix, Matrix.mul_apply]
  simp only [Matrix.transpose_apply, oddParentIncidenceMatrix_apply]
  calc
    (∑ q : EvenVertex G m,
        levelIncidence G (2 * m) (evenHistoryEquiv G m q)
            (oddHistoryEquiv G m h) *
          alternatingMatrix G m q z) =
        ∑ q : LevelVertex G (2 * m),
          levelIncidence G (2 * m) q (oddHistoryEquiv G m h) *
            alternatingMatrix G m ((evenHistoryEquiv G m).symm q) z := by
      apply Fintype.sum_equiv (evenHistoryEquiv G m)
      intro q
      simp
    _ = ∑ q ∈ (oddHistoryEquiv G m h).1.toFinset,
          alternatingMatrix G m ((evenHistoryEquiv G m).symm q) z := by
      unfold levelIncidence
      exact sum_unsignedIncidence_mul (levelGraph G (2 * m))
        (oddHistoryEquiv G m h)
        (fun q ↦ alternatingMatrix G m
          ((evenHistoryEquiv G m).symm q) z)
    _ = alternatingMatrix G m (oddFirstEvenParent G m h) z +
          alternatingMatrix G m (oddSecondEvenParent G m h) z := by
      rw [oddHistoryEquiv_eq_mk_parents, Sym2.toFinset_mk_eq]
      have hne : oddFirstParent G m h ≠ oddSecondParent G m h :=
        (oddParents_adj G m h).ne
      simp [oddFirstEvenParent, oddSecondEvenParent, hne]

/-! ## The normalized odd Gram and forward-lift factorization -/

/-- Concrete normalized Gram of the odd endpoint rows. -/
noncomputable def oddEndpointGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  oddEndpointRowMatrix G m * rootNormalizer G m *
    (oddEndpointRowMatrix G m).transpose

/-- The odd normalized Gram is exactly the one-step forward incidence lift
of the checked even alternating Gram. -/
theorem oddEndpointGramMatrix_eq_incidence_alternatingGram
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    oddEndpointGramMatrix G m =
      (oddParentIncidenceMatrix G m).transpose *
        alternatingGramMatrix G m * oddParentIncidenceMatrix G m := by
  unfold oddEndpointGramMatrix oddEndpointRowMatrix alternatingGramMatrix
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.mul_assoc]

/-! ## Honest odd endpoint pairs -/

/-- An unordered pair of root vertices attains the full odd history depth
inside the literal odd root support. -/
def IsOddEndpointPair
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m)
    (pair : Sym2 G.Vertex) : Prop :=
  ∃ x y : G.Vertex,
    x ∈ oddRootSupport G m h ∧
      y ∈ oddRootSupport G m h ∧
      G.graph.dist x y = 2 * m + 1 ∧
      pair = s(x, y)

/-- Existence of an honest odd endpoint pair is exactly odd saturation. -/
theorem exists_isOddEndpointPair_iff_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    (∃ pair : Sym2 G.Vertex, IsOddEndpointPair G m h pair) ↔
      IsOddSaturated G m h := by
  rw [← hasOddGeodesicDiameterPair_iff_isOddSaturated]
  constructor
  · rintro ⟨pair, x, y, hx, hy, hDist, _hpair⟩
    exact ⟨x, hx, y, hy, hDist⟩
  · rintro ⟨x, hx, y, hy, hDist⟩
    exact ⟨s(x, y), x, y, hx, hy, hDist, rfl⟩

/-- A saturated odd history has a unique unordered endpoint pair.  Unlike
the even construction, no positive-depth side condition is needed because
`2m+1` is positive for every `m`, including `m = 0`. -/
theorem isOddEndpointPair_unique
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m)
    {pair other : Sym2 G.Vertex}
    (hpair : IsOddEndpointPair G m h pair)
    (hother : IsOddEndpointPair G m h other) :
    pair = other := by
  obtain ⟨x, y, hx, hy, hDist, rfl⟩ := hpair
  obtain ⟨x', y', hx', hy', hDist', rfl⟩ := hother
  have hxRoot : x ∈
      rootSupport G (2 * m + 1) (oddHistoryEquiv G m h) := by
    simpa only [oddRootSupport] using hx
  have hyRoot : y ∈
      rootSupport G (2 * m + 1) (oddHistoryEquiv G m h) := by
    simpa only [oddRootSupport] using hy
  obtain ⟨p, _hpPath, hpLength, hpSupport⟩ :=
    exists_shortestPath_support_eq_rootSupport G (2 * m + 1)
      (oddHistoryEquiv G m h) hxRoot hyRoot hDist
  have hpShortest : p.length = G.graph.dist x y :=
    hpLength.trans hDist.symm
  have hx'List : x' ∈ p.support := by
    rw [← List.mem_toFinset, hpSupport]
    simpa only [oddRootSupport] using hx'
  have hy'List : y' ∈ p.support := by
    rw [← List.mem_toFinset, hpSupport]
    simpa only [oddRootSupport] using hy'
  let i : Nat := p.support.idxOf x'
  let j : Nat := p.support.idxOf y'
  have hiLt : i < p.support.length :=
    List.idxOf_lt_length_of_mem hx'List
  have hjLt : j < p.support.length :=
    List.idxOf_lt_length_of_mem hy'List
  have hi : i ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hiLt
    omega
  have hj : j ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hjLt
    omega
  have hiDepth : i ≤ 2 * m + 1 := by omega
  have hjDepth : j ≤ 2 * m + 1 := by omega
  have hgetI : p.getVert i = x' :=
    p.getVert_support_idxOf hx'List
  have hgetJ : p.getVert j = y' :=
    p.getVert_support_idxOf hy'List
  by_cases hij : i ≤ j
  · have hSub := dist_getVert_getVert_of_shortest
      p hpShortest hij hj
    rw [hgetI, hgetJ, hDist'] at hSub
    have hiZero : i = 0 := by omega
    have hjEnd : j = 2 * m + 1 := by omega
    have hx'Eq : x' = x := by
      calc
        x' = p.getVert i := hgetI.symm
        _ = p.getVert 0 := by rw [hiZero]
        _ = x := p.getVert_zero
    have hy'Eq : y' = y := by
      calc
        y' = p.getVert j := hgetJ.symm
        _ = p.getVert (2 * m + 1) := by rw [hjEnd]
        _ = p.getVert p.length := by rw [hpLength]
        _ = y := p.getVert_length
    rw [hx'Eq, hy'Eq]
  · have hji : j ≤ i := Nat.le_of_not_ge hij
    have hSub := dist_getVert_getVert_of_shortest
      p hpShortest hji hi
    have hDistRev : G.graph.dist y' x' = 2 * m + 1 := by
      rw [G.graph.dist_comm]
      exact hDist'
    rw [hgetJ, hgetI, hDistRev] at hSub
    have hjZero : j = 0 := by omega
    have hiEnd : i = 2 * m + 1 := by omega
    have hx'Eq : x' = y := by
      calc
        x' = p.getVert i := hgetI.symm
        _ = p.getVert (2 * m + 1) := by rw [hiEnd]
        _ = p.getVert p.length := by rw [hpLength]
        _ = y := p.getVert_length
    have hy'Eq : y' = x := by
      calc
        y' = p.getVert j := hgetJ.symm
        _ = p.getVert 0 := by rw [hjZero]
        _ = x := p.getVert_zero
    rw [hx'Eq, hy'Eq]
    exact Sym2.eq_swap

/-! ## Odd path-stencil row semantics -/

/-- The checked even alternating row attached to a parent support window is
the corresponding real alternating path-stencil row. -/
private theorem alternatingMatrix_apply_of_parent_window
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (q : EvenVertex G m) {x y : G.Vertex}
    (p : G.graph.Walk x y)
    (hpShortest : p.length = G.graph.dist x y)
    (start : Nat) (hBound : start + 2 * m ≤ p.length)
    (hSupport : evenRootSupport G m q =
      pathWindow p start (start + 2 * m))
    (z : EvenVertex G m) :
    alternatingMatrix G m q z =
      realWindowRowEvaluator p start (2 * m)
        (alternatingStencil (2 * m)) (rootCenter G m z) := by
  have hStartMem : p.getVert start ∈ evenRootSupport G m q := by
    rw [hSupport, mem_pathWindow]
    exact ⟨start, le_rfl, by omega, rfl⟩
  have hEndMem : p.getVert (start + 2 * m) ∈
      evenRootSupport G m q := by
    rw [hSupport, mem_pathWindow]
    exact ⟨start + 2 * m, by omega, le_rfl, rfl⟩
  have hParentDist :
      G.graph.dist (p.getVert start) (p.getVert (start + 2 * m)) =
        2 * m := by
    have hdist := dist_getVert_getVert_of_shortest p hpShortest
      (show start ≤ start + 2 * m by omega) hBound
    omega
  calc
    alternatingMatrix G m q z =
        alternatingGeodesicValue G m q (p.getVert start)
          (rootCenter G m z) :=
      alternatingMatrix_apply_of_geodesic G m P q
        hStartMem hEndMem hParentDist z
    _ = realWindowRowEvaluator p start (2 * m)
          (alternatingStencil (2 * m)) (rootCenter G m z) :=
      alternatingGeodesicValue_eq_realWindowRow G m q p hpShortest
        start (2 * m) hBound hSupport (rootCenter G m z)

/-- A chosen shortest-path parent alignment telescopes to its two outer
endpoint indicators. -/
private theorem oddEndpointRowMatrix_apply_of_window_alignment
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) {x y : G.Vertex}
    (p : G.graph.Walk x y)
    (hpLength : p.length = 2 * m + 1)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hWindows :
      (oddFirstParentSupport G m h = pathWindow p 0 (2 * m) ∧
          oddSecondParentSupport G m h =
            pathWindow p 1 (2 * m + 1)) ∨
        (oddFirstParentSupport G m h =
            pathWindow p 1 (2 * m + 1) ∧
          oddSecondParentSupport G m h = pathWindow p 0 (2 * m)))
    (z : EvenVertex G m) :
    oddEndpointRowMatrix G m h z =
      endpointIndicator x y (rootCenter G m z) := by
  have hpShortest : p.length = G.graph.dist x y :=
    hpLength.trans hDist.symm
  have hpEnd : p.getVert (2 * m + 1) = y := by
    rw [← hpLength]
    exact p.getVert_length
  rw [oddEndpointRowMatrix_apply]
  rcases hWindows with hWindows | hWindows
  · have hFirstSupport :
        evenRootSupport G m (oddFirstEvenParent G m h) =
          pathWindow p 0 (0 + 2 * m) := by
      simpa only [evenRootSupport_oddFirstEvenParent, Nat.zero_add] using
        hWindows.1
    have hSecondSupport :
        evenRootSupport G m (oddSecondEvenParent G m h) =
          pathWindow p 1 (1 + 2 * m) := by
      simpa only [evenRootSupport_oddSecondEvenParent, Nat.add_comm] using
        hWindows.2
    rw [alternatingMatrix_apply_of_parent_window G m P
        (oddFirstEvenParent G m h) p hpShortest 0 (by omega)
        hFirstSupport z,
      alternatingMatrix_apply_of_parent_window G m P
        (oddSecondEvenParent G m h) p hpShortest 1 (by omega)
        hSecondSupport z,
      real_windowRow_oddPathStencil_apply]
    simp only [p.getVert_zero, hpEnd, endpointIndicator, eq_comm]
  · have hFirstSupport :
        evenRootSupport G m (oddFirstEvenParent G m h) =
          pathWindow p 1 (1 + 2 * m) := by
      simpa only [evenRootSupport_oddFirstEvenParent, Nat.add_comm] using
        hWindows.1
    have hSecondSupport :
        evenRootSupport G m (oddSecondEvenParent G m h) =
          pathWindow p 0 (0 + 2 * m) := by
      simpa only [evenRootSupport_oddSecondEvenParent, Nat.zero_add] using
        hWindows.2
    rw [alternatingMatrix_apply_of_parent_window G m P
        (oddFirstEvenParent G m h) p hpShortest 1 (by omega)
        hFirstSupport z,
      alternatingMatrix_apply_of_parent_window G m P
        (oddSecondEvenParent G m h) p hpShortest 0 (by omega)
        hSecondSupport z]
    rw [add_comm, real_windowRow_oddPathStencil_apply]
    simp only [p.getVert_zero, hpEnd, endpointIndicator, eq_comm]

/-- Equality of unordered endpoint pairs preserves their two-indicator row. -/
private theorem endpointIndicator_eq_of_sym2_eq
    {X : Type*} [DecidableEq X] {x y x' y' v : X}
    (hpair : s(x, y) = s(x', y')) :
    endpointIndicator x y v = endpointIndicator x' y' v := by
  rw [Sym2.eq_iff] at hpair
  rcases hpair with hpair | hpair
  · rcases hpair with ⟨rfl, rfl⟩
    rfl
  · rcases hpair with ⟨rfl, rfl⟩
    simp only [endpointIndicator, add_comm]

/-- **Odd geodesic endpoint row.**  On a saturated odd history, the
incidence pullback of the two even alternating parent rows is precisely the
two root-endpoint indicator row. -/
theorem oddEndpointRowMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (z : EvenVertex G m) :
    oddEndpointRowMatrix G m h z =
      endpointIndicator x y (rootCenter G m z) := by
  have hSat : IsOddSaturated G m h :=
    (hasOddGeodesicDiameterPair_iff_isOddSaturated G m h).1
      ⟨x, hx, y, hy, hDist⟩
  obtain ⟨a, b, p, hpPath, hpLength, hpDist, hpSupport, hWindows⟩ :=
    exists_shortestPath_parent_window_alignment_of_isOddSaturated
      G m h hSat
  have hAlignedRow :=
    oddEndpointRowMatrix_apply_of_window_alignment
      G m P h p hpLength hpDist hWindows z
  have ha : a ∈ oddRootSupport G m h := by
    rw [← hpSupport, List.mem_toFinset]
    exact p.start_mem_support
  have hb : b ∈ oddRootSupport G m h := by
    rw [← hpSupport, List.mem_toFinset]
    exact p.end_mem_support
  have hAlignedPair : IsOddEndpointPair G m h s(a, b) :=
    ⟨a, b, ha, hb, hpDist, rfl⟩
  have hGivenPair : IsOddEndpointPair G m h s(x, y) :=
    ⟨x, y, hx, hy, hDist, rfl⟩
  have hPair : s(a, b) = s(x, y) :=
    isOddEndpointPair_unique G m h hAlignedPair hGivenPair
  exact hAlignedRow.trans (endpointIndicator_eq_of_sym2_eq hPair)

/-! ## Normalized odd Gram semantics -/

/-- On two saturated odd histories, normalized multiplication collapses the
even root-centre fibres and leaves the four possible endpoint matches. -/
theorem oddEndpointGramMatrix_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : OddVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hx' : x' ∈ oddRootSupport G m k)
    (hy' : y' ∈ oddRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m + 1) :
    oddEndpointGramMatrix G m h k =
      endpointPairOverlap x y x' y' := by
  have hsurj : Function.Surjective (rootCenter G m) :=
    P.rootSurjectiveOfFive
  have hMulNormalizer (q : EvenVertex G m) :
      (oddEndpointRowMatrix G m * rootNormalizer G m) h q =
        oddEndpointRowMatrix G m h q *
          (fiberSize (rootCenter G m) (rootCenter G m q) : ℝ)⁻¹ := by
    classical
    simp [Matrix.mul_apply, rootNormalizer, normalizer]
  calc
    oddEndpointGramMatrix G m h k =
        ∑ q : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m q) : ℝ)⁻¹ *
            (endpointIndicator x y (rootCenter G m q) *
              endpointIndicator x' y' (rootCenter G m q)) := by
      rw [oddEndpointGramMatrix, Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro q _hq
      rw [hMulNormalizer, Matrix.transpose_apply,
        oddEndpointRowMatrix_apply_of_geodesic
          G m P h hx hy hDist q,
        oddEndpointRowMatrix_apply_of_geodesic
          G m P k hx' hy' hDist' q]
      unfold endpointIndicator
      ring
    _ = ∑ v : G.Vertex,
          endpointIndicator x y v * endpointIndicator x' y' v := by
      exact sum_normalized_pullback (rootCenter G m) hsurj
        (fun v ↦ endpointIndicator x y v * endpointIndicator x' y' v)
    _ = endpointPairOverlap x y x' y' :=
      sum_endpointIndicator_mul_endpointIndicator x y x' y'

/-- At every odd depth, including `m=0`, normalized Gram value two is
equivalent to equality of the two unordered endpoint pairs. -/
theorem oddEndpointGramMatrix_eq_two_iff_unordered_endpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : OddVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hx' : x' ∈ oddRootSupport G m k)
    (hy' : y' ∈ oddRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m + 1) :
    oddEndpointGramMatrix G m h k = 2 ↔
      s(x, y) = s(x', y') := by
  have hxy : x ≠ y := by
    intro hEq
    subst y
    simp at hDist
  have hxy' : x' ≠ y' := by
    intro hEq
    subst y'
    simp at hDist'
  rw [oddEndpointGramMatrix_apply_of_geodesic
    G m P h k hx hy hDist hx' hy' hDist']
  exact endpointPairOverlap_eq_two_iff_sym2 hxy hxy'

/-! ## Supplied coherent odd Gram only -/

/-- Conditional pointwise semantics for a supplied coherent term whose
matrix is exactly the concrete odd endpoint Gram.  The matrix equation is
an input, not a conclusion or provenance claim. -/
theorem suppliedOddEndpointGramTerm_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (qGram : CoherentTerm)
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m)
    (h k : OddVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hx' : x' ∈ oddRootSupport G m k)
    (hy' : y' ∈ oddRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m + 1) :
    CoherentTerm.matrixEval (oddGraph G m).Adj qGram h k =
      endpointPairOverlap x y x' y' := by
  rw [hqGram]
  exact oddEndpointGramMatrix_apply_of_geodesic
    G m P h k hx hy hDist hx' hy' hDist'

/-- Conditional value-two criterion for a supplied coherent odd Gram term.
No existence or bridge transport of `qGram` is asserted. -/
theorem suppliedOddEndpointGramTerm_eq_two_iff_unordered_endpoints
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (qGram : CoherentTerm)
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m)
    (h k : OddVertex G m)
    {x y x' y' : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hx' : x' ∈ oddRootSupport G m k)
    (hy' : y' ∈ oddRootSupport G m k)
    (hDist' : G.graph.dist x' y' = 2 * m + 1) :
    CoherentTerm.matrixEval (oddGraph G m).Adj qGram h k = 2 ↔
      s(x, y) = s(x', y') := by
  rw [hqGram]
  exact oddEndpointGramMatrix_eq_two_iff_unordered_endpoints
    G m P h k hx hy hDist hx' hy' hDist'

end ILGTower.OddEndpointGram
