import ILGTower.Algebra.EvenForwardAncestryTerm

/-!
# Odd-depth forward ancestry from one supplied square forward-lift term

An odd line depth has the canonical decomposition

`2m + 1 = 1 + 2m`.

Accordingly, its ancestry matrix factors as the root unsigned incidence
matrix followed by the even ancestry matrix rooted at `L(G)`.  This file
makes the carrier reindexing explicit and proves that factorization against
the literal depth-`2m+1` ancestry matrix.

If a supplied coherent term `q` has matrix semantics exactly
`B_Gᵀ M B_G`, the existing even compiler rooted at `L(G)` therefore
realizes the genuine odd-depth ancestry sandwich under the explicit
degree-five prefix on that line-rooted even tower.  Thus `q` is a square
first-forward-lift term, not a rectangular incidence term.  No claim is made
here that such a `q` exists, is shared across a bridge, or is transported from
a bare basis-algebra bridge; those are separate provenance obligations.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.OddForwardAncestry

open scoped BigOperators Matrix

open ILGProof.BackwardTransfer
open ILGTower.Algebra.EvenForwardAncestryTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks

universe u

local instance oddForwardVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddForwardAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The odd carrier and its literal-depth equivalence -/

/-- Recursive odd level `L^(2m+1)(G)`, presented as the `m`th even level
rooted at `L(G)`. -/
abbrev oddLevel (G : FiniteSimpleGraph.{u}) (m : ℕ) :=
  evenLevel G.lineGraph m

/-- Vertex carrier of the recursive odd level. -/
abbrev OddVertex (G : FiniteSimpleGraph.{u}) (m : ℕ) :=
  EvenVertex G.lineGraph m

/-- Simple graph carried by the recursive odd level. -/
abbrev oddGraph (G : FiniteSimpleGraph.{u}) (m : ℕ) :=
  evenGraph G.lineGraph m

/- The `r`-fold line graph rooted at `L(G)` is the literal depth-`r+1`
line graph rooted at `G`. -/
private theorem lineIteratedLineGraph_eq
    (G : FiniteSimpleGraph.{u}) :
    ∀ r : ℕ,
      G.lineGraph.iteratedLineGraph r = G.iteratedLineGraph (r + 1) := by
  intro r
  induction r with
  | zero => rfl
  | succ r ih =>
      simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using
        congrArg FiniteSimpleGraph.lineGraph ih

private noncomputable def vertexCastEquiv
    {K H : FiniteSimpleGraph.{u}} (e : K = H) : K.Vertex ≃ H.Vertex :=
  Equiv.cast (congrArg FiniteSimpleGraph.Vertex e)

private noncomputable def lineVertexCastEquiv
    {K H : FiniteSimpleGraph.{u}} (e : K = H) :
    K.lineGraph.Vertex ≃ H.lineGraph.Vertex :=
  Equiv.cast (congrArg FiniteSimpleGraph.Vertex
    (congrArg FiniteSimpleGraph.lineGraph e))

/-- Carrier equivalence implementing the first line step before `r` further
line steps. -/
private noncomputable def firstStepHistoryEquiv
    (G : FiniteSimpleGraph.{u}) (r : ℕ) :
    LevelVertex G.lineGraph r ≃ LevelVertex G (r + 1) :=
  vertexCastEquiv (lineIteratedLineGraph_eq G r)

@[simp]
private theorem firstStepHistoryEquiv_zero_apply
    (G : FiniteSimpleGraph.{u}) (e : LevelVertex G.lineGraph 0) :
    firstStepHistoryEquiv G 0 e = e :=
  rfl

/-- At a successor depth, the first-step carrier cast is the line lift of
the preceding carrier cast. -/
private theorem firstStepHistoryEquiv_succ_apply
    (G : FiniteSimpleGraph.{u}) (r : ℕ)
    (h : LevelVertex G.lineGraph (r + 1)) :
    firstStepHistoryEquiv G (r + 1) h =
      lineVertexCastEquiv (lineIteratedLineGraph_eq G r) h := by
  unfold firstStepHistoryEquiv vertexCastEquiv lineVertexCastEquiv
  apply congrArg (fun e ↦ Equiv.cast e h)
  apply Subsingleton.elim

/-- Explicit equivalence between the recursive odd carrier and the literal
vertex carrier at line depth `2m+1`. -/
noncomputable def oddHistoryEquiv
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    OddVertex G m ≃ LevelVertex G (2 * m + 1) :=
  (evenHistoryEquiv G.lineGraph m).trans
    (firstStepHistoryEquiv G (2 * m))

@[simp]
theorem oddHistoryEquiv_zero_apply
    (G : FiniteSimpleGraph.{u}) (e : OddVertex G 0) :
    oddHistoryEquiv G 0 e = e :=
  rfl

/-- The root unsigned incidence matrix with its column type presented as
the vertex carrier of the packaged line graph.  This wrapper exposes the
middle matrix index to typeclass synthesis without changing any entry. -/
noncomputable def firstIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) :
    Matrix G.Vertex G.lineGraph.Vertex ℝ :=
  fun x e ↦ unsignedIncidenceMatrix G.graph x e

@[simp]
theorem firstIncidenceMatrix_apply
    (G : FiniteSimpleGraph.{u}) (x : G.Vertex)
    (e : G.lineGraph.Vertex) :
    firstIncidenceMatrix G x e =
      unsignedIncidenceMatrix G.graph x e :=
  rfl

/-! ## First-step ancestry factorization -/

/-- Unsigned incidence is invariant under a packaged-graph equality and
the induced vertex and line-vertex casts. -/
private theorem unsignedIncidenceMatrix_cast
    {K H : FiniteSimpleGraph.{u}} (e : K = H)
    (x : K.Vertex) (h : K.lineGraph.Vertex) :
    unsignedIncidenceMatrix H.graph (vertexCastEquiv e x)
        (lineVertexCastEquiv e h) =
      unsignedIncidenceMatrix K.graph x h := by
  cases e
  rfl

/-- Incidence between shifted literal levels respects the explicit
first-step carrier equivalence. -/
private theorem levelIncidence_firstStepHistoryEquiv
    (G : FiniteSimpleGraph.{u}) (r : ℕ)
    (x : LevelVertex G.lineGraph r)
    (h : LevelVertex G.lineGraph (r + 1)) :
    levelIncidence G (r + 1) (firstStepHistoryEquiv G r x)
        (firstStepHistoryEquiv G (r + 1) h) =
      levelIncidence G.lineGraph r x h := by
  change unsignedIncidenceMatrix
      (G.iteratedLineGraph (r + 1)).graph
        (firstStepHistoryEquiv G r x)
        (firstStepHistoryEquiv G (r + 1) h) =
    unsignedIncidenceMatrix
      (G.lineGraph.iteratedLineGraph r).graph x h
  rw [firstStepHistoryEquiv_succ_apply]
  exact unsignedIncidenceMatrix_cast
    (lineIteratedLineGraph_eq G r) x h

/-- Pointwise form of the raw ancestry identity

`C^(G)_(r+1) = B_G C^(L(G))_r`,

with the target carrier reindexed by `firstStepHistoryEquiv`. -/
private theorem ancestryMatrix_firstStep_factor_apply
    (G : FiniteSimpleGraph.{u}) (r : ℕ)
    (x : G.Vertex) (h : LevelVertex G.lineGraph r) :
    ancestryMatrix G (r + 1) x (firstStepHistoryEquiv G r h) =
      ∑ e : G.lineGraph.Vertex,
        firstIncidenceMatrix G x e *
          ancestryMatrix G.lineGraph r e h := by
  classical
  induction r with
  | zero =>
      rw [firstStepHistoryEquiv_zero_apply]
      let h0 : G.lineGraph.Vertex := h
      change
        (∑ y : G.Vertex,
            (if x = y then (1 : ℝ) else 0) *
              firstIncidenceMatrix G y h0) =
          ∑ e : G.lineGraph.Vertex,
            firstIncidenceMatrix G x e *
              (if e = h0 then (1 : ℝ) else 0)
      calc
        (∑ y : G.Vertex,
            (if x = y then (1 : ℝ) else 0) *
              firstIncidenceMatrix G y h0) =
            firstIncidenceMatrix G x h0 := by
          rw [Finset.sum_eq_single x]
          · simp
          · intro y _hy hyx
            simp [Ne.symm hyx]
          · simp
        _ = ∑ e : G.lineGraph.Vertex,
              firstIncidenceMatrix G x e *
                (if e = h0 then (1 : ℝ) else 0) := by
          symm
          rw [Finset.sum_eq_single h0]
          · simp
          · intro e _he heh
            simp [heh]
          · simp
  | succ r ih =>
      rw [ancestryMatrix_succ_apply]
      calc
        (∑ y : LevelVertex G (r + 1),
            ancestryMatrix G (r + 1) x y *
              levelIncidence G (r + 1) y
                (firstStepHistoryEquiv G (r + 1) h)) =
            ∑ y : LevelVertex G.lineGraph r,
              ancestryMatrix G (r + 1) x
                  (firstStepHistoryEquiv G r y) *
                levelIncidence G (r + 1)
                  (firstStepHistoryEquiv G r y)
                  (firstStepHistoryEquiv G (r + 1) h) := by
          symm
          apply Fintype.sum_equiv (firstStepHistoryEquiv G r)
          intro y
          rfl
        _ = ∑ y : LevelVertex G.lineGraph r,
              (∑ e : G.lineGraph.Vertex,
                  firstIncidenceMatrix G x e *
                    ancestryMatrix G.lineGraph r e y) *
                levelIncidence G.lineGraph r y h := by
          apply Finset.sum_congr rfl
          intro y _hy
          rw [ih y, levelIncidence_firstStepHistoryEquiv]
        _ = ∑ y : LevelVertex G.lineGraph r,
              ∑ e : G.lineGraph.Vertex,
                (firstIncidenceMatrix G x e *
                    ancestryMatrix G.lineGraph r e y) *
                  levelIncidence G.lineGraph r y h := by
          apply Finset.sum_congr rfl
          intro y _hy
          rw [Finset.sum_mul]
        _ = ∑ e : G.lineGraph.Vertex,
              ∑ y : LevelVertex G.lineGraph r,
                (firstIncidenceMatrix G x e *
                    ancestryMatrix G.lineGraph r e y) *
                  levelIncidence G.lineGraph r y h := by
          rw [Finset.sum_comm]
        _ = ∑ e : G.lineGraph.Vertex,
              firstIncidenceMatrix G x e *
                ∑ y : LevelVertex G.lineGraph r,
                  ancestryMatrix G.lineGraph r e y *
                    levelIncidence G.lineGraph r y h := by
          apply Finset.sum_congr rfl
          intro e _he
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro y _hy
          ring
        _ = ∑ e : G.lineGraph.Vertex,
              firstIncidenceMatrix G x e *
                ancestryMatrix G.lineGraph (r + 1) e h := by
          apply Finset.sum_congr rfl
          intro e _he
          rw [ancestryMatrix_succ_apply]

/-- Genuine odd-depth root ancestry, reindexed from the literal
depth-`2m+1` carrier to `OddVertex G m`. -/
noncomputable def oddAncestryMatrix
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    Matrix G.Vertex (OddVertex G m) ℝ :=
  fun x h ↦
    ancestryMatrix G (2 * m + 1) x (oddHistoryEquiv G m h)

/-- **Raw odd ancestry factorization.**  The literal depth-`2m+1`
ancestry matrix is one root incidence step followed by the genuine even
ancestry matrix rooted at `L(G)`. -/
theorem oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    oddAncestryMatrix G m =
      firstIncidenceMatrix G *
        evenAncestryMatrix G.lineGraph m := by
  ext x h
  unfold oddAncestryMatrix oddHistoryEquiv evenAncestryMatrix
    firstIncidenceMatrix
  rw [Matrix.mul_apply]
  exact ancestryMatrix_firstStep_factor_apply G (2 * m) x
    (evenHistoryEquiv G.lineGraph m h)

/-- At `m=0`, odd ancestry is exactly the unsigned root incidence matrix;
there is no identity-depth normalization at odd depth one. -/
@[simp]
theorem oddAncestryMatrix_zero (G : FiniteSimpleGraph.{u}) :
    oddAncestryMatrix G 0 = firstIncidenceMatrix G := by
  rw [oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry,
    evenAncestryMatrix_zero]
  exact Matrix.mul_one _

/-- Entrywise, the depth-one ancestry base case is the ordinary unsigned
incidence matrix on the root graph. -/
@[simp]
theorem oddAncestryMatrix_zero_apply
    (G : FiniteSimpleGraph.{u}) (x : G.Vertex)
    (e : OddVertex G 0) :
    oddAncestryMatrix G 0 x e =
      unsignedIncidenceMatrix G.graph x e := by
  rw [oddAncestryMatrix_zero, firstIncidenceMatrix_apply]

/-! ## Odd ancestry sandwiches and coherent-term semantics -/

/-- Genuine odd-depth ancestry sandwich on the recursive odd carrier. -/
noncomputable def oddIteratedForwardLift
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  (oddAncestryMatrix G m).transpose * M * oddAncestryMatrix G m

/-- The first square forward lift, on the packaged line-vertex carrier. -/
noncomputable def firstForwardIncidenceLift
    (G : FiniteSimpleGraph.{u})
    (M : Matrix G.Vertex G.Vertex ℝ) :
    Matrix G.lineGraph.Vertex G.lineGraph.Vertex ℝ :=
  (firstIncidenceMatrix G).transpose * M * firstIncidenceMatrix G

/-- The packaged first lift has literally the ordinary
`forwardIncidenceLift` entries. -/
theorem firstForwardIncidenceLift_apply
    (G : FiniteSimpleGraph.{u})
    (M : Matrix G.Vertex G.Vertex ℝ)
    (e f : G.lineGraph.Vertex) :
    firstForwardIncidenceLift G M e f =
      forwardIncidenceLift G.graph M e f := by
  rfl

/-- The recursive-carrier odd sandwich is the literal depth-`2m+1`
`iteratedForwardLift`, reindexed by `oddHistoryEquiv`. -/
theorem oddIteratedForwardLift_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix G.Vertex G.Vertex ℝ)
    (h k : OddVertex G m) :
    oddIteratedForwardLift G m M h k =
      iteratedForwardLift G (2 * m + 1) M
        (oddHistoryEquiv G m h) (oddHistoryEquiv G m k) := by
  classical
  rw [oddIteratedForwardLift, iteratedForwardLift_apply]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, oddAncestryMatrix,
    Finset.sum_mul]
  rw [Finset.sum_comm]

/-- Factoring the odd ancestry sandwich exposes one genuine forward
incidence lift at the root, followed by the existing even ancestry lift on
`L(G)`. -/
theorem oddIteratedForwardLift_eq_evenAfterFirstIncidence
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix G.Vertex G.Vertex ℝ) :
    oddIteratedForwardLift G m M =
      evenIteratedForwardLift G.lineGraph m
        (firstForwardIncidenceLift G M) := by
  rw [oddIteratedForwardLift,
    oddAncestryMatrix_eq_firstIncidence_mul_evenAncestry]
  unfold evenIteratedForwardLift firstForwardIncidenceLift
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-- **Exact odd-depth coherent semantics from a supplied base term.**
If `q` denotes the first unsigned-incidence lift `B_Gᵀ M B_G`, then the
existing even compiler rooted at `L(G)` denotes the genuine depth-`2m+1`
ancestry sandwich. -/
theorem evenAncestryLiftTerm_realizes_oddIteratedForwardLift
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5)
    (M : Matrix G.Vertex G.Vertex ℝ) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph M) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (evenAncestryLiftTerm m q) =
      oddIteratedForwardLift G m M := by
  have hq' : CoherentTerm.matrixEval G.lineGraph.graph.Adj q =
      firstForwardIncidenceLift G M := by
    ext e f
    rw [firstForwardIncidenceLift_apply]
    change CoherentTerm.matrixEval G.graph.lineGraph.Adj q e f =
      forwardIncidenceLift G.graph M e f
    exact congrFun (congrFun hq e) f
  rw [evenAncestryLiftTerm_matrix G.lineGraph m P q, hq']
  exact (oddIteratedForwardLift_eq_evenAfterFirstIncidence G m M).symm

/-- Pointwise literal-depth form of the supplied-base-term semantics. -/
theorem evenAncestryLiftTerm_realizes_oddIteratedForwardLift_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (P : Prefix G.lineGraph m 5)
    (M : Matrix G.Vertex G.Vertex ℝ) (q : CoherentTerm)
    (hq : CoherentTerm.matrixEval G.graph.lineGraph.Adj q =
      forwardIncidenceLift G.graph M)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (evenAncestryLiftTerm m q) h k =
      iteratedForwardLift G (2 * m + 1) M
        (oddHistoryEquiv G m h) (oddHistoryEquiv G m k) := by
  rw [evenAncestryLiftTerm_realizes_oddIteratedForwardLift G m P M q hq]
  exact oddIteratedForwardLift_apply G m M h k

end ILGTower.Algebra.OddForwardAncestry
