import ILGTower.Algebra.OddForwardAncestry
import ILGTower.Algebra.RecoveredForwardIncidenceTerm

/-!
# Transport from the current even level to the odd carrier

The recursive odd carrier rooted at `G` is the line-vertex carrier of the
current recursive even level.  For a symbolic level this identification is
propositional rather than definitional, so this file records the packaged
graph equality and keeps its induced carrier cast explicit.

After reindexing the current unsigned incidence matrix along that cast, a
rectangular odd row has the form `Bᵀ A`.  Its normalized sandwich therefore is
the reindexed square forward lift of `A D Aᵀ`.  This is the safe provenance
boundary: recovered backward transfer is applied only to the square base
matrix, never to a bare rectangular incidence matrix.

No alternating-row, endpoint, shortest-path, or prefix claim is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.OddCurrentLineTransport

open scoped BigOperators Matrix

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredForwardIncidenceTerm
open ILGTower.NestedCenterBlocks

universe u v w

local instance oddCurrentVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddCurrentAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The current line carrier -/

/-- The recursive odd packaged level is the packaged line graph of the
current recursive even level.  The equality is not definitional at a
symbolic `m`. -/
theorem oddLevel_eq_evenLevel_lineGraph
    (G : FiniteSimpleGraph.{u}) :
    ∀ m : ℕ, oddLevel G m = (evenLevel G m).lineGraph := by
  intro m
  induction m with
  | zero => rfl
  | succ m ih =>
      simpa only [evenLevel_succ] using
        congrArg (fun K : FiniteSimpleGraph.{u} ↦ K.lineGraph.lineGraph) ih

/-- Carrier equivalence induced by
`oddLevel G m = (evenLevel G m).lineGraph`. -/
noncomputable def oddToCurrentLineEquiv
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    OddVertex G m ≃ (evenLevel G m).lineGraph.Vertex :=
  Equiv.cast
    (congrArg FiniteSimpleGraph.Vertex
      (oddLevel_eq_evenLevel_lineGraph G m))

/-- Pull a square matrix on the current line graph back to the recursive
odd carrier. -/
noncomputable def currentLineMatrixOnOdd
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix (evenLevel G m).lineGraph.Vertex
      (evenLevel G m).lineGraph.Vertex ℝ) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  fun h k ↦
    M (oddToCurrentLineEquiv G m h) (oddToCurrentLineEquiv G m k)

@[simp]
theorem currentLineMatrixOnOdd_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix (evenLevel G m).lineGraph.Vertex
      (evenLevel G m).lineGraph.Vertex ℝ)
    (h k : OddVertex G m) :
    currentLineMatrixOnOdd G m M h k =
      M (oddToCurrentLineEquiv G m h)
        (oddToCurrentLineEquiv G m k) :=
  rfl

/-- Matrix semantics is invariant under a packaged-graph equality and the
induced carrier cast. -/
private theorem matrixEval_packagedCast
    {K L : FiniteSimpleGraph.{u}} (e : K = L)
    (q : CoherentTerm) :
    CoherentTerm.matrixEval K.graph.Adj q =
      fun x y ↦
        CoherentTerm.matrixEval L.graph.Adj q
          (Equiv.cast (congrArg FiniteSimpleGraph.Vertex e) x)
          (Equiv.cast (congrArg FiniteSimpleGraph.Vertex e) y) := by
  cases e
  rfl

/-- A coherent term evaluated on the recursive odd graph is the pullback of
the same term evaluated on the line graph of the current even graph. -/
theorem matrixEval_oddGraph_eq_currentLineMatrixOnOdd
    (G : FiniteSimpleGraph.{u}) (m : ℕ) (q : CoherentTerm) :
    CoherentTerm.matrixEval (oddGraph G m).Adj q =
      currentLineMatrixOnOdd G m
        (CoherentTerm.matrixEval (evenGraph G m).lineGraph.Adj q) := by
  ext h k
  change
    CoherentTerm.matrixEval (oddLevel G m).graph.Adj q h k =
      CoherentTerm.matrixEval ((evenLevel G m).lineGraph).graph.Adj q
        (oddToCurrentLineEquiv G m h)
        (oddToCurrentLineEquiv G m k)
  exact congrFun
    (congrFun
      (matrixEval_packagedCast
        (oddLevel_eq_evenLevel_lineGraph G m) q) h) k

/-! ## Reindexed current incidence and the generic sandwich factorization -/

/-- Unsigned incidence from the current even carrier to its line carrier,
with the columns pulled back to `OddVertex G m`. -/
noncomputable def currentParentIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    Matrix (EvenVertex G m) (OddVertex G m) ℝ :=
  fun x h ↦
    unsignedIncidenceMatrix (evenGraph G m) x
      (oddToCurrentLineEquiv G m h)

@[simp]
theorem currentParentIncidenceMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (x : EvenVertex G m) (h : OddVertex G m) :
    currentParentIncidenceMatrix G m x h =
      unsignedIncidenceMatrix (evenGraph G m) x
        (oddToCurrentLineEquiv G m h) :=
  rfl

/-- The odd-by-current row obtained by applying the transpose of current
parent incidence to a square current-level matrix. -/
noncomputable def currentOddRow
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (A : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    Matrix (OddVertex G m) (EvenVertex G m) ℝ :=
  (currentParentIncidenceMatrix G m).transpose * A

@[simp]
theorem currentOddRow_apply
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (A : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)
    (h : OddVertex G m) (z : EvenVertex G m) :
    currentOddRow G m A h z =
      ∑ x : EvenVertex G m,
        unsignedIncidenceMatrix (evenGraph G m) x
          (oddToCurrentLineEquiv G m h) * A x z := by
  rw [currentOddRow, Matrix.mul_apply]
  rfl

/-- Reindexing the current square forward lift is exactly compression by
the reindexed current parent-incidence matrix. -/
theorem currentLineMatrixOnOdd_forwardIncidenceLift
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    currentLineMatrixOnOdd G m
        (forwardIncidenceLift (evenGraph G m) M) =
      (currentParentIncidenceMatrix G m).transpose * M *
        currentParentIncidenceMatrix G m := by
  ext h k
  rfl

/-- **Generic current odd sandwich factorization.**  For arbitrary square
current-level matrices `A` and `D`, the sandwich of `Bᵀ A` is the odd-carrier
pullback of the square forward lift of `A D Aᵀ`. -/
theorem currentOddRow_gram
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (A D : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    currentOddRow G m A * D * (currentOddRow G m A).transpose =
      currentLineMatrixOnOdd G m
        (forwardIncidenceLift (evenGraph G m)
          (A * D * A.transpose)) := by
  rw [currentLineMatrixOnOdd_forwardIncidenceLift]
  unfold currentOddRow
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

/-! ## Recovered square provenance at the current level -/

/-- A residual context on the two current even graphs and one recovered
left root-algebra element produce a single coherent term on both recursive
odd carriers.  Only the square forward lift is transported. -/
theorem exists_recoveredCurrentOddTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (Ctxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (Z : (leftFrame (evenGraph G m) (evenGraph H m) Ctxt).rootAlgebra
      (transportHypothesis
        (evenGraph G m) (evenGraph H m) Ctxt).leftClosure) :
    ∃ q : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj q =
          currentLineMatrixOnOdd G m
            (forwardIncidenceLift (evenGraph G m)
              (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj q =
          currentLineMatrixOnOdd H m
            (forwardIncidenceLift (evenGraph H m)
              (Omega (evenGraph G m) (evenGraph H m) Ctxt Z :
                Matrix (EvenVertex H m) (EvenVertex H m) ℝ)) := by
  obtain ⟨q, hG, hH⟩ :=
    exists_recoveredForwardIncidenceTerm
      (evenGraph G m) (evenGraph H m) Ctxt Z
  refine ⟨q, ?_, ?_⟩
  · rw [matrixEval_oddGraph_eq_currentLineMatrixOnOdd G m q]
    ext h k
    exact congrFun
      (congrFun hG (oddToCurrentLineEquiv G m h))
      (oddToCurrentLineEquiv G m k)
  · rw [matrixEval_oddGraph_eq_currentLineMatrixOnOdd H m q]
    ext h k
    exact congrFun
      (congrFun hH (oddToCurrentLineEquiv H m h))
      (oddToCurrentLineEquiv H m k)

end ILGTower.Algebra.OddCurrentLineTransport
