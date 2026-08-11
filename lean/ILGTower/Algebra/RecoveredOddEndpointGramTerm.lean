import ILGTower.Algebra.OddCurrentLineTransport
import ILGTower.WL.OddEndpointGram

/-!
# Recovered coherent terms for odd endpoint Grams

The literal parent-incidence matrix used by `OddEndpointGram` and the
current-level parent-incidence matrix used by `OddCurrentLineTransport`
present the same unsigned incidence map.  Their carriers are not
definitionally identical at a symbolic level, so the first part of this
file verifies the equality through the explicit packaged-graph casts.

Consequently the concrete odd endpoint Gram is the pullback of the square
forward-incidence lift of the current even alternating Gram.  A recovered
current-level root-algebra element with that exact matrix on both sides can
therefore be compiled to one shared coherent term on the two odd graphs.

This module does not assert that the required recovered element exists.  It
also makes no prefix, distance-term, selector, or parabolic claim.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddEndpointGramTerm

open scoped Matrix

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.OddCurrentLineTransport
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram

universe u v w

local instance recoveredOddGramVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance recoveredOddGramAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Compatibility of the two parent-incidence presentations -/

/- The `r` line steps rooted at `L(G)` are the literal `r+1` line steps
rooted at `G`. -/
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

/- Composing two packaged vertex casts is the vertex cast of the composite
packaged equality. -/
private theorem vertexCast_trans_apply
    {K L M : FiniteSimpleGraph.{u}} (e : K = L) (f : L = M)
    (x : K.Vertex) :
    Equiv.cast (congrArg FiniteSimpleGraph.Vertex f)
        (Equiv.cast (congrArg FiniteSimpleGraph.Vertex e) x) =
      Equiv.cast (congrArg FiniteSimpleGraph.Vertex (e.trans f)) x := by
  cases e
  cases f
  rfl

/- Vertex casts induced by two proofs of the same packaged equality agree. -/
private theorem vertexCast_proof_irrel_apply
    {K L : FiniteSimpleGraph.{u}} (e f : K = L) (x : K.Vertex) :
    Equiv.cast (congrArg FiniteSimpleGraph.Vertex e) x =
      Equiv.cast (congrArg FiniteSimpleGraph.Vertex f) x := by
  have hef : e = f := Subsingleton.elim _ _
  rw [hef]

/-- Line-lift the recursive-even-to-literal-even carrier equivalence. -/
noncomputable def currentLineToLiteralOddEquiv
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    (evenLevel G m).lineGraph.Vertex ≃ LevelVertex G (2 * m + 1) :=
  Equiv.cast
    (congrArg FiniteSimpleGraph.Vertex
      (congrArg FiniteSimpleGraph.lineGraph
        (evenLevel_eq_iteratedLineGraph G m)))

/-- The route through the current even line carrier is exactly the existing
recursive-odd-to-literal-odd carrier equivalence. -/
theorem currentLineToLiteralOddEquiv_oddToCurrentLineEquiv
    (G : FiniteSimpleGraph.{u}) (m : ℕ) (h : OddVertex G m) :
    currentLineToLiteralOddEquiv G m (oddToCurrentLineEquiv G m h) =
      oddHistoryEquiv G m h := by
  change
    Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          (congrArg FiniteSimpleGraph.lineGraph
            (evenLevel_eq_iteratedLineGraph G m)))
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (oddLevel_eq_evenLevel_lineGraph G m)) h) =
      Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          (lineIteratedLineGraph_eq G (2 * m)))
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (evenLevel_eq_iteratedLineGraph G.lineGraph m)) h)
  calc
    Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          (congrArg FiniteSimpleGraph.lineGraph
            (evenLevel_eq_iteratedLineGraph G m)))
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (oddLevel_eq_evenLevel_lineGraph G m)) h) =
      Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          ((oddLevel_eq_evenLevel_lineGraph G m).trans
            (congrArg FiniteSimpleGraph.lineGraph
              (evenLevel_eq_iteratedLineGraph G m)))) h :=
        vertexCast_trans_apply
          (oddLevel_eq_evenLevel_lineGraph G m)
          (congrArg FiniteSimpleGraph.lineGraph
            (evenLevel_eq_iteratedLineGraph G m)) h
    _ = Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          ((evenLevel_eq_iteratedLineGraph G.lineGraph m).trans
            (lineIteratedLineGraph_eq G (2 * m)))) h :=
      vertexCast_proof_irrel_apply
        ((oddLevel_eq_evenLevel_lineGraph G m).trans
          (congrArg FiniteSimpleGraph.lineGraph
            (evenLevel_eq_iteratedLineGraph G m)))
        ((evenLevel_eq_iteratedLineGraph G.lineGraph m).trans
          (lineIteratedLineGraph_eq G (2 * m))) h
    _ = Equiv.cast
        (congrArg FiniteSimpleGraph.Vertex
          (lineIteratedLineGraph_eq G (2 * m)))
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (evenLevel_eq_iteratedLineGraph G.lineGraph m)) h) :=
      (vertexCast_trans_apply
        (evenLevel_eq_iteratedLineGraph G.lineGraph m)
        (lineIteratedLineGraph_eq G (2 * m)) h).symm

/- Unsigned incidence is invariant under a packaged equality and its
induced vertex and line-vertex casts. -/
private theorem unsignedIncidenceMatrix_packagedCast
    {K L : FiniteSimpleGraph.{u}} (e : K = L)
    (x : K.Vertex) (h : K.lineGraph.Vertex) :
    unsignedIncidenceMatrix L.graph
        (Equiv.cast (congrArg FiniteSimpleGraph.Vertex e) x)
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (congrArg FiniteSimpleGraph.lineGraph e)) h) =
      unsignedIncidenceMatrix K.graph x h := by
  cases e
  rfl

/- Current parent incidence is literal parent incidence after the explicit
even carrier cast and its line lift. -/
private theorem unsignedIncidenceMatrix_evenHistoryCast
    (G : FiniteSimpleGraph.{u}) (m : ℕ)
    (q : EvenVertex G m) (h : (evenLevel G m).lineGraph.Vertex) :
    unsignedIncidenceMatrix (levelGraph G (2 * m))
        (evenHistoryEquiv G m q)
        (currentLineToLiteralOddEquiv G m h) =
      unsignedIncidenceMatrix (evenGraph G m) q h := by
  change
    unsignedIncidenceMatrix (G.iteratedLineGraph (2 * m)).graph
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (evenLevel_eq_iteratedLineGraph G m)) q)
        (Equiv.cast
          (congrArg FiniteSimpleGraph.Vertex
            (congrArg FiniteSimpleGraph.lineGraph
              (evenLevel_eq_iteratedLineGraph G m))) h) =
      unsignedIncidenceMatrix (evenLevel G m).graph q h
  exact unsignedIncidenceMatrix_packagedCast
    (evenLevel_eq_iteratedLineGraph G m) q h

/-- The literal parent-incidence matrix of `OddEndpointGram` and the
reindexed current parent-incidence matrix are exactly equal. -/
theorem oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    oddParentIncidenceMatrix G m = currentParentIncidenceMatrix G m := by
  ext q h
  rw [oddParentIncidenceMatrix_apply,
    currentParentIncidenceMatrix_apply]
  unfold levelIncidence
  rw [← currentLineToLiteralOddEquiv_oddToCurrentLineEquiv G m h]
  exact unsignedIncidenceMatrix_evenHistoryCast G m q
    (oddToCurrentLineEquiv G m h)

/-! ## Concrete Gram factorization -/

/-- The concrete odd endpoint Gram is the odd-carrier pullback of the
current even alternating Gram after one square forward-incidence lift. -/
theorem oddEndpointGramMatrix_eq_currentLineForwardIncidence
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    oddEndpointGramMatrix G m =
      currentLineMatrixOnOdd G m
        (forwardIncidenceLift (evenGraph G m)
          (alternatingGramMatrix G m)) := by
  rw [oddEndpointGramMatrix_eq_incidence_alternatingGram,
    oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix]
  exact
    (currentLineMatrixOnOdd_forwardIncidenceLift G m
      (alternatingGramMatrix G m)).symm

/-! ## Conditional recovered provenance -/

/-- If one recovered current-level root-algebra element is exactly the
alternating Gram on both sides, its recovered forward-incidence term is one
shared coherent term for the two concrete odd endpoint Grams. -/
theorem exists_recoveredOddEndpointGramTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (Ctxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (Z : (leftFrame (evenGraph G m) (evenGraph H m) Ctxt).rootAlgebra
      (transportHypothesis
        (evenGraph G m) (evenGraph H m) Ctxt).leftClosure)
    (hZG : (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) =
      alternatingGramMatrix G m)
    (hZH :
      (Omega (evenGraph G m) (evenGraph H m) Ctxt Z :
          Matrix (EvenVertex H m) (EvenVertex H m) ℝ) =
        alternatingGramMatrix H m) :
    ∃ qGram : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
          oddEndpointGramMatrix G m ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qGram =
          oddEndpointGramMatrix H m := by
  obtain ⟨qGram, hqG, hqH⟩ :=
    exists_recoveredCurrentOddTerm G H m Ctxt Z
  refine ⟨qGram, ?_, ?_⟩
  · calc
      CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
          currentLineMatrixOnOdd G m
            (forwardIncidenceLift (evenGraph G m)
              (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)) := hqG
      _ = currentLineMatrixOnOdd G m
            (forwardIncidenceLift (evenGraph G m)
              (alternatingGramMatrix G m)) := by rw [hZG]
      _ = oddEndpointGramMatrix G m :=
        (oddEndpointGramMatrix_eq_currentLineForwardIncidence G m).symm
  · calc
      CoherentTerm.matrixEval (oddGraph H m).Adj qGram =
          currentLineMatrixOnOdd H m
            (forwardIncidenceLift (evenGraph H m)
              (Omega (evenGraph G m) (evenGraph H m) Ctxt Z :
                Matrix (EvenVertex H m) (EvenVertex H m) ℝ)) := hqH
      _ = currentLineMatrixOnOdd H m
            (forwardIncidenceLift (evenGraph H m)
              (alternatingGramMatrix H m)) := by rw [hZH]
      _ = oddEndpointGramMatrix H m :=
        (oddEndpointGramMatrix_eq_currentLineForwardIncidence H m).symm

end ILGTower.Algebra.RecoveredOddEndpointGramTerm
