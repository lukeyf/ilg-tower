import ILGTower.Graph.NestedCenterBlocks
import ILGTower.Theorem.Statement

/-!
# Residual contexts at current even levels

A residual context on an even tower level needs exact pair-refinement
equivalence of its line graphs.  Paper-3-WL equivalence at the corresponding
odd literal depth supplies exactly that field: stable tuple equivalence is
converted first to all-round exact triple equivalence and then, by the checked
arity shift, to exact pair refinement.

The remaining residual hypotheses are deliberately explicit.  In particular,
neither one-level nor all-depth 3-WL equivalence is claimed to imply
connectedness, Whitney-generality, or exclusion of the directly resolved
roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.CurrentResidualContext

open ILGProof.BackwardTransfer
open ILGProof.Framework
open ILGProof.PairRefinement
open ILGTower.NestedCenterBlocks

universe u v w

local instance currentResidualVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance currentResidualAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- The line graph of the recursive even level is the literal odd tower
level at depth `2 * m + 1`. -/
private theorem evenLevel_lineGraph_eq_iteratedLineGraph_odd
    (G : FiniteSimpleGraph.{u}) (m : ℕ) :
    (evenLevel G m).lineGraph =
      G.iteratedLineGraph (2 * m + 1) := by
  calc
    (evenLevel G m).lineGraph =
        (G.iteratedLineGraph (2 * m)).lineGraph :=
      congrArg FiniteSimpleGraph.lineGraph
        (evenLevel_eq_iteratedLineGraph G m)
    _ = G.iteratedLineGraph (2 * m + 1) :=
      (FiniteSimpleGraph.iteratedLineGraph_succ G (2 * m)).symm

/-- Paper-3-WL equivalence at literal odd depth gives exact pair-refinement
equivalence of the line graphs of the two current even levels. -/
theorem currentLinePairEquivalent_of_levelThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (hOdd : LevelThreeWLEquivalent (2 * m + 1) G H) :
    ExactGraphPairRefinementEquivalent
      (evenGraph G m).lineGraph (evenGraph H m).lineGraph := by
  classical
  have hCurrent :
      ThreeWLEquivalent (evenLevel G m).lineGraph
        (evenLevel H m).lineGraph := by
    unfold LevelThreeWLEquivalent at hOdd
    rw [← evenLevel_lineGraph_eq_iteratedLineGraph_odd G m,
      ← evenLevel_lineGraph_eq_iteratedLineGraph_odd H m] at hOdd
    exact hOdd
  have hFintypeG :
      FiniteSimpleGraph.instFintypeVertex (evenLevel G m).lineGraph =
        (evenGraph G m).fintypeEdgeSet :=
    Subsingleton.elim _ _
  have hFintypeH :
      FiniteSimpleGraph.instFintypeVertex (evenLevel H m).lineGraph =
        (evenGraph H m).fintypeEdgeSet :=
    Subsingleton.elim _ _
  unfold ThreeWLEquivalent at hCurrent
  rw [hFintypeG, hFintypeH] at hCurrent
  have hStable :
      StableGraphTupleRefinementEquivalent (k := 3)
        (evenGraph G m).lineGraph (evenGraph H m).lineGraph := by
    simpa only [FiniteSimpleGraph.lineGraph] using hCurrent
  exact
    (exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent
      (evenGraph G m).lineGraph (evenGraph H m).lineGraph).1
      ((stableGraphTupleRefinementEquivalent_iff_exact
        (evenGraph G m).lineGraph (evenGraph H m).lineGraph).1 hStable)

/-- Construct the residual context at the current even level from its
explicit graph-theoretic residual hypotheses and paper-3-WL equivalence at
the following odd level. -/
theorem residualContext_evenGraph_of_levelThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (hWG : WhitneyGeneral (evenGraph G m))
    (hWH : WhitneyGeneral (evenGraph H m))
    (hnot : ¬(IsDirectlyResolvedRoot (evenGraph G m) ∨
      IsDirectlyResolvedRoot (evenGraph H m)))
    (hOdd : LevelThreeWLEquivalent (2 * m + 1) G H) :
    ResidualContext (evenGraph G m) (evenGraph H m) :=
  ResidualContext.of_not_direct
    (evenGraph G m) (evenGraph H m) hWG hWH
      (currentLinePairEquivalent_of_levelThreeWL G H m hOdd) hnot

/-- All-depth paper-3-WL equivalence supplies the one odd-depth equivalence
needed to construct a current even-level residual context; the current
graph-theoretic residual hypotheses remain explicit. -/
theorem residualContext_evenGraph_of_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (hWG : WhitneyGeneral (evenGraph G m))
    (hWH : WhitneyGeneral (evenGraph H m))
    (hnot : ¬(IsDirectlyResolvedRoot (evenGraph G m) ∨
      IsDirectlyResolvedRoot (evenGraph H m)))
    (hAll : AllDepthThreeWLEquivalent G H) :
    ResidualContext (evenGraph G m) (evenGraph H m) :=
  residualContext_evenGraph_of_levelThreeWL
    G H m hWG hWH hnot (hAll (2 * m + 1))

end ILGTower.Algebra.CurrentResidualContext
