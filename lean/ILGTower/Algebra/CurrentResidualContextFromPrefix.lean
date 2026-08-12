import ILGTower.Algebra.CurrentResidualContext
import ILGTower.Graph.EvenLevelResidualConditions

/-!
# Current residual contexts from odd-level degree prefixes

The graph-theoretic helper supplies Whitney-generality and exclusion of the
directly resolved roots at a current even level from a residual root context
and degree-five prefixes on the intervening odd levels.  The current-context
bridge then supplies the remaining exact line-pair equivalence from either
the corresponding odd-depth paper-3-WL hypothesis or all-depth equivalence.

No even-level degree prefix is needed for this construction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.CurrentResidualContextFromPrefix

open ILGProof.BackwardTransfer
open ILGTower.Algebra.CurrentResidualContext
open ILGTower.EvenLevelResidualConditions
open ILGTower.NestedCenterBlocks

universe u v w

local instance currentResidualPrefixVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance currentResidualPrefixAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- A residual root context, degree-five prefixes on the two odd-level
towers, and paper-3-WL equivalence at the following odd depth construct the
residual context on the current even graphs. -/
theorem residualContext_evenGraph_of_rootContext_linePrefixes_of_levelThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (RootCtxt : ResidualContext G.graph H.graph)
    (m : ℕ)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (hOdd : LevelThreeWLEquivalent (2 * m + 1) G H) :
    ResidualContext (evenGraph G m) (evenGraph H m) := by
  obtain ⟨hWG, hWH, hnot⟩ :=
    evenGraph_residualConditions_of_rootContext_linePrefixes
      G H RootCtxt m PlineG PlineH
  exact residualContext_evenGraph_of_levelThreeWL
    G H m hWG hWH hnot hOdd

/-- All-depth paper-3-WL equivalence supplies the odd-depth hypothesis in
the preceding construction. -/
theorem residualContext_evenGraph_of_rootContext_linePrefixes_of_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (RootCtxt : ResidualContext G.graph H.graph)
    (m : ℕ)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ResidualContext (evenGraph G m) (evenGraph H m) := by
  obtain ⟨hWG, hWH, hnot⟩ :=
    evenGraph_residualConditions_of_rootContext_linePrefixes
      G H RootCtxt m PlineG PlineH
  exact residualContext_evenGraph_of_allDepth
    G H m hWG hWH hnot hAll

end ILGTower.Algebra.CurrentResidualContextFromPrefix
