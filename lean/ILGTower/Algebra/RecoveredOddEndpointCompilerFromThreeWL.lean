import ILGTower.Algebra.CurrentResidualContextFromPrefix
import ILGTower.Algebra.RecoveredOddEndpointCompiler

/-!
# Recovered odd endpoint compiler from odd-depth 3-WL

The finite-prefix current-context bridge discharges the explicit residual
context required by the recovered odd endpoint compiler.  A residual context
at the roots, degree-five prefixes on the intervening odd levels, and
paper-3-WL equivalence at depth `2 * m + 1` construct the current context.
The existing compiler then uses that context together with the two even-level
prefixes to produce one shared coherent syntax term.

The conclusion is only the pair of literal matrix-evaluation equations for
the completed odd same-endpoint predicates.  No quotient, tuple, graph
isomorphism, or global all-level object is asserted.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CurrentResidualContextFromPrefix
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredOddEndpointCompiler
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointParabolic

universe u v w

local instance recoveredOddCompilerThreeWLVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance recoveredOddCompilerThreeWLAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- A residual root context, the four finite degree-five prefixes, and
paper-3-WL equivalence at the following odd depth produce one shared coherent
term for the two completed odd same-endpoint predicate matrices. -/
theorem exists_recoveredOddEndpointParabolicTerm_of_levelThreeWL
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (RootCtxt : ResidualContext G.graph H.graph)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5)
    (PevenH : Prefix H m 5)
    (hOdd : LevelThreeWLEquivalent (2 * m + 1) G H) :
    ∃ qParabolic : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints G m) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints H m) := by
  let CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m) :=
    residualContext_evenGraph_of_rootContext_linePrefixes_of_levelThreeWL
      G H RootCtxt m PlineG PlineH hOdd
  exact exists_recoveredOddEndpointParabolicTerm_of_prefixes
    G H m RootCtxt CurrentCtxt PlineG PlineH PevenG PevenH

/-- All-depth paper-3-WL equivalence supplies the single odd-depth
equivalence required by the preceding finite-level construction. -/
theorem exists_recoveredOddEndpointParabolicTerm_of_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (RootCtxt : ResidualContext G.graph H.graph)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5)
    (PevenH : Prefix H m 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ qParabolic : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints G m) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints H m) :=
  exists_recoveredOddEndpointParabolicTerm_of_levelThreeWL
    G H m RootCtxt PlineG PlineH PevenG PevenH (hAll (2 * m + 1))

end ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL
