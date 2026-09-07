import ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL
import ILGTower.Algebra.RecoveredOddEndpointOrientationTerm
import ILGTower.Graph.HighDegreeTail

/-!
# Odd compiler inputs from the connected minimum-degree-five branch

The recovered odd endpoint modules are deliberately stated with residual
contexts and finite degree prefixes.  In the connected minimum-degree-five
branch these are conclusions, not hypotheses.  This file discharges them
from exactly the assumptions of the proposed high-degree completeness
theorem:

* connectedness and pointwise minimum degree five on both roots; and
* paper-3-WL equivalence at every line depth.

It follows that every fixed odd endpoint parabolic and every root-term
weighted odd orientation score has one shared coherent syntax term on the
two corresponding odd levels.  No tuple frame or full-width equivalence is
asserted here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.HighDegreeOddCompiler

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CurrentResidualContext
open ILGTower.Algebra.CurrentResidualContextFromPrefix
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredOddEndpointCompilerFromThreeWL
open ILGTower.Algebra.RecoveredOddEndpointOrientationTerm
open ILGTower.EvenLevelResidualConditions
open ILGTower.HighDegreeTail
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointOrientation
open ILGTower.OddEndpointParabolic
open ILGTower.OddEndpointQuotient

universe u v w

local instance highDegreeOddCompilerVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance highDegreeOddCompilerAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Degree-five prefixes are automatic -/

/-- A pointwise minimum-degree-five root supplies every finite even prefix. -/
theorem evenPrefix_of_minDegree_five
    (G : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast G 5) (m : Nat) :
    Prefix G m 5 := by
  refine ⟨fun i _hi ↦ ?_⟩
  unfold EvenMinDegreeAtLeast
  rw [evenLevel_eq_iteratedLineGraph]
  exact minDegree_five_iteratedLineGraph G hDegree (2 * i)

/-- The same hypothesis supplies every finite even prefix rooted one line
step later, i.e. every intervening odd-level prefix used by the compiler. -/
theorem lineEvenPrefix_of_minDegree_five
    (G : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast G 5) (m : Nat) :
    Prefix G.lineGraph m 5 := by
  have hLine : MinDegreeAtLeast G.lineGraph 5 := by
    have h := minDegree_five_iteratedLineGraph G hDegree 1
    change MinDegreeAtLeast G.lineGraph 5 at h
    exact h
  exact evenPrefix_of_minDegree_five G.lineGraph hLine m

/-! ## Residual contexts are automatic -/

/-- Connected minimum-degree-five roots and all-depth equivalence construct
the residual root context used by recovered backward transfer. -/
theorem rootResidualContext_of_connected_minDegree_five_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ResidualContext G.graph H.graph := by
  have hFourG : ∀ x, 4 ≤ G.graph.degree x :=
    fun x ↦ le_trans (by omega) (hDegreeG x)
  have hFourH : ∀ x, 4 ≤ H.graph.degree x :=
    fun x ↦ le_trans (by omega) (hDegreeH x)
  have hWhitneyG : WhitneyGeneral G.graph :=
    whitneyGeneral_of_connected_minDegree_four
      G.graph hConnectedG hFourG
  have hWhitneyH : WhitneyGeneral H.graph :=
    whitneyGeneral_of_connected_minDegree_four
      H.graph hConnectedH hFourH
  have hNotG : ¬ IsDirectlyResolvedRoot G.graph :=
    not_isDirectlyResolvedRoot_of_minDegree_four G.graph hFourG
  have hNotH : ¬ IsDirectlyResolvedRoot H.graph :=
    not_isDirectlyResolvedRoot_of_minDegree_four H.graph hFourH
  exact residualContext_evenGraph_of_allDepth G H 0
    hWhitneyG hWhitneyH (fun h ↦ h.elim hNotG hNotH) hAll

/-- Every current even pair needed at a fixed odd depth has its residual
context, derived from the same high-degree/all-depth inputs. -/
theorem currentResidualContext_of_connected_minDegree_five_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat) :
    ResidualContext (evenGraph G m) (evenGraph H m) := by
  let RootCtxt :=
    rootResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact
    residualContext_evenGraph_of_rootContext_linePrefixes_of_allDepth
      G H RootCtxt m
        (lineEvenPrefix_of_minDegree_five G hDegreeG m)
        (lineEvenPrefix_of_minDegree_five H hDegreeH m) hAll

/-! ## The recovered odd constructions, with no residual premises -/

/-- At every fixed odd depth the completed same-endpoint parabolic has one
shared coherent term on the two high-degree tower levels. -/
theorem exists_oddEndpointParabolicTerm_of_connected_minDegree_five_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat) :
    ∃ qParabolic : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints G m) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints H m) := by
  let RootCtxt :=
    rootResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact exists_recoveredOddEndpointParabolicTerm_of_allDepth
    G H m RootCtxt
      (lineEvenPrefix_of_minDegree_five G hDegreeG m)
      (lineEvenPrefix_of_minDegree_five H hDegreeH m)
      (evenPrefix_of_minDegree_five G hDegreeG m)
      (evenPrefix_of_minDegree_five H hDegreeH m) hAll

/-- **Unconditional odd orientation compiler in the high-degree branch.**
For every fixed odd depth and arbitrary coherent root term, one shared square
coherent term realizes the exact normalized endpoint-class orientation score
on both graphs. -/
theorem exists_oddEndpointOrientationScoreTerm_of_connected_minDegree_five_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat)
    (rootTerm : CoherentTerm) :
    ∃ qScore : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qScore =
          (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ).hadamard
            (BlockQuotient.inflate (oddEndpointClassOf G m)
              (oddEndpointOrientationQuotientGram G m
                (evenPrefix_of_minDegree_five G hDegreeG m) rootTerm)) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qScore =
          (1 : Matrix (OddVertex H m) (OddVertex H m) ℝ).hadamard
            (BlockQuotient.inflate (oddEndpointClassOf H m)
              (oddEndpointOrientationQuotientGram H m
                (evenPrefix_of_minDegree_five H hDegreeH m) rootTerm)) := by
  let RootCtxt :=
    rootResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  let CurrentCtxt :=
    currentResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll m
  exact exists_recoveredOddEndpointOrientationScoreTerm
    G H m RootCtxt CurrentCtxt
      (lineEvenPrefix_of_minDegree_five G hDegreeG m)
      (lineEvenPrefix_of_minDegree_five H hDegreeH m)
      (evenPrefix_of_minDegree_five G hDegreeG m)
      (evenPrefix_of_minDegree_five H hDegreeH m) rootTerm

/-- The score-one odd carrier selector is likewise available with no
residual-context or prefix premises in the high-degree branch. -/
theorem exists_oddEndpointOrientationSelectorTerm_of_connected_minDegree_five_allDepth
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (m : Nat)
    (rootTerm : CoherentTerm) :
    ∃ qSelector : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qSelector =
          oddEndpointOrientationSelectorMatrix G m
            (evenPrefix_of_minDegree_five G hDegreeG m) rootTerm ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qSelector =
          oddEndpointOrientationSelectorMatrix H m
            (evenPrefix_of_minDegree_five H hDegreeH m) rootTerm := by
  let RootCtxt :=
    rootResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  let CurrentCtxt :=
    currentResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll m
  exact exists_recoveredOddEndpointOrientationSelectorTerm
    G H m RootCtxt CurrentCtxt
      (lineEvenPrefix_of_minDegree_five G hDegreeG m)
      (lineEvenPrefix_of_minDegree_five H hDegreeH m)
      (evenPrefix_of_minDegree_five G hDegreeG m)
      (evenPrefix_of_minDegree_five H hDegreeH m) rootTerm

end ILGTower.HighDegreeOddCompiler
