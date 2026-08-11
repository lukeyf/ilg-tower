import ILGTower.Algebra.RecoveredExactDistanceTerm
import ILGTower.Algebra.RecoveredOddEndpointGramTerm
import ILGTower.WL.OddEndpointParabolic

/-!
# Recovered supplied-term odd endpoint parabolics

A residual context on the two root graphs recovers one shared coherent term
for the reachable exact-distance forward lifts.  Separately, a residual
context on the two current even graphs and a supplied recovered element
with the exact alternating-Gram equations recover one shared coherent term
for the odd endpoint Grams.

Combining those two supplied terms with the checked odd endpoint-parabolic
compiler produces one coherent syntax term whose evaluations are the
completed odd endpoint equivalences on both graphs.

The current residual context, its recovered element, and both exact matrix
equations are inputs.  No existence of that data, quotient or block
correspondence, tuple extraction, or additional transport statement is made
here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddEndpointParabolicTerm

open scoped Matrix

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredExactDistanceTerm
open ILGTower.Algebra.RecoveredOddEndpointGramTerm
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddEndpointParabolic

universe u v w

local instance recoveredOddParabolicVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance recoveredOddParabolicAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- **Recovered odd endpoint parabolic term.**  The shared recovered
distance and Gram terms compile to one coherent term representing the
completed odd endpoint equivalence on both odd carriers. -/
theorem exists_recoveredOddEndpointParabolicTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (RootCtxt : ResidualContext G.graph H.graph)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (Z :
      (leftFrame (evenGraph G m) (evenGraph H m) CurrentCtxt).rootAlgebra
        (transportHypothesis
          (evenGraph G m) (evenGraph H m) CurrentCtxt).leftClosure)
    (hZG : (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) =
      alternatingGramMatrix G m)
    (hZH :
      (Omega (evenGraph G m) (evenGraph H m) CurrentCtxt Z :
          Matrix (EvenVertex H m) (EvenVertex H m) ℝ) =
        alternatingGramMatrix H m)
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5)
    (PevenH : Prefix H m 5) :
    ∃ qParabolic : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints G m) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints H m) := by
  obtain ⟨qDist, hqDistG, hqDistH⟩ :=
    exists_oddExactDistanceForwardIncidenceTerm
      G.graph H.graph RootCtxt m
  obtain ⟨qGram, hqGramG, hqGramH⟩ :=
    exists_recoveredOddEndpointGramTerm
      G H m CurrentCtxt Z hZG hZH
  refine ⟨oddEndpointParabolicTerm m qDist qGram, ?_, ?_⟩
  · exact oddEndpointParabolicTerm_matrix
      G m PlineG PevenG qDist qGram hqDistG hqGramG
  · exact oddEndpointParabolicTerm_matrix
      H m PlineH PevenH qDist qGram hqDistH hqGramH

end ILGTower.Algebra.RecoveredOddEndpointParabolicTerm
