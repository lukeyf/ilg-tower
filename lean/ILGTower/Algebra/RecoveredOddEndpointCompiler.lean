import ILGTower.Algebra.RecoveredCoherentTermElement
import ILGTower.Algebra.RecoveredOddEndpointParabolicTerm

/-!
# Recovered odd endpoint compiler from finite prefixes

The even alternating Gram already has one fixed coherent syntax term.  A
residual context on the two current even graphs therefore recovers a single
left root-algebra element whose two concrete matrices are the alternating
Grams, once the checked degree-five prefix semantics are supplied.

That recovered element discharges the last explicit `Z` hypotheses of the
odd endpoint-Gram and odd endpoint-parabolic recovery theorems.  The results
below retain only the root/current residual contexts and the relevant finite
prefixes.

No residual context is constructed here, and no quotient, block, tuple, or
additional transport statement is asserted.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddEndpointCompiler

open scoped Matrix

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredOddEndpointGramTerm
open ILGTower.Algebra.RecoveredOddEndpointParabolicTerm
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddEndpointParabolic

universe u v w

local instance recoveredOddCompilerVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance recoveredOddCompilerAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Recover the current alternating-Gram element -/

/-- The fixed even alternating-Gram term produces one recovered current-level
root-algebra element with the exact concrete Gram matrices on both sides. -/
theorem exists_recoveredAlternatingGramElement
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PevenG : Prefix G m 5) (PevenH : Prefix H m 5) :
    ∃ Z :
      (leftFrame (evenGraph G m) (evenGraph H m) CurrentCtxt).rootAlgebra
        (transportHypothesis
          (evenGraph G m) (evenGraph H m) CurrentCtxt).leftClosure,
      (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) =
          alternatingGramMatrix G m ∧
        (Omega (evenGraph G m) (evenGraph H m) CurrentCtxt Z :
            Matrix (EvenVertex H m) (EvenVertex H m) ℝ) =
          alternatingGramMatrix H m := by
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredCoherentTermElement
      (evenGraph G m) (evenGraph H m) CurrentCtxt
      (alternatingGramTerm m)
  refine ⟨Z, ?_, ?_⟩
  · exact hZG.trans (alternatingGramTerm_matrix G m PevenG)
  · exact hZH.trans (alternatingGramTerm_matrix H m PevenH)

/-! ## Discharge the recovered-element hypotheses -/

/-- The current residual context and the two even prefixes suffice to
recover one shared coherent term for the concrete odd endpoint Grams. -/
theorem exists_recoveredOddEndpointGramTerm_of_prefixes
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PevenG : Prefix G m 5) (PevenH : Prefix H m 5) :
    ∃ qGram : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
          oddEndpointGramMatrix G m ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qGram =
          oddEndpointGramMatrix H m := by
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredAlternatingGramElement
      G H m CurrentCtxt PevenG PevenH
  exact exists_recoveredOddEndpointGramTerm
    G H m CurrentCtxt Z hZG hZH

/-- Root and current residual contexts together with the four checked finite
prefixes recover one shared coherent term for the completed odd endpoint
equivalences, with no recovered-element input left in the statement. -/
theorem exists_recoveredOddEndpointParabolicTerm_of_prefixes
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : ℕ)
    (RootCtxt : ResidualContext G.graph H.graph)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5)
    (PevenH : Prefix H m 5) :
    ∃ qParabolic : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints G m) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qParabolic =
          predicateMatrix (CompletedOddSameEndpoints H m) := by
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredAlternatingGramElement
      G H m CurrentCtxt PevenG PevenH
  exact exists_recoveredOddEndpointParabolicTerm
    G H m RootCtxt CurrentCtxt Z hZG hZH
      PlineG PlineH PevenG PevenH

end ILGTower.Algebra.RecoveredOddEndpointCompiler
