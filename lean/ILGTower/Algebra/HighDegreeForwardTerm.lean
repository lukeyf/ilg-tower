import ILGTower.Theorem.HighDegreeOddCompiler
import ILGTower.Theorem.ConditionalReduction
import ILGTower.Algebra.RecoveredForwardIncidenceTerm
import ILGTower.Algebra.RecoveredCoherentTermElement

/-! # One shared forward-Gram term on a high-degree all-depth pair -/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.HighDegreeForwardTerm

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredForwardIncidenceTerm

universe u v

local instance forwardVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance forwardAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _
local instance forwardLineAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.lineGraph.Adj := Classical.decRel _

local instance rawLineAdjDecidable {X : Type*} [Fintype X] [DecidableEq X]
    (K : SimpleGraph X) [DecidableRel K.Adj] : DecidableRel K.lineGraph.Adj := Classical.decRel _
local instance rawLineTwoAdjDecidable {X : Type*} [Fintype X] [DecidableEq X]
    (K : SimpleGraph X) [DecidableRel K.Adj] : DecidableRel K.lineGraph.lineGraph.Adj :=
  Classical.decRel _
local instance rawLineThreeAdjDecidable {X : Type*} [Fintype X] [DecidableEq X]
    (K : SimpleGraph X) [DecidableRel K.Adj] : DecidableRel K.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _
local instance rawLineFourAdjDecidable {X : Type*} [Fintype X] [DecidableEq X]
    (K : SimpleGraph X) [DecidableRel K.Adj] :
    DecidableRel K.lineGraph.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- This discharges the compression context and recovered-element premises
for an arbitrary shared old term.  It can be applied after any actual tower
shift, so the odd-anchor assembly need not expose those internal interfaces. -/
theorem exists_forwardTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (t : CoherentTerm) :
    ∃ q : CoherentTerm,
      matrixEval G.graph.lineGraph.Adj q =
        ForwardIncidence.forwardIncidenceLift G.graph (matrixEval G.graph.Adj t) ∧
      matrixEval H.graph.lineGraph.Adj q =
        ForwardIncidence.forwardIncidenceLift H.graph (matrixEval H.graph.Adj t) := by
  let Ctxt := rootResidualContext_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨Z, hZG, hZH⟩ := exists_recoveredCoherentTermElement
    G.graph H.graph Ctxt t
  obtain ⟨q, hqG, hqH⟩ := exists_recoveredForwardIncidenceTerm
    G.graph H.graph Ctxt Z
  exact ⟨q, hqG.trans (congrArg (ForwardIncidence.forwardIncidenceLift G.graph) hZG),
    hqH.trans (congrArg (ForwardIncidence.forwardIncidenceLift H.graph) hZH)⟩

/-- The raw third-line interface explicitly aligns finite carrier instances
with the canonical prefix.  This avoids unfolding nested finite enumerations
when composing the fourth-line odd-anchor matrices. -/
theorem exists_thirdLineForwardTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (t : CoherentTerm) :
    ∃ q : CoherentTerm,
      matrixEval G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q =
        ForwardIncidence.forwardIncidenceLift G.graph.lineGraph.lineGraph.lineGraph
          (matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj t) ∧
      matrixEval H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj q =
        ForwardIncidence.forwardIncidenceLift H.graph.lineGraph.lineGraph.lineGraph
          (matrixEval H.graph.lineGraph.lineGraph.lineGraph.Adj t) := by
  have hCG : G.lineGraph.graph.Connected :=
    (HighDegreeTail.connected_tower_of_minDegree_five G hConnectedG hDegreeG 1).1
  have hCH : H.lineGraph.graph.Connected :=
    (HighDegreeTail.connected_tower_of_minDegree_five H hConnectedH hDegreeH 1).1
  have hDG : MinDegreeAtLeast G.lineGraph 5 :=
    HighDegreeTail.minDegree_five_iteratedLineGraph G hDegreeG 1
  have hDH : MinDegreeAtLeast H.lineGraph 5 :=
    HighDegreeTail.minDegree_five_iteratedLineGraph H hDegreeH 1
  have hAll' : AllDepthThreeWLEquivalent G.lineGraph H.lineGraph := hAll.shift 1
  let Raw := currentResidualContext_of_connected_minDegree_five_allDepth
    G.lineGraph H.lineGraph hCG hCH hDG hDH hAll' 1
  have hFG : FiniteSimpleGraph.instFintypeVertex (evenLevel G.lineGraph 1) =
      G.graph.lineGraph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hFH : FiniteSimpleGraph.instFintypeVertex (evenLevel H.lineGraph 1) =
      H.graph.lineGraph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hAG : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel G.lineGraph 1) = rawLineThreeAdjDecidable G.graph := Subsingleton.elim _ _
  have hAH : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel H.lineGraph 1) = rawLineThreeAdjDecidable H.graph := Subsingleton.elim _ _
  rw [hFG, hFH, hAG, hAH] at Raw
  have Ctxt : ResidualContext G.graph.lineGraph.lineGraph.lineGraph
      H.graph.lineGraph.lineGraph.lineGraph := by
    simpa only [evenGraph, evenLevel_succ, evenLevel_zero, FiniteSimpleGraph.lineGraph] using Raw
  obtain ⟨Z, hZG, hZH⟩ := exists_recoveredCoherentTermElement
    G.graph.lineGraph.lineGraph.lineGraph H.graph.lineGraph.lineGraph.lineGraph Ctxt t
  obtain ⟨q, hqG, hqH⟩ := exists_recoveredForwardIncidenceTerm
    G.graph.lineGraph.lineGraph.lineGraph H.graph.lineGraph.lineGraph.lineGraph Ctxt Z
  exact ⟨q, hqG.trans (congrArg (ForwardIncidence.forwardIncidenceLift
      G.graph.lineGraph.lineGraph.lineGraph) hZG),
    hqH.trans (congrArg (ForwardIncidence.forwardIncidenceLift
      H.graph.lineGraph.lineGraph.lineGraph) hZH)⟩

end ILGTower.Algebra.HighDegreeForwardTerm
