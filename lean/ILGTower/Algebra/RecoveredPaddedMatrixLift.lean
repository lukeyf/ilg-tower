import ILGTower.Algebra.RecoveredFourStepTagTransport

/-!
# Public coherent lift to the three-line padded root blocks

The arbitrary-matrix four-step tag proof already constructs this three-line
lift as an intermediate value.  This module exposes it independently for
the odd endpoint anchor: one shared coherent root term has one shared
coherent lift whose exact matrix is `paddedMatrixLift` on the two actual
third-line graphs.  Its residual context is derived from connectedness,
minimum degree five, and all-depth pair equivalence.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredPaddedMatrixLift

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredForwardIncidenceTerm
open ILGTower.Algebra.RecoveredFourStepTagTransport
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v

local instance paddedLiftVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance paddedLiftAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _

variable {X : Type*} [Fintype X] [DecidableEq X]
variable (K : SimpleGraph X) [DecidableRel K.Adj]

local instance paddedLiftLineAdjDecidable : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _
local instance paddedLiftLineTwoAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.Adj := Classical.decRel _
local instance paddedLiftLineThreeAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

private theorem secondLineResidualContext
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ResidualContext G.graph.lineGraph.lineGraph
      H.graph.lineGraph.lineGraph := by
  let Raw := currentResidualContext_of_connected_minDegree_five_allDepth
    G H hConnectedG hConnectedH hDegreeG hDegreeH hAll 1
  have hFG : FiniteSimpleGraph.instFintypeVertex (evenLevel G 1) =
      G.graph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hFH : FiniteSimpleGraph.instFintypeVertex (evenLevel H 1) =
      H.graph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hAG : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel G 1) = paddedLiftLineTwoAdjDecidable G.graph := Subsingleton.elim _ _
  have hAH : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel H 1) = paddedLiftLineTwoAdjDecidable H.graph := Subsingleton.elim _ _
  rw [hFG, hFH, hAG, hAH] at Raw
  simpa only [evenGraph, evenLevel_succ, evenLevel_zero,
    FiniteSimpleGraph.lineGraph] using Raw

/-- One arbitrary coherent root matrix lifts to the literal padded
third-line blocks, with the same expression on both graphs. -/
theorem exists_paddedMatrixLiftTerm_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (rootTerm : CoherentTerm) :
    ∃ qLift : CoherentTerm,
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.Adj qLift =
        paddedMatrixLift G.graph
          (CoherentTerm.matrixEval G.graph.Adj rootTerm) ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.Adj qLift =
        paddedMatrixLift H.graph
          (CoherentTerm.matrixEval H.graph.Adj rootTerm) := by
  obtain ⟨qPadding, hPaddingG, hPaddingH⟩ :=
    exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  let Ctxt := secondLineResidualContext G H hConnectedG hConnectedH
    hDegreeG hDegreeH hAll
  let qTwo := centerInflateTerm rootTerm
  obtain ⟨Z, hZG, hZH⟩ := exists_recoveredCoherentTermElement
    G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt qTwo
  obtain ⟨qRaw, hRawG, hRawH⟩ := exists_recoveredForwardIncidenceTerm
    G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt Z
  have hZG' : (Z : Matrix _ _ ℝ) =
      CenterBlockInflation.centerInflate G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) :=
    hZG.trans (centerInflateTerm_matrix G.graph hDegreeG rootTerm)
  have hZH' :
      (Omega G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt Z :
        Matrix _ _ ℝ) =
      CenterBlockInflation.centerInflate H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) :=
    hZH.trans (centerInflateTerm_matrix H.graph hDegreeH rootTerm)
  have hRawG' : CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.Adj qRaw =
      paddedMiddleGram G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) := by
    rw [paddedMiddleGram, ← hZG']
    exact hRawG
  have hRawH' : CoherentTerm.matrixEval
      H.graph.lineGraph.lineGraph.lineGraph.Adj qRaw =
      paddedMiddleGram H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) := by
    rw [paddedMiddleGram, ← hZH']
    exact hRawH
  exact ⟨paddedTransportTerm qPadding qRaw,
    paddedTransportTerm_matrix G.graph _ qPadding qRaw hPaddingG hRawG',
    paddedTransportTerm_matrix H.graph _ qPadding qRaw hPaddingH hRawH'⟩

end ILGTower.Algebra.RecoveredPaddedMatrixLift
