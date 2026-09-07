import ILGTower.Algebra.RecoveredCoherentTermElement
import ILGTower.Algebra.RecoveredForwardIncidenceTerm
import ILGTower.Algebra.ThreeLineTagPadding
import ILGTower.Theorem.HighDegreeOddCompiler
import ILGTower.Theorem.ConditionalReduction

/-!
# Transported coherent term for universal three-line tag padding

The physical padding identity of `ThreeLineTagPadding` is now connected to
the all-depth 3-WL bridge.  In the connected minimum-degree-five branch, the
recovered root algebra supplies the second-line centre parabolic as an
element, recovered unsigned incidence transports its forward Gram to the
third line level, and one fixed coherent syntax expression performs the
value-four restriction and normalization.

Thus the two graphs receive one shared coherent term whose evaluations are
their literal padded parabolics.  This closes coherent provenance for the
first three of the paper's four tag steps.  The fourth-line internal/boundary
fusion and arbitrary block-matrix lifts remain separate obligations.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredThreeLineTagPadding

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredForwardIncidenceTerm
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.CenterQuotientMediator
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeCenter
open ILGTower.HighDegreeCenterQuotient
open ILGTower.HighDegreeOddCompiler
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u v

/-- Select the diagonal value-four part of a recovered forward Gram. -/
def paddingSelectorTerm (qGram : CoherentTerm) : CoherentTerm :=
  CoherentTerm.valueSelector 4 (.hadamard .identity qGram)

/-- Three-line normalized padding expression. -/
def paddingParabolicTerm (qGram : CoherentTerm) : CoherentTerm :=
  let Z := paddingSelectorTerm qGram
  .scalar (4 : ℝ)⁻¹ (.mul (.mul Z qGram) Z)

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (K : SimpleGraph X) [DecidableRel K.Adj]

local instance lineAdjDecidable : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance lineThreeAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- Exact matrix semantics of the padding selector, once the supplied term
is the concrete forward centre Gram. -/
theorem paddingSelectorTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj qGram =
      paddedGram K) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj
        (paddingSelectorTerm qGram) =
      diagonalValueSelector K 4 (paddedGram K) := by
  classical
  ext eta zeta
  unfold paddingSelectorTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hq]
  by_cases heq : eta = zeta
  · subst zeta
    simp [diagonalValueSelector, predicateMatrix]
  · simp [diagonalValueSelector, predicateMatrix, heq]

/-- Exact matrix semantics of the whole normalized padding term. -/
theorem paddingParabolicTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj qGram =
      paddedGram K) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj
        (paddingParabolicTerm qGram) =
      paddedParabolicMatrix K := by
  unfold paddingParabolicTerm
  simp only [CoherentTerm.matrixEval]
  rw [paddingSelectorTerm_matrix K qGram hq, hq]
  exact paddedParabolicFormula_eq_matrix K

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

local instance recoveredPaddingVertexDecidableEq
    (A : FiniteSimpleGraph) : DecidableEq A.Vertex :=
  Classical.decEq _

local instance recoveredPaddingAdjDecidable
    (A : FiniteSimpleGraph) : DecidableRel A.graph.Adj :=
  Classical.decRel _

/-- **Shared coherent universal padding term.**  Connected high-degree
all-depth equivalent roots have one coherent term on their third line
levels whose values are the exact padded centre parabolics. -/
theorem exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ qPadding : CoherentTerm,
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.Adj qPadding =
        paddedParabolicMatrix G.graph ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.Adj qPadding =
        paddedParabolicMatrix H.graph := by
  let RawCtxt :=
    currentResidualContext_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll 1
  have hFintypeG :
      FiniteSimpleGraph.instFintypeVertex (evenLevel G 1) =
        G.graph.lineGraph.fintypeEdgeSet := by
    exact Subsingleton.elim _ _
  have hFintypeH :
      FiniteSimpleGraph.instFintypeVertex (evenLevel H 1) =
        H.graph.lineGraph.fintypeEdgeSet := by
    exact Subsingleton.elim _ _
  have hAdjG :
      HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
          (evenLevel G 1) = lineTwoAdjDecidable G.graph := by
    exact Subsingleton.elim _ _
  have hAdjH :
      HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
          (evenLevel H 1) = lineTwoAdjDecidable H.graph := by
    exact Subsingleton.elim _ _
  rw [hFintypeG, hFintypeH, hAdjG, hAdjH] at RawCtxt
  have Ctxt : ResidualContext
      G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph := by
    simpa only [evenGraph, evenLevel_succ, evenLevel_zero,
      FiniteSimpleGraph.lineGraph] using RawCtxt
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredCoherentTermElement
      G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph
        Ctxt centerParabolicTerm
  obtain ⟨qGram, hGramG, hGramH⟩ :=
    exists_recoveredForwardIncidenceTerm
      G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt Z
  have hZG' :
      (Z : Matrix (LineTwoVertex G.graph) (LineTwoVertex G.graph) ℝ) =
        sameCenterMatrix G.graph := by
    calc
      (Z : Matrix (LineTwoVertex G.graph) (LineTwoVertex G.graph) ℝ) =
          CoherentTerm.matrixEval
            G.graph.lineGraph.lineGraph.Adj centerParabolicTerm := hZG
      _ = sameCenterMatrix G.graph :=
        centerParabolicTerm_matrix_eq_sameCenterMatrix G.graph hDegreeG
  have hZH' :
      (Omega G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt Z :
          Matrix (LineTwoVertex H.graph) (LineTwoVertex H.graph) ℝ) =
        sameCenterMatrix H.graph := by
    calc
      (Omega G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt Z :
          Matrix (LineTwoVertex H.graph) (LineTwoVertex H.graph) ℝ) =
          CoherentTerm.matrixEval
            H.graph.lineGraph.lineGraph.Adj centerParabolicTerm := hZH
      _ = sameCenterMatrix H.graph :=
        centerParabolicTerm_matrix_eq_sameCenterMatrix H.graph hDegreeH
  have hGramG' :
      CoherentTerm.matrixEval G.graph.lineGraph.lineGraph.lineGraph.Adj qGram =
        paddedGram G.graph := by
    rw [paddedGram, ← hZG']
    exact hGramG
  have hGramH' :
      CoherentTerm.matrixEval H.graph.lineGraph.lineGraph.lineGraph.Adj qGram =
        paddedGram H.graph := by
    rw [paddedGram, ← hZH']
    exact hGramH
  refine ⟨paddingParabolicTerm qGram,
    paddingParabolicTerm_matrix G.graph qGram hGramG',
    paddingParabolicTerm_matrix H.graph qGram hGramH'⟩

end ILGTower.Algebra.RecoveredThreeLineTagPadding
