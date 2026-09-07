import ILGTower.Algebra.FourLineTagBlocks
import ILGTower.Algebra.RecoveredThreeLineTagPadding

/-!
# Transported coherent terms for the fourth tag step

This file connects the exact fourth-line Gram identities to the all-depth
3-WL transport bridge.  In the connected minimum-degree-five branch, the
already recovered padded parabolic on `L³` is realized in the current root
algebra, recovered unsigned incidence supplies its forward Gram on `L⁴`,
and fixed coherent syntax produces the four normalized tag blocks and their
two-tag parabolic.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredFourLineTagFusion

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourLineTagBlocks
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredForwardIncidenceTerm
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v

/-! ## Fixed coherent syntax -/

/-- Select a diagonal value of a fourth-line Gram term. -/
def tagSelectorTerm (a : ℝ) (qGram : CoherentTerm) : CoherentTerm :=
  .hadamard .identity
    (CoherentTerm.valueSelector a (.hadamard .identity qGram))

/-- A normalized fourth-line tag block. -/
def tagBlockTerm (c a b : ℝ) (qGram : CoherentTerm) : CoherentTerm :=
  .scalar c (.mul (.mul (tagSelectorTerm a qGram) qGram)
    (tagSelectorTerm b qGram))

/-- Internal/internal block syntax. -/
def internalInternalTerm (qGram : CoherentTerm) : CoherentTerm :=
  tagBlockTerm (4 : ℝ)⁻¹ 4 4 qGram

/-- Internal/boundary block syntax. -/
def internalBoundaryTerm (qGram : CoherentTerm) : CoherentTerm :=
  tagBlockTerm (2 : ℝ)⁻¹ 4 1 qGram

/-- Boundary/internal block syntax. -/
def boundaryInternalTerm (qGram : CoherentTerm) : CoherentTerm :=
  tagBlockTerm (2 : ℝ)⁻¹ 1 4 qGram

/-- Boundary/boundary block syntax. -/
def boundaryBoundaryTerm (qGram : CoherentTerm) : CoherentTerm :=
  tagBlockTerm 1 1 1 qGram

/-- Physical two-tag parabolic syntax. -/
def taggedParabolicTerm (qGram : CoherentTerm) : CoherentTerm :=
  .add (internalInternalTerm qGram) (boundaryBoundaryTerm qGram)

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

local instance lineFourVertexDecidableEq :
    DecidableEq (LineFourVertex K) :=
  Classical.decEq _

theorem tagSelectorTerm_matrix
    (a : ℝ) (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (tagSelectorTerm a qGram) =
      tagValueSelector K a := by
  classical
  ext t s
  unfold tagSelectorTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hq]
  by_cases hEq : t = s
  · subst s
    simp [tagValueSelector, predicateMatrix]
  · simp [tagValueSelector, predicateMatrix, hEq]

theorem tagBlockTerm_matrix
    (c a b : ℝ) (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (tagBlockTerm c a b qGram) =
      c • (tagValueSelector K a * tagGram K * tagValueSelector K b) := by
  unfold tagBlockTerm
  simp only [CoherentTerm.matrixEval]
  rw [tagSelectorTerm_matrix K a qGram hq,
    tagSelectorTerm_matrix K b qGram hq, hq]

theorem internalInternalTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (internalInternalTerm qGram) =
      predicateMatrix (SameInternalTag K) := by
  rw [internalInternalTerm, tagBlockTerm_matrix K _ _ _ qGram hq]
  exact internalInternalBlock_eq K

theorem internalBoundaryTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (internalBoundaryTerm qGram) =
      predicateMatrix (SameInternalBoundaryTag K) := by
  rw [internalBoundaryTerm, tagBlockTerm_matrix K _ _ _ qGram hq]
  exact internalBoundaryBlock_eq K

theorem boundaryInternalTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (boundaryInternalTerm qGram) =
      predicateMatrix (SameBoundaryInternalTag K) := by
  rw [boundaryInternalTerm, tagBlockTerm_matrix K _ _ _ qGram hq]
  exact boundaryInternalBlock_eq K

theorem boundaryBoundaryTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (boundaryBoundaryTerm qGram) =
      predicateMatrix (SameBoundaryTag K) := by
  rw [boundaryBoundaryTerm, tagBlockTerm_matrix K _ _ _ qGram hq]
  exact boundaryBoundaryBlock_eq K

theorem taggedParabolicTerm_matrix
    (qGram : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K) :
    CoherentTerm.matrixEval
        K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
          (taggedParabolicTerm qGram) =
      taggedParabolicMatrix K := by
  unfold taggedParabolicTerm
  simp only [CoherentTerm.matrixEval]
  rw [internalInternalTerm_matrix K qGram hq,
    boundaryBoundaryTerm_matrix K qGram hq]
  ext t s
  unfold taggedParabolicMatrix SameTaggedClass predicateMatrix
  by_cases hI : SameInternalTag K t s
  · have hNotB : ¬ SameBoundaryTag K t s := by
      intro hB
      obtain ⟨u, hut, _hus⟩ := hI
      obtain ⟨v, hvt, _hvs⟩ := hB
      have hFour := (tagGram_diag_eq_four_iff K t).mpr ⟨u, hut⟩
      have hOne := (tagGram_diag_eq_one_iff K t).mpr ⟨v, hvt⟩
      linarith
    simp [hI, hNotB]
  · by_cases hB : SameBoundaryTag K t s <;> simp [hI, hB]

/-! ## All-depth recovery -/

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

local instance recoveredTagVertexDecidableEq
    (A : FiniteSimpleGraph) : DecidableEq A.Vertex :=
  Classical.decEq _

local instance recoveredTagAdjDecidable
    (A : FiniteSimpleGraph) : DecidableRel A.graph.Adj :=
  Classical.decRel _

/-- A shared fourth-line Gram term, from connected minimum-degree-five roots
and all-depth 3-WL equivalence alone. -/
theorem exists_tagGramTerm_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ qGram : CoherentTerm,
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram =
        tagGram G.graph ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram =
        tagGram H.graph := by
  obtain ⟨qPadding, hPaddingG, hPaddingH⟩ :=
    exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  have hConnectedLineG : G.lineGraph.graph.Connected := by
    have h := HighDegreeTail.connected_tower_of_minDegree_five
      G hConnectedG hDegreeG 1
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using h.1
  have hConnectedLineH : H.lineGraph.graph.Connected := by
    have h := HighDegreeTail.connected_tower_of_minDegree_five
      H hConnectedH hDegreeH 1
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using h.1
  have hDegreeLineG : MinDegreeAtLeast G.lineGraph 5 := by
    have h := HighDegreeTail.minDegree_five_iteratedLineGraph G hDegreeG 1
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using h
  have hDegreeLineH : MinDegreeAtLeast H.lineGraph 5 := by
    have h := HighDegreeTail.minDegree_five_iteratedLineGraph H hDegreeH 1
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using h
  have hAllLine : AllDepthThreeWLEquivalent G.lineGraph H.lineGraph := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hAll.shift 1
  let RawCtxt :=
    currentResidualContext_of_connected_minDegree_five_allDepth
      G.lineGraph H.lineGraph hConnectedLineG hConnectedLineH
        hDegreeLineG hDegreeLineH hAllLine 1
  have hFintypeG :
      FiniteSimpleGraph.instFintypeVertex (evenLevel G.lineGraph 1) =
        G.graph.lineGraph.lineGraph.fintypeEdgeSet := by
    exact Subsingleton.elim _ _
  have hFintypeH :
      FiniteSimpleGraph.instFintypeVertex (evenLevel H.lineGraph 1) =
        H.graph.lineGraph.lineGraph.fintypeEdgeSet := by
    exact Subsingleton.elim _ _
  have hAdjG :
      HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
          (evenLevel G.lineGraph 1) = lineThreeAdjDecidable G.graph := by
    exact Subsingleton.elim _ _
  have hAdjH :
      HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
          (evenLevel H.lineGraph 1) = lineThreeAdjDecidable H.graph := by
    exact Subsingleton.elim _ _
  rw [hFintypeG, hFintypeH, hAdjG, hAdjH] at RawCtxt
  have Ctxt : ResidualContext
      G.graph.lineGraph.lineGraph.lineGraph
        H.graph.lineGraph.lineGraph.lineGraph := by
    simpa only [evenGraph, evenLevel_succ, evenLevel_zero,
      FiniteSimpleGraph.lineGraph] using RawCtxt
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredCoherentTermElement
      G.graph.lineGraph.lineGraph.lineGraph
        H.graph.lineGraph.lineGraph.lineGraph Ctxt qPadding
  obtain ⟨qGram, hGramG, hGramH⟩ :=
    exists_recoveredForwardIncidenceTerm
      G.graph.lineGraph.lineGraph.lineGraph
        H.graph.lineGraph.lineGraph.lineGraph Ctxt Z
  have hZG' :
      (Z : Matrix (LineThreeVertex G.graph) (LineThreeVertex G.graph) ℝ) =
        paddedParabolicMatrix G.graph := hZG.trans hPaddingG
  have hZH' :
      (Omega G.graph.lineGraph.lineGraph.lineGraph
          H.graph.lineGraph.lineGraph.lineGraph Ctxt Z :
        Matrix (LineThreeVertex H.graph) (LineThreeVertex H.graph) ℝ) =
          paddedParabolicMatrix H.graph := hZH.trans hPaddingH
  refine ⟨qGram, ?_, ?_⟩
  · rw [tagGram, ← hZG']
    exact hGramG
  · rw [tagGram, ← hZH']
    exact hGramH

/-- **Shared coherent physical two-tag parabolic.** -/
theorem exists_taggedParabolicTerm_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5)
    (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ qTagged : CoherentTerm,
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix G.graph ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix H.graph := by
  obtain ⟨qGram, hGramG, hGramH⟩ :=
    exists_tagGramTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact ⟨taggedParabolicTerm qGram,
    taggedParabolicTerm_matrix G.graph qGram hGramG,
    taggedParabolicTerm_matrix H.graph qGram hGramH⟩

end ILGTower.Algebra.RecoveredFourLineTagFusion
