import ILGTower.Algebra.FourStepTagTransport
import ILGTower.Algebra.RecoveredFourLineTagFusion
import ILGTower.Algebra.CenterTermInflation

/-!
# Recovered simultaneous four-step lifts

Every coherent root term is transported through the same physical two-tag
geometry.  The result is a shared coherent term on the two fourth line
graphs whose restriction to each ordered tag rectangle has exactly the old
root-matrix value.  A finite-family endpoint packages these lifts on one
canonical tagged carrier, so their class indices cannot be independently
permuted.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredFourStepTagTransport

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourLineTagBlocks
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredForwardIncidenceTerm
open ILGTower.Algebra.RecoveredFourLineTagFusion
open ILGTower.Algebra.RecoveredThreeLineTagPadding
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v w

/-! ## Syntax and its exact semantics -/

/-- Diagonal support of the padded parabolic. -/
def paddingDomainSelectorTerm (qPadding : CoherentTerm) : CoherentTerm :=
  .hadamard .identity qPadding

/-- Normalize and restrict a raw third-line forward Gram. -/
def paddedTransportTerm
    (qPadding qRaw : CoherentTerm) : CoherentTerm :=
  let Z := paddingDomainSelectorTerm qPadding
  .scalar (4 : ℝ)⁻¹ (.mul (.mul Z qRaw) Z)

/-- One ordered fourth-line block, with canonical selectors separated from
the arbitrary transported middle Gram. -/
def transportedTagTerm (c a b : ℝ)
    (qTagGram qMiddle : CoherentTerm) : CoherentTerm :=
  .scalar c (.mul (.mul (tagSelectorTerm a qTagGram) qMiddle)
    (tagSelectorTerm b qTagGram))

/-- Simultaneous arbitrary-matrix lift through all four tag rectangles. -/
def fourStepTransportTerm
    (qTagGram qMiddle : CoherentTerm) : CoherentTerm :=
  .add
    (.add
      (.add (transportedTagTerm (4 : ℝ)⁻¹ 4 4 qTagGram qMiddle)
        (transportedTagTerm (2 : ℝ)⁻¹ 4 1 qTagGram qMiddle))
      (transportedTagTerm (2 : ℝ)⁻¹ 1 4 qTagGram qMiddle))
    (transportedTagTerm 1 1 1 qTagGram qMiddle)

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

theorem paddingDomainSelectorTerm_matrix
    (qPadding : CoherentTerm)
    (hq : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.Adj qPadding =
        paddedParabolicMatrix K) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj
        (paddingDomainSelectorTerm qPadding) =
      diagonalValueSelector K 4 (paddedGram K) := by
  classical
  ext eta zeta
  unfold paddingDomainSelectorTerm
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply, hq]
  by_cases hEq : eta = zeta
  · subst zeta
    rw [diagonalValueSelector_four_apply]
    unfold paddedParabolicMatrix SamePaddedCenter predicateMatrix
    by_cases hp : IsPadded K eta
    · obtain ⟨u, hu⟩ := hp
      simp [IsPadded]
    · have hNo : ¬ ∃ u, IsPaddedAt K u eta := by
        rintro ⟨u, hu⟩
        exact hp ⟨u, hu⟩
      simp [IsPadded, hNo]
  · simp [diagonalValueSelector, predicateMatrix, hEq]

theorem paddedTransportTerm_matrix
    (M : Matrix X X ℝ) (qPadding qRaw : CoherentTerm)
    (hPadding : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.Adj qPadding =
        paddedParabolicMatrix K)
    (hRaw : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.Adj qRaw = paddedMiddleGram K M) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.Adj
        (paddedTransportTerm qPadding qRaw) = paddedMatrixLift K M := by
  unfold paddedTransportTerm paddedMatrixLift
  simp only [CoherentTerm.matrixEval]
  rw [paddingDomainSelectorTerm_matrix K qPadding hPadding, hRaw]

theorem transportedTagTerm_matrix
    (M : Matrix X X ℝ) (c a b : ℝ)
    (qTagGram qMiddle : CoherentTerm)
    (hTag : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagGram = tagGram K)
    (hMiddle : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qMiddle =
        tagMiddleGram K M) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
        (transportedTagTerm c a b qTagGram qMiddle) =
      transportedTagBlock K c a b M := by
  unfold transportedTagTerm transportedTagBlock
  simp only [CoherentTerm.matrixEval]
  rw [tagSelectorTerm_matrix K a qTagGram hTag,
    tagSelectorTerm_matrix K b qTagGram hTag, hMiddle]

theorem fourStepTransportTerm_matrix
    (M : Matrix X X ℝ) (qTagGram qMiddle : CoherentTerm)
    (hTag : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagGram = tagGram K)
    (hMiddle : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qMiddle =
        tagMiddleGram K M) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
        (fourStepTransportTerm qTagGram qMiddle) =
      fourStepTagLift K M := by
  unfold fourStepTransportTerm fourStepTagLift
  simp only [CoherentTerm.matrixEval]
  rw [transportedTagTerm_matrix K M _ _ _ qTagGram qMiddle hTag hMiddle,
    transportedTagTerm_matrix K M _ _ _ qTagGram qMiddle hTag hMiddle,
    transportedTagTerm_matrix K M _ _ _ qTagGram qMiddle hTag hMiddle,
    transportedTagTerm_matrix K M _ _ _ qTagGram qMiddle hTag hMiddle]

/-! ## Literal residual contexts on the second and third line levels -/

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

local instance recoveredTransportVertexDecidableEq
    (A : FiniteSimpleGraph) : DecidableEq A.Vertex :=
  Classical.decEq _

local instance recoveredTransportAdjDecidable
    (A : FiniteSimpleGraph) : DecidableRel A.graph.Adj :=
  Classical.decRel _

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
      (evenLevel G 1) = lineTwoAdjDecidable G.graph := Subsingleton.elim _ _
  have hAH : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel H 1) = lineTwoAdjDecidable H.graph := Subsingleton.elim _ _
  rw [hFG, hFH, hAG, hAH] at Raw
  simpa only [evenGraph, evenLevel_succ, evenLevel_zero,
    FiniteSimpleGraph.lineGraph] using Raw

private theorem thirdLineResidualContext
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ResidualContext G.graph.lineGraph.lineGraph.lineGraph
      H.graph.lineGraph.lineGraph.lineGraph := by
  have hCG := (HighDegreeTail.connected_tower_of_minDegree_five
    G hConnectedG hDegreeG 1).1
  have hCH := (HighDegreeTail.connected_tower_of_minDegree_five
    H hConnectedH hDegreeH 1).1
  have hDG := HighDegreeTail.minDegree_five_iteratedLineGraph G hDegreeG 1
  have hDH := HighDegreeTail.minDegree_five_iteratedLineGraph H hDegreeH 1
  have hCG' : G.lineGraph.graph.Connected := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hCG
  have hCH' : H.lineGraph.graph.Connected := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hCH
  have hDG' : MinDegreeAtLeast G.lineGraph 5 := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hDG
  have hDH' : MinDegreeAtLeast H.lineGraph 5 := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hDH
  have hAll' : AllDepthThreeWLEquivalent G.lineGraph H.lineGraph := by
    simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using hAll.shift 1
  let Raw := currentResidualContext_of_connected_minDegree_five_allDepth
    G.lineGraph H.lineGraph hCG' hCH' hDG' hDH' hAll' 1
  have hFG : FiniteSimpleGraph.instFintypeVertex (evenLevel G.lineGraph 1) =
      G.graph.lineGraph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hFH : FiniteSimpleGraph.instFintypeVertex (evenLevel H.lineGraph 1) =
      H.graph.lineGraph.lineGraph.fintypeEdgeSet := Subsingleton.elim _ _
  have hAG : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel G.lineGraph 1) = lineThreeAdjDecidable G.graph :=
    Subsingleton.elim _ _
  have hAH : HighDegreeOddCompiler.highDegreeOddCompilerAdjDecidable
      (evenLevel H.lineGraph 1) = lineThreeAdjDecidable H.graph :=
    Subsingleton.elim _ _
  rw [hFG, hFH, hAG, hAH] at Raw
  simpa only [evenGraph, evenLevel_succ, evenLevel_zero,
    FiniteSimpleGraph.lineGraph] using Raw

/-! ## One arbitrary term, then a finite jointly aligned family -/

/-- **Recovered arbitrary four-step lift.** -/
theorem exists_fourStepTagLiftTerm_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (rootTerm : CoherentTerm) :
    ∃ qLift : CoherentTerm,
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qLift =
        fourStepTagLift G.graph
          (CoherentTerm.matrixEval G.graph.Adj rootTerm) ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qLift =
        fourStepTagLift H.graph
          (CoherentTerm.matrixEval H.graph.Adj rootTerm) := by
  obtain ⟨qPadding, hPaddingG, hPaddingH⟩ :=
    exists_paddingParabolicTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  let Ctxt2 := secondLineResidualContext G H hConnectedG hConnectedH
    hDegreeG hDegreeH hAll
  let qTwo := centerInflateTerm rootTerm
  obtain ⟨Z2, hZ2G, hZ2H⟩ := exists_recoveredCoherentTermElement
    G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt2 qTwo
  obtain ⟨qRaw, hRawG, hRawH⟩ := exists_recoveredForwardIncidenceTerm
    G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt2 Z2
  have hZ2G' : (Z2 : Matrix _ _ ℝ) =
      CenterBlockInflation.centerInflate G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) :=
    hZ2G.trans (centerInflateTerm_matrix G.graph hDegreeG rootTerm)
  have hZ2H' :
      (Omega G.graph.lineGraph.lineGraph H.graph.lineGraph.lineGraph Ctxt2 Z2 :
        Matrix _ _ ℝ) =
      CenterBlockInflation.centerInflate H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) :=
    hZ2H.trans (centerInflateTerm_matrix H.graph hDegreeH rootTerm)
  have hRawG' : CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.Adj qRaw =
      paddedMiddleGram G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) := by
    rw [paddedMiddleGram, ← hZ2G']
    exact hRawG
  have hRawH' : CoherentTerm.matrixEval
      H.graph.lineGraph.lineGraph.lineGraph.Adj qRaw =
      paddedMiddleGram H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) := by
    rw [paddedMiddleGram, ← hZ2H']
    exact hRawH
  let qPadded := paddedTransportTerm qPadding qRaw
  have hPaddedG : CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.Adj qPadded =
      paddedMatrixLift G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) :=
    paddedTransportTerm_matrix G.graph _ qPadding qRaw
      hPaddingG hRawG'
  have hPaddedH : CoherentTerm.matrixEval
      H.graph.lineGraph.lineGraph.lineGraph.Adj qPadded =
      paddedMatrixLift H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) :=
    paddedTransportTerm_matrix H.graph _ qPadding qRaw
      hPaddingH hRawH'
  let Ctxt3 := thirdLineResidualContext G H hConnectedG hConnectedH
    hDegreeG hDegreeH hAll
  obtain ⟨Z3, hZ3G, hZ3H⟩ := exists_recoveredCoherentTermElement
    G.graph.lineGraph.lineGraph.lineGraph
      H.graph.lineGraph.lineGraph.lineGraph Ctxt3 qPadded
  obtain ⟨qMiddle, hMiddleG, hMiddleH⟩ := exists_recoveredForwardIncidenceTerm
    G.graph.lineGraph.lineGraph.lineGraph
      H.graph.lineGraph.lineGraph.lineGraph Ctxt3 Z3
  have hMiddleG' : CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qMiddle =
      tagMiddleGram G.graph
        (CoherentTerm.matrixEval G.graph.Adj rootTerm) := by
    rw [tagMiddleGram, ← hZ3G.trans hPaddedG]
    exact hMiddleG
  have hMiddleH' : CoherentTerm.matrixEval
      H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qMiddle =
      tagMiddleGram H.graph
        (CoherentTerm.matrixEval H.graph.Adj rootTerm) := by
    rw [tagMiddleGram, ← hZ3H.trans hPaddedH]
    exact hMiddleH
  obtain ⟨qTagGram, hTagG, hTagH⟩ :=
    exists_tagGramTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact ⟨fourStepTransportTerm qTagGram qMiddle,
    fourStepTransportTerm_matrix G.graph _ qTagGram qMiddle hTagG hMiddleG',
    fourStepTransportTerm_matrix H.graph _ qTagGram qMiddle hTagH hMiddleH'⟩

/-- **Finite jointly aligned tag-lift package.**  All family members live on
the same canonical physical tag carrier and hence have one common class map.
No product carrier is asserted here. -/
theorem exists_finite_fourStepTagLiftTerms_of_connected_minDegree_five_allDepth
    {I : Type w} [Fintype I]
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (rootTerms : I → CoherentTerm) :
    ∃ qLift : I → CoherentTerm,
      (∀ i, CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i) =
        fourStepTagLift G.graph
          (CoherentTerm.matrixEval G.graph.Adj (rootTerms i))) ∧
      (∀ i, CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i) =
        fourStepTagLift H.graph
          (CoherentTerm.matrixEval H.graph.Adj (rootTerms i))) := by
  have hEach (i : I) :=
    exists_fourStepTagLiftTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll (rootTerms i)
  choose qLift hG hH using hEach
  exact ⟨qLift, hG, hH⟩

/-- Load-bearing finite interface: one transported physical tag parabolic
and every requested matrix lift on that same canonical carrier. -/
theorem exists_finite_jointlyAlignedTagPackage_of_connected_minDegree_five_allDepth
    {I : Type w} [Fintype I]
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (rootTerms : I → CoherentTerm) :
    ∃ (qTagged : CoherentTerm) (qLift : I → CoherentTerm),
      CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix G.graph ∧
      CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix H.graph ∧
      (∀ i, CoherentTerm.matrixEval
          G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i) =
        fourStepTagLift G.graph
          (CoherentTerm.matrixEval G.graph.Adj (rootTerms i))) ∧
      (∀ i, CoherentTerm.matrixEval
          H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i) =
        fourStepTagLift H.graph
          (CoherentTerm.matrixEval H.graph.Adj (rootTerms i))) := by
  obtain ⟨qTagged, hTaggedG, hTaggedH⟩ :=
    exists_taggedParabolicTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  obtain ⟨qLift, hLiftG, hLiftH⟩ :=
    exists_finite_fourStepTagLiftTerms_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll rootTerms
  exact ⟨qTagged, qLift, hTaggedG, hTaggedH, hLiftG, hLiftH⟩

/-- Entrywise endpoint on the physical tagged carriers for every member of
the jointly aligned finite family. -/
theorem finite_fourStepTagLiftTerms_physical_values
    {I : Type w} [Fintype I]
    (rootTerms : I → CoherentTerm) (qLift : I → CoherentTerm)
    (hLift : ∀ i, CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i) =
        fourStepTagLift G.graph
          (CoherentTerm.matrixEval G.graph.Adj (rootTerms i)))
    (i : I) (a b : TaggedCarrier G.graph) :
    CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qLift i)
          (forget G.graph a) (forget G.graph b) =
      CoherentTerm.matrixEval G.graph.Adj (rootTerms i)
        (tagClass G.graph a).1 (tagClass G.graph b).1 := by
  rw [hLift i]
  exact fourStepTagLift_forget_apply G.graph _ a b

end ILGTower.Algebra.RecoveredFourStepTagTransport
