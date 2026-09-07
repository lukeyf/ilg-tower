import ILGTower.Algebra.CurrentResidualContextFromPrefix
import ILGTower.Algebra.RecoveredCoherentTermElement
import ILGTower.Algebra.RecoveredExactDistanceTerm
import ILGTower.Algebra.RecoveredOddEndpointGramTerm
import ILGTower.WL.OddEndpointOrientation

/-!
# Recovered coherent orientation terms for odd endpoint classes

The semantic odd endpoint quotient already has the right oriented score, but
until this file it did not have square coherent provenance.  The missing
square matrix is obtained without transporting a rectangular incidence:

* on the current even level, form the weighted alternating-boundary Gram
  `V D Mhat D Vᵀ` as one coherent term;
* recover that square element through the current residual context; and
* apply the verified recovered forward-incidence construction once.

After reindexing the current line carrier, the result is literally
`Bᵀ V D Mhat D Vᵀ B`.  Masking its diagonal by the recovered odd
saturation selector gives the block-quotient orientation score.  Thus the
same finite coherent syntax term realizes the score on both graphs.  No
rectangular relabelling, endpoint representative, tuple frame, or new
hypothesis is introduced.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredOddEndpointOrientationTerm

open scoped Matrix

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockNormalizedProduct
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.OddCurrentLineTransport
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.Algebra.RecoveredCoherentTermElement
open ILGTower.Algebra.RecoveredExactDistanceTerm
open ILGTower.Algebra.RecoveredOddEndpointGramTerm
open ILGTower.Algebra.RootTermInflation
open ILGTower.EvenEndpointOrientation
open ILGTower.EvenEndpointRowRecurrence
open ILGTower.EvenEndpointTerms
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddEndpointIncidence
open ILGTower.OddEndpointOrientation
open ILGTower.OddEndpointQuotient
open ILGTower.OddShortestPathSelector

universe u v w

local instance recoveredOddOrientationVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance recoveredOddOrientationAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The square weighted Gram at the current even level -/

/-- One coherent term for the alternating endpoint row, two intrinsic root
normalizers, and an arbitrary inflated root term. -/
def alternatingWeightedGramTerm (m : Nat)
    (rootTerm : CoherentTerm) : CoherentTerm :=
  .mul
    (.mul
      (.mul
        (.mul (state m).alternating (rootNormalizerTerm m))
        (rootInflateTerm m rootTerm))
      (rootNormalizerTerm m))
    (.transpose (state m).alternating)

/-- Concrete matrix denoted by `alternatingWeightedGramTerm`. -/
noncomputable def alternatingWeightedGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (rootTerm : CoherentTerm) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  alternatingMatrix G m * rootNormalizer G m *
      rootInflate G m (CoherentTerm.matrixEval G.graph.Adj rootTerm) *
    rootNormalizer G m * (alternatingMatrix G m).transpose

/-- Exact semantics of the current-level weighted Gram. -/
theorem alternatingWeightedGramTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (alternatingWeightedGramTerm m rootTerm) =
      alternatingWeightedGramMatrix G m rootTerm := by
  unfold alternatingWeightedGramTerm alternatingWeightedGramMatrix
  simp only [CoherentTerm.matrixEval, alternatingMatrix]
  rw [rootNormalizerTerm_matrix G m P.minDegree,
    rootInflateTerm_matrix G m P.minDegree]

/-! ## Pull the square Gram through one current line step -/

/-- The raw odd weighted endpoint Gram.  It is intentionally unmasked;
the coherent saturation selector is applied only after square provenance has
been recovered. -/
noncomputable def oddEndpointWeightedGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (rootTerm : CoherentTerm) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  oddEndpointRowMatrix G m * rootNormalizer G m *
      rootInflate G m (CoherentTerm.matrixEval G.graph.Adj rootTerm) *
    rootNormalizer G m * (oddEndpointRowMatrix G m).transpose

/-- The raw odd weighted Gram is exactly the reindexed current-line forward
lift of the square even weighted Gram. -/
theorem oddEndpointWeightedGramMatrix_eq_currentLineForwardIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (rootTerm : CoherentTerm) :
    oddEndpointWeightedGramMatrix G m rootTerm =
      currentLineMatrixOnOdd G m
        (ForwardIncidence.forwardIncidenceLift (evenGraph G m)
          (alternatingWeightedGramMatrix G m rootTerm)) := by
  rw [currentLineMatrixOnOdd_forwardIncidenceLift]
  rw [← oddParentIncidenceMatrix_eq_currentParentIncidenceMatrix]
  unfold oddEndpointWeightedGramMatrix alternatingWeightedGramMatrix
    oddEndpointRowMatrix
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

/-- A current residual context recovers one shared coherent term for the raw
odd weighted Grams of `G` and `H`.  The root term is arbitrary but syntactically
the same on both sides. -/
theorem exists_recoveredOddEndpointWeightedGramTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : Nat)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PevenG : Prefix G m 5) (PevenH : Prefix H m 5)
    (rootTerm : CoherentTerm) :
    ∃ qWeighted : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
          oddEndpointWeightedGramMatrix G m rootTerm ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qWeighted =
          oddEndpointWeightedGramMatrix H m rootTerm := by
  obtain ⟨Z, hZG, hZH⟩ :=
    exists_recoveredCoherentTermElement
      (evenGraph G m) (evenGraph H m) CurrentCtxt
      (alternatingWeightedGramTerm m rootTerm)
  have hZG' :
      (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) =
        alternatingWeightedGramMatrix G m rootTerm :=
    hZG.trans (alternatingWeightedGramTerm_matrix G m PevenG rootTerm)
  have hZH' :
      (Omega (evenGraph G m) (evenGraph H m) CurrentCtxt Z :
          Matrix (EvenVertex H m) (EvenVertex H m) ℝ) =
        alternatingWeightedGramMatrix H m rootTerm :=
    hZH.trans (alternatingWeightedGramTerm_matrix H m PevenH rootTerm)
  obtain ⟨qWeighted, hqG, hqH⟩ :=
    exists_recoveredCurrentOddTerm G H m CurrentCtxt Z
  refine ⟨qWeighted, ?_, ?_⟩
  · calc
      CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
          currentLineMatrixOnOdd G m
            (ForwardIncidence.forwardIncidenceLift (evenGraph G m)
              (Z : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)) := hqG
      _ = currentLineMatrixOnOdd G m
            (ForwardIncidence.forwardIncidenceLift (evenGraph G m)
              (alternatingWeightedGramMatrix G m rootTerm)) := by rw [hZG']
      _ = oddEndpointWeightedGramMatrix G m rootTerm :=
        (oddEndpointWeightedGramMatrix_eq_currentLineForwardIncidence
          G m rootTerm).symm
  · calc
      CoherentTerm.matrixEval (oddGraph H m).Adj qWeighted =
          currentLineMatrixOnOdd H m
            (ForwardIncidence.forwardIncidenceLift (evenGraph H m)
              (Omega (evenGraph G m) (evenGraph H m) CurrentCtxt Z :
                Matrix (EvenVertex H m) (EvenVertex H m) ℝ)) := hqH
      _ = currentLineMatrixOnOdd H m
            (ForwardIncidence.forwardIncidenceLift (evenGraph H m)
              (alternatingWeightedGramMatrix H m rootTerm)) := by rw [hZH']
      _ = oddEndpointWeightedGramMatrix H m rootTerm :=
        (oddEndpointWeightedGramMatrix_eq_currentLineForwardIncidence
          H m rootTerm).symm

/-! ## Exact normalized quotient semantics -/

/-- The raw Gram with nonsaturated odd rows deleted on both sides. -/
noncomputable def maskedOddEndpointWeightedGramMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (rootTerm : CoherentTerm) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  oddEndpointIncidenceMatrix G m * rootNormalizer G m *
      rootInflate G m (CoherentTerm.matrixEval G.graph.Adj rootTerm) *
    rootNormalizer G m * (oddEndpointIncidenceMatrix G m).transpose

/-- Normalized rectangular descent identifies the masked ambient Gram with
the inflation of the literal endpoint-class quotient Gram. -/
theorem maskedOddEndpointWeightedGramMatrix_eq_inflate
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    maskedOddEndpointWeightedGramMatrix G m rootTerm =
      BlockQuotient.inflate (oddEndpointClassOf G m)
        (oddEndpointOrientationQuotientGram G m P rootTerm) := by
  unfold maskedOddEndpointWeightedGramMatrix
    oddEndpointOrientationQuotientGram
  rw [← inflate_oddEndpointRootIncidence G m P]
  change
    BiBlockQuotient.inflate (oddEndpointClassOf G m) (rootCenter G m)
          (oddEndpointRootIncidence G m P) *
        BlockQuotient.normalizer (rootCenter G m) *
          BlockQuotient.inflate (rootCenter G m)
            (CoherentTerm.matrixEval G.graph.Adj rootTerm) *
        BlockQuotient.normalizer (rootCenter G m) *
          (BiBlockQuotient.inflate (oddEndpointClassOf G m)
            (rootCenter G m) (oddEndpointRootIncidence G m P)).transpose = _
  exact inflate_sandwich_normalized
    (oddEndpointClassOf G m) (rootCenter G m)
      P.rootSurjectiveOfFive (oddEndpointRootIncidence G m P)
        (CoherentTerm.matrixEval G.graph.Adj rootTerm)

/-- Coherent odd orientation score: retain only saturated diagonal entries of
the recovered raw weighted Gram. -/
def recoveredOddEndpointOrientationScoreTerm (m : Nat)
    (qDist qWeighted : CoherentTerm) : CoherentTerm :=
  .hadamard (oddSaturationSelectorTerm m qDist) qWeighted

/-- Score-one carrier selector.  As in the even construction, this selects a
carrier history; it does not order the two endpoints of that history. -/
def recoveredOddEndpointOrientationSelectorTerm (m : Nat)
    (qDist qWeighted : CoherentTerm) : CoherentTerm :=
  CoherentTerm.valueSelector 1
    (recoveredOddEndpointOrientationScoreTerm m qDist qWeighted)

/-- Literal ambient diagonal selected by quotient score one. -/
noncomputable def oddEndpointOrientationSelectorMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  fun h k ↦
    if h = k ∧
        oddEndpointOrientationQuotientGram G m P rootTerm
          (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) = 1
    then 1 else 0

/-- Exact square semantics of the recovered odd orientation score. -/
theorem recoveredOddEndpointOrientationScoreTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (rootTerm qDist qWeighted : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      ForwardIncidence.forwardIncidenceLift G.graph
        (predicateMatrix (DistanceTerm.Exact G.graph (2 * m + 1))))
    (hqWeighted : CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
      oddEndpointWeightedGramMatrix G m rootTerm) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (recoveredOddEndpointOrientationScoreTerm m qDist qWeighted) =
      (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ).hadamard
        (BlockQuotient.inflate (oddEndpointClassOf G m)
          (oddEndpointOrientationQuotientGram G m Peven rootTerm)) := by
  rw [← maskedOddEndpointWeightedGramMatrix_eq_inflate
    G m Peven rootTerm]
  ext h k
  unfold recoveredOddEndpointOrientationScoreTerm
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply]
  rw [oddSaturationSelectorTerm_apply G m Pline qDist hqDist, hqWeighted]
  by_cases hhk : h = k
  · subst k
    by_cases hSat : IsOddSaturated G m h
    · rw [if_pos ⟨rfl, hSat⟩]
      rw [show (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ) h h = 1 by
        simp, one_mul]
      have hRow (z : EvenVertex G m) :
          oddEndpointIncidenceMatrix G m h z =
            oddEndpointRowMatrix G m h z := by
        rw [oddEndpointIncidenceMatrix_apply, if_pos hSat]
      unfold maskedOddEndpointWeightedGramMatrix
        oddEndpointWeightedGramMatrix
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp_rw [hRow]
      simp
    · have hCond : ¬ (h = h ∧ IsOddSaturated G m h) :=
        fun hConj ↦ hSat hConj.2
      rw [if_neg hCond]
      rw [zero_mul]
      rw [show (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ) h h = 1 by
        simp, one_mul]
      unfold maskedOddEndpointWeightedGramMatrix
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp_rw [oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
        G m h hSat]
      simp
  · have hCond : ¬ (h = k ∧ IsOddSaturated G m h) :=
      fun hConj ↦ hhk hConj.1
    rw [if_neg hCond]
    rw [show (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ) h k = 0 by
      simp [hhk]]
    simp

/-- Pointwise class-diagonal form of the recovered odd score. -/
theorem recoveredOddEndpointOrientationScoreTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (rootTerm qDist qWeighted : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      ForwardIncidence.forwardIncidenceLift G.graph
        (predicateMatrix (DistanceTerm.Exact G.graph (2 * m + 1))))
    (hqWeighted : CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
      oddEndpointWeightedGramMatrix G m rootTerm)
    (h k : OddVertex G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (recoveredOddEndpointOrientationScoreTerm m qDist qWeighted) h k =
      if h = k then
        oddEndpointOrientationQuotientGram G m Peven rootTerm
          (oddEndpointClassOf G m h) (oddEndpointClassOf G m h)
      else 0 := by
  rw [recoveredOddEndpointOrientationScoreTerm_matrix
    G m Pline Peven rootTerm qDist qWeighted hqDist hqWeighted]
  by_cases hhk : h = k
  · subst k
    simp [Matrix.hadamard_apply]
  · simp [Matrix.hadamard_apply, hhk]

/-- Value selection of an exact recovered score is the literal ambient
score-one diagonal. -/
theorem recoveredOddEndpointOrientationSelectorTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (rootTerm qDist qWeighted : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      ForwardIncidence.forwardIncidenceLift G.graph
        (predicateMatrix (DistanceTerm.Exact G.graph (2 * m + 1))))
    (hqWeighted : CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
      oddEndpointWeightedGramMatrix G m rootTerm) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (recoveredOddEndpointOrientationSelectorTerm
          m qDist qWeighted) =
      oddEndpointOrientationSelectorMatrix G m Peven rootTerm := by
  ext h k
  unfold recoveredOddEndpointOrientationSelectorTerm
    CoherentTerm.valueSelector oddEndpointOrientationSelectorMatrix
  simp only [CoherentTerm.matrixEval]
  rw [recoveredOddEndpointOrientationScoreTerm_apply
    G m Pline Peven rootTerm qDist qWeighted hqDist hqWeighted h k]
  by_cases hhk : h = k
  · subst k
    simp
  · simp [hhk]

/-- Exact typed carrier-selection formula for the coherent odd selector. -/
theorem recoveredOddEndpointOrientationSelectorTerm_apply_of_typed_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (rootTerm qDist qWeighted : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      ForwardIncidence.forwardIncidenceLift G.graph
        (predicateMatrix (DistanceTerm.Exact G.graph (2 * m + 1))))
    (hqWeighted : CoherentTerm.matrixEval (oddGraph G m).Adj qWeighted =
      oddEndpointWeightedGramMatrix G m rootTerm)
    (A B : G.Vertex → Prop)
    (hSupport : IsTypedCrossSupport A B
      (CoherentTerm.matrixEval G.graph.Adj rootTerm))
    (hDisjoint : AreTypedDomainsDisjoint A B)
    (h k : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hxA : A x) (hyB : B y) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (recoveredOddEndpointOrientationSelectorTerm
          m qDist qWeighted) h k =
      if h = k ∧ CoherentTerm.matrixEval G.graph.Adj rootTerm x y = 1
      then 1 else 0 := by
  unfold recoveredOddEndpointOrientationSelectorTerm
    CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval]
  by_cases hhk : h = k
  · subst k
    rw [recoveredOddEndpointOrientationScoreTerm_apply
      G m Pline Peven rootTerm qDist qWeighted hqDist hqWeighted h h,
      if_pos rfl,
      oddEndpointOrientationQuotientGram_eq_crossEntry_of_typed
        G m Peven rootTerm A B hSupport hDisjoint h hx hy hDist hxA hyB]
    simp
  · rw [recoveredOddEndpointOrientationScoreTerm_apply
      G m Pline Peven rootTerm qDist qWeighted hqDist hqWeighted h k,
      if_neg hhk]
    simp [hhk]

/-! ## One shared recovered score on a graph pair -/

/-- Root and current residual contexts construct one shared coherent odd
orientation score term on both graphs.  This is the square coherent
odd-to-even anchor absent from the semantic quotient-only development. -/
theorem exists_recoveredOddEndpointOrientationScoreTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : Nat)
    (RootCtxt : ResidualContext G.graph H.graph)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5) (PevenH : Prefix H m 5)
    (rootTerm : CoherentTerm) :
    ∃ qScore : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qScore =
          (1 : Matrix (OddVertex G m) (OddVertex G m) ℝ).hadamard
            (BlockQuotient.inflate (oddEndpointClassOf G m)
              (oddEndpointOrientationQuotientGram
                G m PevenG rootTerm)) ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qScore =
          (1 : Matrix (OddVertex H m) (OddVertex H m) ℝ).hadamard
            (BlockQuotient.inflate (oddEndpointClassOf H m)
              (oddEndpointOrientationQuotientGram
                H m PevenH rootTerm)) := by
  obtain ⟨qDist, hqDistG, hqDistH⟩ :=
    exists_oddExactDistanceForwardIncidenceTerm
      G.graph H.graph RootCtxt m
  obtain ⟨qWeighted, hqWeightedG, hqWeightedH⟩ :=
    exists_recoveredOddEndpointWeightedGramTerm
      G H m CurrentCtxt PevenG PevenH rootTerm
  refine ⟨recoveredOddEndpointOrientationScoreTerm
    m qDist qWeighted, ?_, ?_⟩
  · exact recoveredOddEndpointOrientationScoreTerm_matrix
      G m PlineG PevenG rootTerm qDist qWeighted hqDistG hqWeightedG
  · exact recoveredOddEndpointOrientationScoreTerm_matrix
      H m PlineH PevenH rootTerm qDist qWeighted hqDistH hqWeightedH

/-- The same recovered construction supplies the paper's score-one odd
carrier selector itself, with exact matrix semantics on both graphs. -/
theorem exists_recoveredOddEndpointOrientationSelectorTerm
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (m : Nat)
    (RootCtxt : ResidualContext G.graph H.graph)
    (CurrentCtxt : ResidualContext (evenGraph G m) (evenGraph H m))
    (PlineG : Prefix G.lineGraph m 5)
    (PlineH : Prefix H.lineGraph m 5)
    (PevenG : Prefix G m 5) (PevenH : Prefix H m 5)
    (rootTerm : CoherentTerm) :
    ∃ qSelector : CoherentTerm,
      CoherentTerm.matrixEval (oddGraph G m).Adj qSelector =
          oddEndpointOrientationSelectorMatrix G m PevenG rootTerm ∧
        CoherentTerm.matrixEval (oddGraph H m).Adj qSelector =
          oddEndpointOrientationSelectorMatrix H m PevenH rootTerm := by
  obtain ⟨qDist, hqDistG, hqDistH⟩ :=
    exists_oddExactDistanceForwardIncidenceTerm
      G.graph H.graph RootCtxt m
  obtain ⟨qWeighted, hqWeightedG, hqWeightedH⟩ :=
    exists_recoveredOddEndpointWeightedGramTerm
      G H m CurrentCtxt PevenG PevenH rootTerm
  refine ⟨recoveredOddEndpointOrientationSelectorTerm
    m qDist qWeighted, ?_, ?_⟩
  · exact recoveredOddEndpointOrientationSelectorTerm_matrix
      G m PlineG PevenG rootTerm qDist qWeighted hqDistG hqWeightedG
  · exact recoveredOddEndpointOrientationSelectorTerm_matrix
      H m PlineH PevenH rootTerm qDist qWeighted hqDistH hqWeightedH

/-! ## Structural transport of the finite syntax -/

/-- Any basis-algebra bridge transports a fixed recovered odd score syntax
term.  The substantive existence theorem above supplies the shared syntax in
the high-degree pair construction. -/
theorem BasisAlgebraBridge.map_recoveredOddEndpointOrientationScoreTerm
    {X Y C D : Type*}
    [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    {adjX : X → X → Prop} {adjY : Y → Y → Prop}
    {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (m : Nat) (qDist qWeighted : CoherentTerm) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (recoveredOddEndpointOrientationScoreTerm
            m qDist qWeighted)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (recoveredOddEndpointOrientationScoreTerm m qDist qWeighted) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B
    (recoveredOddEndpointOrientationScoreTerm m qDist qWeighted)

/-- The corresponding score-one selector is transported by the same bridge. -/
theorem BasisAlgebraBridge.map_recoveredOddEndpointOrientationSelectorTerm
    {X Y C D : Type*}
    [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    {adjX : X → X → Prop} {adjY : Y → Y → Prop}
    {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (m : Nat) (qDist qWeighted : CoherentTerm) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (recoveredOddEndpointOrientationSelectorTerm
            m qDist qWeighted)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (recoveredOddEndpointOrientationSelectorTerm m qDist qWeighted) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B
    (recoveredOddEndpointOrientationSelectorTerm m qDist qWeighted)

end ILGTower.Algebra.RecoveredOddEndpointOrientationTerm
