import ILGTower.Graph.KneserCenterRelation
import ILGTower.Algebra.CoherentTerm
import ILGProof.PairRefinement.GraphCoherentClosure
import ILGProof.PairRefinement.StableLocalData

/-!
# Coherent recovery of the root centre on the second line graph

This module is the coherent-algebra half of the high-degree Tower argument.
For `Y = L²(G)`, let `A` be the adjacency matrix of `Y`.  The canonical
coherent term

`D = 1_{A² = 4} ∘ (J - I - A)`

is the indicator of pairs of distinct, nonadjacent vertices of `Y` having
exactly four common neighbours.  The graph-theoretic development in
`KneserCenterRelation` identifies this relation with Kneser disjointness
inside root-centre fibres.  When every root degree is at least five, the
support of `I + D + D²` is therefore exactly equality of root centres.

All coherent matrices in this file are evaluations of finite
`CoherentTerm`s.  Consequently their transport through an arbitrary
`BasisAlgebraBridge` follows from the already proved structural transport
theorem; no definability or transport assumption is hidden here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.HighDegreeCenter

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.KneserCenterRelation
open ILGTower.LineTwoCenter

universe u

/-! ## The canonical finite terms -/

/-- The square `A²` of the ambient graph adjacency matrix. -/
def adjacencySquareTerm : CoherentTerm :=
  .mul .adjacency .adjacency

/-- The exact level set on which `A²` has entry four. -/
def exactFourCommonNeighborTerm : CoherentTerm :=
  CoherentTerm.valueSelector 4 adjacencySquareTerm

/-- The initial distinct-nonadjacent relation `J - I - A`. -/
def distinctNonadjacentTerm : CoherentTerm :=
  .sub (.sub .allOnes .identity) .adjacency

/-- Distinct, nonadjacent pairs with exactly four common neighbours. -/
def fourCommonNeighborTerm : CoherentTerm :=
  .hadamard exactFourCommonNeighborTerm distinctNonadjacentTerm

/-- The raw reflexive two-step closure `I + D + D²`. -/
def centerClosureRawTerm : CoherentTerm :=
  .add .identity
    (.add fourCommonNeighborTerm
      (.mul fourCommonNeighborTerm fourCommonNeighborTerm))

/-- The `0`--`1` support of `I + D + D²`.

At root minimum degree at least five, this is the root-centre parabolic.
-/
def centerParabolicTerm : CoherentTerm :=
  CoherentTerm.nonzero centerClosureRawTerm

/-! ## Exact matrix semantics of `D` -/

variable {V : Type u} [Fintype V] [DecidableEq V]

/-- The directed count used by matrix multiplication agrees with the usual
common-neighbour subtype cardinality for a simple graph. -/
theorem pairCommonNeighborCount_eq_card_commonNeighbors
    (K : SimpleGraph V) [DecidableRel K.Adj] (x y : V) :
    pairCommonNeighborCount K.Adj x y =
      Fintype.card (K.commonNeighbors x y) := by
  classical
  unfold pairCommonNeighborCount
  rw [Fintype.card_subtype]
  apply congrArg Finset.card
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  rw [SimpleGraph.mem_commonNeighbors]
  exact and_congr_right (fun _ ↦ K.adj_comm z y)

/-- Squaring a simple-graph adjacency term counts common neighbours. -/
theorem adjacencySquareTerm_matrix_apply
    (K : SimpleGraph V) [DecidableRel K.Adj] (x y : V) :
    CoherentTerm.matrixEval K.Adj adjacencySquareTerm x y =
      (Fintype.card (K.commonNeighbors x y) : ℝ) := by
  rw [show CoherentTerm.matrixEval K.Adj adjacencySquareTerm =
      predicateMatrix K.Adj * predicateMatrix K.Adj by
        rfl]
  rw [StablePairPartition.predicateMatrix_mul_self_apply]
  exact_mod_cast pairCommonNeighborCount_eq_card_commonNeighbors K x y

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance fourCommonNeighborDecidable :
    DecidableRel (FourCommonNeighbor G) :=
  Classical.decRel _

local instance reflexiveSquareDecidable :
    DecidableRel (ReflexiveSquare G) :=
  Classical.decRel _

/-- The canonical `D` term is exactly the graph-theoretic
`FourCommonNeighbor` relation on `L²(G)`. -/
theorem fourCommonNeighborTerm_matrix_apply
    (y z : LineTwoVertex G) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        fourCommonNeighborTerm y z =
      if FourCommonNeighbor G y z then 1 else 0 := by
  classical
  unfold fourCommonNeighborTerm exactFourCommonNeighborTerm
    distinctNonadjacentTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply,
    Matrix.sub_apply]
  simp only [allOnesMatrix, predicateMatrix]
  rw [adjacencySquareTerm_matrix_apply G.lineGraph.lineGraph y z]
  by_cases heq : y = z
  · simp [FourCommonNeighbor, heq]
  · by_cases hadj : G.lineGraph.lineGraph.Adj y z
    · simp [FourCommonNeighbor, heq, hadj]
    · simp [FourCommonNeighbor, heq, hadj]
      norm_cast
      simp [commonNeighborCount, Fintype.card_subtype]

/-- Matrix-level form of the preceding pointwise calculation. -/
theorem fourCommonNeighborTerm_matrix :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        fourCommonNeighborTerm =
      predicateMatrix (FourCommonNeighbor G) := by
  ext y z
  rw [fourCommonNeighborTerm_matrix_apply G]
  simp [predicateMatrix]

/-! ## Exact matrix semantics of the centre parabolic -/

/-- The support of `I + R + R²` is the literal reflexive square of `R`.

This is an algebraic lemma, independent of the Kneser geometry.  The
nonnegativity needed to pass from a matrix sum to its support is explicit in
the proof: all three summands are `0`--`1` indicators or a natural-number
count cast to `ℝ`.
-/
private theorem support_reflexiveSquare_apply
    {W : Type*} [Fintype W] [DecidableEq W]
    (R : W → W → Prop) [DecidableRel R] (x y : W) :
    nonzeroIndicatorValue
        (predicateMatrix (fun a b : W ↦ a = b) x y +
          (predicateMatrix R x y +
            (predicateMatrix R * predicateMatrix R) x y)) =
      if x = y ∨ R x y ∨ ∃ z : W, R x z ∧ R z y then 1 else 0 := by
  classical
  rw [StablePairPartition.predicateMatrix_mul_self_apply]
  let n := pairCommonNeighborCount R x y
  change
    nonzeroIndicatorValue
        (predicateMatrix (fun a b : W ↦ a = b) x y +
          (predicateMatrix R x y + (n : ℝ))) =
      if x = y ∨ R x y ∨ ∃ z : W, R x z ∧ R z y then 1 else 0
  have hnzero : n = 0 ↔ ¬∃ z : W, R x z ∧ R z y := by
    simp [n, pairCommonNeighborCount]
  have hnnonneg : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  by_cases hxy : x = y
  · by_cases hR : R x y
    · have hne :
          predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ)) ≠ 0 := by
        simp only [predicateMatrix, if_pos hxy, if_pos hR]
        exact ne_of_gt
          (add_pos_of_pos_of_nonneg zero_lt_one
            (add_nonneg zero_le_one hnnonneg))
      rw [show nonzeroIndicatorValue
          (predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ))) = 1 by
          simp only [nonzeroIndicatorValue, if_neg hne]]
      simp only [hxy, true_or, if_true]
    · have hne :
          predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ)) ≠ 0 := by
        simp only [predicateMatrix, if_pos hxy, if_neg hR]
        exact ne_of_gt
          (add_pos_of_pos_of_nonneg zero_lt_one
            (add_nonneg (le_refl 0) hnnonneg))
      rw [show nonzeroIndicatorValue
          (predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ))) = 1 by
          simp only [nonzeroIndicatorValue, if_neg hne]]
      simp only [hxy, true_or, if_true]
  · by_cases hR : R x y
    · have hpos :
          0 < predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ)) := by
        simp only [predicateMatrix, if_neg hxy, if_pos hR, zero_add]
        exact add_pos_of_pos_of_nonneg zero_lt_one hnnonneg
      rw [show nonzeroIndicatorValue
          (predicateMatrix (fun a b : W ↦ a = b) x y +
            (predicateMatrix R x y + (n : ℝ))) = 1 by
          simp [nonzeroIndicatorValue, ne_of_gt hpos]]
      simp only [hxy, false_or, hR, true_or, if_true]
    · by_cases hw : ∃ z : W, R x z ∧ R z y
      · have hn : n ≠ 0 := fun hn ↦ (hnzero.mp hn) hw
        have hnpos : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
        simp only [predicateMatrix, if_neg hxy, if_neg hR, zero_add]
        rw [show nonzeroIndicatorValue (n : ℝ) = 1 by
          simp only [nonzeroIndicatorValue, if_neg (ne_of_gt hnpos)]]
        simp only [hxy, hR, hw, or_true, if_true]
      · have hn : n = 0 := hnzero.mpr hw
        simp only [predicateMatrix, if_neg hxy, if_neg hR, zero_add]
        rw [show nonzeroIndicatorValue (n : ℝ) = 0 by
          simp [nonzeroIndicatorValue, hn]]
        simp only [hxy, hR, hw, or_false, if_false]

/-- The centre term denotes the graph-theoretic relation
`I ∪ D ∪ D²`, before any degree hypothesis is used. -/
theorem centerParabolicTerm_matrix_apply
    (y z : LineTwoVertex G) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerParabolicTerm y z =
      if ReflexiveSquare G y z then 1 else 0 := by
  classical
  rw [show CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerParabolicTerm y z =
      nonzeroIndicatorValue
        (predicateMatrix (fun a b : LineTwoVertex G ↦ a = b) y z +
          (predicateMatrix (FourCommonNeighbor G) y z +
            (predicateMatrix (FourCommonNeighbor G) *
              predicateMatrix (FourCommonNeighbor G)) y z)) by
        simp only [centerParabolicTerm, centerClosureRawTerm,
          CoherentTerm.nonzero, CoherentTerm.matrixEval]
        rw [fourCommonNeighborTerm_matrix G]
        simp only [Matrix.add_apply]]
  have hsupport :=
    support_reflexiveSquare_apply (FourCommonNeighbor G) y z
  by_cases h : ReflexiveSquare G y z
  · have hexpanded :
        y = z ∨ FourCommonNeighbor G y z ∨
          ∃ w, FourCommonNeighbor G y w ∧ FourCommonNeighbor G w z := h
    simpa only [if_pos h, if_pos hexpanded] using hsupport
  · have hexpanded :
        ¬(y = z ∨ FourCommonNeighbor G y z ∨
          ∃ w, FourCommonNeighbor G y w ∧ FourCommonNeighbor G w z) := h
    simpa only [if_neg h, if_neg hexpanded] using hsupport

/-- Matrix-level form of the exact reflexive-square semantics. -/
theorem centerParabolicTerm_matrix :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerParabolicTerm =
      predicateMatrix (ReflexiveSquare G) := by
  ext y z
  rw [centerParabolicTerm_matrix_apply G]
  simp [predicateMatrix]

/-! ## Bundled coherent elements in the stable graph algebra -/

/-- The compatibility context of the exact stable graph partition of
`L²(G)`. -/
def lineTwoStableContext :
    CoherentTerm.EvaluationContext
      (graphStablePairPartition G.lineGraph.lineGraph)
      G.lineGraph.lineGraph.Adj where
  equalityCompatible :=
    graphStablePairPartition_equalityCompatible G.lineGraph.lineGraph
  adjacencyCompatible :=
    graphStablePairPartition_adjacencyCompatible G.lineGraph.lineGraph
  swapCompatible :=
    graphStablePairPartition_swapCompatible G.lineGraph.lineGraph

/-- The coherent `D` element of the stable graph algebra of `L²(G)`. -/
def fourCommonNeighborElement :
    (graphStablePairPartition G.lineGraph.lineGraph).coherentAlgebra :=
  CoherentTerm.eval (lineTwoStableContext G) fourCommonNeighborTerm

/-- The coherent root-centre parabolic candidate. -/
def centerParabolicElement :
    (graphStablePairPartition G.lineGraph.lineGraph).coherentAlgebra :=
  CoherentTerm.eval (lineTwoStableContext G) centerParabolicTerm

/-- The bundled `D` element has exactly the four-common-neighbour matrix. -/
theorem fourCommonNeighborElement_coe :
    (fourCommonNeighborElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (FourCommonNeighbor G) := by
  rw [fourCommonNeighborElement, CoherentTerm.eval_coe]
  exact fourCommonNeighborTerm_matrix G

/-- Before imposing a degree hypothesis, the bundled centre element is
exactly the indicator of `I ∪ D ∪ D²`. -/
theorem centerParabolicElement_coe_reflexiveSquare :
    (centerParabolicElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (ReflexiveSquare G) := by
  rw [centerParabolicElement, CoherentTerm.eval_coe]
  exact centerParabolicTerm_matrix G

/-- A graph-theoretic identification of the reflexive square with a relation
turns the same finite term into that relation's coherent indicator.

This argument form is useful while developing alternative centre-recovery
lemmas: the graph-theoretic premise remains an explicit theorem argument.
-/
theorem centerParabolicElement_coe_of_reflexiveSquare
    (S : LineTwoVertex G → LineTwoVertex G → Prop)
    (hS : ∀ y z, ReflexiveSquare G y z ↔ S y z) :
    (centerParabolicElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix S := by
  rw [centerParabolicElement_coe_reflexiveSquare G]
  ext y z
  simp only [predicateMatrix]
  rw [hS]

/-- **Coherent centre recovery.**  If every root degree is at least five,
the finite term `support(I + D + D²)` is exactly the equivalence relation
of having the same root centre. -/
theorem centerParabolicElement_coe_sameCenter
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    (centerParabolicElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (fun y z ↦ center G y = center G z) := by
  apply centerParabolicElement_coe_of_reflexiveSquare G
  exact reflexiveSquare_iff_same_center G hdegree

/-! ## Canonical transport through an arbitrary basis bridge -/

variable {Y C D : Type*}
variable [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every operation-preserving basis bridge transports the canonical `D`
term.  This is a specialization of structural term transport, not an extra
bridge assumption. -/
theorem BasisAlgebraBridge.map_fourCommonNeighborTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          fourCommonNeighborTerm) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        fourCommonNeighborTerm :=
  CoherentTerm.BasisAlgebraBridge.map_eval B fourCommonNeighborTerm

/-- Every operation-preserving basis bridge transports the canonical centre
parabolic term. -/
theorem BasisAlgebraBridge.map_centerParabolicTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          centerParabolicTerm) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        centerParabolicTerm :=
  CoherentTerm.BasisAlgebraBridge.map_eval B centerParabolicTerm

/-! ## Quotient-mediator term and its explicit graph-theoretic boundary -/

/-- `support(E A E) ∘ (J - E)`, where `E` is the recovered centre
parabolic.  Its intended quotient semantics is root adjacency between centre
classes. -/
def centerAdjacencyMediatorTerm : CoherentTerm :=
  .hadamard
    (CoherentTerm.nonzero
      (.mul (.mul centerParabolicTerm .adjacency) centerParabolicTerm))
    (.sub .allOnes centerParabolicTerm)

/-- The pure graph-theoretic witness relation represented by the support of
`E A E`: some vertex in the first centre fibre is adjacent in `L²(G)` to
some vertex in the second centre fibre. -/
def CenterFiberAdjacencyWitness (y z : LineTwoVertex G) : Prop :=
  ∃ p q : LineTwoVertex G,
    center G p = center G y ∧
      G.lineGraph.lineGraph.Adj p q ∧
      center G q = center G z

/-- The remaining quotient geometry is deliberately exposed as a named
property.  Under minimum root degree at least two (hence under the degree-five
hypothesis used above), it should follow by choosing one additional incident
edge at each endpoint of a root edge. -/
def CenterAdjacencyWitnessProperty : Prop :=
  ∀ y z : LineTwoVertex G,
    center G y ≠ center G z →
      (CenterFiberAdjacencyWitness G y z ↔
        G.Adj (center G y) (center G z))

/-- Canonical transport also applies to the quotient-mediator term. -/
theorem BasisAlgebraBridge.map_centerAdjacencyMediatorTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          centerAdjacencyMediatorTerm) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        centerAdjacencyMediatorTerm :=
  CoherentTerm.BasisAlgebraBridge.map_eval B centerAdjacencyMediatorTerm

end ILGTower.HighDegreeCenter
