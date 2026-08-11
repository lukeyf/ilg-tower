import ILGTower.WL.HighDegreeCenter
import ILGTower.Graph.CenterQuotientMediator

/-!
# The coherent quotient mediator in the high-degree regime

This module joins the two independently verified halves of centre-quotient
recovery:

* `HighDegreeCenter` constructs the coherent centre parabolic `E` on
  `L²(G)` from the finite term `support(I + D + D²)`;
* `CenterQuotientMediator` proves the graph and matrix geometry of the masked
  block spread `support(E A E) ∘ (J - E)`.

At root minimum degree at least five, the canonical coherent mediator term
is exactly `CenterBlockSpreadSupport`, hence exactly root adjacency lifted to
pairs of centre fibres.  Transport remains syntactic through
`CoherentTerm.BasisAlgebraBridge.map_eval`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.HighDegreeCenterQuotient

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterQuotientMediator
open ILGTower.HighDegreeCenter
open ILGTower.LineTwoCenter

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance sameCenterDecidable :
    DecidableRel (fun y z : LineTwoVertex G ↦ center G y = center G z) :=
  Classical.decRel _

local instance centerBlockSpreadSupportDecidable :
    DecidableRel (CenterBlockSpreadSupport G) :=
  Classical.decRel _

/-! ## Nonnegativity of the concrete block spread -/

private theorem predicateMatrix_apply_nonneg
    {W : Type*} (R : W → W → Prop) (x y : W) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases h : R x y <;> simp [predicateMatrix, h]

private theorem predicateMatrix_mul_apply_nonneg
    {W : Type*} [Fintype W]
    (R S : W → W → Prop) (x z : W) :
    0 ≤ (predicateMatrix R * predicateMatrix S) x z := by
  classical
  rw [Matrix.mul_apply]
  exact Finset.sum_nonneg fun y _ ↦
    mul_nonneg (predicateMatrix_apply_nonneg R x y)
      (predicateMatrix_apply_nonneg S y z)

/-- Every entry of `E A E` is nonnegative. -/
theorem centerBlockSpreadMatrix_nonneg (y z : LineTwoVertex G) :
    0 ≤ centerBlockSpreadMatrix G y z := by
  classical
  rw [centerBlockSpreadMatrix, Matrix.mul_apply]
  exact Finset.sum_nonneg fun q _ ↦
    mul_nonneg
      (predicateMatrix_mul_apply_nonneg
        (fun a b : LineTwoVertex G ↦ center G a = center G b)
        G.lineGraph.lineGraph.Adj y q)
      (predicateMatrix_apply_nonneg
        (fun a b : LineTwoVertex G ↦ center G a = center G b) q z)

/-! ## Exact semantics of the coherent mediator term -/

/-- Under minimum root degree five, evaluation of the centre-parabolic
subterm is the concrete `sameCenterMatrix`. -/
theorem centerParabolicTerm_matrix_eq_sameCenterMatrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj centerParabolicTerm =
      sameCenterMatrix G := by
  rw [sameCenterMatrix]
  rw [← CoherentTerm.eval_coe (lineTwoStableContext G)]
  exact centerParabolicElement_coe_sameCenter G hdegree

/-- Pointwise exact semantics of the canonical quotient-mediator term. -/
theorem centerAdjacencyMediatorTerm_matrix_apply
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (y z : LineTwoVertex G) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerAdjacencyMediatorTerm y z =
      if CenterBlockSpreadSupport G y z then 1 else 0 := by
  classical
  unfold centerAdjacencyMediatorTerm CoherentTerm.nonzero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply,
    Matrix.sub_apply]
  rw [centerParabolicTerm_matrix_eq_sameCenterMatrix G hdegree]
  change
    nonzeroIndicatorValue (centerBlockSpreadMatrix G y z) *
        (allOnesMatrix y z - sameCenterMatrix G y z) =
      if CenterBlockSpreadSupport G y z then 1 else 0
  simp only [allOnesMatrix, sameCenterMatrix, predicateMatrix]
  by_cases hsame : center G y = center G z
  · have hnotSupport : ¬CenterBlockSpreadSupport G y z := by
      exact fun h ↦ h.1 hsame
    simp [hsame, hnotSupport]
  · by_cases hpos : 0 < centerBlockSpreadMatrix G y z
    · have hsupport : CenterBlockSpreadSupport G y z := ⟨hsame, hpos⟩
      simp [nonzeroIndicatorValue, ne_of_gt hpos, hsame, hsupport]
    · have hzero : centerBlockSpreadMatrix G y z = 0 :=
        le_antisymm (not_lt.mp hpos) (centerBlockSpreadMatrix_nonneg G y z)
      have hnotSupport : ¬CenterBlockSpreadSupport G y z := by
        intro h
        exact hpos h.2
      simp [nonzeroIndicatorValue, hzero, hsame, hnotSupport]

/-- Matrix-level exact block-spread support. -/
theorem centerAdjacencyMediatorTerm_matrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerAdjacencyMediatorTerm =
      predicateMatrix (CenterBlockSpreadSupport G) := by
  ext y z
  rw [centerAdjacencyMediatorTerm_matrix_apply G hdegree]
  simp [predicateMatrix]

/-- Equivalent spelling using the graph-theoretic lifted root adjacency
relation. -/
theorem centerAdjacencyMediatorTerm_matrix_rootAdjacencyLift
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerAdjacencyMediatorTerm =
      predicateMatrix (RootAdjacencyLift G) := by
  rw [centerAdjacencyMediatorTerm_matrix G hdegree]
  ext y z
  simp only [predicateMatrix]
  rw [centerBlockSpreadSupport_iff_rootAdjacencyLift]

/-- The quotient mediator bundled inside the stable coherent algebra of
`L²(G)`. -/
def centerAdjacencyMediatorElement :
    (graphStablePairPartition G.lineGraph.lineGraph).coherentAlgebra :=
  CoherentTerm.eval (lineTwoStableContext G) centerAdjacencyMediatorTerm

/-- The bundled mediator is exactly the masked block-spread support. -/
theorem centerAdjacencyMediatorElement_coe
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    (centerAdjacencyMediatorElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (CenterBlockSpreadSupport G) := by
  rw [centerAdjacencyMediatorElement, CoherentTerm.eval_coe]
  exact centerAdjacencyMediatorTerm_matrix G hdegree

/-- Equivalent bundled spelling as the lifted root-adjacency relation. -/
theorem centerAdjacencyMediatorElement_coe_rootAdjacencyLift
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    (centerAdjacencyMediatorElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (RootAdjacencyLift G) := by
  rw [centerAdjacencyMediatorElement, CoherentTerm.eval_coe]
  exact centerAdjacencyMediatorTerm_matrix_rootAdjacencyLift G hdegree

/-- At minimum degree five the same coherent matrix is root adjacency
evaluated on centre labels. -/
theorem centerAdjacencyMediatorElement_coe_rootAdjacency
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    (centerAdjacencyMediatorElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix
        (fun y z ↦ G.Adj (center G y) (center G z)) := by
  rw [centerAdjacencyMediatorElement_coe G hdegree]
  ext y z
  simp only [predicateMatrix]
  rw [centerBlockSpreadSupport_iff_root_adj G
    (fun u ↦ le_trans (by omega) (hdegree u)) y z]

/-! ## Syntactic transport -/

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Any basis-algebra bridge transports the same canonical mediator term. -/
theorem BasisAlgebraBridge.map_centerAdjacencyMediatorTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          centerAdjacencyMediatorTerm) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        centerAdjacencyMediatorTerm :=
  CoherentTerm.BasisAlgebraBridge.map_eval B centerAdjacencyMediatorTerm

end ILGTower.HighDegreeCenterQuotient
