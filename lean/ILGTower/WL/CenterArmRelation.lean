import ILGTower.WL.HighDegreeCenterQuotient
import ILGTower.Graph.CenterArmGeometry

/-!
# The coherent two-arm relation on the second line graph

Let `E` be the centre parabolic on `L²(G)` and `A` its adjacency matrix.
The bare support of `A E` also sees the history's own centre class.  The
correct arm relation is

`P = support(A E) ∘ (J - E)`.

The graph and finite-matrix geometry is proved separately in
`CenterArmGeometry`: at root minimum degree at least five, masking `A E` by
centre inequality leaves exactly the centre fibres indexed by the two outer
endpoints of the history wedge.  This file contains only the coherent-term
syntax, its exact matrix semantics, the bundled coherent element, and
transport through a basis-algebra bridge.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.CenterArmRelation

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterArmGeometry
open ILGTower.CenterQuotientMediator
open ILGTower.HighDegreeCenter
open ILGTower.LineTwoCenter

universe u

/-! ## Canonical coherent syntax -/

/-- The unmasked support of `A E`.  It is a named intermediate because it
also contains the history-centre fibre. -/
def rawCenterArmTerm : CoherentTerm :=
  CoherentTerm.nonzero (.mul .adjacency centerParabolicTerm)

/-- The two-arm term `support(A E) ∘ (J - E)`. -/
def centerArmTerm : CoherentTerm :=
  .hadamard rawCenterArmTerm (.sub .allOnes centerParabolicTerm)

/-! ## Exact coherent semantics -/

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- The two outer-endpoint centre fibres selected by an arm row. -/
def IsOuterCenter (h z : LineTwoVertex G) : Prop :=
  center G z = sourceOuterEndpoint G h ∨
    center G z = targetOuterEndpoint G h

local instance isOuterCenterDecidable : DecidableRel (IsOuterCenter G) :=
  Classical.decRel _

private theorem predicateMatrix_apply_nonneg
    {W : Type*} (R : W → W → Prop) (x y : W) :
    0 ≤ predicateMatrix R x y := by
  classical
  by_cases h : R x y <;> simp [predicateMatrix, h]

/-- Every entry of the arm-spread matrix `A E` is nonnegative. -/
theorem centerArmSpreadMatrix_nonneg (h z : LineTwoVertex G) :
    0 ≤ centerArmSpreadMatrix G h z := by
  classical
  rw [centerArmSpreadMatrix, lineTwoAdjacencyMatrix, sameCenterMatrix,
    Matrix.mul_apply]
  exact Finset.sum_nonneg fun q _ ↦
    mul_nonneg
      (predicateMatrix_apply_nonneg G.lineGraph.lineGraph.Adj h q)
      (predicateMatrix_apply_nonneg
        (fun a b : LineTwoVertex G ↦ center G a = center G b) q z)

/-- Evaluation of the centre-parabolic subterm is the concrete same-centre
matrix. -/
theorem centerParabolicTerm_matrix_eq_sameCenterMatrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj centerParabolicTerm =
      sameCenterMatrix G :=
  ILGTower.HighDegreeCenterQuotient.centerParabolicTerm_matrix_eq_sameCenterMatrix
    G hdegree

/-- Pointwise exact semantics of the masked coherent arm term. -/
theorem centerArmTerm_matrix_apply
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (h z : LineTwoVertex G) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj centerArmTerm h z =
      if IsOuterCenter G h z then 1 else 0 := by
  classical
  unfold centerArmTerm rawCenterArmTerm CoherentTerm.nonzero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply,
    Matrix.sub_apply]
  rw [centerParabolicTerm_matrix_eq_sameCenterMatrix G hdegree]
  change
    nonzeroIndicatorValue (centerArmSpreadMatrix G h z) *
        (allOnesMatrix h z - sameCenterMatrix G h z) =
      if IsOuterCenter G h z then 1 else 0
  simp only [allOnesMatrix, sameCenterMatrix, predicateMatrix]
  have hgeometry :=
    centerArmMaskedMatrix_pos_iff_outer_of_degree_five G hdegree h z
  by_cases hsame : center G h = center G z
  · have hnotOuter : ¬IsOuterCenter G h z := by
      intro hout
      rcases hout with hsource | htarget
      · exact center_ne_sourceOuterEndpoint G h (hsame.trans hsource)
      · exact center_ne_targetOuterEndpoint G h (hsame.trans htarget)
    simp [hsame, hnotOuter]
  · have hmask : differentCenterMaskMatrix G h z = 1 := by
      simp [differentCenterMaskMatrix, predicateMatrix, hsame]
    have hmasked : centerArmMaskedMatrix G h z =
        centerArmSpreadMatrix G h z := by
      rw [centerArmMaskedMatrix]
      change centerArmSpreadMatrix G h z *
        differentCenterMaskMatrix G h z = _
      rw [hmask, mul_one]
    by_cases hout : IsOuterCenter G h z
    · have hpos : 0 < centerArmSpreadMatrix G h z := by
        rw [← hmasked]
        exact hgeometry.mpr hout
      simp [hsame, hout, nonzeroIndicatorValue, ne_of_gt hpos]
    · have hnotPos : ¬0 < centerArmSpreadMatrix G h z := by
        intro hpos
        apply hout
        apply hgeometry.mp
        rwa [hmasked]
      have hzero : centerArmSpreadMatrix G h z = 0 :=
        le_antisymm (not_lt.mp hnotPos)
          (centerArmSpreadMatrix_nonneg G h z)
      simp [hsame, hout, nonzeroIndicatorValue, hzero]

/-- Matrix-level exact outer-fibre relation. -/
theorem centerArmTerm_matrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj centerArmTerm =
      predicateMatrix (IsOuterCenter G) := by
  ext h z
  rw [centerArmTerm_matrix_apply G hdegree]
  simp [predicateMatrix]

/-- The arm relation bundled in the stable coherent algebra of `L²(G)`. -/
def centerArmElement :
    (graphStablePairPartition G.lineGraph.lineGraph).coherentAlgebra :=
  CoherentTerm.eval (lineTwoStableContext G) centerArmTerm

/-- The bundled arm element is exactly the two-outer-endpoint relation. -/
theorem centerArmElement_coe
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    (centerArmElement G :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      predicateMatrix (IsOuterCenter G) := by
  rw [centerArmElement, CoherentTerm.eval_coe]
  exact centerArmTerm_matrix G hdegree

/-! ## Syntactic transport -/

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every basis-algebra bridge transports the canonical masked arm term. -/
theorem BasisAlgebraBridge.map_centerArmTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          centerArmTerm) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        centerArmTerm :=
  CoherentTerm.BasisAlgebraBridge.map_eval B centerArmTerm

end ILGTower.CenterArmRelation
