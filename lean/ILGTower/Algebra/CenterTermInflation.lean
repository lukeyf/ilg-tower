import ILGTower.Algebra.CenterBlockInflation
import ILGTower.WL.HighDegreeCenterQuotient

/-!
# Compiling root coherent terms into the second-line centre quotient

At minimum degree at least five, the canonical centre parabolic on `L²(G)`
and its adjacency mediator expose the identity and adjacency matrices of the
root quotient.  Ordinary multiplication needs one reciprocal fibre-size
normalizer between its two inflated factors.

This file turns that observation into a structural compiler on
`CoherentTerm`.  Its central semantic theorem says that evaluating the
compiled term on `L²(G)` is *exactly* block inflation of the original term
on `G`, including nonuniform centre-fibre sizes.  Because the output is an
ordinary finite coherent term, every basis-algebra bridge transports it
without selecting a centre class or a representative vertex.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CenterTermInflation

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterQuotientMediator
open ILGTower.HighDegreeCenter
open ILGTower.HighDegreeCenterQuotient
open ILGTower.LineTwoCenter

universe u

/-! ## The quotient-normalized term compiler -/

/-- The diagonal reciprocal centre-fibre normalizer, written using only
coherent-term operations.  If `E` is the centre parabolic, then
`I ∘ E²` has on each diagonal entry the size of its centre class. -/
def centerNormalizerTerm : CoherentTerm :=
  CoherentTerm.reciprocalWithZero
    (.hadamard .identity
      (.mul centerParabolicTerm centerParabolicTerm))

/-- Compile a root coherent expression to its block-constant realization on
`L²(G)`.  The multiplication case inserts the intrinsic centre-fibre
normalizer; all other constructors commute pointwise with inflation. -/
def centerInflateTerm : CoherentTerm → CoherentTerm
  | .identity => centerParabolicTerm
  | .allOnes => .allOnes
  | .adjacency => centerAdjacencyMediatorTerm
  | .constant a => .constant a
  | .scalar a t => .scalar a (centerInflateTerm t)
  | .add s t => .add (centerInflateTerm s) (centerInflateTerm t)
  | .sub s t => .sub (centerInflateTerm s) (centerInflateTerm t)
  | .mul s t =>
      .mul (.mul (centerInflateTerm s) centerNormalizerTerm)
        (centerInflateTerm t)
  | .hadamard s t =>
      .hadamard (centerInflateTerm s) (centerInflateTerm t)
  | .transpose t => .transpose (centerInflateTerm t)
  | .entrywise f t => .entrywise f (centerInflateTerm t)

/-! ## Exact matrix semantics -/

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance rootLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- Multiplication of the same-centre parabolic counts the size of the
intermediate centre fibre on its diagonal. -/
theorem sameCenterSquare_diag
    (y : LineTwoVertex G) :
    (sameCenterMatrix G * sameCenterMatrix G) y y =
      (fiberSize (center G) (center G y) : ℝ) := by
  classical
  rw [Matrix.mul_apply]
  simp only [sameCenterMatrix, predicateMatrix]
  let indicator (p : Prop) : ℝ :=
    @ite ℝ p (Classical.propDecidable p) 1 0
  change
    (∑ z, indicator (center G y = center G z) *
      indicator (center G z = center G y)) = _
  calc
    (∑ z, indicator (center G y = center G z) *
        indicator (center G z = center G y)) =
        ∑ z, indicator (center G z = center G y) := by
      apply Finset.sum_congr rfl
      intro z _
      by_cases hz : center G z = center G y <;>
        simp [indicator, hz]
    _ = ((Finset.univ.filter
          (fun z : LineTwoVertex G ↦ center G z = center G y)).card : ℝ) := by
      calc
        (∑ z, indicator (center G z = center G y)) =
            ∑ z, if center G z = center G y then (1 : ℝ) else 0 := by
          apply Finset.sum_congr rfl
          intro z _
          by_cases hz : center G z = center G y <;>
            simp [indicator, hz]
        _ = _ := Finset.sum_boole (R := ℝ)
          (fun z : LineTwoVertex G ↦ center G z = center G y)
          Finset.univ
    _ = (fiberSize (center G) (center G y) : ℝ) := by
      norm_cast
      simpa only [fiberSize] using
        (Fintype.card_subtype
          (fun z : LineTwoVertex G ↦ center G z = center G y)).symm

/-- The coherent syntax for the normalizer has exactly the concrete
nonuniform centre-normalizer semantics. -/
theorem centerNormalizerTerm_matrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        centerNormalizerTerm =
      centerNormalizer G := by
  classical
  ext y z
  unfold centerNormalizerTerm CoherentTerm.reciprocalWithZero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply]
  rw [centerParabolicTerm_matrix_eq_sameCenterMatrix G hdegree]
  by_cases hyz : y = z
  · subst z
    rw [sameCenterSquare_diag G]
    simp [predicateMatrix, reciprocalWithZeroValue,
      centerNormalizer, normalizer_apply]
  · simp [predicateMatrix, reciprocalWithZeroValue,
      centerNormalizer, normalizer_apply, hyz]

/-- Entrywise maps commute literally with centre-block inflation. -/
theorem centerInflate_entrywise
    (f : ℝ → ℝ) (M : Matrix X X ℝ) :
    centerInflate G (fun x y ↦ f (M x y)) =
      fun a b ↦ f (centerInflate G M a b) :=
  rfl

/-- The all-ones matrix is unchanged by block inflation. -/
theorem centerInflate_allOnes :
    centerInflate G (allOnesMatrix : Matrix X X ℝ) =
      (allOnesMatrix : Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) :=
  rfl

/-- Scalar constants are unchanged by block inflation. -/
theorem centerInflate_constant (a : ℝ) :
    centerInflate G (a • (allOnesMatrix : Matrix X X ℝ)) =
      a • (allOnesMatrix :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) :=
  rfl

/-- **Exact compiler semantics.**  Evaluating the compiled term on `L²(G)`
is precisely the centre-block inflation of its root evaluation. -/
theorem centerInflateTerm_matrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (t : CoherentTerm) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        (centerInflateTerm t) =
      centerInflate G (CoherentTerm.matrixEval G.Adj t) := by
  have hdegreeTwo : ∀ u : X, 2 ≤ G.degree u := fun u ↦
    le_trans (by omega) (hdegree u)
  induction t with
  | identity =>
      rw [centerInflateTerm]
      rw [centerParabolicTerm_matrix_eq_sameCenterMatrix G hdegree]
      ext y z
      simp [sameCenterMatrix, centerInflate_apply,
        CoherentTerm.matrixEval, predicateMatrix]
  | allOnes =>
      exact centerInflate_allOnes G
  | adjacency =>
      rw [centerInflateTerm]
      rw [centerAdjacencyMediatorTerm_matrix_rootAdjacencyLift G hdegree]
      exact rootAdjacencyLiftMatrix_eq_centerInflate G hdegreeTwo
  | constant a =>
      exact centerInflate_constant G a
  | scalar a t ih =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ih]
      exact (inflate_smul (center G) a
        (CoherentTerm.matrixEval G.Adj t)).symm
  | add s t ihs iht =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ihs, iht]
      exact (inflate_add (center G)
        (CoherentTerm.matrixEval G.Adj s)
        (CoherentTerm.matrixEval G.Adj t)).symm
  | sub s t ihs iht =>
      change
        CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
            (centerInflateTerm s) -
          CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
            (centerInflateTerm t) = _
      rw [ihs, iht]
      rfl
  | mul s t ihs iht =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ihs, iht]
      rw [centerNormalizerTerm_matrix G hdegree]
      exact (centerInflate_mul_normalized G hdegreeTwo
        (CoherentTerm.matrixEval G.Adj s)
        (CoherentTerm.matrixEval G.Adj t)).symm
  | hadamard s t ihs iht =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ihs, iht]
      exact (inflate_hadamard (center G)
        (CoherentTerm.matrixEval G.Adj s)
        (CoherentTerm.matrixEval G.Adj t)).symm
  | transpose t ih =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ih]
      exact (inflate_transpose (center G)
        (CoherentTerm.matrixEval G.Adj t)).symm
  | entrywise f t ih =>
      simp only [centerInflateTerm, CoherentTerm.matrixEval, ih]
      rfl

/-! ## Bundled coherent realization and bridge transport -/

/-- The compiled root term as an element of the stable coherent algebra of
`L²(G)`. -/
def centerInflateElement (t : CoherentTerm) :
    (graphStablePairPartition G.lineGraph.lineGraph).coherentAlgebra :=
  CoherentTerm.eval (lineTwoStableContext G) (centerInflateTerm t)

/-- Coercion of the bundled term is exact centre-block inflation. -/
theorem centerInflateElement_coe
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (t : CoherentTerm) :
    (centerInflateElement G t :
        Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) =
      centerInflate G (CoherentTerm.matrixEval G.Adj t) := by
  rw [centerInflateElement, CoherentTerm.eval_coe]
  exact centerInflateTerm_matrix G hdegree t

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- A basis-algebra bridge transports every compiled centre-quotient term
structurally.  No centre class or representative is chosen. -/
theorem BasisAlgebraBridge.map_centerInflateTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) (t : CoherentTerm) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (centerInflateTerm t)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (centerInflateTerm t) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (centerInflateTerm t)

end ILGTower.Algebra.CenterTermInflation
