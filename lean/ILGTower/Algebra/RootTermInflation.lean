import ILGTower.Algebra.CenterTermInflation
import ILGTower.Graph.NestedCenterBlocks

/-!
# Coherent terms for nested root-block inflation

Repeated two-step centre inflation carries a root matrix to every even line
level.  This file mirrors that recursion in the finite coherent-term language
and proves exact semantics under the same explicit degree-five prefix used by
the one-step centre compiler.

It also constructs the reciprocal normalizer of the *composite* root-centre
fibres directly from the nested same-root parabolic.  Fibre sizes may vary;
no regularity assumption is used.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RootTermInflation

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentFunctionalCalculus
open ILGTower.Algebra.CoherentTerm
open ILGTower.NestedCenterBlocks

/-! ## Nested syntax -/

/-- Compile a root term through `m` successive two-line centre quotients. -/
def rootInflateTerm : Nat → CoherentTerm → CoherentTerm
  | 0, t => t
  | m + 1, t => centerInflateTerm (rootInflateTerm m t)

/-- The nested same-root parabolic term. -/
def rootParabolicTerm (m : Nat) : CoherentTerm :=
  rootInflateTerm m .identity

/-- Reciprocal diagonal normalizer for the composite root-centre fibres. -/
def rootNormalizerTerm (m : Nat) : CoherentTerm :=
  CoherentTerm.reciprocalWithZero
    (.hadamard .identity
      (.mul (rootParabolicTerm m) (rootParabolicTerm m)))

universe u

local instance rootTermVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance rootTermAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

local instance rootTermRootEdgeFintype
    (K : FiniteSimpleGraph.{u}) : Fintype K.graph.edgeSet :=
  K.graph.fintypeEdgeSet

local instance rootTermRootLineAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.lineGraph.Adj :=
  Classical.decRel _

local instance rootTermLineEdgeFintype
    (K : FiniteSimpleGraph.{u}) : Fintype K.graph.lineGraph.edgeSet :=
  K.graph.lineGraph.fintypeEdgeSet

local instance rootTermLineTwoAdjDecidable
    (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-! ## Exact nested matrix semantics -/

/-- Evaluating the recursively compiled term is direct block inflation along
the composite root-centre map. -/
theorem rootInflateTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G m 5)
    (t : CoherentTerm) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (rootInflateTerm m t) =
      rootInflate G m (CoherentTerm.matrixEval G.graph.Adj t) := by
  induction m with
  | zero => rfl
  | succ m ih =>
      have hbelow : EvenMinDegreeAtLeastBelow G m 5 := by
        intro i hi
        exact hdegree i (Nat.lt_succ_of_lt hi)
      have hlocal : EvenMinDegreeAtLeast G m 5 :=
        hdegree m (Nat.lt_succ_self m)
      change
        CoherentTerm.matrixEval
            (evenGraph G m).lineGraph.lineGraph.Adj
            (centerInflateTerm (rootInflateTerm m t)) = _
      rw [centerInflateTerm_matrix (evenGraph G m) hlocal]
      rw [ih hbelow]
      rw [rootInflate_succ, stepInflate_eq_centerInflate]

/-- The nested parabolic term is exactly equality of composite root centres. -/
theorem rootParabolicTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (rootParabolicTerm m) =
      sameRootParabolic G m := by
  unfold rootParabolicTerm
  rw [rootInflateTerm_matrix G m hdegree]
  rw [CoherentTerm.matrixEval_identity_eq_one]
  exact (sameRootParabolic_eq_rootInflate_one G m).symm

/-- Squaring the nested parabolic counts the composite root-centre fibre on
its diagonal. -/
theorem sameRootSquare_diag
    (G : FiniteSimpleGraph.{u}) (m : Nat) (y : EvenVertex G m) :
    (sameRootParabolic G m * sameRootParabolic G m) y y =
      (fiberSize (rootCenter G m) (rootCenter G m y) : ℝ) := by
  classical
  rw [Matrix.mul_apply]
  simp only [sameRootParabolic, SameRoot, predicateMatrix]
  let indicator (p : Prop) : ℝ :=
    @ite ℝ p (Classical.propDecidable p) 1 0
  change
    (∑ z, indicator (rootCenter G m y = rootCenter G m z) *
      indicator (rootCenter G m z = rootCenter G m y)) = _
  calc
    (∑ z, indicator (rootCenter G m y = rootCenter G m z) *
        indicator (rootCenter G m z = rootCenter G m y)) =
        ∑ z, indicator (rootCenter G m z = rootCenter G m y) := by
      apply Finset.sum_congr rfl
      intro z _
      by_cases hz : rootCenter G m z = rootCenter G m y <;>
        simp [indicator, hz]
    _ = ((Finset.univ.filter
          (fun z : EvenVertex G m ↦
            rootCenter G m z = rootCenter G m y)).card : ℝ) := by
      calc
        (∑ z, indicator (rootCenter G m z = rootCenter G m y)) =
            ∑ z, if rootCenter G m z = rootCenter G m y then
              (1 : ℝ) else 0 := by
          apply Finset.sum_congr rfl
          intro z _
          by_cases hz : rootCenter G m z = rootCenter G m y <;>
            simp [indicator, hz]
        _ = _ := Finset.sum_boole (R := ℝ)
          (fun z : EvenVertex G m ↦
            rootCenter G m z = rootCenter G m y) Finset.univ
    _ = (fiberSize (rootCenter G m) (rootCenter G m y) : ℝ) := by
      norm_cast
      simpa only [fiberSize] using
        (Fintype.card_subtype
          (fun z : EvenVertex G m ↦
            rootCenter G m z = rootCenter G m y)).symm

/-- The composite normalizer term has exactly the direct nonuniform
root-fibre normalizer semantics. -/
theorem rootNormalizerTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeastBelow G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj (rootNormalizerTerm m) =
      rootNormalizer G m := by
  classical
  ext y z
  unfold rootNormalizerTerm CoherentTerm.reciprocalWithZero
  simp only [CoherentTerm.matrixEval, Matrix.hadamard_apply]
  rw [rootParabolicTerm_matrix G m hdegree]
  by_cases hyz : y = z
  · subst z
    rw [sameRootSquare_diag G m]
    simp [predicateMatrix, reciprocalWithZeroValue,
      rootNormalizer, normalizer_apply]
  · simp [predicateMatrix, reciprocalWithZeroValue,
      rootNormalizer, normalizer_apply, hyz]

/-! ## Uniform bridge transport -/

universe v

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition V C} {Q : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- Every fixed-depth nested root-inflation expression is transported by an
ordinary basis-algebra bridge. -/
theorem BasisAlgebraBridge.map_rootInflateTerm
    (B : BasisAlgebraBridge P Q adjV adjY e)
    (m : Nat) (t : CoherentTerm) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (rootInflateTerm m t)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (rootInflateTerm m t) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (rootInflateTerm m t)

/-- The composite root normalizer expression is transported at every fixed
depth. -/
theorem BasisAlgebraBridge.map_rootNormalizerTerm
    (B : BasisAlgebraBridge P Q adjV adjY e) (m : Nat) :
    basisLinearEquiv P Q e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (rootNormalizerTerm m)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (rootNormalizerTerm m) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B (rootNormalizerTerm m)

end ILGTower.Algebra.RootTermInflation
