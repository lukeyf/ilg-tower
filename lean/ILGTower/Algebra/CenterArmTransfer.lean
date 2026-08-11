import ILGTower.Algebra.CenterTermInflation
import ILGTower.WL.CenterArmRelation

/-!
# Exact normalized centre-arm transfer

Let `P` be the two-arm relation on `L²(G)`, `D` the reciprocal centre-
fibre normalizer, and `ι(M)` the centre-block inflation of a root matrix.
This file proves the pointwise identity

`P D ι(M) (h,z) = M(a,center z) + M(b,center z)`,

where `a,b` are the two outer endpoints of the history `h`.  Consequently

`(2I + P D) ι(M)`

has the exact arm-centre-arm row `M(a,·) + 2M(center h,·) + M(b,·)`.
Reciprocal fibre sizes are treated pointwise, so this theorem is valid for
irregular roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.CenterArmTransfer

open scoped BigOperators Matrix
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterArmGeometry
open ILGTower.CenterArmRelation
open ILGTower.HighDegreeCenter
open ILGTower.LineTwoCenter

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance armTransferRootLineAdjDecidable :
    DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance armTransferLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- Matrix form of the normalized arm transfer. -/
def centerArmTransferMatrix (M : Matrix X X ℝ) :
    Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ :=
  ((2 : ℝ) • (1 : Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) +
      predicateMatrix (IsOuterCenter G) * centerNormalizer G) *
    centerInflate G M

/-- Coherent syntax for the same normalized arm transfer. -/
def centerArmTransferTerm (t : CoherentTerm) : CoherentTerm :=
  .mul
    (.add (.scalar 2 .identity)
      (.mul centerArmTerm centerNormalizerTerm))
    (centerInflateTerm t)

private theorem two_point_indicator_sum
    (M : Matrix X X ℝ) {a b c : X} (hab : a ≠ b) :
    (∑ u : X,
      (if u = a ∨ u = b then (1 : ℝ) else 0) * M u c) =
      M a c + M b c := by
  classical
  calc
    (∑ u : X,
        (if u = a ∨ u = b then (1 : ℝ) else 0) * M u c) =
        (∑ u : X, if u = a then M u c else 0) +
          ∑ u : X, if u = b then M u c else 0 := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro u _
      by_cases hua : u = a
      · subst u
        simp [hab]
      · by_cases hub : u = b <;> simp [hua, hub, hab.symm]
    _ = M a c + M b c := by
      rw [Fintype.sum_ite_eq', Fintype.sum_ite_eq']

set_option maxHeartbeats 800000 in
-- Needed for elaborating the dependent centre-fibre sum normalization.
/-- The normalized arm part contributes one copy of each outer-endpoint
root row, independently of the two centre-fibre sizes.  The extra local
elaboration budget covers the dependent centre-fibre sum normalization. -/
theorem centerArm_mul_normalizer_mul_inflate_apply
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (M : Matrix X X ℝ) (h z : LineTwoVertex G) :
    (predicateMatrix (IsOuterCenter G) * centerNormalizer G *
        centerInflate G M) h z =
      M (sourceOuterEndpoint G h) (center G z) +
        M (targetOuterEndpoint G h) (center G z) := by
  classical
  have hdegreeTwo : ∀ u : X, 2 ≤ G.degree u := fun u ↦
    le_trans (by omega) (hdegree u)
  have hsurj : Function.Surjective (center G) :=
    center_surjective_of_minDegree_two G hdegreeTwo
  let a := sourceOuterEndpoint G h
  let b := targetOuterEndpoint G h
  let c := center G z
  let f : X → ℝ := fun u ↦
    (if u = a ∨ u = b then (1 : ℝ) else 0) * M u c
  have hnormalized (q : LineTwoVertex G) :
      (centerNormalizer G * centerInflate G M) q z =
        (fiberSize (center G) (center G q) : ℝ)⁻¹ *
          M (center G q) (center G z) := by
    change
      (normalizer (center G) * inflate (center G) M) q z = _
    exact normalizer_mul_apply (center G) M q z
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  calc
    (∑ q : LineTwoVertex G,
        predicateMatrix (IsOuterCenter G) h q *
          (centerNormalizer G * centerInflate G M) q z) =
        ∑ q : LineTwoVertex G,
          predicateMatrix (IsOuterCenter G) h q *
            ((fiberSize (center G) (center G q) : ℝ)⁻¹ *
              M (center G q) (center G z)) := by
      apply Finset.sum_congr rfl
      intro q _
      rw [hnormalized q]
    _ =
        ∑ q : LineTwoVertex G,
          (fiberSize (center G) (center G q) : ℝ)⁻¹ *
            f (center G q) := by
      apply Finset.sum_congr rfl
      intro q _
      simp only [predicateMatrix, IsOuterCenter, f, a, b, c]
      by_cases houter : center G q = sourceOuterEndpoint G h ∨
          center G q = targetOuterEndpoint G h <;>
        simp [houter, mul_comm]
    _ = ∑ u : X, f u :=
      sum_normalized_pullback (center G) hsurj f
    _ = M a c + M b c :=
      two_point_indicator_sum M
        (sourceOuterEndpoint_ne_targetOuterEndpoint G h)
    _ = _ := rfl

/-- **Exact irregular arm transfer.** -/
theorem centerArmTransferMatrix_apply
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (M : Matrix X X ℝ) (h z : LineTwoVertex G) :
    centerArmTransferMatrix G M h z =
      M (sourceOuterEndpoint G h) (center G z) +
        2 * M (center G h) (center G z) +
        M (targetOuterEndpoint G h) (center G z) := by
  classical
  unfold centerArmTransferMatrix
  rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul]
  simp only [Matrix.add_apply, Matrix.smul_apply]
  rw [centerArm_mul_normalizer_mul_inflate_apply G hdegree M h z]
  simp only [centerInflate_apply]
  ring

/-- Evaluation of the coherent arm-transfer syntax is the concrete
normalized arm-transfer matrix. -/
theorem centerArmTransferTerm_matrix
    (hdegree : ∀ u : X, 5 ≤ G.degree u)
    (t : CoherentTerm) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.Adj
        (centerArmTransferTerm t) =
      centerArmTransferMatrix G
        (CoherentTerm.matrixEval G.Adj t) := by
  classical
  unfold centerArmTransferTerm centerArmTransferMatrix
  simp only [CoherentTerm.matrixEval]
  have hIdentity :
      predicateMatrix
          (fun x y : LineTwoVertex G ↦ x = y) =
        (1 : Matrix (LineTwoVertex G) (LineTwoVertex G) ℝ) :=
    CoherentTerm.matrixEval_identity_eq_one
      (adjX := G.lineGraph.lineGraph.Adj)
  rw [hIdentity]
  rw [centerArmTerm_matrix G hdegree]
  rw [centerNormalizerTerm_matrix G hdegree]
  rw [centerInflateTerm_matrix G hdegree]

end ILGTower.Algebra.CenterArmTransfer
