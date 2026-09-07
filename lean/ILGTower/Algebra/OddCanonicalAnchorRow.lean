import ILGTower.Algebra.OddAnchorInternalRow

/-!
# The normalized odd row on the full canonical fourth-line anchor

The internal fourth-line row initially has columns only on the actual
internal padded-root classes.  Their labels agree with the full canonical
root blocks and every root has a nonempty internal class.  The intrinsic
partial normalizer therefore extends the row to every vertex of each full
canonical block, separately cancelling each internal class size.

This proves the exact ambient matrix used by the final odd-row compiler.
The expression explicitly inserts the internal target selector before the
full canonical parabolic, matching the supported rectangular-normalization
theorem.  No coverage condition is needed on the final ambient target.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OddCanonicalAnchorRow

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.OddAnchorInternalRow
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.FourStepTagGeometry
open ILGTower.InternalTagCanonicalAnchor
open ILGTower.OddAnchorInternalClasses
open ILGTower.NestedCenterBlocks

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance canonicalRowLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _
local instance canonicalRowLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance canonicalRowLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance canonicalRowPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The full canonical two-successive-centre parabolic. -/
def fullCanonicalParabolic : Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  predicateMatrix fun t s ↦ canonicalRoot G t = canonicalRoot G s

/-- Root-indexed row before its target labels are inflated. -/
def internalRootSumRow (M : Matrix X X ℝ) : Matrix (LineFourVertex G) X ℝ :=
  fun t u ↦ if InternalSource G t then
    ((unsignedIncidenceMatrix G).transpose * M) (sourceClass G t) u else 0

/-- The actual internal row is a supported rectangular inflation through
the target's full canonical root labels. -/
theorem internalRow_eq_rowLift (M : Matrix X X ℝ) :
    internalRow G M =
      rowLift (InternalTarget G) (canonicalRoot G) (internalRootSumRow G M) := by
  ext t s
  rw [internalRow_apply]
  by_cases ht : InternalSource G t <;> by_cases hs : InternalTarget G s <;>
    simp [rowLift, internalRootSumRow, ht, hs]

/-- Every canonical root label has a selected internal representative. -/
theorem internalTarget_covers_canonicalRoot
    (hDegree : ∀ x, 5 ≤ G.degree x) :
    ∀ u, ∃ s : LineFourVertex G, InternalTarget G s ∧ canonicalRoot G s = u := by
  intro u
  obtain ⟨s, hs, _hClass, hRoot⟩ := targetInternalClass_covers_roots G hDegree u
  exact ⟨s, hs, hRoot⟩

/-- Restriction of the full canonical parabolic is precisely the supported
target lift of root equality. -/
theorem internalTargetSelector_mul_fullCanonicalParabolic :
    internalTargetSelector G * fullCanonicalParabolic G =
      Matrix.of (fun s z ↦ if InternalTarget G s then
        (1 : Matrix X X ℝ) (canonicalRoot G s) (canonicalRoot G z) else 0) := by
  ext s z
  by_cases hs : InternalTarget G s <;>
    simp [internalTargetSelector, fullCanonicalParabolic, Matrix.diagonal_mul,
      predicateMatrix, Matrix.one_apply, hs]

/-- The literal normalized extension from internal target classes to all
canonical target blocks. -/
def canonicalRow (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  internalRow G M * partialNormalizer (InternalTarget G) (canonicalRoot G) *
    (internalTargetSelector G * fullCanonicalParabolic G)

/-- Intrinsic normalization gives the complete canonical block row; the
final target carrier has no additional coverage premise. -/
theorem canonicalRow_eq_matrixOf
    (hDegree : ∀ x, 5 ≤ G.degree x) (M : Matrix X X ℝ) :
    canonicalRow G M = Matrix.of
      (fun t z ↦ internalRootSumRow G M t (canonicalRoot G z)) := by
  unfold canonicalRow
  rw [internalRow_eq_rowLift, internalTargetSelector_mul_fullCanonicalParabolic]
  have h := rowLift_mul_normalizer_mul_targetLift
    (InternalTarget G) (canonicalRoot G) (canonicalRoot G)
      (internalTarget_covers_canonicalRoot G hDegree)
      (internalRootSumRow G M) (1 : Matrix X X ℝ)
  simpa only [Matrix.mul_one] using h

/-- Exact ambient odd-row entries on the common full canonical anchor. -/
theorem canonicalRow_apply
    (hDegree : ∀ x, 5 ≤ G.degree x) (M : Matrix X X ℝ)
    (t z : LineFourVertex G) :
    canonicalRow G M t z =
      if InternalSource G t then
        ((unsignedIncidenceMatrix G).transpose * M)
          (sourceClass G t) (canonicalRoot G z)
      else 0 := by
  rw [canonicalRow_eq_matrixOf G hDegree M]
  rfl

local instance canonicalRowPackagedVertexDecidableEq (K : FiniteSimpleGraph) :
    DecidableEq K.Vertex := Classical.decEq _
local instance canonicalRowPackagedAdjDecidable (K : FiniteSimpleGraph) :
    DecidableRel K.graph.Adj := Classical.decRel _

/-- The full anchor is exactly the canonical root parabolic already supplied
by the coherent two-step inflation recurrence. -/
theorem fullCanonicalParabolic_eq_sameRootParabolic (K : FiniteSimpleGraph.{u}) :
    fullCanonicalParabolic K.graph = sameRootParabolic K 2 := by
  ext t s
  rfl

end ILGTower.Algebra.OddCanonicalAnchorRow
