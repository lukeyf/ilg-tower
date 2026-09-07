import ILGTower.Algebra.OddAnchorRow
import ILGTower.Graph.OddAnchorInternalClasses

/-!
# Exact four-parent odd endpoint row on the fourth line graph

The already normalized third-line row is constant on the two parent classes
of each actual source/target internal history.  Its unsigned-incidence lift
therefore contributes four copies of the same value.  Restriction to the
actual internal domains and division by four gives the original
edge-incidence-times-root-matrix value, with the target indexed by the full
canonical root anchor.  The identity holds for arbitrary root matrices and
does not assume uniform fibre sizes or nonempty classes.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.OddAnchorInternalRow

open ILGProof.BackwardTransfer
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.InternalClassLift
open ILGTower.Algebra.IntersectionNormalizedIncidence
open ILGTower.Algebra.OddAnchorRow
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter
open ILGTower.InternalTagCanonicalAnchor
open ILGTower.OddAnchorInternalClasses

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance internalRowLineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _
local instance internalRowLineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj := Classical.decRel _
local instance internalRowLineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance internalRowPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- Actual source internal histories, lying outside the padded domain at
both third-line parents. -/
def InternalSource (t : LineFourVertex G) : Prop :=
  Internal G.lineGraph.lineGraph.lineGraph
    (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) t

/-- Actual target internal histories, the internal padded-root tags. -/
def InternalTarget (t : LineFourVertex G) : Prop :=
  Internal G.lineGraph.lineGraph.lineGraph (IsPadded G) (paddedRoot G) t

/-- Root-edge label of a source internal history. -/
def sourceClass (t : LineFourVertex G) : G.edgeSet :=
  internalClass G.lineGraph.lineGraph.lineGraph (center G.lineGraph) t

/-- The normalized third-line row on one outside-padded/padded rectangle. -/
theorem paddedRow_apply_of_outside_of_padded
    (M : Matrix X X ℝ) (eta zeta : LineThreeVertex G)
    (hOutside : ¬IsPadded G eta) (hPadded : IsPadded G zeta) :
    paddedRow G M eta zeta =
      ((unsignedIncidenceMatrix G).transpose * M)
        (center G.lineGraph eta) (paddedRoot G zeta) := by
  simp only [paddedRow, rowLift, if_pos hPadded, rootSumRow, Matrix.mul_apply,
    rootIncidenceRow, if_pos hOutside, Matrix.transpose_apply]

/-- Every one of the four actual parent pairs has the same value.  The
target index is the full canonical root label, by geometric containment. -/
theorem paddedRow_constant_on_internal_parents
    (M : Matrix X X ℝ) (t s : LineFourVertex G)
    (ht : InternalSource G t) (hs : InternalTarget G s) :
    ∀ eta ∈ t.1, ∀ zeta ∈ s.1,
      paddedRow G M eta zeta =
        ((unsignedIncidenceMatrix G).transpose * M)
          (sourceClass G t) (canonicalRoot G s) := by
  have hAtT := internalAt_internalClass G.lineGraph.lineGraph.lineGraph
    (fun eta ↦ ¬IsPadded G eta) (center G.lineGraph) t ht
  have hAtS := internalAt_internalClass G.lineGraph.lineGraph.lineGraph
    (IsPadded G) (paddedRoot G) s hs
  intro eta hEta zeta hZeta
  rw [paddedRow_apply_of_outside_of_padded G M eta zeta
    (hAtT eta hEta).1 (hAtS zeta hZeta).1]
  rw [(hAtT eta hEta).2, (hAtS zeta hZeta).2,
    targetInternalClass_eq_canonicalRoot G s hs]
  rfl

/-- Source-domain selector on the literal fourth-line graph. -/
def internalSourceSelector : Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  Matrix.diagonal fun t ↦ if InternalSource G t then 1 else 0

/-- Target-domain selector on the same literal fourth-line graph. -/
def internalTargetSelector : Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  Matrix.diagonal fun s ↦ if InternalTarget G s then 1 else 0

/-- The actual restricted four-parent lift of the normalized third-line row. -/
def internalRow (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  (4 : ℝ)⁻¹ • (internalSourceSelector G *
    forwardIncidenceLift G.lineGraph.lineGraph.lineGraph (paddedRow G M) *
      internalTargetSelector G)

/-- Global exact fourth-line odd-row semantics, including zero entries
outside either selected domain. -/
theorem internalRow_apply (M : Matrix X X ℝ) (t s : LineFourVertex G) :
    internalRow G M t s =
      if InternalSource G t ∧ InternalTarget G s then
        ((unsignedIncidenceMatrix G).transpose * M)
          (sourceClass G t) (canonicalRoot G s)
      else 0 := by
  unfold internalRow internalSourceSelector internalTargetSelector
  simp only [Matrix.smul_apply, smul_eq_mul, Matrix.diagonal_mul, Matrix.mul_diagonal]
  by_cases ht : InternalSource G t
  · by_cases hs : InternalTarget G s
    · simp only [if_pos ht, if_pos hs, one_mul, mul_one,
        if_pos (show InternalSource G t ∧ InternalTarget G s from ⟨ht, hs⟩)]
      exact quarter_forward_apply_of_constant G.lineGraph.lineGraph.lineGraph
        (paddedRow G M) t s _ (paddedRow_constant_on_internal_parents G M t s ht hs)
    · simp [hs]
  · simp [ht]

end ILGTower.Algebra.OddAnchorInternalRow
