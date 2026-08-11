import ILGTower.Algebra.CenterArmTransfer
import ILGTower.Graph.NestedCenterBlocks
import ILGTower.WL.EvenEndpointTerms

/-!
# Actual-carrier recurrence for even endpoint rows

The coherent syntax in `EvenEndpointTerms` is independent of any graph
carrier.  Here it is evaluated on the literal dependent even levels

`G, L²(G), L⁴(G), ...`

from `NestedCenterBlocks`.  One checked application of the normalized
centre-arm transfer gives the exact pointwise recurrence for the endpoint
and alternating rows.  The only graph hypothesis is minimum degree at least
five at the level across which that one transition is made.

This file makes no shortest-path or geodesic claim.  It is the matrix-row
recurrence to which a later history-window semantics can be attached.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointRowRecurrence

open ILGTower.Algebra
open ILGTower.Algebra.CenterArmTransfer
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.Algebra.CenterTermInflation
open ILGTower.Algebra.CoherentTerm
open ILGTower.CenterArmGeometry
open ILGTower.EvenEndpointTerms
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u

local instance endpointRowVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance endpointRowAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- The concrete endpoint-state matrix on the literal `m`th even level. -/
noncomputable def endpointMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  CoherentTerm.matrixEval (evenGraph G m).Adj (state m).endpoint

/-- The concrete alternating-state matrix on the literal `m`th even level. -/
noncomputable def alternatingMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  CoherentTerm.matrixEval (evenGraph G m).Adj (state m).alternating

/-! ## Depth-zero rows -/

/-- At virtual depth zero the endpoint matrix is twice the identity. -/
@[simp]
theorem endpointMatrix_zero (G : FiniteSimpleGraph.{u}) :
    endpointMatrix G 0 =
      (2 : ℝ) • (1 : Matrix (EvenVertex G 0) (EvenVertex G 0) ℝ) := by
  classical
  unfold endpointMatrix
  rw [endpoint_zero]
  change 2 • CoherentTerm.matrixEval (evenGraph G 0).Adj .identity = _
  rw [CoherentTerm.matrixEval_identity_eq_one]

/-- At virtual depth zero the alternating matrix is the identity. -/
@[simp]
theorem alternatingMatrix_zero (G : FiniteSimpleGraph.{u}) :
    alternatingMatrix G 0 =
      (1 : Matrix (EvenVertex G 0) (EvenVertex G 0) ℝ) := by
  classical
  unfold alternatingMatrix
  rw [alternating_zero]
  exact CoherentTerm.matrixEval_identity_eq_one

/-- Pointwise endpoint row at virtual depth zero. -/
@[simp]
theorem endpointMatrix_zero_apply
    (G : FiniteSimpleGraph.{u}) (x y : EvenVertex G 0) :
    endpointMatrix G 0 x y = if x = y then 2 else 0 := by
  rw [endpointMatrix_zero]
  by_cases hxy : x = y <;>
    simp [hxy]

/-- Pointwise alternating row at virtual depth zero. -/
@[simp]
theorem alternatingMatrix_zero_apply
    (G : FiniteSimpleGraph.{u}) (x y : EvenVertex G 0) :
    alternatingMatrix G 0 x y = if x = y then 1 else 0 := by
  rw [alternatingMatrix_zero]
  simp [Matrix.one_apply]

/-! ## Exact one-step matrix recurrences -/

/-- The normalized centre-arm transfer, retyped on the actual dependent
successor carrier.  This wrapper hides only the definitional identification
`EvenVertex G (m+1) = LineTwoVertex (evenGraph G m)`. -/
noncomputable def evenArmTransferMatrix
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) :
    Matrix (EvenVertex G (m + 1)) (EvenVertex G (m + 1)) ℝ := by
  change Matrix (LineTwoVertex (evenGraph G m))
    (LineTwoVertex (evenGraph G m)) ℝ
  exact centerArmTransferMatrix (evenGraph G m) M

/-- The dependent-carrier wrapper has exactly the checked centre-arm row. -/
@[simp]
theorem evenArmTransferMatrix_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5)
    (M : Matrix (EvenVertex G m) (EvenVertex G m) ℝ)
    (h z : EvenVertex G (m + 1)) :
    evenArmTransferMatrix G m M h z =
      M (sourceOuterEndpoint (evenGraph G m) h) (evenCenterStep G m z) +
        2 * M (evenCenterStep G m h) (evenCenterStep G m z) +
        M (targetOuterEndpoint (evenGraph G m) h)
          (evenCenterStep G m z) := by
  classical
  change centerArmTransferMatrix (evenGraph G m) M h z = _
  rw [centerArmTransferMatrix_apply (evenGraph G m) hdegree]
  rfl

/-- Matrix form of one endpoint transition on the actual dependent
carriers. -/
theorem endpointMatrix_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5) :
    endpointMatrix G (m + 1) =
      evenArmTransferMatrix G m (alternatingMatrix G m) -
        stepInflate G m (endpointMatrix G m) := by
  classical
  unfold endpointMatrix alternatingMatrix
  change
    CoherentTerm.matrixEval
        (evenGraph G m).lineGraph.lineGraph.Adj
        (state (m + 1)).endpoint = _
  rw [endpoint_succ]
  simp only [CoherentTerm.matrixEval]
  rw [EvenEndpointTerms.armTransferTerm_matrix
    (evenGraph G m) hdegree (state m).alternating]
  rw [centerInflateTerm_matrix (evenGraph G m) hdegree
    (state m).endpoint]
  rw [stepInflate_eq_centerInflate]
  unfold evenArmTransferMatrix
  rfl

/-- Matrix form of one alternating-boundary transition on the actual
dependent carriers. -/
theorem alternatingMatrix_succ
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5) :
    alternatingMatrix G (m + 1) =
      endpointMatrix G (m + 1) -
        stepInflate G m (alternatingMatrix G m) := by
  classical
  unfold alternatingMatrix endpointMatrix
  change
    CoherentTerm.matrixEval
        (evenGraph G m).lineGraph.lineGraph.Adj
        (state (m + 1)).alternating = _
  rw [alternating_succ]
  simp only [CoherentTerm.matrixEval]
  rw [centerInflateTerm_matrix (evenGraph G m) hdegree
    (state m).alternating]
  rfl

/-! ## Exact pointwise row recurrences -/

/-- **Actual endpoint-row recurrence.**  The source outer history, middle
history, and target outer history contribute with coefficients `1, 2, 1`,
and the previous endpoint row at the middle history is subtracted. -/
theorem endpointMatrix_succ_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5)
    (h z : EvenVertex G (m + 1)) :
    endpointMatrix G (m + 1) h z =
      alternatingMatrix G m
          (sourceOuterEndpoint (evenGraph G m) h)
          (evenCenterStep G m z) +
        2 * alternatingMatrix G m
          (evenCenterStep G m h) (evenCenterStep G m z) +
        alternatingMatrix G m
          (targetOuterEndpoint (evenGraph G m) h)
          (evenCenterStep G m z) -
        endpointMatrix G m
          (evenCenterStep G m h) (evenCenterStep G m z) := by
  classical
  rw [endpointMatrix_succ G m hdegree]
  simp only [Matrix.sub_apply, stepInflate_apply]
  rw [evenArmTransferMatrix_apply G m hdegree]

/-- **Actual alternating-row recurrence.**  The new alternating row is the
new endpoint row minus the previous alternating row inflated through the
middle centre history. -/
theorem alternatingMatrix_succ_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (hdegree : EvenMinDegreeAtLeast G m 5)
    (h z : EvenVertex G (m + 1)) :
    alternatingMatrix G (m + 1) h z =
      endpointMatrix G (m + 1) h z -
        alternatingMatrix G m
          (evenCenterStep G m h) (evenCenterStep G m z) := by
  rw [alternatingMatrix_succ G m hdegree]
  rfl

end ILGTower.EvenEndpointRowRecurrence
