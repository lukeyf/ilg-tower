import ILGProof.BackwardTransfer.EqualFiberDistanceOne
import ILGProof.BackwardTransfer.RootProfileCellTransport
import ILGProof.BackwardTransfer.UnequalFiberDistanceOne

/-!
# Complete distance-one root-profile cells

The equal- and unequal-endpoint constructions are fiberwise.  This module
joins them over all diagonal line-graph fibers.  Every root edge belongs to
exactly one such fiber, so the resulting sum is the complete ordered
distance-one profile cell.  The construction and the partition use the same
fiber labels on both roots, hence the sum is transported exactly by `Omega`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The exact portion of a left distance-one profile cell carried by one
diagonal line-graph fiber. -/
def leftDistanceOneFiberCellMatrix
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix X X Real :=
  fun x y =>
    if hadj : G.Adj x y then
      if (⟨s(x, y), hadj⟩ : G.edgeSet) ∈
            edgeFiber G (LinePartitionG G H) fiber ∧
          leftRootPairProfile G H Ctxt x y = lambda
        then 1 else 0
    else 0

/-- The corresponding portion on the right root, indexed by the transported
left fiber label. -/
def rightDistanceOneFiberCellMatrix
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix Y Y Real :=
  fun x y =>
    if hadj : H.Adj x y then
      if (⟨s(x, y), hadj⟩ : H.edgeSet) ∈
            edgeFiber H (LinePartitionH G H)
              ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber) ∧
          rightRootPairProfile G H Ctxt x y = lambda
        then 1 else 0
    else 0

/-- Select the already-constructed equal- or unequal-endpoint cell according
to the recovered endpoint pair of the line fiber. -/
def leftDistanceOneFiberCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  if hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
    leftEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda
  else
    leftUnequalFiberOrderedEdgeCell G H Ctxt ⟨fiber, hdiag⟩ lambda

/-- The matching right-root cell selected by the same dichotomy. -/
def rightDistanceOneFiberCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : RightRootAlgebra G H Ctxt :=
  if hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag then
    rightEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda
  else
    rightUnequalFiberOrderedEdgeCell G H Ctxt ⟨fiber, hdiag⟩ lambda

theorem leftDistanceOneFiberCellElement_coe
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftDistanceOneFiberCellElement G H Ctxt fiber lambda :
        Matrix X X Real) =
      leftDistanceOneFiberCellMatrix G H Ctxt fiber lambda := by
  by_cases hdiag :
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag
  · simp only [leftDistanceOneFiberCellElement, dif_pos hdiag]
    rfl
  · simp only [leftDistanceOneFiberCellElement, dif_neg hdiag]
    exact leftUnequalFiberOrderedEdgeCell_coe_eq_profileCell
      G H Ctxt ⟨fiber, hdiag⟩ lambda

theorem rightDistanceOneFiberCellElement_coe
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightDistanceOneFiberCellElement G H Ctxt fiber lambda :
        Matrix Y Y Real) =
      rightDistanceOneFiberCellMatrix G H Ctxt fiber lambda := by
  by_cases hdiag :
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag
  · simp only [rightDistanceOneFiberCellElement, dif_pos hdiag]
    rfl
  · simp only [rightDistanceOneFiberCellElement, dif_neg hdiag]
    exact rightUnequalFiberOrderedEdgeCell_coe_eq_profileCell
      G H Ctxt ⟨fiber, hdiag⟩ lambda

/-- Each fiberwise distance-one cell is transported exactly. -/
theorem Omega_leftDistanceOneFiberCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) :
    Omega G H Ctxt (leftDistanceOneFiberCellElement G H Ctxt fiber lambda) =
      rightDistanceOneFiberCellElement G H Ctxt fiber lambda := by
  by_cases hdiag :
      (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag
  · simp only [leftDistanceOneFiberCellElement,
      rightDistanceOneFiberCellElement, dif_pos hdiag]
    exact Omega_leftEqualFiberProfileCellElement
      G H Ctxt fiber hdiag lambda
  · simp only [leftDistanceOneFiberCellElement,
      rightDistanceOneFiberCellElement, dif_neg hdiag]
    exact Omega_leftUnequalFiberOrderedEdgeCell
      G H Ctxt ⟨fiber, hdiag⟩ lambda

/-- Sum the fiberwise constructions over all left diagonal line fibers. -/
def leftDistanceOneProfileCellElement
    (lambda : ConcreteRootProfile G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ∑ fiber : FiberColor (LinePartitionG G H),
    leftDistanceOneFiberCellElement G H Ctxt fiber lambda

/-- The corresponding sum on the right. -/
def rightDistanceOneProfileCellElement
    (lambda : ConcreteRootProfile G H Ctxt) : RightRootAlgebra G H Ctxt :=
  ∑ fiber : FiberColor (LinePartitionG G H),
    rightDistanceOneFiberCellElement G H Ctxt fiber lambda

theorem Omega_leftDistanceOneProfileCellElement
    (lambda : ConcreteRootProfile G H Ctxt) :
    Omega G H Ctxt (leftDistanceOneProfileCellElement G H Ctxt lambda) =
      rightDistanceOneProfileCellElement G H Ctxt lambda := by
  simp only [leftDistanceOneProfileCellElement,
    rightDistanceOneProfileCellElement, map_sum,
    Omega_leftDistanceOneFiberCellElement]

/-- The left fiber partition sums to the literal complete distance-one
profile cell. -/
theorem sum_leftDistanceOneFiberCellMatrix_eq_profileCell
    (lambda : ConcreteRootProfile G H Ctxt) :
    (∑ fiber : FiberColor (LinePartitionG G H),
        leftDistanceOneFiberCellMatrix G H Ctxt fiber lambda) =
      leftRootProfileCellMatrix G H Ctxt 1 lambda := by
  classical
  let P := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  ext x y
  simp only [Matrix.sum_apply]
  by_cases hadj : G.Adj x y
  · let edgeXY : G.edgeSet := ⟨s(x, y), hadj⟩
    let fiberXY : FiberColor P :=
      P.diagonalFiberColor B.equalityCompatibleP edgeXY
    rw [Finset.sum_eq_single fiberXY]
    · simp only [leftDistanceOneFiberCellMatrix, dif_pos hadj]
      have hedge : edgeXY ∈ edgeFiber G P fiberXY :=
        (mem_edgeFiber_iff_diagonalFiberColor G P
          B.equalityCompatibleP fiberXY edgeXY).2 rfl
      have hedge' :
          ⟨s(x, y), hadj⟩ ∈ edgeFiber G (LinePartitionG G H) fiberXY := by
        exact hedge
      have hdist : G.dist x y = 1 := G.dist_eq_one_iff_adj.mpr hadj
      by_cases hprofile : leftRootPairProfile G H Ctxt x y = lambda
      · rw [if_pos ⟨hedge', hprofile⟩]
        simp [leftRootProfileCellMatrix, hdist, hprofile]
      · rw [if_neg]
        · simp [leftRootProfileCellMatrix, hdist, hprofile]
        · exact fun hcell => hprofile hcell.2
    · intro fiber _ hne
      simp only [leftDistanceOneFiberCellMatrix, dif_pos hadj]
      rw [if_neg]
      intro hcell
      have heq : fiberXY = fiber :=
        (mem_edgeFiber_iff_diagonalFiberColor G P
          B.equalityCompatibleP fiber edgeXY).1 hcell.1
      exact hne heq.symm
    · simp
  · have hdist : G.dist x y ≠ 1 := by
      intro h
      exact hadj (G.dist_eq_one_iff_adj.mp h)
    simp [leftDistanceOneFiberCellMatrix, leftRootProfileCellMatrix,
      hadj, hdist]

/-- The transported right fiber partition is likewise the literal complete
distance-one profile cell. -/
theorem sum_rightDistanceOneFiberCellMatrix_eq_profileCell
    (lambda : ConcreteRootProfile G H Ctxt) :
    (∑ fiber : FiberColor (LinePartitionG G H),
        rightDistanceOneFiberCellMatrix G H Ctxt fiber lambda) =
      rightRootProfileCellMatrix G H Ctxt 1 lambda := by
  classical
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  ext x y
  simp only [Matrix.sum_apply]
  by_cases hadj : H.Adj x y
  · let edgeXY : H.edgeSet := ⟨s(x, y), hadj⟩
    let rightFiberXY : FiberColor Q :=
      Q.diagonalFiberColor B.equalityCompatibleQ edgeXY
    let fiberXY : FiberColor P := B.fiberColorEquiv.symm rightFiberXY
    rw [Finset.sum_eq_single fiberXY]
    · simp only [rightDistanceOneFiberCellMatrix, dif_pos hadj]
      have hedge : edgeXY ∈
          edgeFiber H Q (B.fiberColorEquiv fiberXY) := by
        apply (mem_edgeFiber_iff_diagonalFiberColor H Q
          B.equalityCompatibleQ (B.fiberColorEquiv fiberXY) edgeXY).2
        exact (B.fiberColorEquiv.apply_symm_apply rightFiberXY).symm
      have hedge' :
          ⟨s(x, y), hadj⟩ ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
              fiberXY) := by
        exact hedge
      have hdist : H.dist x y = 1 := H.dist_eq_one_iff_adj.mpr hadj
      by_cases hprofile : rightRootPairProfile G H Ctxt x y = lambda
      · rw [if_pos ⟨hedge', hprofile⟩]
        simp [rightRootProfileCellMatrix, hdist, hprofile]
      · rw [if_neg]
        · simp [rightRootProfileCellMatrix, hdist, hprofile]
        · exact fun hcell => hprofile hcell.2
    · intro fiber _ hne
      simp only [rightDistanceOneFiberCellMatrix, dif_pos hadj]
      rw [if_neg]
      intro hcell
      have heqRight : rightFiberXY = B.fiberColorEquiv fiber :=
        (mem_edgeFiber_iff_diagonalFiberColor H Q
          B.equalityCompatibleQ (B.fiberColorEquiv fiber) edgeXY).1 hcell.1
      have heq : fiberXY = fiber := by
        apply B.fiberColorEquiv.injective
        simpa only [fiberXY, B.fiberColorEquiv.apply_symm_apply] using heqRight
      exact hne heq.symm
    · simp
  · have hdist : H.dist x y ≠ 1 := by
      intro h
      exact hadj (H.dist_eq_one_iff_adj.mp h)
    simp [rightDistanceOneFiberCellMatrix, rightRootProfileCellMatrix,
      hadj, hdist]

theorem leftDistanceOneProfileCellElement_coe
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftDistanceOneProfileCellElement G H Ctxt lambda : Matrix X X Real) =
      leftRootProfileCellMatrix G H Ctxt 1 lambda := by
  rw [show (leftDistanceOneProfileCellElement G H Ctxt lambda :
      Matrix X X Real) =
      ∑ fiber : FiberColor (LinePartitionG G H),
        (leftDistanceOneFiberCellElement G H Ctxt fiber lambda :
          Matrix X X Real) by simp [leftDistanceOneProfileCellElement]]
  simp_rw [leftDistanceOneFiberCellElement_coe]
  exact sum_leftDistanceOneFiberCellMatrix_eq_profileCell G H Ctxt lambda

theorem rightDistanceOneProfileCellElement_coe
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightDistanceOneProfileCellElement G H Ctxt lambda : Matrix Y Y Real) =
      rightRootProfileCellMatrix G H Ctxt 1 lambda := by
  rw [show (rightDistanceOneProfileCellElement G H Ctxt lambda :
      Matrix Y Y Real) =
      ∑ fiber : FiberColor (LinePartitionG G H),
        (rightDistanceOneFiberCellElement G H Ctxt fiber lambda :
          Matrix Y Y Real) by simp [rightDistanceOneProfileCellElement]]
  simp_rw [rightDistanceOneFiberCellElement_coe]
  exact sum_rightDistanceOneFiberCellMatrix_eq_profileCell G H Ctxt lambda

/-- Complete distance-one profile cells are transported.  This closes the
base case needed by the far-endpoint distance induction. -/
theorem rootProfileCellTransported_one
    (lambda : ConcreteRootProfile G H Ctxt) :
    RootProfileCellTransported G H Ctxt 1 lambda := by
  refine ⟨leftDistanceOneProfileCellElement G H Ctxt lambda,
    leftDistanceOneProfileCellElement_coe G H Ctxt lambda, ?_⟩
  rw [Omega_leftDistanceOneProfileCellElement,
    rightDistanceOneProfileCellElement_coe]

/-- Distances zero and one supply the below-two induction hypothesis. -/
theorem rootProfileCellsTransportedBelow_two :
    RootProfileCellsTransportedBelow G H Ctxt 2 := by
  intro s hs lambda
  interval_cases s
  · exact rootProfileCellTransported_zero G H Ctxt lambda
  · exact rootProfileCellTransported_one G H Ctxt lambda

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
