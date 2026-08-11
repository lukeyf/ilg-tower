import ILGProof.BackwardTransfer.RootDistanceCompression
import ILGProof.BackwardTransfer.StableLineSelectors

/-!
# Transported unique-far-endpoint carrier selectors

This module packages the line-algebra selector used by the distance
induction.  The selector intersects two stable conditions without assuming
Hadamard closure of the recovered root algebra: the exact-`d - 2`
compression is nonzero and the at-least-`d` compression is exactly one.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Matrix
open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The two Boolean coordinates whose joint level one is the left carrier
selector.  `false` records nonzero near compression and `true` records
far-compression value one. -/
def leftCarrierCoordinate
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    Bool → (leftFrame G H Ctxt).lineAlgebra
  | false =>
      StableLineSelector.nonzero (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
        (leftCompression G H Ctxt none none near)
  | true =>
      StableLineSelector.level (LinePartitionG G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
        (leftCompression G H Ctxt none none far) 1

/-- The matching two carrier coordinates on the right root. -/
def rightCarrierCoordinate
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure) :
    Bool → (rightFrame G H Ctxt).lineAlgebra
  | false =>
      StableLineSelector.nonzero (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        (rightCompression G H Ctxt none none near)
  | true =>
      StableLineSelector.level (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        (rightCompression G H Ctxt none none far) 1

/-- The transported stable line relation union selecting left carriers. -/
def leftCarrierSelector
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    (leftFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (leftCarrierCoordinate G H Ctxt near far) (fun _ : Bool => 1)

/-- The matching stable line relation union on the right root. -/
def rightCarrierSelector
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure) :
    (rightFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
    (rightCarrierCoordinate G H Ctxt near far) (fun _ : Bool => 1)

/-- Each Boolean carrier coordinate commutes with the concrete line
equivalence. -/
theorem lineEquiv_leftCarrierCoordinate
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) (b : Bool) :
    lineEquiv G H Ctxt (leftCarrierCoordinate G H Ctxt near far b) =
      rightCarrierCoordinate G H Ctxt (Omega G H Ctxt near)
        (Omega G H Ctxt far) b := by
  cases b
  · simp only [leftCarrierCoordinate, rightCarrierCoordinate]
    rw [lineEquiv_nonzero, lineEquiv_leftCompression]
  · simp only [leftCarrierCoordinate, rightCarrierCoordinate]
    rw [lineEquiv_level, lineEquiv_leftCompression]

/-- The line equivalence transports the full unique-far carrier selector. -/
theorem lineEquiv_leftCarrierSelector
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure) :
    lineEquiv G H Ctxt (leftCarrierSelector G H Ctxt near far) =
      rightCarrierSelector G H Ctxt (Omega G H Ctxt near)
        (Omega G H Ctxt far) := by
  rw [leftCarrierSelector, lineEquiv_joint, rightCarrierSelector]
  congr 1
  funext b
  exact lineEquiv_leftCarrierCoordinate G H Ctxt near far b

/-- Entrywise meaning of the nonzero-support coordinate. -/
theorem leftCarrierCoordinate_false_apply
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure)
    (edge other : G.edgeSet) :
    (leftCarrierCoordinate G H Ctxt near far false :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if (leftCompression G H Ctxt none none near :
          Matrix G.edgeSet G.edgeSet Real) edge other ≠ 0
      then 1 else 0 := by
  rw [leftCarrierCoordinate, StableLineSelector.nonzero_coe]
  simp only [
    ILGProof.PairRefinement.StablePairPartition.predicateMatrix]
  by_cases h :
      (leftCompression G H Ctxt none none near :
        Matrix G.edgeSet G.edgeSet Real) edge other ≠ 0
  · rw [if_pos h, if_pos h]
  · rw [if_neg h, if_neg h]

/-- Entrywise meaning of the value-one far coordinate. -/
theorem leftCarrierCoordinate_true_apply
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure)
    (edge other : G.edgeSet) :
    (leftCarrierCoordinate G H Ctxt near far true :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if (leftCompression G H Ctxt none none far :
          Matrix G.edgeSet G.edgeSet Real) edge other = 1
      then 1 else 0 := by
  rw [leftCarrierCoordinate, StableLineSelector.level_coe]
  rfl

/-- Entrywise meaning of the abstract carrier selector. -/
theorem leftCarrierSelector_apply
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure)
    (edge other : G.edgeSet) :
    (leftCarrierSelector G H Ctxt near far :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if (leftCompression G H Ctxt none none near :
            Matrix G.edgeSet G.edgeSet Real) edge other ≠ 0 ∧
          (leftCompression G H Ctxt none none far :
            Matrix G.edgeSet G.edgeSet Real) edge other = 1
      then 1 else 0 := by
  rw [leftCarrierSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  have hcoordinates :
      (∀ b : Bool,
          (leftCarrierCoordinate G H Ctxt near far b :
            Matrix G.edgeSet G.edgeSet Real) edge other = 1) ↔
        (leftCompression G H Ctxt none none near :
            Matrix G.edgeSet G.edgeSet Real) edge other ≠ 0 ∧
          (leftCompression G H Ctxt none none far :
            Matrix G.edgeSet G.edgeSet Real) edge other = 1 := by
    constructor
    · intro h
      have hfalse := h false
      have htrue := h true
      rw [leftCarrierCoordinate_false_apply] at hfalse
      rw [leftCarrierCoordinate_true_apply] at htrue
      constructor
      · by_contra hzero
        simp [hzero] at hfalse
      · by_contra hne
        rw [if_neg hne] at htrue
        norm_num at htrue
    · rintro ⟨hnear, hfar⟩ b
      cases b
      · rw [leftCarrierCoordinate_false_apply, if_pos hnear]
      · rw [leftCarrierCoordinate_true_apply, if_pos hfar]
  by_cases h : ∀ b : Bool,
      (leftCarrierCoordinate G H Ctxt near far b :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1
  · rw [if_pos h, if_pos (hcoordinates.mp h)]
  · rw [if_neg h, if_neg]
    intro hp
    exact h (hcoordinates.mpr hp)

/-- With exact root-distance inputs, the abstract selector has precisely the
clean carrier condition used by the geometry lemma. -/
theorem leftCarrierSelector_distance_apply
    (d : Nat)
    (near far : (leftFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).leftClosure)
    (hnear : (near : Matrix X X Real) = rootDistanceMatrix G (d - 2))
    (hfar : (far : Matrix X X Real) = rootDistanceAtLeastMatrix G d)
    (edge other : G.edgeSet) :
    (leftCarrierSelector G H Ctxt near far :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if endpointDistanceCount G edge other (d - 2) ≠ 0 ∧
          endpointDistanceAtLeastCount G edge other d = 1
      then 1 else 0 := by
  rw [leftCarrierSelector_apply]
  have hnearCompression :
      (leftCompression G H Ctxt none none near :
          Matrix G.edgeSet G.edgeSet Real) edge other =
        (endpointDistanceCount G edge other (d - 2) : Real) := by
    change (Matrix.transpose (unsignedIncidenceMatrix G) *
        (near : Matrix X X Real) * unsignedIncidenceMatrix G) edge other = _
    rw [hnear]
    exact rootDistanceMatrix_compression_apply G (d - 2) edge other
  have hfarCompression :
      (leftCompression G H Ctxt none none far :
          Matrix G.edgeSet G.edgeSet Real) edge other =
        (endpointDistanceAtLeastCount G edge other d : Real) := by
    change (Matrix.transpose (unsignedIncidenceMatrix G) *
        (far : Matrix X X Real) * unsignedIncidenceMatrix G) edge other = _
    rw [hfar]
    exact rootDistanceAtLeastMatrix_compression_apply G d edge other
  simp only [hnearCompression, hfarCompression]
  norm_cast

/-- Right-root entrywise meaning of the nonzero-support coordinate. -/
theorem rightCarrierCoordinate_false_apply
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure)
    (edge other : H.edgeSet) :
    (rightCarrierCoordinate G H Ctxt near far false :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if (rightCompression G H Ctxt none none near :
          Matrix H.edgeSet H.edgeSet Real) edge other ≠ 0
      then 1 else 0 := by
  rw [rightCarrierCoordinate, StableLineSelector.nonzero_coe]
  simp only [
    ILGProof.PairRefinement.StablePairPartition.predicateMatrix]
  by_cases h :
      (rightCompression G H Ctxt none none near :
        Matrix H.edgeSet H.edgeSet Real) edge other ≠ 0
  · rw [if_pos h, if_pos h]
  · rw [if_neg h, if_neg h]

/-- Right-root entrywise meaning of the value-one far coordinate. -/
theorem rightCarrierCoordinate_true_apply
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure)
    (edge other : H.edgeSet) :
    (rightCarrierCoordinate G H Ctxt near far true :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if (rightCompression G H Ctxt none none far :
          Matrix H.edgeSet H.edgeSet Real) edge other = 1
      then 1 else 0 := by
  rw [rightCarrierCoordinate, StableLineSelector.level_coe]
  rfl

/-- Entrywise meaning of the abstract carrier selector on the right root. -/
theorem rightCarrierSelector_apply
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure)
    (edge other : H.edgeSet) :
    (rightCarrierSelector G H Ctxt near far :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if (rightCompression G H Ctxt none none near :
            Matrix H.edgeSet H.edgeSet Real) edge other ≠ 0 ∧
          (rightCompression G H Ctxt none none far :
            Matrix H.edgeSet H.edgeSet Real) edge other = 1
      then 1 else 0 := by
  rw [rightCarrierSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  have hcoordinates :
      (∀ b : Bool,
          (rightCarrierCoordinate G H Ctxt near far b :
            Matrix H.edgeSet H.edgeSet Real) edge other = 1) ↔
        (rightCompression G H Ctxt none none near :
            Matrix H.edgeSet H.edgeSet Real) edge other ≠ 0 ∧
          (rightCompression G H Ctxt none none far :
            Matrix H.edgeSet H.edgeSet Real) edge other = 1 := by
    constructor
    · intro h
      have hfalse := h false
      have htrue := h true
      rw [rightCarrierCoordinate_false_apply] at hfalse
      rw [rightCarrierCoordinate_true_apply] at htrue
      constructor
      · by_contra hzero
        simp [hzero] at hfalse
      · by_contra hne
        rw [if_neg hne] at htrue
        norm_num at htrue
    · rintro ⟨hnear, hfar⟩ b
      cases b
      · rw [rightCarrierCoordinate_false_apply, if_pos hnear]
      · rw [rightCarrierCoordinate_true_apply, if_pos hfar]
  by_cases h : ∀ b : Bool,
      (rightCarrierCoordinate G H Ctxt near far b :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1
  · rw [if_pos h, if_pos (hcoordinates.mp h)]
  · rw [if_neg h, if_neg]
    intro hp
    exact h (hcoordinates.mpr hp)

/-- With exact right root-distance inputs, the right selector has the same
clean carrier-count meaning. -/
theorem rightCarrierSelector_distance_apply
    (d : Nat)
    (near far : (rightFrame G H Ctxt).rootAlgebra
      (transportHypothesis G H Ctxt).rightClosure)
    (hnear : (near : Matrix Y Y Real) = rootDistanceMatrix H (d - 2))
    (hfar : (far : Matrix Y Y Real) = rootDistanceAtLeastMatrix H d)
    (edge other : H.edgeSet) :
    (rightCarrierSelector G H Ctxt near far :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if endpointDistanceCount H edge other (d - 2) ≠ 0 ∧
          endpointDistanceAtLeastCount H edge other d = 1
      then 1 else 0 := by
  rw [rightCarrierSelector_apply]
  have hnearCompression :
      (rightCompression G H Ctxt none none near :
          Matrix H.edgeSet H.edgeSet Real) edge other =
        (endpointDistanceCount H edge other (d - 2) : Real) := by
    change (Matrix.transpose (unsignedIncidenceMatrix H) *
        (near : Matrix Y Y Real) * unsignedIncidenceMatrix H) edge other = _
    rw [hnear]
    exact rootDistanceMatrix_compression_apply H (d - 2) edge other
  have hfarCompression :
      (rightCompression G H Ctxt none none far :
          Matrix H.edgeSet H.edgeSet Real) edge other =
        (endpointDistanceAtLeastCount H edge other d : Real) := by
    change (Matrix.transpose (unsignedIncidenceMatrix H) *
        (far : Matrix Y Y Real) * unsignedIncidenceMatrix H) edge other = _
    rw [hfar]
    exact rootDistanceAtLeastMatrix_compression_apply H d edge other
  simp only [hnearCompression, hfarCompression]
  norm_cast

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
