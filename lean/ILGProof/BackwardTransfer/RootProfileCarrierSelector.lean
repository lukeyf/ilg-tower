import ILGProof.BackwardTransfer.RootProfileResidualReadout

/-!
# Complete-profile selectors on distance carriers

The carrier coordinate `none` enforces the unique-far carrier relation.  A
coordinate `some i` reads the residual value of canonical root atom `i` at
that far pair.  Their stable joint level set therefore selects exactly the
carriers whose far endpoint has one prescribed complete root profile.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Left carrier and residual-profile coordinates in one finite family. -/
def leftProfileCarrierCoordinate
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (leftFrame G H Ctxt).lineAlgebra
  | none => leftDistanceCarrierSelector G H Ctxt d hbelow
  | some i => leftResidualAtomCompression G H Ctxt d hbelow i

/-- Matching right carrier/profile coordinate family. -/
def rightProfileCarrierCoordinate
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (rightFrame G H Ctxt).lineAlgebra
  | none => rightDistanceCarrierSelector G H Ctxt d hbelow
  | some i => rightResidualAtomCompression G H Ctxt d hbelow i

/-- Joint target: carrier value one and canonical profile `lambda`. -/
def profileCarrierTarget
    (lambda : ConcreteRootProfile G H Ctxt) :
    Option (ConcreteRootAtomIndex G H Ctxt) → Real
  | none => 1
  | some i => lambda i

/-- Stable left line relation selecting carriers with far profile `lambda`. -/
def leftProfileCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (leftProfileCarrierCoordinate G H Ctxt d hbelow)
    (profileCarrierTarget G H Ctxt lambda)

/-- Stable transported right line relation for the same profile value. -/
def rightProfileCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
    (rightProfileCarrierCoordinate G H Ctxt d hbelow)
    (profileCarrierTarget G H Ctxt lambda)

theorem lineEquiv_leftProfileCarrierCoordinate
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (k : Option (ConcreteRootAtomIndex G H Ctxt)) :
    lineEquiv G H Ctxt
        (leftProfileCarrierCoordinate G H Ctxt d hbelow k) =
      rightProfileCarrierCoordinate G H Ctxt d hbelow k := by
  cases k with
  | none => exact lineEquiv_leftDistanceCarrierSelector G H Ctxt d hbelow
  | some i =>
      exact lineEquiv_leftResidualAtomCompression G H Ctxt d hbelow i

/-- Exact transport of every complete-profile carrier selector. -/
theorem lineEquiv_leftProfileCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    lineEquiv G H Ctxt
        (leftProfileCarrierSelector G H Ctxt d hbelow lambda) =
      rightProfileCarrierSelector G H Ctxt d hbelow lambda := by
  rw [leftProfileCarrierSelector, lineEquiv_joint,
    rightProfileCarrierSelector]
  congr 1
  funext k
  exact lineEquiv_leftProfileCarrierCoordinate G H Ctxt d hbelow k

theorem leftProfileCarrierSelector_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) :
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
          (leftProfileCarrierCoordinate G H Ctxt d hbelow k :
            Matrix G.edgeSet G.edgeSet Real) edge other =
            profileCarrierTarget G H Ctxt lambda k
      then 1 else 0 := by
  rw [leftProfileCarrierSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]

theorem rightProfileCarrierSelector_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) :
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
          (rightProfileCarrierCoordinate G H Ctxt d hbelow k :
            Matrix H.edgeSet H.edgeSet Real) edge other =
            profileCarrierTarget G H Ctxt lambda k
      then 1 else 0 := by
  rw [rightProfileCarrierSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]

theorem leftProfileCarrierSelector_eq_one_iff_coordinates
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) :
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1 ↔
      ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
        (leftProfileCarrierCoordinate G H Ctxt d hbelow k :
          Matrix G.edgeSet G.edgeSet Real) edge other =
          profileCarrierTarget G H Ctxt lambda k := by
  rw [leftProfileCarrierSelector_apply]
  by_cases h : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (leftProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix G.edgeSet G.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos h]
    exact iff_of_true rfl h
  · rw [if_neg h]
    exact iff_of_false zero_ne_one h

theorem rightProfileCarrierSelector_eq_one_iff_coordinates
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) :
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1 ↔
      ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
        (rightProfileCarrierCoordinate G H Ctxt d hbelow k :
          Matrix H.edgeSet H.edgeSet Real) edge other =
          profileCarrierTarget G H Ctxt lambda k := by
  rw [rightProfileCarrierSelector_apply]
  by_cases h : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (rightProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix H.edgeSet H.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos h]
    exact iff_of_true rfl h
  · rw [if_neg h]
    exact iff_of_false zero_ne_one h

/-- Exact left semantics once the displayed endpoint is known to be far. -/
theorem leftProfileCarrierSelector_eq_one_iff_farProfile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) (p : X × X)
    (hp : p ∈ edgeEndpointPairs G edge other ∧ G.dist p.1 p.2 = d) :
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1 ↔
      (leftDistanceCarrierSelector G H Ctxt d hbelow :
          Matrix G.edgeSet G.edgeSet Real) edge other = 1 ∧
        leftRootPairProfile G H Ctxt p.1 p.2 = lambda := by
  rw [leftProfileCarrierSelector_eq_one_iff_coordinates]
  constructor
  · intro h
    have hselected := h none
    simp only [leftProfileCarrierCoordinate, profileCarrierTarget] at hselected
    refine ⟨hselected, ?_⟩
    funext i
    have hi := h (some i)
    simp only [leftProfileCarrierCoordinate, profileCarrierTarget] at hi
    rw [leftResidualAtomCompression_eq_far
      G H Ctxt d hd hbelow i edge other p hselected hp] at hi
    exact hi
  · rintro ⟨hselected, hprofile⟩ k
    cases k with
    | none =>
        simpa only [leftProfileCarrierCoordinate, profileCarrierTarget]
          using hselected
    | some i =>
        simp only [leftProfileCarrierCoordinate, profileCarrierTarget]
        rw [leftResidualAtomCompression_eq_far
          G H Ctxt d hd hbelow i edge other p hselected hp]
        exact congrFun hprofile i

/-- Exact right semantics once the displayed endpoint is known to be far. -/
theorem rightProfileCarrierSelector_eq_one_iff_farProfile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) (p : Y × Y)
    (hp : p ∈ edgeEndpointPairs H edge other ∧ H.dist p.1 p.2 = d) :
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1 ↔
      (rightDistanceCarrierSelector G H Ctxt d hbelow :
          Matrix H.edgeSet H.edgeSet Real) edge other = 1 ∧
        rightRootPairProfile G H Ctxt p.1 p.2 = lambda := by
  rw [rightProfileCarrierSelector_eq_one_iff_coordinates]
  constructor
  · intro h
    have hselected := h none
    simp only [rightProfileCarrierCoordinate, profileCarrierTarget] at hselected
    refine ⟨hselected, ?_⟩
    funext i
    have hi := h (some i)
    simp only [rightProfileCarrierCoordinate, profileCarrierTarget] at hi
    rw [rightResidualAtomCompression_eq_far
      G H Ctxt d hd hbelow i edge other p hselected hp] at hi
    exact hi
  · rintro ⟨hselected, hprofile⟩ k
    cases k with
    | none =>
        simpa only [rightProfileCarrierCoordinate, profileCarrierTarget]
          using hselected
    | some i =>
        simp only [rightProfileCarrierCoordinate, profileCarrierTarget]
        rw [rightResidualAtomCompression_eq_far
          G H Ctxt d hd hbelow i edge other p hselected hp]
        exact congrFun hprofile i

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
