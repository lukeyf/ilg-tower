import ILGProof.BackwardTransfer.DistanceOneProfileCells
import ILGProof.BackwardTransfer.RootAlgebraLowerRestriction
import ILGProof.BackwardTransfer.RootCarrierCountElement

/-!
# Complete root-profile cells at every distance

The distance carrier with prescribed far-endpoint profile is sandwiched by
the unsigned incidence matrix.  After removing all already-known lower
distance layers, its count element is supported on exactly one complete
profile cell.  Profile evaluation shows that the nonzero multiplicity of
that cell is the same on the two roots, so one common scalar normalization
constructs and transports the cell.  Strong induction, with the separately
verified distance-zero and distance-one constructions as base cases, then
supplies every root distance.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The common carrier multiplicity attached to one complete profile. -/
def rootProfileCarrierMultiplicity
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) : Real :=
  rootAlgebraProfileValue G H Ctxt
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) lambda

/-- Remove every already-constructed lower-distance layer from the carrier
count element. -/
def rootProfileCarrierResidualElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    LeftRootAlgebra G H Ctxt :=
  transportedRootAlgebraResidualElement G H Ctxt
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) d hbelow

/-- On the left root, the lower-distance residual of a profile carrier count
is exactly one scalar multiple of the requested complete profile cell. -/
theorem rootProfileCarrierResidualElement_coe
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda :
        Matrix X X Real) =
      (rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda) •
        leftRootProfileCellMatrix G H Ctxt d lambda := by
  ext x y
  rw [show
      (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda :
        Matrix X X Real) x y =
      (transportedRootAlgebraResidualElement G H Ctxt
        (leftProfileCarrierCountElement G H Ctxt d hbelow lambda)
        d hbelow : Matrix X X Real) x y by rfl]
  rw [transportedRootAlgebraResidualElement_apply]
  simp only [Matrix.smul_apply, smul_eq_mul]
  by_cases hlt : G.dist x y < d
  · rw [if_neg (by omega)]
    simp [leftRootProfileCellMatrix, ne_of_lt hlt]
  · have hle : d ≤ G.dist x y := by omega
    rw [if_pos hle]
    by_cases hgt : d < G.dist x y
    · rw [leftProfileCarrierCountElement_eq_zero_of_dist_gt
          G H Ctxt d hd hbelow lambda x y hgt]
      have hne : G.dist x y ≠ d := by omega
      simp [leftRootProfileCellMatrix, hne]
    · have hdist : G.dist x y = d := by omega
      by_cases hprofile : leftRootPairProfile G H Ctxt x y = lambda
      · rw [leftRootAlgebra_apply_eq_profileValue G H Ctxt
          (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) x y]
        simp only [rootProfileCarrierMultiplicity,
          rootAlgebraProfileValue, hprofile]
        simp [leftRootProfileCellMatrix, hdist, hprofile]
      · rw [leftProfileCarrierCountElement_eq_zero_of_profile_ne
          G H Ctxt d hd hbelow lambda x y hdist hprofile]
        simp [leftRootProfileCellMatrix, hdist, hprofile]

/-- The same lower-distance residual is the identical scalar multiple of the
corresponding right complete profile cell. -/
theorem Omega_rootProfileCarrierResidualElement_coe
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (Omega G H Ctxt
        (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda) :
      Matrix Y Y Real) =
      (rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda) •
        rightRootProfileCellMatrix G H Ctxt d lambda := by
  ext x y
  rw [show
      (Omega G H Ctxt
        (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda) :
          Matrix Y Y Real) x y =
      (Omega G H Ctxt
        (transportedRootAlgebraResidualElement G H Ctxt
          (leftProfileCarrierCountElement G H Ctxt d hbelow lambda)
          d hbelow) : Matrix Y Y Real) x y by rfl]
  rw [Omega_transportedRootAlgebraResidualElement_apply]
  simp only [Matrix.smul_apply, smul_eq_mul]
  by_cases hlt : H.dist x y < d
  · rw [if_neg (by omega)]
    simp [rightRootProfileCellMatrix, ne_of_lt hlt]
  · have hle : d ≤ H.dist x y := by omega
    rw [if_pos hle]
    rw [Omega_leftProfileCarrierCountElement]
    by_cases hgt : d < H.dist x y
    · rw [rightProfileCarrierCountElement_eq_zero_of_dist_gt
          G H Ctxt d hd hbelow lambda x y hgt]
      have hne : H.dist x y ≠ d := by omega
      simp [rightRootProfileCellMatrix, hne]
    · have hdist : H.dist x y = d := by omega
      by_cases hprofile : rightRootPairProfile G H Ctxt x y = lambda
      · rw [← Omega_leftProfileCarrierCountElement G H Ctxt d hbelow lambda]
        rw [Omega_apply_eq_profileValue G H Ctxt
          (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) x y]
        simp only [rootProfileCarrierMultiplicity,
          rootAlgebraProfileValue, hprofile]
        simp [rightRootProfileCellMatrix, hdist, hprofile]
      · rw [rightProfileCarrierCountElement_eq_zero_of_profile_ne
          G H Ctxt d hd hbelow lambda x y hdist hprofile]
        simp [rightRootProfileCellMatrix, hdist, hprofile]

/-- A profile realized on the left at distance `d` has positive common
carrier multiplicity. -/
theorem rootProfileCarrierMultiplicity_pos_of_left
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (x y : X)
    (hdist : G.dist x y = d)
    (hprofile : leftRootPairProfile G H Ctxt x y = lambda) :
    0 < rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda := by
  rw [rootProfileCarrierMultiplicity, rootAlgebraProfileValue]
  have heval := leftRootAlgebra_apply_eq_profileValue G H Ctxt
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) x y
  rw [hprofile] at heval
  rw [← heval]
  exact leftProfileCarrierCountElement_pos_of_dist_and_profile
    G H Ctxt d hd hbelow lambda x y hdist hprofile

/-- A profile realized on the right at distance `d` has the same positive
common carrier multiplicity. -/
theorem rootProfileCarrierMultiplicity_pos_of_right
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (x y : Y)
    (hdist : H.dist x y = d)
    (hprofile : rightRootPairProfile G H Ctxt x y = lambda) :
    0 < rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda := by
  rw [rootProfileCarrierMultiplicity, rootAlgebraProfileValue]
  have heval := Omega_apply_eq_profileValue G H Ctxt
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) x y
  rw [hprofile] at heval
  rw [← heval, Omega_leftProfileCarrierCountElement]
  exact rightProfileCarrierCountElement_pos_of_dist_and_profile
    G H Ctxt d hd hbelow lambda x y hdist hprofile

/-- The carrier residual constructs and transports one complete cell at every
distance at least two, provided all lower cells are already available. -/
theorem rootProfileCellTransported_of_two_le
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    RootProfileCellTransported G H Ctxt d lambda := by
  classical
  by_cases hrealized :
      (∃ x y : X, G.dist x y = d ∧
        leftRootPairProfile G H Ctxt x y = lambda) ∨
      (∃ x y : Y, H.dist x y = d ∧
        rightRootPairProfile G H Ctxt x y = lambda)
  · have hwpos :
        0 < rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda := by
      rcases hrealized with hleft | hright
      · rcases hleft with ⟨x, y, hdist, hprofile⟩
        exact rootProfileCarrierMultiplicity_pos_of_left
          G H Ctxt d hd hbelow lambda x y hdist hprofile
      · rcases hright with ⟨x, y, hdist, hprofile⟩
        exact rootProfileCarrierMultiplicity_pos_of_right
          G H Ctxt d hd hbelow lambda x y hdist hprofile
    have hw : rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda ≠ 0 :=
      ne_of_gt hwpos
    refine ⟨(rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda)⁻¹ •
        rootProfileCarrierResidualElement G H Ctxt d hbelow lambda,
      ?_, ?_⟩
    · change
        (rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda)⁻¹ •
            (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda :
              Matrix X X Real) =
          leftRootProfileCellMatrix G H Ctxt d lambda
      rw [rootProfileCarrierResidualElement_coe G H Ctxt d hd hbelow lambda]
      ext x y
      simp [hw]
    · rw [map_smul]
      change
        (rootProfileCarrierMultiplicity G H Ctxt d hbelow lambda)⁻¹ •
            (Omega G H Ctxt
              (rootProfileCarrierResidualElement G H Ctxt d hbelow lambda) :
                Matrix Y Y Real) =
          rightRootProfileCellMatrix G H Ctxt d lambda
      rw [Omega_rootProfileCarrierResidualElement_coe
        G H Ctxt d hd hbelow lambda]
      ext x y
      simp [hw]
  · refine ⟨0, ?_, ?_⟩
    · ext x y
      have hnot : ¬(G.dist x y = d ∧
          leftRootPairProfile G H Ctxt x y = lambda) := by
        intro hcell
        exact hrealized (Or.inl ⟨x, y, hcell.1, hcell.2⟩)
      simp [leftRootProfileCellMatrix, hnot]
    · ext x y
      have hnot : ¬(H.dist x y = d ∧
          rightRootPairProfile G H Ctxt x y = lambda) := by
        intro hcell
        exact hrealized (Or.inr ⟨x, y, hcell.1, hcell.2⟩)
      simp [rightRootProfileCellMatrix, hnot]

/-- Adjoin the transported cells at the current distance to a strict-below
hypothesis. -/
theorem rootProfileCellsTransportedBelow_succ
    (d : Nat)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (hcurrent : ∀ lambda : ConcreteRootProfile G H Ctxt,
      RootProfileCellTransported G H Ctxt d lambda) :
    RootProfileCellsTransportedBelow G H Ctxt (d + 1) := by
  intro s hs lambda
  have hle : s ≤ d := by omega
  rcases lt_or_eq_of_le hle with hlt | rfl
  · exact hbelow s hlt lambda
  · exact hcurrent lambda

/-- Every complete root-profile cell at every root distance is constructed
in the recovered left root algebra and transported literally by `Omega`. -/
theorem rootProfileCellTransported_all_distances
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) :
    RootProfileCellTransported G H Ctxt d lambda := by
  revert lambda
  induction d using Nat.strong_induction_on with
  | h d ih =>
      intro lambda
      by_cases hd0 : d = 0
      · subst d
        exact rootProfileCellTransported_zero G H Ctxt lambda
      by_cases hd1 : d = 1
      · subst d
        exact rootProfileCellTransported_one G H Ctxt lambda
      have hd2 : 2 ≤ d := by omega
      have hbelow : RootProfileCellsTransportedBelow G H Ctxt d := by
        intro s hs mu
        exact ih s hs mu
      exact rootProfileCellTransported_of_two_le
        G H Ctxt d hd2 hbelow lambda

/-- Consequently, all complete cells strictly below any requested threshold
are transported. -/
theorem rootProfileCellsTransportedBelow_all (d : Nat) :
    RootProfileCellsTransportedBelow G H Ctxt d := by
  intro s _ lambda
  exact rootProfileCellTransported_all_distances G H Ctxt s lambda

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
