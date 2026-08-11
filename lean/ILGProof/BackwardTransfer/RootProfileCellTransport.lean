import ILGProof.BackwardTransfer.RootProfileCellDefinitions

/-!
# Transport predicates for complete root-profile cells

This module packages the exact statement used by the distance induction:
one left recovered-root element is the requested profile cell and its `Omega`
image is the literally corresponding right profile cell.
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

/-- A complete profile cell is present in the recovered left root algebra
and is carried by `Omega` to the literally corresponding right cell. -/
def RootProfileCellTransported
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) : Prop :=
  ∃ Z : LeftRootAlgebra G H Ctxt,
    (Z : Matrix X X Real) =
        leftRootProfileCellMatrix G H Ctxt d lambda ∧
      (Omega G H Ctxt Z : Matrix Y Y Real) =
        rightRootProfileCellMatrix G H Ctxt d lambda

/-- Every distance-zero complete profile cell is transported. -/
theorem rootProfileCellTransported_zero
    (lambda : ConcreteRootProfile G H Ctxt) :
    RootProfileCellTransported G H Ctxt 0 lambda := by
  refine ⟨leftDiagonalJointCell G H Ctxt lambda, ?_, ?_⟩
  · rw [leftDiagonalJointCell_coe]
    exact (leftRootProfileCellMatrix_zero_eq_diagonalJointCellMatrix
      G H Ctxt lambda).symm
  · rw [Omega_leftDiagonalJointCell, rightDiagonalJointCell_coe]
    exact (rightRootProfileCellMatrix_zero_eq_diagonalJointCellMatrix
      G H Ctxt lambda).symm

/-- All complete cells strictly below one distance threshold are transported. -/
def RootProfileCellsTransportedBelow (d : Nat) : Prop :=
  ∀ s : Nat, s < d → ∀ lambda : ConcreteRootProfile G H Ctxt,
    RootProfileCellTransported G H Ctxt s lambda

/-- Distance zero supplies the below-one induction hypothesis. -/
theorem rootProfileCellsTransportedBelow_one :
    RootProfileCellsTransportedBelow G H Ctxt 1 := by
  intro s hs lambda
  have hs0 : s = 0 := by omega
  subst s
  exact rootProfileCellTransported_zero G H Ctxt lambda

/-- A chosen left algebra representative of a transported cell. -/
def transportedProfileCellElement
    {d : Nat} {lambda : ConcreteRootProfile G H Ctxt}
    (h : RootProfileCellTransported G H Ctxt d lambda) :
    LeftRootAlgebra G H Ctxt :=
  Classical.choose h

theorem transportedProfileCellElement_coe
    {d : Nat} {lambda : ConcreteRootProfile G H Ctxt}
    (h : RootProfileCellTransported G H Ctxt d lambda) :
    (transportedProfileCellElement G H Ctxt h : Matrix X X Real) =
      leftRootProfileCellMatrix G H Ctxt d lambda :=
  (Classical.choose_spec h).1

theorem Omega_transportedProfileCellElement_coe
    {d : Nat} {lambda : ConcreteRootProfile G H Ctxt}
    (h : RootProfileCellTransported G H Ctxt d lambda) :
    (Omega G H Ctxt (transportedProfileCellElement G H Ctxt h) :
        Matrix Y Y Real) =
      rightRootProfileCellMatrix G H Ctxt d lambda :=
  (Classical.choose_spec h).2

/-- A common finite profile index set containing every profile attained on
either root at one distance. -/
def commonRootProfileValuesAtDistance
    (d : Nat) : Finset (ConcreteRootProfile G H Ctxt) :=
  leftRootProfileValuesAtDistance G H Ctxt d ∪
    rightRootProfileValuesAtDistance G H Ctxt d

/-- Summing left cells over the common finite index set still gives the exact
distance matrix; indices attained only on the right contribute zero. -/
theorem sum_leftRootProfileCells_common_eq_rootDistanceMatrix (d : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
        leftRootProfileCellMatrix G H Ctxt d lambda) =
      rootDistanceMatrix G d := by
  classical
  ext u v
  simp only [Matrix.sum_apply]
  by_cases hd : G.dist u v = d
  · let lambda₀ := leftRootPairProfile G H Ctxt u v
    have hleft : lambda₀ ∈
        leftRootProfileValuesAtDistance G H Ctxt d :=
      (mem_leftRootProfileValuesAtDistance_iff G H Ctxt d lambda₀).2
        ⟨u, v, hd, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt d :=
      Finset.mem_union_left _ hleft
    rw [Finset.sum_eq_single lambda₀]
    · simp [leftRootProfileCellMatrix, rootDistanceMatrix, hd, lambda₀]
    · intro lambda hlambda hne
      rw [leftRootProfileCellMatrix_apply, if_neg]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [rootDistanceMatrix, hd]
    · intro lambda hlambda
      simp [leftRootProfileCellMatrix, hd]

/-- Right analogue of the common-index distance partition. -/
theorem sum_rightRootProfileCells_common_eq_rootDistanceMatrix (d : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
        rightRootProfileCellMatrix G H Ctxt d lambda) =
      rootDistanceMatrix H d := by
  classical
  ext u v
  simp only [Matrix.sum_apply]
  by_cases hd : H.dist u v = d
  · let lambda₀ := rightRootPairProfile G H Ctxt u v
    have hright : lambda₀ ∈
        rightRootProfileValuesAtDistance G H Ctxt d :=
      (mem_rightRootProfileValuesAtDistance_iff G H Ctxt d lambda₀).2
        ⟨u, v, hd, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt d :=
      Finset.mem_union_right _ hright
    rw [Finset.sum_eq_single lambda₀]
    · simp [rightRootProfileCellMatrix, rootDistanceMatrix, hd, lambda₀]
    · intro lambda hlambda hne
      rw [rightRootProfileCellMatrix_apply, if_neg]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [rootDistanceMatrix, hd]
    · intro lambda hlambda
      simp [rightRootProfileCellMatrix, hd]

/-- Exact-distance element obtained by summing all transported cells at that
distance over the common finite profile set. -/
def transportedExactDistanceElement
    (d : Nat)
    (h : ∀ lambda : ConcreteRootProfile G H Ctxt,
      RootProfileCellTransported G H Ctxt d lambda) :
    LeftRootAlgebra G H Ctxt :=
  ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
    transportedProfileCellElement G H Ctxt (h lambda)

theorem transportedExactDistanceElement_coe
    (d : Nat)
    (h : ∀ lambda : ConcreteRootProfile G H Ctxt,
      RootProfileCellTransported G H Ctxt d lambda) :
    (transportedExactDistanceElement G H Ctxt d h :
        Matrix X X Real) = rootDistanceMatrix G d := by
  rw [show (transportedExactDistanceElement G H Ctxt d h :
      Matrix X X Real) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
        (transportedProfileCellElement G H Ctxt (h lambda) :
          Matrix X X Real) by
    simp [transportedExactDistanceElement]]
  simp_rw [transportedProfileCellElement_coe]
  exact sum_leftRootProfileCells_common_eq_rootDistanceMatrix G H Ctxt d

theorem Omega_transportedExactDistanceElement_coe
    (d : Nat)
    (h : ∀ lambda : ConcreteRootProfile G H Ctxt,
      RootProfileCellTransported G H Ctxt d lambda) :
    (Omega G H Ctxt (transportedExactDistanceElement G H Ctxt d h) :
        Matrix Y Y Real) = rootDistanceMatrix H d := by
  rw [show Omega G H Ctxt (transportedExactDistanceElement G H Ctxt d h) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
        Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt (h lambda)) by
    simp [transportedExactDistanceElement]]
  calc
    ((↑(∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
        Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt (h lambda))) :
          Matrix Y Y Real)) =
        ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
          (Omega G H Ctxt
            (transportedProfileCellElement G H Ctxt (h lambda)) :
              Matrix Y Y Real) := by simp
    _ = ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt d,
          rightRootProfileCellMatrix G H Ctxt d lambda := by
      apply Finset.sum_congr rfl
      intro lambda _
      exact Omega_transportedProfileCellElement_coe G H Ctxt (h lambda)
    _ = rootDistanceMatrix H d :=
      sum_rightRootProfileCells_common_eq_rootDistanceMatrix G H Ctxt d

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
