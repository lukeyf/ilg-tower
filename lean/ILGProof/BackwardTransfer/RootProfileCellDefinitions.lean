import ILGProof.BackwardTransfer.RootDiagonalProfileCells
import ILGProof.BackwardTransfer.RootDistanceMatrices

/-!
# Complete recovered-root pair profiles and their cells

The finite canonical atom family is used as a coordinate system for the
complete recovered-root profile of an ordered vertex pair.  This file gives
the common definitions used by the distance-zero, distance-one, and carrier
induction stages.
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

/-- Coordinate space for complete recovered-root pair profiles. -/
abbrev ConcreteRootProfile :=
  ConcreteRootAtomIndex G H Ctxt → Real

/-- Complete canonical-atom profile of a left ordered root pair. -/
def leftRootPairProfile (u v : X) : ConcreteRootProfile G H Ctxt :=
  fun i => leftFiniteRootAtom G H Ctxt i u v

/-- Complete canonical-atom profile of a right ordered root pair. -/
def rightRootPairProfile (u v : Y) : ConcreteRootProfile G H Ctxt :=
  fun i => rightFiniteRootAtom G H Ctxt i u v

/-- Exact left cell at root distance `d` and complete profile `lambda`. -/
def leftRootProfileCellMatrix
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) :
    Matrix X X Real :=
  fun u v =>
    if G.dist u v = d ∧ leftRootPairProfile G H Ctxt u v = lambda
    then 1 else 0

/-- Exact right cell at root distance `d` and complete profile `lambda`. -/
def rightRootProfileCellMatrix
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) :
    Matrix Y Y Real :=
  fun u v =>
    if H.dist u v = d ∧ rightRootPairProfile G H Ctxt u v = lambda
    then 1 else 0

@[simp]
theorem leftRootProfileCellMatrix_apply
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) (u v : X) :
    leftRootProfileCellMatrix G H Ctxt d lambda u v =
      if G.dist u v = d ∧ leftRootPairProfile G H Ctxt u v = lambda
      then 1 else 0 :=
  rfl

@[simp]
theorem rightRootProfileCellMatrix_apply
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) (u v : Y) :
    rightRootProfileCellMatrix G H Ctxt d lambda u v =
      if H.dist u v = d ∧ rightRootPairProfile G H Ctxt u v = lambda
      then 1 else 0 :=
  rfl

/-- Equality of canonical left profiles is equivalent to equality of every
recovered-root-space entry at the two ordered pairs. -/
theorem leftRootPairProfile_eq_iff_rootSpace_entries_eq
    (u v u' v' : X) :
    leftRootPairProfile G H Ctxt u v =
        leftRootPairProfile G H Ctxt u' v' ↔
      ∀ (Z : Matrix X X Real), Z ∈ (leftFrame G H Ctxt).rootSpace →
        Z u v = Z u' v' := by
  rw [← leftFiniteRootAtoms_complete G H Ctxt u v u' v']
  constructor
  · intro h i
    exact congrFun h i
  · intro h
    funext i
    exact h i

/-- Right analogue of complete-profile equality. -/
theorem rightRootPairProfile_eq_iff_rootSpace_entries_eq
    (u v u' v' : Y) :
    rightRootPairProfile G H Ctxt u v =
        rightRootPairProfile G H Ctxt u' v' ↔
      ∀ (Z : Matrix Y Y Real), Z ∈ (rightFrame G H Ctxt).rootSpace →
        Z u v = Z u' v' := by
  rw [← rightFiniteRootAtoms_complete G H Ctxt u v u' v']
  constructor
  · intro h i
    exact congrFun h i
  · intro h
    funext i
    exact h i

/-- The finite set of complete left profiles actually attained at distance
`d`. -/
def leftRootProfileValuesAtDistance
    (d : Nat) : Finset (ConcreteRootProfile G H Ctxt) := by
  classical
  exact (Finset.univ.filter fun p : X × X => G.dist p.1 p.2 = d).image
    (fun p => leftRootPairProfile G H Ctxt p.1 p.2)

/-- The finite set of complete right profiles actually attained at distance
`d`. -/
def rightRootProfileValuesAtDistance
    (d : Nat) : Finset (ConcreteRootProfile G H Ctxt) := by
  classical
  exact (Finset.univ.filter fun p : Y × Y => H.dist p.1 p.2 = d).image
    (fun p => rightRootPairProfile G H Ctxt p.1 p.2)

theorem mem_leftRootProfileValuesAtDistance_iff
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) :
    lambda ∈ leftRootProfileValuesAtDistance G H Ctxt d ↔
      ∃ u v : X, G.dist u v = d ∧
        leftRootPairProfile G H Ctxt u v = lambda := by
  classical
  simp only [leftRootProfileValuesAtDistance, Finset.mem_image,
    Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨p, hp, rfl⟩
    exact ⟨p.1, p.2, hp, rfl⟩
  · rintro ⟨u, v, hd, rfl⟩
    exact ⟨(u, v), hd, rfl⟩

theorem mem_rightRootProfileValuesAtDistance_iff
    (d : Nat) (lambda : ConcreteRootProfile G H Ctxt) :
    lambda ∈ rightRootProfileValuesAtDistance G H Ctxt d ↔
      ∃ u v : Y, H.dist u v = d ∧
        rightRootPairProfile G H Ctxt u v = lambda := by
  classical
  simp only [rightRootProfileValuesAtDistance, Finset.mem_image,
    Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨p, hp, rfl⟩
    exact ⟨p.1, p.2, hp, rfl⟩
  · rintro ⟨u, v, hd, rfl⟩
    exact ⟨(u, v), hd, rfl⟩

/-- The attained complete cells partition one exact left distance layer. -/
theorem sum_leftRootProfileCells_eq_rootDistanceMatrix (d : Nat) :
    (∑ lambda ∈ leftRootProfileValuesAtDistance G H Ctxt d,
        leftRootProfileCellMatrix G H Ctxt d lambda) =
      rootDistanceMatrix G d := by
  classical
  ext u v
  simp only [Matrix.sum_apply]
  by_cases hd : G.dist u v = d
  · let lambda₀ := leftRootPairProfile G H Ctxt u v
    have hmem : lambda₀ ∈
        leftRootProfileValuesAtDistance G H Ctxt d :=
      (mem_leftRootProfileValuesAtDistance_iff G H Ctxt d lambda₀).2
        ⟨u, v, hd, rfl⟩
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

/-- The attained complete cells partition one exact right distance layer. -/
theorem sum_rightRootProfileCells_eq_rootDistanceMatrix (d : Nat) :
    (∑ lambda ∈ rightRootProfileValuesAtDistance G H Ctxt d,
        rightRootProfileCellMatrix G H Ctxt d lambda) =
      rootDistanceMatrix H d := by
  classical
  ext u v
  simp only [Matrix.sum_apply]
  by_cases hd : H.dist u v = d
  · let lambda₀ := rightRootPairProfile G H Ctxt u v
    have hmem : lambda₀ ∈
        rightRootProfileValuesAtDistance G H Ctxt d :=
      (mem_rightRootProfileValuesAtDistance_iff G H Ctxt d lambda₀).2
        ⟨u, v, hd, rfl⟩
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

/-- Distance-zero complete cells are exactly the previously constructed
joint diagonal cells. -/
theorem leftRootProfileCellMatrix_zero_eq_diagonalJointCellMatrix
    (lambda : ConcreteRootProfile G H Ctxt) :
    leftRootProfileCellMatrix G H Ctxt 0 lambda =
      leftDiagonalJointCellMatrix G H Ctxt lambda := by
  classical
  ext u v
  by_cases huv : u = v
  · subst v
    rw [leftRootProfileCellMatrix_apply,
      leftDiagonalJointCellMatrix_apply_same]
    simp only [G.dist_self, true_and]
    have hprofile :
        leftRootPairProfile G H Ctxt u u = lambda ↔
          ∀ i, leftFiniteRootAtom G H Ctxt i u u = lambda i := by
      constructor
      · intro h i
        exact congrFun h i
      · intro h
        funext i
        exact h i
    by_cases h : leftRootPairProfile G H Ctxt u u = lambda
    · rw [if_pos h, if_pos (hprofile.mp h)]
    · rw [if_neg h, if_neg]
      exact fun hp => h (hprofile.mpr hp)
  · rw [leftRootProfileCellMatrix_apply,
      leftDiagonalJointCellMatrix_apply_of_ne G H Ctxt lambda huv]
    have hdist : G.dist u v ≠ 0 := by
      intro hdist
      exact huv (Ctxt.connectedG.dist_eq_zero_iff.mp hdist)
    rw [if_neg]
    exact fun h => hdist h.1

/-- Right distance-zero cells are the transported joint diagonal cells. -/
theorem rightRootProfileCellMatrix_zero_eq_diagonalJointCellMatrix
    (lambda : ConcreteRootProfile G H Ctxt) :
    rightRootProfileCellMatrix G H Ctxt 0 lambda =
      rightDiagonalJointCellMatrix G H Ctxt lambda := by
  classical
  ext u v
  by_cases huv : u = v
  · subst v
    rw [rightRootProfileCellMatrix_apply,
      rightDiagonalJointCellMatrix_apply_same]
    simp only [H.dist_self, true_and]
    have hprofile :
        rightRootPairProfile G H Ctxt u u = lambda ↔
          ∀ i, rightFiniteRootAtom G H Ctxt i u u = lambda i := by
      constructor
      · intro h i
        exact congrFun h i
      · intro h
        funext i
        exact h i
    by_cases h : rightRootPairProfile G H Ctxt u u = lambda
    · rw [if_pos h, if_pos (hprofile.mp h)]
    · rw [if_neg h, if_neg]
      exact fun hp => h (hprofile.mpr hp)
  · rw [rightRootProfileCellMatrix_apply,
      rightDiagonalJointCellMatrix_apply_of_ne G H Ctxt lambda huv]
    have hdist : H.dist u v ≠ 0 := by
      intro hdist
      exact huv (Ctxt.connectedH.dist_eq_zero_iff.mp hdist)
    rw [if_neg]
    exact fun h => hdist h.1

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
