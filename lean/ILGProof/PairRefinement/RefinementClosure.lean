import ILGProof.Matrix.FiniteLevelSet
import ILGProof.PairRefinement.Exact
import Mathlib.Data.Matrix.Mul

/-!
# Algebraic generation by exact pair refinement

One exact refinement class is a joint level set of the previous relation
matrices and their ordinary products.  This is the constructive step behind
the statement that stable pair refinement is the coherent closure of its
initial relations.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

open scoped BigOperators

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- The real `0`--`1` relation matrix of a color in an arbitrary (not
necessarily stable) pair coloring. -/
def colorRelationMatrix (color : X -> X -> C) (rho : C) :
    Matrix X X Real :=
  fun x y => if color x y = rho then 1 else 0

omit [Fintype X] in
@[simp]
theorem colorRelationMatrix_apply
    (color : X -> X -> C) (rho : C) (x y : X) :
    colorRelationMatrix color rho x y =
      if color x y = rho then 1 else 0 := rfl

/-- The product in the reversed relation order counts the paper's token
`(alpha,beta)`: `alpha` colors `(z,y)` and `beta` colors `(x,z)`. -/
theorem colorRelationMatrix_mul_apply_tokenMultiplicity
    (color : X -> X -> C) (alpha beta : C) (x y : X) :
    (colorRelationMatrix color beta * colorRelationMatrix color alpha) x y =
      (tokenMultiplicity color alpha beta x y : Real) := by
  classical
  rw [Matrix.mul_apply]
  unfold tokenMultiplicity
  calc
    (∑ z : X, colorRelationMatrix color beta x z *
        colorRelationMatrix color alpha z y) =
        ∑ z : X, if color z y = alpha ∧ color x z = beta
          then (1 : Real) else 0 := by
      apply Finset.sum_congr rfl
      intro z _
      by_cases ha : color z y = alpha <;>
        by_cases hb : color x z = beta <;>
        simp [colorRelationMatrix, ha, hb]
    _ = (((Finset.univ : Finset X).filter
        (fun z => color z y = alpha ∧ color x z = beta)).card : Real) := by
      exact Finset.sum_boole (R := Real)
        (fun z : X => color z y = alpha ∧ color x z = beta)
        (Finset.univ : Finset X)

/-- A token whose first color is unrealized has multiplicity zero. -/
theorem tokenMultiplicity_eq_zero_of_left_not_mem_range
    (color : X -> X -> C) {alpha beta : C}
    (ha : alpha ∉ Set.range (fun p : X × X => color p.1 p.2))
    (x y : X) :
    tokenMultiplicity color alpha beta x y = 0 := by
  rw [tokenMultiplicity, Finset.card_eq_zero,
    Finset.filter_eq_empty_iff]
  intro z _ hz
  exact ha ⟨(z, y), hz.1⟩

/-- A token whose second color is unrealized has multiplicity zero. -/
theorem tokenMultiplicity_eq_zero_of_right_not_mem_range
    (color : X -> X -> C) {alpha beta : C}
    (hb : beta ∉ Set.range (fun p : X × X => color p.1 p.2))
    (x y : X) :
    tokenMultiplicity color alpha beta x y = 0 := by
  rw [tokenMultiplicity, Finset.card_eq_zero,
    Finset.filter_eq_empty_iff]
  intro z _ hz
  exact hb ⟨(x, z), hz.2⟩

/-- Coordinates needed to describe one exact refinement class: `none`
selects its parent color, and `some (alpha,beta)` selects one replacement
token multiplicity. -/
abbrev RefinementCoordinate (color : X -> X -> C) :=
  Option (RealizedPairColor color × RealizedPairColor color)

/-- Matrices whose joint level sets are the exact refined color classes. -/
noncomputable def refinementCoordinateMatrix
    (color : X -> X -> C)
    (gamma : RealizedPairColor (exactJointRefinement color)) :
    RefinementCoordinate color -> Matrix X X Real
  | none => colorRelationMatrix color gamma.1.1
  | some token =>
      colorRelationMatrix color token.2.1 *
        colorRelationMatrix color token.1.1

/-- The target level of each coordinate for the refined color `gamma`. -/
noncomputable def refinementCoordinateTarget
    (color : X -> X -> C)
    (gamma : RealizedPairColor (exactJointRefinement color)) :
    RefinementCoordinate color -> Real
  | none => 1
  | some token => (gamma.1.2.count (token.1.1, token.2.1) : Real)

/-- Simultaneously matching the parent relation and every realized token
count is equivalent to having the exact refined color `gamma`. -/
theorem refinementCoordinates_iff
    (color : X -> X -> C)
    (gamma : RealizedPairColor (exactJointRefinement color))
    (x y : X) :
    (∀ i : RefinementCoordinate color,
      refinementCoordinateMatrix color gamma i x y =
        refinementCoordinateTarget color gamma i) ↔
      exactJointRefinement color x y = gamma.1 := by
  classical
  constructor
  · intro hall
    have hparent : color x y = gamma.1.1 := by
      have hnone := hall none
      simp only [refinementCoordinateMatrix, refinementCoordinateTarget,
        colorRelationMatrix_apply] at hnone
      by_contra hne
      simp [hne] at hnone
    apply Prod.ext hparent
    apply Multiset.ext.mpr
    rintro ⟨alpha, beta⟩
    simp only [exactJointRefinement_snd]
    by_cases ha : alpha ∈ Set.range
        (fun p : X × X => color p.1 p.2)
    · by_cases hb : beta ∈ Set.range
          (fun p : X × X => color p.1 p.2)
      · let alpha' : RealizedPairColor color := ⟨alpha, ha⟩
        let beta' : RealizedPairColor color := ⟨beta, hb⟩
        have htoken := hall (some (alpha', beta'))
        simp only [refinementCoordinateMatrix, refinementCoordinateTarget] at htoken
        rw [colorRelationMatrix_mul_apply_tokenMultiplicity] at htoken
        rw [replacementTokenMultiset_count]
        exact_mod_cast htoken
      · rw [replacementTokenMultiset_count,
          tokenMultiplicity_eq_zero_of_right_not_mem_range color hb]
        rcases gamma.2 with ⟨⟨u, v⟩, hgamma⟩
        have hsnd : replacementTokenMultiset color u v = gamma.1.2 := by
          simpa only [exactJointRefinement_snd] using
            congrArg Prod.snd hgamma
        rw [← hsnd, replacementTokenMultiset_count,
          tokenMultiplicity_eq_zero_of_right_not_mem_range color hb]
    · rw [replacementTokenMultiset_count,
          tokenMultiplicity_eq_zero_of_left_not_mem_range color ha]
      rcases gamma.2 with ⟨⟨u, v⟩, hgamma⟩
      have hsnd : replacementTokenMultiset color u v = gamma.1.2 := by
        simpa only [exactJointRefinement_snd] using
          congrArg Prod.snd hgamma
      rw [← hsnd, replacementTokenMultiset_count,
        tokenMultiplicity_eq_zero_of_left_not_mem_range color ha]
  · intro hgamma i
    cases i with
    | none =>
        have hparent : color x y = gamma.1.1 := by
          simpa only [exactJointRefinement_fst] using
            congrArg Prod.fst hgamma
        simp [refinementCoordinateMatrix, refinementCoordinateTarget,
          colorRelationMatrix, hparent]
    | some token =>
        rcases token with ⟨alpha, beta⟩
        simp only [refinementCoordinateMatrix, refinementCoordinateTarget]
        rw [colorRelationMatrix_mul_apply_tokenMultiplicity]
        have hsnd := congrArg Prod.snd hgamma
        rw [← replacementTokenMultiset_count]
        exact_mod_cast congrArg
          (fun m : Multiset (C × C) => m.count (alpha.1, beta.1)) hsnd

/-- The relation matrix of one exact refined color is precisely the joint
level-set indicator of the previous relation matrices and their products. -/
theorem colorRelationMatrix_exactJointRefinement_eq_jointLevelIndicator
    (color : X -> X -> C)
    (gamma : RealizedPairColor (exactJointRefinement color)) :
    colorRelationMatrix (exactJointRefinement color) gamma.1 =
      ILGProof.Matrix.jointLevelIndicator Finset.univ
        (refinementCoordinateMatrix color gamma)
        (refinementCoordinateTarget color gamma) := by
  classical
  ext x y
  rw [ILGProof.Matrix.jointLevelIndicator_univ_apply]
  simp only [colorRelationMatrix_apply]
  have hiff := refinementCoordinates_iff color gamma x y
  by_cases hgamma : exactJointRefinement color x y = gamma.1
  · have hall := hiff.mpr hgamma
    simp [hgamma, hall]
  · have hall : ¬∀ i : RefinementCoordinate color,
        refinementCoordinateMatrix color gamma i x y =
          refinementCoordinateTarget color gamma i :=
      fun h => hgamma (hiff.mp h)
    simp [hgamma, hall]

/-- If a real matrix submodule contains every current color relation and is
closed under ordinary and Hadamard multiplication, it contains every color
relation produced by one exact refinement round. -/
theorem exactJointRefinement_relationMatrix_mem
    (color : X -> X -> C)
    (W : Submodule Real (Matrix X X Real))
    (hJ : (ILGProof.Matrix.allOnes : Matrix X X Real) ∈ W)
    (hMul : ∀ A ∈ W, ∀ B ∈ W, A * B ∈ W)
    (hHad : ILGProof.Matrix.IsHadamardClosed W)
    (hCurrent : ∀ rho : RealizedPairColor color,
      colorRelationMatrix color rho.1 ∈ W)
    (gamma : RealizedPairColor (exactJointRefinement color)) :
    colorRelationMatrix (exactJointRefinement color) gamma.1 ∈ W := by
  classical
  rw [colorRelationMatrix_exactJointRefinement_eq_jointLevelIndicator]
  apply ILGProof.Matrix.jointLevelIndicator_mem W hJ hHad
  intro i _
  cases i with
  | none =>
      rcases gamma.2 with ⟨⟨x, y⟩, hgamma⟩
      apply hCurrent
        ⟨gamma.1.1, ⟨(x, y), congrArg Prod.fst hgamma⟩⟩
  | some token =>
      exact hMul _ (hCurrent token.2) _ (hCurrent token.1)

/-- Inductively, a coherent matrix space containing all initial color
relations contains every relation produced at every finite exact-refinement
round. -/
theorem iteratedExactRefinement_relationMatrix_mem
    (initial : X -> X -> C)
    (W : Submodule Real (Matrix X X Real))
    (hJ : (ILGProof.Matrix.allOnes : Matrix X X Real) ∈ W)
    (hMul : ∀ A ∈ W, ∀ B ∈ W, A * B ∈ W)
    (hHad : ILGProof.Matrix.IsHadamardClosed W)
    (hInitial : ∀ rho : RealizedPairColor initial,
      colorRelationMatrix initial rho.1 ∈ W) :
    ∀ (t : Nat) (rho : RealizedPairColor (iteratedExactRefinement initial t)),
      colorRelationMatrix (iteratedExactRefinement initial t) rho.1 ∈ W := by
  intro t
  induction t with
  | zero =>
      intro rho
      exact hInitial rho
  | succ t ih =>
      intro rho
      exact exactJointRefinement_relationMatrix_mem
        (iteratedExactRefinement initial t) W hJ hMul hHad ih rho

end ILGProof.PairRefinement
