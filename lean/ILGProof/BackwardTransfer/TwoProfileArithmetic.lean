import ILGProof.BackwardTransfer.RootProfileCounts

/-!
# Arithmetic for two exceptional profile coordinates

The mixed-central-profile branch isolates two diagonal fibers `ξ` and `χ`.
Outside those coordinates the two star profiles agree, while their values at
`ξ,χ` are `(1,0)` and `(0,1)`.  This file packages the finite-sum arithmetic
behind the common residual valency `κ`; all identities remain in `Nat`.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

open scoped BigOperators

variable {I : Type*} [Fintype I] [DecidableEq I]

/-- Sum of a natural-valued profile away from the two named coordinates. -/
def profileSumAway (profile : I → Nat) (xi chi : I) : Nat :=
  ∑ delta ∈ (Finset.univ.erase xi).erase chi, profile delta

/-- Split a profile sum into the two named coordinates and the residual
sum. -/
theorem sum_eq_coordinates_add_profileSumAway
    (profile : I → Nat) {xi chi : I} (hne : xi ≠ chi) :
    ∑ delta : I, profile delta =
      profile xi + profile chi + profileSumAway profile xi chi := by
  have hchi : chi ∈ (Finset.univ.erase xi : Finset I) := by
    simp [hne.symm]
  have hxi : xi ∈ (Finset.univ : Finset I) := Finset.mem_univ xi
  have hremoveChi :=
    Finset.sum_erase_add (Finset.univ.erase xi) profile hchi
  have hremoveXi := Finset.sum_erase_add Finset.univ profile hxi
  unfold profileSumAway
  omega

/-- Profiles equal away from `ξ,χ` have equal residual sums. -/
theorem profileSumAway_eq_of_eq_away
    {left right : I → Nat} {xi chi : I}
    (hEq : ∀ delta, delta ≠ xi → delta ≠ chi →
      left delta = right delta) :
    profileSumAway left xi chi = profileSumAway right xi chi := by
  unfold profileSumAway
  apply Finset.sum_congr rfl
  intro delta hdelta
  simp only [Finset.mem_erase] at hdelta
  exact hEq delta hdelta.2.1 hdelta.1

/-- The profile with exceptional coordinates `(1,0)` has total `κ+1`. -/
theorem sum_eq_profileSumAway_add_one_of_coordinates_one_zero
    (profile : I → Nat) {xi chi : I} (hne : xi ≠ chi)
    (hxi : profile xi = 1) (hchi : profile chi = 0) :
    ∑ delta : I, profile delta = profileSumAway profile xi chi + 1 := by
  rw [sum_eq_coordinates_add_profileSumAway profile hne, hxi, hchi]
  omega

/-- The profile with exceptional coordinates `(0,1)` has the same form. -/
theorem sum_eq_profileSumAway_add_one_of_coordinates_zero_one
    (profile : I → Nat) {xi chi : I} (hne : xi ≠ chi)
    (hxi : profile xi = 0) (hchi : profile chi = 1) :
    ∑ delta : I, profile delta = profileSumAway profile xi chi + 1 := by
  rw [sum_eq_coordinates_add_profileSumAway profile hne, hxi, hchi]
  omega

/-- The complete arithmetic package used in the two-profile branch: both
profiles have total `κ+1`, for the common residual sum `κ`. -/
theorem twoProfile_totals_eq_commonAway_add_one
    {left right : I → Nat} {xi chi : I} (hne : xi ≠ chi)
    (hleftXi : left xi = 1) (hleftChi : left chi = 0)
    (hrightXi : right xi = 0) (hrightChi : right chi = 1)
    (hAway : ∀ delta, delta ≠ xi → delta ≠ chi →
      left delta = right delta) :
    (∑ delta : I, left delta = profileSumAway left xi chi + 1) ∧
      (∑ delta : I, right delta = profileSumAway left xi chi + 1) := by
  constructor
  · exact sum_eq_profileSumAway_add_one_of_coordinates_one_zero
      left hne hleftXi hleftChi
  · rw [sum_eq_profileSumAway_add_one_of_coordinates_zero_one
      right hne hrightXi hrightChi]
    exact congrArg (fun n => n + 1)
      (profileSumAway_eq_of_eq_away hAway).symm

end ILGProof.BackwardTransfer
