import Mathlib.Data.Finset.Card
import Lean.Elab.Tactic.Omega

/-!
# Stabilization of finite descending chains

This elementary lemma supplies the finite-termination argument for exact pair
refinement: a sequence of finite relations that can only lose pairs must have
two consecutive equal stages.
-/

set_option autoImplicit false

namespace ILGProof.Finite

/-- Every descending sequence of finite sets has a consecutive fixed point.
-/
theorem exists_eq_succ_of_antitone_finset
    {A : Type*}
    (S : Nat -> Finset A)
    (hmono : ∀ n, S (n + 1) ⊆ S n) :
    ∃ n, S (n + 1) = S n := by
  classical
  by_contra hfixed
  push Not at hfixed
  have hcard : ∀ n, (S n).card + n ≤ (S 0).card := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
        have hstrict : S (n + 1) ⊂ S n :=
          Finset.ssubset_iff_subset_ne.mpr ⟨hmono n, hfixed n⟩
        have hlt : (S (n + 1)).card < (S n).card :=
          Finset.card_lt_card hstrict
        omega
  have hbound := hcard ((S 0).card + 1)
  omega

end ILGProof.Finite
