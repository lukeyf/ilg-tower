import Mathlib.Algebra.BigOperators.Group.Multiset.Basic
import Mathlib.Data.Multiset.Lattice
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Lean.Elab.Tactic.Omega

/-!
# The local line-degree signature

For an edge whose endpoint excess degrees are `a ≤ b` and whose endpoints
have `t ≤ a` common neighbours, Appendix A uses the multiset

`F(a,b,t) = [a]^t ⊎ [a-1]^(a-t) ⊎ [b]^t ⊎ [b-1]^(b-t)`.

This file proves the elementary cardinality, sum, and maximum formulas and
then classifies all collisions symbolically.  The only nontrivial collision
is `F(0,2,0) = F(1,1,1) = [1,1]`.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

/-- The contribution from one endpoint of excess degree `a`. -/
def localWing (a t : Nat) : Multiset Nat :=
  Multiset.replicate t a + Multiset.replicate (a - t) (a - 1)

/-- The multiset `F(a,b,t)` from (A.2). -/
def localSignature (a b t : Nat) : Multiset Nat :=
  localWing a t + localWing b t

/-- The local signature is insensitive to the order of the two endpoints. -/
theorem localSignature_comm (a b t : Nat) :
    localSignature a b t = localSignature b a t := by
  simp only [localSignature, add_comm]

/-- One endpoint wing contains exactly `a` entries. -/
theorem localWing_card {a t : Nat} (ht : t ≤ a) :
    (localWing a t).card = a := by
  simp only [localWing, Multiset.card_add, Multiset.card_replicate]
  omega

/-- The cardinality invariant in the proof of (A.3). -/
theorem localSignature_card {a b t : Nat} (hab : a ≤ b) (ht : t ≤ a) :
    (localSignature a b t).card = a + b := by
  rw [localSignature, Multiset.card_add, localWing_card ht,
    localWing_card (ht.trans hab)]

/-- The numerical sum of one endpoint wing. -/
theorem localWing_sum {a t : Nat} (ht : t ≤ a) :
    (localWing a t).sum = a * (a - 1) + t := by
  simp only [localWing, Multiset.sum_add, Multiset.sum_replicate,
    nsmul_eq_mul]
  by_cases ha : a = 0
  · subst a
    simp_all
  · have hapos : 0 < a := Nat.pos_of_ne_zero ha
    have hsplit : a = t + (a - t) := by omega
    have hpred : a = (a - 1) + 1 := by omega
    nlinarith

/-- The sum invariant in the proof of (A.3). -/
theorem localSignature_sum {a b t : Nat} (hab : a ≤ b) (ht : t ≤ a) :
    (localSignature a b t).sum =
      a * (a - 1) + b * (b - 1) + 2 * t := by
  rw [localSignature, Multiset.sum_add, localWing_sum ht,
    localWing_sum (ht.trans hab)]
  omega

/-- For a nonempty zero-`t` signature, the largest entry is `b-1`. -/
theorem localSignature_sup_of_t_eq_zero
    {a b : Nat} (hab : a ≤ b) (hne : 0 < a + b) :
    (localSignature a b 0).sup = b - 1 := by
  have hbpos : 0 < b := by omega
  apply le_antisymm
  · rw [Multiset.sup_le]
    intro x hx
    simp only [localSignature, localWing, Multiset.mem_add] at hx
    rcases hx with (hx | hx) | (hx | hx)
    · simp at hx
    · have hxa := Multiset.eq_of_mem_replicate hx
      subst x
      exact Nat.sub_le_sub_right hab 1
    · simp at hx
    · have hxb := Multiset.eq_of_mem_replicate hx
      subst x
      exact le_rfl
  · apply Multiset.le_sup
    apply Multiset.mem_add.mpr
    right
    apply Multiset.mem_add.mpr
    right
    exact Multiset.mem_replicate.mpr ⟨hbpos.ne', rfl⟩

/-- For positive `t`, the largest signature entry is `b`. -/
theorem localSignature_sup_of_t_pos
    {a b t : Nat} (hab : a ≤ b) (ht : t ≤ a) (htpos : 0 < t) :
    (localSignature a b t).sup = b := by
  have hapos : 0 < a := lt_of_lt_of_le htpos ht
  have hbpos : 0 < b := lt_of_lt_of_le hapos hab
  apply le_antisymm
  · rw [Multiset.sup_le]
    intro x hx
    simp only [localSignature, localWing, Multiset.mem_add] at hx
    rcases hx with (hx | hx) | (hx | hx)
    · exact (Multiset.eq_of_mem_replicate hx).symm ▸ hab
    · exact (Multiset.eq_of_mem_replicate hx).symm ▸
        (Nat.sub_le a 1 |>.trans hab)
    · exact (Multiset.eq_of_mem_replicate hx).symm ▸ le_rfl
    · exact (Multiset.eq_of_mem_replicate hx).symm ▸ Nat.sub_le b 1
  · apply Multiset.le_sup
    apply Multiset.mem_add.mpr
    right
    apply Multiset.mem_add.mpr
    left
    exact Multiset.mem_replicate.mpr ⟨htpos.ne', rfl⟩

/-- Entry multiplicities in the signature, used to isolate the exceptional
cross-status collision. -/
theorem localSignature_count (a b t x : Nat) :
    (localSignature a b t).count x =
      (if a = x then t else 0) +
      (if a - 1 = x then a - t else 0) +
      (if b = x then t else 0) +
      (if b - 1 = x then b - t else 0) := by
  simp [localSignature, localWing, Multiset.count_add,
    Multiset.count_replicate]
  omega

/-- Multiplicity of the maximum `b` in a positive-`t` signature. -/
private theorem localSignature_count_top_of_t_pos
    {a b t : Nat} (hab : a ≤ b) (ht : t ≤ a) (htpos : 0 < t) :
    (localSignature a b t).count b = if a = b then 2 * t else t := by
  rw [localSignature_count]
  by_cases heq : a = b
  · subst b
    have hpred : a - 1 ≠ a := by omega
    simp [hpred]
    omega
  · have halt : a < b := lt_of_le_of_ne hab heq
    have hbpos : 0 < b := lt_of_lt_of_le htpos (ht.trans hab)
    have hpreda : a - 1 ≠ b := by omega
    have hpredb : b - 1 ≠ b := by omega
    simp [heq, hpreda, hpredb]

/-- In a zero-`t` signature with unequal endpoints, the maximum `d-1` occurs
exactly `d` times. -/
private theorem localSignature_count_pred_of_t_zero
    {c d : Nat} (hcd : c < d) (hdpos : 0 < d) :
    (localSignature c d 0).count (d - 1) = d := by
  rw [localSignature_count]
  by_cases hc : c = 0
  · subst c
    simp
  · have hcpos : 0 < c := Nat.pos_of_ne_zero hc
    have hcpred : c - 1 ≠ d - 1 := by omega
    have hdne : d ≠ d - 1 := by omega
    simp [hcpred, hdne]

/-- A positive-`t` signature can equal a zero-`t` signature only in the
exceptional orientation `F(1,1,1) = F(0,2,0)`. -/
private theorem localSignature_collision_pos_zero
    {a b t c d : Nat}
    (hab : a ≤ b) (ht : t ≤ a) (htpos : 0 < t) (hcd : c ≤ d)
    (hsig : localSignature a b t = localSignature c d 0) :
    (a, b, t) = (1, 1, 1) ∧ (c, d, 0) = (0, 2, 0) := by
  have hcard := congrArg Multiset.card hsig
  rw [localSignature_card hab ht,
    localSignature_card hcd (Nat.zero_le c)] at hcard
  have hleftNonempty : 0 < a + b := by omega
  have hrightNonempty : 0 < c + d := by omega
  have hsup := congrArg Multiset.sup hsig
  rw [localSignature_sup_of_t_pos hab ht htpos,
    localSignature_sup_of_t_eq_zero hcd hrightNonempty] at hsup
  have hdpos : 0 < d := by omega
  have hd : d = b + 1 := by omega
  have hc : c = a - 1 := by omega
  have hcdlt : c < d := by omega
  have hcount := congrArg (Multiset.count b) hsig
  have hcountLeft := localSignature_count_top_of_t_pos hab ht htpos
  have hcountRight : (localSignature c d 0).count b = d := by
    rw [hsup]
    exact localSignature_count_pred_of_t_zero hcdlt hdpos
  rw [hcountLeft, hcountRight] at hcount
  have habEq : a = b := by
    by_contra hne
    rw [if_neg hne] at hcount
    have halt : a < b := lt_of_le_of_ne hab hne
    omega
  have haSmall : a < 2 := by
    by_contra ha
    have ha2 : 2 ≤ a := by omega
    have hcountLow := congrArg (Multiset.count (a - 2)) hsig
    have hleftLow : (localSignature a b t).count (a - 2) = 0 := by
      rw [localSignature_count]
      have hane : a ≠ a - 2 := by omega
      have hapred : a - 1 ≠ a - 2 := by omega
      have hbne : b ≠ a - 2 := by omega
      have hbpred : b - 1 ≠ a - 2 := by omega
      simp [hane, hapred, hbne, hbpred]
    have hrightLow : (localSignature c d 0).count (a - 2) = a - 1 := by
      rw [localSignature_count, hc, hd]
      have hpred : a - 1 - 1 = a - 2 := by omega
      have hbne : b ≠ a - 2 := by omega
      have hbsucc : b + 1 ≠ a - 2 := by omega
      simp [hpred, hbne, hbsucc]
    rw [hleftLow, hrightLow] at hcountLow
    omega
  have ha : a = 1 := by omega
  have hb : b = 1 := by omega
  have htone : t = 1 := by omega
  have hc0 : c = 0 := by omega
  have hd2 : d = 2 := by omega
  simp [ha, hb, htone, hc0, hd2]

/-- The exceptional signatures are indeed equal. -/
theorem localSignature_exceptional :
    localSignature 0 2 0 = localSignature 1 1 1 := by
  simp [localSignature, localWing, Multiset.replicate_succ]

/-- **Sole collision theorem (A.3).**  Under the canonical ordering and
common-neighbour bounds, two local signatures are equal exactly when the
parameter triples agree or they are the two orientations of the unique
exceptional collision. -/
theorem localSignature_sole_collision
    {a b t a' b' t' : Nat}
    (hab : a ≤ b) (ht : t ≤ a)
    (hab' : a' ≤ b') (ht' : t' ≤ a') :
    localSignature a b t = localSignature a' b' t' ↔
      (a, b, t) = (a', b', t') ∨
      ((a, b, t) = (0, 2, 0) ∧ (a', b', t') = (1, 1, 1)) ∨
      ((a, b, t) = (1, 1, 1) ∧ (a', b', t') = (0, 2, 0)) := by
  constructor
  · intro hsig
    by_cases ht0 : t = 0
    · by_cases ht0' : t' = 0
      · have hcard := congrArg Multiset.card hsig
        rw [localSignature_card hab ht,
          localSignature_card hab' ht'] at hcard
        by_cases hnonempty : 0 < a + b
        · have hnonempty' : 0 < a' + b' := by omega
          have hsup := congrArg Multiset.sup hsig
          rw [ht0, ht0', localSignature_sup_of_t_eq_zero hab hnonempty,
            localSignature_sup_of_t_eq_zero hab' hnonempty'] at hsup
          have hbpos : 0 < b := by omega
          have hbpos' : 0 < b' := by omega
          have hb : b = b' := by omega
          have ha : a = a' := by omega
          left
          simp [ha, hb, ht0, ht0']
        · have ha : a = 0 := by omega
          have hb : b = 0 := by omega
          have ha' : a' = 0 := by omega
          have hb' : b' = 0 := by omega
          left
          simp [ha, hb, ht0, ha', hb', ht0']
      · have htpos' : 0 < t' := Nat.pos_of_ne_zero ht0'
        have hsig0 : localSignature a' b' t' = localSignature a b 0 := by
          simpa [ht0] using hsig.symm
        have hcollision := localSignature_collision_pos_zero
          hab' ht' htpos' hab hsig0
        right
        left
        simpa [ht0] using And.intro hcollision.2 hcollision.1
    · have htpos : 0 < t := Nat.pos_of_ne_zero ht0
      by_cases ht0' : t' = 0
      · have hsig0 : localSignature a b t = localSignature a' b' 0 := by
          simpa [ht0'] using hsig
        have hcollision := localSignature_collision_pos_zero
          hab ht htpos hab' hsig0
        right
        right
        simpa [ht0'] using hcollision
      · have htpos' : 0 < t' := Nat.pos_of_ne_zero ht0'
        have hcard := congrArg Multiset.card hsig
        rw [localSignature_card hab ht,
          localSignature_card hab' ht'] at hcard
        have hsup := congrArg Multiset.sup hsig
        rw [localSignature_sup_of_t_pos hab ht htpos,
          localSignature_sup_of_t_pos hab' ht' htpos'] at hsup
        have hb : b = b' := hsup
        have ha : a = a' := by omega
        subst b'
        subst a'
        have hsum := congrArg Multiset.sum hsig
        rw [localSignature_sum hab ht,
          localSignature_sum hab' ht'] at hsum
        have htt : t = t' := by omega
        left
        simp [htt]
  · rintro (heq | hexc | hexc)
    · rcases Prod.mk.inj heq with ⟨rfl, hrest⟩
      rcases Prod.mk.inj hrest with ⟨rfl, rfl⟩
      rfl
    · rcases Prod.mk.inj hexc.1 with ⟨rfl, hrest⟩
      rcases Prod.mk.inj hrest with ⟨rfl, rfl⟩
      rcases Prod.mk.inj hexc.2 with ⟨rfl, hrest'⟩
      rcases Prod.mk.inj hrest' with ⟨rfl, rfl⟩
      exact localSignature_exceptional
    · rcases Prod.mk.inj hexc.1 with ⟨rfl, hrest⟩
      rcases Prod.mk.inj hrest with ⟨rfl, rfl⟩
      rcases Prod.mk.inj hexc.2 with ⟨rfl, hrest'⟩
      rcases Prod.mk.inj hrest' with ⟨rfl, rfl⟩
      exact localSignature_exceptional.symm

end ILGProof.BackwardTransfer
