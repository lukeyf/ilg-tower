import ILGTower.Combinatorics.PathStencilEvaluator

/-!
# The odd path-stencil identity

Two consecutive copies of the even alternating stencil telescope to the two
outer endpoints of their odd-width union.  This file proves that identity
directly for the bounded integer path-row evaluator and for its real cast.

No shortestness, path, or length-bound hypothesis is needed.  The proof is
an equality of finite sums indexed by local path positions, so it remains
valid when several displayed positions name the same vertex.  In particular,
all multiplicities are preserved, including the case `m = 0`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

noncomputable section

namespace ILGTower.OddPathStencil

open scoped BigOperators
open Polynomial
open ILGTower.EndpointStencil
open ILGTower.PathStencilEvaluator

/-! ## Integer rows -/

/-- **Pointwise odd path-stencil identity.**  The width-`2m` alternating row
at start zero plus its translate to start one leaves exactly the two outer
endpoint indicators of the width-`2m+1` union.  Repeated vertices retain
their full multiplicity on both sides. -/
theorem windowRow_oddPathStencil_apply
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (m : Nat) :
    windowRowEvaluator p 0 (2 * m) (alternatingStencil (2 * m)) v +
        windowRowEvaluator p 1 (2 * m) (alternatingStencil (2 * m)) v =
      (if p.getVert 0 = v then 1 else 0) +
        (if p.getVert (2 * m + 1) = v then 1 else 0) := by
  classical
  let n := 2 * m
  let source : Fin (n + 1) → ℤ := fun i ↦
    if p.getVert i.1 = v
    then (alternatingStencil n).coeff i.1 else 0
  let shifted : Fin (n + 1) → ℤ := fun i ↦
    if p.getVert (1 + i.1) = v
    then (alternatingStencil n).coeff i.1 else 0
  have hSourceRow :
      windowRowEvaluator p 0 n (alternatingStencil n) v =
        ∑ i : Fin (n + 1), source i := by
    unfold windowRowEvaluator
    apply Finset.sum_congr rfl
    intro i _hi
    simp only [source, Nat.zero_add]
  have hShiftedRow :
      windowRowEvaluator p 1 n (alternatingStencil n) v =
        ∑ i : Fin (n + 1), shifted i := by
    rfl
  have hSourceZero :
      source 0 = if p.getVert 0 = v then 1 else 0 := by
    simp [source, coeff_alternatingStencil]
  have hnEven : Even n := ⟨m, by simp [n, two_mul]⟩
  have hShiftedLast :
      shifted (Fin.last n) =
        if p.getVert (n + 1) = v then 1 else 0 := by
    simp only [shifted, Fin.val_last]
    rw [coeff_alternatingStencil, if_pos le_rfl,
      hnEven.neg_one_pow]
    simp only [Nat.add_comm]
  have hCancel (i : Fin n) :
      source i.succ + shifted i.castSucc = 0 := by
    simp only [source, shifted, Fin.val_succ, Fin.val_castSucc,
      coeff_alternatingStencil]
    have hIndex : 1 + i.1 = i.1 + 1 := by omega
    rw [hIndex, pow_succ]
    by_cases hv : p.getVert (i.1 + 1) = v <;> simp [hv]
  have hInteriorCancel :
      (∑ i : Fin n, source i.succ) +
          ∑ i : Fin n, shifted i.castSucc = 0 := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_eq_zero fun i _hi ↦ hCancel i
  rw [show 2 * m = n by rfl, hSourceRow, hShiftedRow]
  rw [Fin.sum_univ_succ source, Fin.sum_univ_castSucc shifted]
  rw [hSourceZero, hShiftedLast]
  calc
    (if p.getVert 0 = v then 1 else 0) +
          (∑ i : Fin n, source i.succ) +
          ((∑ i : Fin n, shifted i.castSucc) +
            if p.getVert (n + 1) = v then 1 else 0) =
        ((if p.getVert 0 = v then 1 else 0) +
          (if p.getVert (n + 1) = v then 1 else 0)) +
          ((∑ i : Fin n, source i.succ) +
            ∑ i : Fin n, shifted i.castSucc) := by ring
    _ = (if p.getVert 0 = v then 1 else 0) +
          (if p.getVert (n + 1) = v then 1 else 0) := by
      rw [hInteriorCancel]
      ring

/-- **Integer row form.**  The same identity, with the two endpoint
indicators packaged as the endpoint-polynomial evaluator of the odd union.
-/
theorem windowRow_oddPathStencil
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (m : Nat) :
    windowRowEvaluator p 0 (2 * m) (alternatingStencil (2 * m)) +
        windowRowEvaluator p 1 (2 * m) (alternatingStencil (2 * m)) =
      windowRowEvaluator p 0 (2 * m + 1)
        (1 + z ^ (2 * m + 1)) := by
  funext v
  simp only [Pi.add_apply]
  rw [windowRow_oddPathStencil_apply p m,
    windowRow_endpointPolynomial]
  simp only [Nat.zero_add]

/-! ## Real rows -/

/-- Pointwise real-valued odd path-stencil identity. -/
theorem real_windowRow_oddPathStencil_apply
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (m : Nat) :
    realWindowRowEvaluator p 0 (2 * m) (alternatingStencil (2 * m)) v +
        realWindowRowEvaluator p 1 (2 * m)
          (alternatingStencil (2 * m)) v =
      (if p.getVert 0 = v then 1 else 0) +
        (if p.getVert (2 * m + 1) = v then 1 else 0) := by
  unfold realWindowRowEvaluator
  exact_mod_cast windowRow_oddPathStencil_apply p m (v := v)

/-- **Real row form.**  The two real alternating rows equal the real
endpoint-polynomial row of their odd-width union. -/
theorem real_windowRow_oddPathStencil
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (m : Nat) :
    realWindowRowEvaluator p 0 (2 * m) (alternatingStencil (2 * m)) +
        realWindowRowEvaluator p 1 (2 * m)
          (alternatingStencil (2 * m)) =
      realWindowRowEvaluator p 0 (2 * m + 1)
        (1 + z ^ (2 * m + 1)) := by
  funext v
  simp only [Pi.add_apply]
  rw [real_windowRow_oddPathStencil_apply p m,
    real_windowRow_endpointPolynomial]
  simp only [Nat.zero_add]

end ILGTower.OddPathStencil
