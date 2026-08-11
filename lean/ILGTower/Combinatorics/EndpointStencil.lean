import Mathlib.Algebra.Polynomial.Basic
import Mathlib.Algebra.Polynomial.Coeff
import Mathlib.Algebra.Ring.GeomSum
import Lean.Elab.Tactic.Omega
import Mathlib.Tactic.Ring

/-!
# The two-state endpoint-stencil recurrence

This file extracts the purely algebraic recurrence from the all-distance
typed endpoint-cover argument.  Stencils are polynomials over `ℤ`; no graph,
line-graph carrier, coherent algebra, or provenance object is asserted to
exist here.

The virtual depth-zero state is `(2, 1)`.  One recurrence step is

* `u' = (1 + z)^2 v - z u`,
* `v' = u' - z v`.

After `m` steps, `u = 1 + z^(2m)` and
`v = ∑ i ≤ 2m, (-z)^i`.  Multiplying the latter by `1 + z` yields
the odd endpoint stencil `1 + z^(2m+1)`.
-/

set_option autoImplicit false

namespace ILGTower.EndpointStencil

open scoped BigOperators
open Polynomial

noncomputable section

/-- Integer polynomials used as finite coefficient stencils. -/
abbrev Stencil := Polynomial ℤ

/-- The formal shift along a path. -/
abbrev z : Stencil := Polynomial.X

/-- The inclusive alternating stencil
`1 - z + z² - ⋯ + (-z)^n`. -/
def alternatingStencil (n : Nat) : Stencil :=
  ∑ i ∈ Finset.range (n + 1), (-z) ^ i

/-- The two polynomial states in the even-depth recurrence. -/
structure State where
  endpoint : Stencil
  alternating : Stencil
  deriving DecidableEq

/-- One arm-centre-arm recurrence step. -/
def step (s : State) : State :=
  let nextEndpoint := (1 + z) ^ 2 * s.alternating - z * s.endpoint
  { endpoint := nextEndpoint
    alternating := nextEndpoint - z * s.alternating }

/-- The recurrence, indexed so that state `m` describes distance `2m`.
The virtual state zero makes the closed forms valid without a side
condition; state one is the paper's actual base case at distance two. -/
def state : Nat → State
  | 0 => { endpoint := 2, alternating := 1 }
  | m + 1 => step (state m)

@[simp]
theorem state_zero_endpoint : (state 0).endpoint = 2 := rfl

@[simp]
theorem state_zero_alternating : (state 0).alternating = 1 := rfl

@[simp]
theorem state_succ_endpoint (m : Nat) :
    (state (m + 1)).endpoint =
      (1 + z) ^ 2 * (state m).alternating - z * (state m).endpoint :=
  rfl

@[simp]
theorem state_succ_alternating (m : Nat) :
    (state (m + 1)).alternating =
      (state (m + 1)).endpoint - z * (state m).alternating :=
  rfl

/-! ## Closed polynomial identities -/

/-- The basic telescoping identity for the inclusive alternating stencil. -/
theorem one_add_z_mul_alternatingStencil (n : Nat) :
    (1 + z) * alternatingStencil n = 1 - (-z) ^ (n + 1) := by
  simpa only [alternatingStencil, sub_neg_eq_add, mul_comm] using
    (geom_sum_mul_neg (-z) (n + 1))

/-- For an even alternating stencil, the two unsigned parents leave only
the two odd-distance endpoints. -/
theorem odd_endpoint_identity (m : Nat) :
    (1 + z) * alternatingStencil (2 * m) = 1 + z ^ (2 * m + 1) := by
  rw [one_add_z_mul_alternatingStencil]
  rw [(show Odd (2 * m + 1) from ⟨m, rfl⟩).neg_pow]
  ring

/-- Appending two terms to an even alternating stencil gives the next even
alternating stencil. -/
theorem alternatingStencil_even_add_two (m : Nat) :
    alternatingStencil (2 * m + 2) =
      alternatingStencil (2 * m) - z ^ (2 * m + 1) +
        z ^ (2 * m + 2) := by
  have hodd : Odd (2 * m + 1) := ⟨m, rfl⟩
  have heven : Even (2 * m + 2) := ⟨m + 1, by omega⟩
  unfold alternatingStencil
  rw [show 2 * m + 2 + 1 = (2 * m + 2) + 1 by omega,
    Finset.sum_range_succ,
    show 2 * m + 2 = (2 * m + 1) + 1 by omega,
    Finset.sum_range_succ, hodd.neg_pow, heven.neg_pow]
  ring

/-- Exact coefficient pattern of the alternating stencil. -/
theorem coeff_alternatingStencil (n k : Nat) :
    (alternatingStencil n).coeff k =
      if k ≤ n then (-1 : ℤ) ^ k else 0 := by
  classical
  have hterm (i : Nat) :
      (-z) ^ i = Polynomial.C ((-1 : ℤ) ^ i) * z ^ i := by
    calc
      (-z) ^ i = (Polynomial.C (-1 : ℤ) * z) ^ i := by simp
      _ = Polynomial.C (-1 : ℤ) ^ i * z ^ i := mul_pow _ _ _
      _ = Polynomial.C ((-1 : ℤ) ^ i) * z ^ i := by rw [map_pow]
  have hcoeff (i : Nat) :
      (Polynomial.lcoeff ℤ k) ((-z) ^ i) =
        if k = i then (-1 : ℤ) ^ i else 0 := by
    change ((-z) ^ i).coeff k = _
    rw [hterm, Polynomial.coeff_C_mul_X_pow]
  rw [alternatingStencil]
  change (Polynomial.lcoeff ℤ k)
      (∑ i ∈ Finset.range (n + 1), (-z) ^ i) = _
  rw [map_sum]
  simp_rw [hcoeff]
  by_cases hk : k ≤ n
  · rw [if_pos hk]
    have hsum :
        (∑ i ∈ Finset.range (n + 1),
          if k = i then (-1 : ℤ) ^ i else 0) =
          (if k = k then (-1 : ℤ) ^ k else 0) := by
      apply Finset.sum_eq_single k
      · intro i hi hik
        simp [hik.symm]
      · simp [hk]
    simpa using hsum
  · rw [if_neg hk]
    apply Finset.sum_eq_zero
    intro i hi
    have hki : k ≠ i := by
      intro h
      subst i
      exact hk (by simpa using (Finset.mem_range.mp hi))
    simp [hki]

/-- Substituting the alternating closed form into the first recurrence
produces the next even endpoint polynomial. -/
theorem even_endpoint_step_identity (m : Nat) :
    (1 + z) ^ 2 * alternatingStencil (2 * m) -
        z * (1 + z ^ (2 * m)) =
      1 + z ^ (2 * m + 2) := by
  have hodd := odd_endpoint_identity m
  have hp1 : z ^ (2 * m + 1) = z ^ (2 * m) * z := by
    rw [show 2 * m + 1 = 2 * m + 1 by rfl, pow_succ]
  have hp2 : z ^ (2 * m + 2) = z ^ (2 * m + 1) * z := by
    rw [show 2 * m + 2 = (2 * m + 1) + 1 by omega, pow_succ]
  calc
    (1 + z) ^ 2 * alternatingStencil (2 * m) -
          z * (1 + z ^ (2 * m)) =
        (1 + z) * ((1 + z) * alternatingStencil (2 * m)) -
          z * (1 + z ^ (2 * m)) := by ring
    _ = (1 + z) * (1 + z ^ (2 * m + 1)) -
          z * (1 + z ^ (2 * m)) := by rw [hodd]
    _ = 1 + z ^ (2 * m + 2) := by rw [hp2, hp1]; ring

/-- Substituting the two closed forms into the second recurrence produces
the next alternating stencil. -/
theorem alternating_step_identity (m : Nat) :
    (1 + z ^ (2 * m + 2)) - z * alternatingStencil (2 * m) =
      alternatingStencil (2 * m + 2) := by
  have hodd := odd_endpoint_identity m
  have hone :
      (1 : Stencil) =
        (1 + z) * alternatingStencil (2 * m) - z ^ (2 * m + 1) := by
    rw [hodd]
    ring
  rw [alternatingStencil_even_add_two, hone]
  ring

/-- Simultaneous closed form of the two-state recurrence. -/
theorem state_closed_form (m : Nat) :
    (state m).endpoint = 1 + z ^ (2 * m) ∧
      (state m).alternating = alternatingStencil (2 * m) := by
  induction m with
  | zero =>
      constructor
      · change (2 : Stencil) = 1 + z ^ 0
        ring
      · change (1 : Stencil) = alternatingStencil 0
        simp [alternatingStencil]
  | succ m ih =>
      have hendpoint :
          (state (m + 1)).endpoint = 1 + z ^ (2 * (m + 1)) := by
        rw [state_succ_endpoint, ih.1, ih.2]
        simpa only [Nat.mul_add, Nat.mul_one, Nat.add_assoc] using
          even_endpoint_step_identity m
      constructor
      · exact hendpoint
      · rw [state_succ_alternating, ih.2]
        rw [hendpoint]
        simpa only [Nat.mul_add, Nat.mul_one, Nat.add_assoc] using
          alternating_step_identity m

/-- The endpoint component at even distance `2m`. -/
theorem even_endpoint_closed_form (m : Nat) :
    (state m).endpoint = 1 + z ^ (2 * m) :=
  (state_closed_form m).1

/-- The alternating component at even distance `2m`. -/
theorem even_alternating_closed_form (m : Nat) :
    (state m).alternating =
      ∑ i ∈ Finset.range (2 * m + 1), (-z) ^ i :=
  (state_closed_form m).2

/-- The odd-distance endpoint identity obtained from the alternating state. -/
theorem odd_endpoint_closed_form (m : Nat) :
    (1 + z) * (state m).alternating = 1 + z ^ (2 * m + 1) := by
  rw [(state_closed_form m).2]
  exact odd_endpoint_identity m

end

end ILGTower.EndpointStencil
