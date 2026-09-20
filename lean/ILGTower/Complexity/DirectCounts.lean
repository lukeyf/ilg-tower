import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Nat.Size
import Mathlib.Tactic

/-!
# Direct refinement enumeration counts

These counts model the literal tuple/replacement enumerations in one round.
They are not bounds for compressed implementations, sorting workspace, or
numbers of rounds to separation. Parameters name FWL arity, not OWL arity.
-/

set_option autoImplicit false

namespace ILGTower.Complexity

/-- Persistent colors of the direct `k`-FWL tuple table. -/
def fwlStates (n k : Nat) : Nat := n ^ k

/-- Literal color reads in one direct `k`-FWL round. -/
def fwlReads (n k : Nat) : Nat := k * n ^ (k + 1)

/-- Feng's global `(2,t)`-FWL retains a pair-color table. -/
def fengStates (n : Nat) : Nat := n ^ 2

/-- Literal leaf-color reads, including the old pair color, in `(2,t)`-FWL. -/
def fengReads (n t : Nat) : Nat := (t + 2).choose 2 * n ^ (t + 2)

/-- Pair-state count on a represented line graph of order `N`. -/
def lineStates (N : Nat) : Nat := N ^ 2

/-- Direct joint pair-refinement color reads on that represented graph. -/
def lineReads (N : Nat) : Nat := 2 * N ^ 3

/-- The stored tuple count is a finite function-space cardinality. -/
theorem fwlStates_eq_card (n k : Nat) :
    fwlStates n k = Fintype.card (Fin k → Fin n) := by
  simp [fwlStates]

/-- Each read is indexed by a coordinate and a tuple/replacement assignment. -/
theorem fwlReads_eq_card (n k : Nat) :
    fwlReads n k = Fintype.card (Fin k × (Fin (k + 1) → Fin n)) := by
  simp [fwlReads]

/-- Every pair-color entry in a Feng leaf is indexed by a pair of positions
and one assignment of all `t+2` positions. -/
theorem fengReads_eq_card (n t : Nat) :
    fengReads n t =
      Fintype.card (Fin ((t + 2).choose 2) × (Fin (t + 2) → Fin n)) := by
  simp [fengReads]

/-- Increasing stored tuple arity multiplies the color table by root order. -/
theorem fwlStates_succ (n k : Nat) : fwlStates n (k + 1) = n * fwlStates n k := by
  simp [fwlStates, pow_succ, Nat.mul_comm]

/-- Exact arity-step ratio, written without division and valid also at zero. -/
theorem fwlReads_succ_ratio (n k : Nat) :
    k * fwlReads n (k + 1) = n * (k + 1) * fwlReads n k := by
  simp only [fwlReads, pow_succ]
  ring

/-- Exact increase in Feng leaf reads when the aggregation arity increases. -/
theorem fengReads_succ_ratio (n t : Nat) :
    (t + 1) * fengReads n (t + 1) = n * (t + 3) * fengReads n t := by
  have hc := Nat.choose_mul_succ_eq (t + 2) 2
  have ht : t + 2 + 1 - 2 = t + 1 := by omega
  rw [ht] at hc
  unfold fengReads
  rw [show t + 1 + 2 = (t + 2) + 1 by omega, pow_succ]
  calc
    (t + 1) * ((t + 2 + 1).choose 2 * (n ^ (t + 2) * n)) =
        ((t + 2 + 1).choose 2 * (t + 1)) * (n ^ (t + 2) * n) := by ring
    _ = ((t + 2).choose 2 * (t + 2 + 1)) * (n ^ (t + 2) * n) := by rw [← hc]
    _ = _ := by ring

/-- At fixed root order Feng's stored pair table is independent of `t`. -/
theorem fengStates_eq_fwlStates_two (n : Nat) : fengStates n = fwlStates n 2 := rfl

/-- Pair refinement is precisely the arity-two direct count. -/
theorem lineReads_eq_fwlReads_two (N : Nat) : lineReads N = fwlReads N 2 := rfl

/-- A graph-size multiplier acts quadratically on explicit pair storage. -/
theorem lineStates_mul (N a : Nat) : lineStates (a * N) = a ^ 2 * lineStates N := by
  simp [lineStates, mul_pow]

/-- The same multiplier acts cubically on direct pair-refinement reads. -/
theorem lineReads_mul (N a : Nat) : lineReads (a * N) = a ^ 3 * lineReads N := by
  simp only [lineReads, mul_pow]
  ring

/-- One-step regular-graph state comparison, with denominators cleared. -/
theorem regular_one_step_states (n d N : Nat) (h : 2 * N = n * d) :
    4 * lineStates N = d ^ 2 * fengStates n := by
  unfold lineStates fengStates
  nlinarith [congrArg (fun x : Nat => x ^ 2) h]

/-- One-step regular-graph literal work comparison against `(2,2)`-FWL.
The ratio is `d^3/(24*n)` when `n` is positive. -/
theorem regular_one_step_reads (n d N : Nat) (h : 2 * N = n * d) :
    24 * n * lineReads N = d ^ 3 * fengReads n 2 := by
  have hh := congrArg (fun x : Nat => x ^ 3) h
  norm_num [lineReads, fengReads, Nat.choose]
  nlinarith [congrArg (fun x : Nat => 6 * n * x) hh]

/-- Complete stored arity: assigning all `n` vertex positions has `n^n` states. -/
theorem full_arity_states (n : Nat) : fwlStates n n = n ^ n := rfl

/-- At Feng's sufficient parameter `t=n-2`, the literal leaf enumeration
has `n^n` assignments, each carrying `choose(n,2)` colors. -/
theorem feng_full_arity_reads (n : Nat) (hn : 3 ≤ n) :
    fengReads n (n - 2) = n.choose 2 * n ^ n := by
  simp only [fengReads, Nat.sub_add_cancel (show 2 ≤ n by omega)]

/-- Direct full-arity enumeration has an explicit `n log n` binary exponent.
`Nat.size n` is the bit length of `n`. -/
theorem full_arity_binary_bound (n : Nat) :
    fwlStates n n ≤ 2 ^ (n * n.size) := by
  unfold fwlStates
  calc
    n ^ n ≤ (2 ^ n.size) ^ n := Nat.pow_le_pow_left (Nat.lt_size_self n).le n
    _ = _ := by rw [← pow_mul, Nat.mul_comm]

/-- Including every color in a full-arity Feng leaf adds only a quadratic
factor to `n^n`. -/
theorem feng_full_arity_bound (n : Nat) (hn : 3 ≤ n) :
    fengReads n (n - 2) ≤ n ^ (n + 2) := by
  rw [feng_full_arity_reads n hn, pow_add]
  have hc : n.choose 2 ≤ n ^ 2 := by
    rw [Nat.choose_two_right]
    calc
      n * (n - 1) / 2 ≤ n * (n - 1) := Nat.div_le_self _ _
      _ ≤ n * n := Nat.mul_le_mul_left _ (Nat.sub_le _ _)
      _ = _ := (pow_two n).symm
  simpa only [Nat.mul_comm] using Nat.mul_le_mul_right (n ^ n) hc

/-- An explicit binary-exponent version of the direct complete-test count. -/
theorem feng_full_arity_binary_bound (n : Nat) (hn : 3 ≤ n) :
    fengReads n (n - 2) ≤ 2 ^ ((n + 2) * n.size) := by
  calc
    fengReads n (n - 2) ≤ n ^ (n + 2) := feng_full_arity_bound n hn
    _ ≤ (2 ^ n.size) ^ (n + 2) := Nat.pow_le_pow_left (Nat.lt_size_self n).le _
    _ = _ := by rw [← pow_mul, Nat.mul_comm]

/-- The sequential root/final color-array peak stores the larger pair table. -/
theorem endpoint_state_peak (n N : Nat) :
    max (lineStates n) (lineStates N) = (max n N) ^ 2 := by
  unfold lineStates
  rcases le_total n N with h | h
  · rw [max_eq_right h, max_eq_right]
    exact Nat.pow_le_pow_left h 2
  · rw [max_eq_left h, max_eq_left]
    exact Nat.pow_le_pow_left h 2

end ILGTower.Complexity
