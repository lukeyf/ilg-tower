import Mathlib.Data.Fintype.BigOperators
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

/-- Increasing stored tuple arity multiplies the color table by root order. -/
theorem fwlStates_succ (n k : Nat) : fwlStates n (k + 1) = n * fwlStates n k := by
  simp [fwlStates, pow_succ, Nat.mul_comm]

/-- Exact arity-step ratio, written without division and valid also at zero. -/
theorem fwlReads_succ_ratio (n k : Nat) :
    k * fwlReads n (k + 1) = n * (k + 1) * fwlReads n k := by
  simp only [fwlReads, pow_succ]
  ring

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
    4 * lineStates N = d ^ 2 * fwlStates n 2 := by
  unfold lineStates fwlStates
  nlinarith [congrArg (fun x : Nat => x ^ 2) h]

/-- Complete stored arity: assigning all `n` vertex positions has `n^n` states. -/
theorem full_arity_states (n : Nat) : fwlStates n n = n ^ n := rfl

/-- Direct full-arity enumeration has an explicit `n log n` binary exponent.
`Nat.size n` is the bit length of `n`. -/
theorem full_arity_binary_bound (n : Nat) :
    fwlStates n n ≤ 2 ^ (n * n.size) := by
  unfold fwlStates
  calc
    n ^ n ≤ (2 ^ n.size) ^ n := Nat.pow_le_pow_left (Nat.lt_size_self n).le n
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
