import ILGTower.Complexity.StructuralGrowth
import ILGTower.Theorem.HardPrefixes

/-!
# Literal graph size at the first separating depth

The cubic witnesses are derived from the proved line-history pullback and
published root CFI hardness. No lower bound on line depth is assumed here.
The conclusion concerns explicitly represented line graphs, not compressed
executors or the intrinsic complexity of graph isomorphism.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Complexity

open Counting

local instance identificationDecidableAdj (G : FiniteSimpleGraph.{0}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- The first depth at which this particular pair is separated. -/
def FirstSeparatingDepth (G H : FiniteSimpleGraph.{0}) (t : Nat) : Prop :=
  (∀ s, s < t → LevelThreeWLEquivalent s G H) ∧ ¬ LevelThreeWLEquivalent t G H

/-- Nonisomorphic connected regular graphs have a first separating depth,
using the already proved identification theorem with Whitney reconstruction. -/
theorem exists_first_separating_depth
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (G H : FiniteSimpleGraph.{0}) (hG : ConnectedCubic G) (hH : ConnectedCubic H)
    (hNotIso : ¬ G.Isomorphic H) : ∃ t, FirstSeparatingDepth G H t := by
  classical
  have hNotAll : ¬ ∀ r, LevelThreeWLEquivalent r G H := by
    intro hAll
    exact hNotIso (RegularIdentification.isomorphic_of_allDepth_of_whitney
      hWhitney G H hG.regularDomain hH.regularDomain hAll)
  have hex : ∃ t, ¬ LevelThreeWLEquivalent t G H := not_forall.mp hNotAll
  refine ⟨Nat.find hex, ?_, Nat.find_spec hex⟩
  intro s hs
  by_contra hne
  exact Nat.find_min hex hs hne

private theorem quadratic_exponent_comparison (n C t : Nat)
    (hC : 1 ≤ C) (hn : n ≤ 3 * C * t) :
    n ^ 2 / (72 * C ^ 2) ≤ t ^ 2 / 8 := by
  have hc : 0 < 9 * C ^ 2 := by positivity
  have hs := Nat.pow_le_pow_left hn 2
  have hs' : n ^ 2 ≤ (9 * C ^ 2) * t ^ 2 := by nlinarith
  calc
    n ^ 2 / (72 * C ^ 2) ≤ ((9 * C ^ 2) * t ^ 2) / (72 * C ^ 2) :=
      Nat.div_le_div_right hs'
    _ = t ^ 2 / 8 := by
      rw [show 72 * C ^ 2 = (9 * C ^ 2) * 8 by ring,
        Nat.mul_div_mul_left _ _ hc]

/-- Explicit cubic-order lower bound after substituting a linear depth bound. -/
theorem cubic_order_lower_of_linear_depth
    (G : FiniteSimpleGraph.{0}) (hG : G.graph.IsRegularOfDegree 3)
    (C t : Nat) (hC : 1 ≤ C) (ht : 4 ≤ t) (hn : 1 ≤ order G)
    (hDepth : order G ≤ 3 * C * t) :
    2 ^ ((order G) ^ 2 / (72 * C ^ 2)) ≤ lineOrder G t := by
  have hp := Nat.pow_le_pow_right (show 1 ≤ 2 by decide)
    (quadratic_exponent_comparison (order G) C t hC hDepth)
  have hmul : 2 ^ (t ^ 2 / 8) ≤ order G * 2 ^ (t ^ 2 / 8) := by
    simpa only [one_mul] using Nat.mul_le_mul_right (2 ^ (t ^ 2 / 8)) hn
  exact hp.trans (hmul.trans (cubic_order_quadratic_lower G hG t ht))

/-- Worst-case literal size at the first separating depth. Root orders are
unbounded, the first depth is at least linear in root order, and both
represented graphs have a quadratic exponential lower bound on order.
All external inputs concern published background results on the roots or
ordinary interpretations; the line-graph cost conclusion is proved here. -/
theorem exists_unbounded_first_separation_cost
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (hCFI : LinearCubicCFILowerBound)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y) :
    ∃ C : Nat, 1 ≤ C ∧ ∀ N : Nat, ∃ G H : FiniteSimpleGraph.{0}, ∃ t : Nat,
      ConnectedCubic G ∧ ConnectedCubic H ∧
      order G = order H ∧ N ≤ order G ∧ ¬ G.Isomorphic H ∧
      FirstSeparatingDepth G H t ∧ 4 ≤ t ∧ order G ≤ 3 * C * t ∧
      2 ^ ((order G) ^ 2 / (72 * C ^ 2)) ≤ lineOrder G t ∧
      2 ^ ((order H) ^ 2 / (72 * C ^ 2)) ≤ lineOrder H t := by
  obtain ⟨C, hC, hFamily⟩ := HardPrefixes.exists_linear_cubic_hard_prefixes hOtto hWL hCFI
  refine ⟨C, hC, ?_⟩
  intro N
  obtain ⟨G, H, hG, hH, hOrder, hLower, hUpper, hNotIso, hPrefix⟩ := hFamily (N + 3)
  obtain ⟨t, ht⟩ := exists_first_separating_depth hWhitney G H hG hH hNotIso
  have hLater : N + 3 < t := by
    by_contra h
    exact ht.2 (hPrefix t (by omega))
  have hDepth : order G ≤ 3 * C * t := by
    change Fintype.card G.Vertex ≤ _
    have hm := Nat.mul_le_mul_left (3 * C) (show N + 3 + 1 ≤ t by omega)
    nlinarith
  have hDepthH : order H ≤ 3 * C * t := by
    change Fintype.card H.Vertex ≤ _
    rw [← hOrder]
    exact hDepth
  have hn : 1 ≤ order G := by change 1 ≤ Fintype.card G.Vertex; omega
  have hnH : 1 ≤ order H := by change 1 ≤ Fintype.card H.Vertex; omega
  refine ⟨G, H, t, hG, hH, hOrder, ?_, hNotIso, ht, by omega, hDepth, ?_, ?_⟩
  · change N ≤ Fintype.card G.Vertex
    omega
  · exact cubic_order_lower_of_linear_depth G hG.2 C t hC (by omega) hn hDepth
  · exact cubic_order_lower_of_linear_depth H hH.2 C t hC (by omega) hnH hDepthH

end ILGTower.Complexity
