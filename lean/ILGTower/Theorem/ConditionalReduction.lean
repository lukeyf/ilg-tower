import ILGTower.Combinatorics.NestedMatching
import ILGTower.Theorem.Statement
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Conditional reductions for the Line-WL Tower theorem

This file proves the bookkeeping needed by the proposed tower proof without
asserting any of its still-missing graph-theoretic ingredients.  In
particular:

* all-depth and cumulative equivalence can be shifted to any line level;
* an isomorphic tail descends to the roots when a descent implication is
  supplied explicitly at every intervening level;
* a proposed connected/high-minimum-degree completeness theorem can be
  assembled with eventual high degree and explicit descent.

The last result is deliberately conditional.  The high-degree completeness
and descent principles are ordinary theorem arguments, not axioms, typeclass
fields, or hidden assumptions.
-/

set_option autoImplicit false

namespace ILGTower

universe u v

namespace FiniteSimpleGraph

/-- Every vertex has degree at least `d`. -/
noncomputable def MinimumDegreeAtLeast (d : Nat)
    (G : FiniteSimpleGraph.{u}) : Prop := by
  classical
  exact ∀ x, d ≤ G.graph.degree x

end FiniteSimpleGraph

/-- Refinement at depth `r` after shifting the root by `s` is refinement at
depth `s + r` in the original tower. -/
theorem levelThreeWLEquivalent_iteratedLineGraph
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (s r : Nat) :
    LevelThreeWLEquivalent r (G.iteratedLineGraph s)
        (H.iteratedLineGraph s) ↔
      LevelThreeWLEquivalent (s + r) G H := by
  simp only [LevelThreeWLEquivalent,
    FiniteSimpleGraph.iteratedLineGraph_add]

/-- All-depth equivalence survives removal of any finite prefix of the line
tower. -/
theorem AllDepthThreeWLEquivalent.shift
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) (s : Nat) :
    AllDepthThreeWLEquivalent (G.iteratedLineGraph s)
      (H.iteratedLineGraph s) := by
  intro r
  exact (levelThreeWLEquivalent_iteratedLineGraph G H s r).2 (h (s + r))

/-- Cumulative equivalence on a shifted tower is exactly equivalence on the
corresponding interval of original levels. -/
theorem cumulativeThreeWLEquivalent_iteratedLineGraph_iff
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (s R : Nat) :
    CumulativeThreeWLEquivalent R (G.iteratedLineGraph s)
        (H.iteratedLineGraph s) ↔
      ∀ r, r ≤ R → LevelThreeWLEquivalent (s + r) G H := by
  constructor
  · intro h r hr
    exact (levelThreeWLEquivalent_iteratedLineGraph G H s r).1 (h r hr)
  · intro h r hr
    exact (levelThreeWLEquivalent_iteratedLineGraph G H s r).2 (h r hr)

/-- A cumulative signature restricts to every shallower depth. -/
theorem CumulativeThreeWLEquivalent.mono
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    {R S : Nat} (hSR : S ≤ R)
    (h : CumulativeThreeWLEquivalent R G H) :
    CumulativeThreeWLEquivalent S G H := by
  intro r hr
  exact h r (hr.trans hSR)

/-- The successor cumulative signature consists of the root signature and
the cumulative signature of the line-graph tail. -/
theorem cumulativeThreeWLEquivalent_succ_iff
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat) :
    CumulativeThreeWLEquivalent (R + 1) G H ↔
      ThreeWLEquivalent G H ∧
        CumulativeThreeWLEquivalent R G.lineGraph H.lineGraph := by
  constructor
  · intro h
    refine ⟨(levelThreeWLEquivalent_zero G H).1 (h 0 (Nat.zero_le _)), ?_⟩
    intro r hr
    exact (levelThreeWLEquivalent_iteratedLineGraph G H 1 r).2
      (h (1 + r) (by omega))
  · rintro ⟨hRoot, hTail⟩ r hr
    cases r with
    | zero => exact (levelThreeWLEquivalent_zero G H).2 hRoot
    | succ r =>
        simpa only [Nat.one_add] using
          (levelThreeWLEquivalent_iteratedLineGraph G H 1 r).1
            (hTail r (by omega))

/-- All-depth equivalence is equivalently root equivalence together with
all-depth equivalence of the line-graph tail. -/
theorem allDepthThreeWLEquivalent_iff_root_and_lineGraph
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    AllDepthThreeWLEquivalent G H ↔
      ThreeWLEquivalent G H ∧
        AllDepthThreeWLEquivalent G.lineGraph H.lineGraph := by
  constructor
  · intro h
    exact ⟨(levelThreeWLEquivalent_zero G H).1 (h 0), h.shift 1⟩
  · rintro ⟨hRoot, hTail⟩ r
    cases r with
    | zero => exact (levelThreeWLEquivalent_zero G H).2 hRoot
    | succ r =>
        simpa only [Nat.one_add] using
          (levelThreeWLEquivalent_iteratedLineGraph G H 1 r).1 (hTail r)

/-- If the tower graphs are isomorphic at level `R`, and isomorphism can be
descended explicitly at every preceding level, then the roots are
isomorphic.  No converse to Whitney's theorem is assumed here: it must be
provided in `hDescent` for the concrete pair and levels at hand. -/
theorem isomorphic_of_tail_of_levelwise_descent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hTail : (G.iteratedLineGraph R).Isomorphic
      (H.iteratedLineGraph R))
    (hDescent : ∀ r, r < R →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
          (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  induction R with
  | zero => simpa using hTail
  | succ R ih =>
      apply ih
      · exact hDescent R (Nat.lt_succ_self R) hTail
      · intro r hr
        exact hDescent r (hr.trans (Nat.lt_succ_self R))

/-- All-depth WL equivalence plus a complete tail theorem and explicit
levelwise descent imply root isomorphism. -/
theorem isomorphic_of_allDepth_of_tail_completeness
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hTailComplete :
      AllDepthThreeWLEquivalent (G.iteratedLineGraph R)
          (H.iteratedLineGraph R) →
        (G.iteratedLineGraph R).Isomorphic
          (H.iteratedLineGraph R))
    (hDescent : ∀ r, r < R →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
          (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  apply isomorphic_of_tail_of_levelwise_descent G H R
  · exact hTailComplete (hAll.shift R)
  · exact hDescent

/-- **Conditional connected/high-degree assembly.** Suppose all-depth
paper-3-WL equivalence is complete for every connected pair of minimum degree
at least `d`.  If a concrete tower pair reaches that domain at level `R` and
isomorphism descends through all earlier levels, then its roots are
isomorphic.

Both substantive ingredients are explicit arguments: `hHighDegreeComplete`
is the proposed high-degree theorem, and `hDescent` records every required
inverse-line step.  Consequently this theorem does not claim the
unconditional Line-WL Tower theorem. -/
theorem isomorphic_of_eventually_connected_highDegree
    (d : Nat) (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (R : Nat)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hConnectedG : (G.iteratedLineGraph R).graph.Connected)
    (hConnectedH : (H.iteratedLineGraph R).graph.Connected)
    (hDegreeG : FiniteSimpleGraph.MinimumDegreeAtLeast d
      (G.iteratedLineGraph R))
    (hDegreeH : FiniteSimpleGraph.MinimumDegreeAtLeast d
      (H.iteratedLineGraph R))
    (hHighDegreeComplete :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        FiniteSimpleGraph.MinimumDegreeAtLeast d X →
        FiniteSimpleGraph.MinimumDegreeAtLeast d Y →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y)
    (hDescent : ∀ r, r < R →
      (G.iteratedLineGraph (r + 1)).Isomorphic
          (H.iteratedLineGraph (r + 1)) →
        (G.iteratedLineGraph r).Isomorphic
          (H.iteratedLineGraph r)) :
    G.Isomorphic H := by
  apply isomorphic_of_allDepth_of_tail_completeness G H R hAll
  · intro hTail
    exact hHighDegreeComplete _ _ hConnectedG hConnectedH
      hDegreeG hDegreeH hTail
  · exact hDescent

end ILGTower
