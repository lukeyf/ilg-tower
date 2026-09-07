import ILGTower.Graph.HighDegreeTail
import ILGTower.Graph.NonprolificCanonicalPaths

/-!
# Reduction of prolific growth to its graph-theoretic core

The minimum degree of an empty finite graph satisfies every pointwise lower
bound vacuously.  Consequently, the conventional statement that the minimum
degrees of the iterated line graphs tend to infinity must record
nonemptiness when translated into Lean.

This module checks all bookkeeping between that nonvacuous statement and the
growth interface used by the final tower assembly.  It intentionally does
not assert the substantive Hartke--Higgins/Niepel--Knor--Soltes theorem that a
connected graph outside the path/cycle/claw families has this growth.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace ProlificGrowthReduction

open NestedCenterBlocks
open NonprolificClassification

universe u

/-- A source-faithful, nonvacuous formulation of minimum-degree divergence
along the line tower.  The explicit vertex witness is essential: without it,
`MinDegreeAtLeast` is true on an empty iterate. -/
def MinimumDegreeTendsToInfinity
    (K : FiniteSimpleGraph.{u}) : Prop :=
  ∀ d, ∃ Q, ∀ q, Q ≤ q →
    Nonempty (K.iteratedLineGraph q).Vertex ∧
      MinDegreeAtLeast (K.iteratedLineGraph q) d

/-- Connectedness propagates from a connected root to any line level known
to be nonempty.  A vertex at level `s + 1` is an edge at level `s`, which is
exactly the extra hypothesis needed for connectedness of the next line
graph. -/
theorem iteratedLineGraph_connected_of_connected_of_nonempty
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected) :
    ∀ s, Nonempty (K.iteratedLineGraph s).Vertex →
      (K.iteratedLineGraph s).graph.Connected := by
  intro s
  induction s with
  | zero =>
      intro _hVertex
      simpa using hConnected
  | succ s ih =>
      intro hLater
      have hEdge :
          (K.iteratedLineGraph s).graph.edgeSet.Nonempty := by
        rw [FiniteSimpleGraph.iteratedLineGraph_succ] at hLater
        change Nonempty (K.iteratedLineGraph s).graph.edgeSet at hLater
        obtain ⟨e⟩ := hLater
        exact ⟨e.1, e.2⟩
      have hVertex : Nonempty (K.iteratedLineGraph s).Vertex := by
        obtain ⟨e, _he⟩ := hEdge
        exact ⟨e.out.1⟩
      rw [FiniteSimpleGraph.iteratedLineGraph_succ]
      exact LineGeometry.FiniteSimpleGraph.lineGraph_connected
        (K.iteratedLineGraph s) (ih hVertex) hEdge

/-- For a connected root, the final assembly's growth interface is exactly
the nonvacuous threshold-three statement.  Thus connectedness is bookkeeping,
not part of the remaining graph-theoretic gap. -/
theorem eventuallyConnectedMinDegreeThree_iff_exists_nonempty
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected) :
    HighDegreeTail.EventuallyConnectedMinDegreeThree K ↔
      ∃ s, Nonempty (K.iteratedLineGraph s).Vertex ∧
        MinDegreeAtLeast (K.iteratedLineGraph s) 3 := by
  constructor
  · rintro ⟨s, hConnectedS, hDegreeS⟩
    exact ⟨s, hConnectedS.nonempty, hDegreeS⟩
  · rintro ⟨s, hVertexS, hDegreeS⟩
    exact ⟨s,
      iteratedLineGraph_connected_of_connected_of_nonempty
        K hConnected s hVertexS,
      hDegreeS⟩

/-- The published divergence statement supplies the precise growth interface
used by `FinalTowerAssembly`, by specialization to degree three. -/
theorem eventuallyConnectedMinDegreeThree_of_minimumDegreeTendsToInfinity
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected)
    (hGrowth : MinimumDegreeTendsToInfinity K) :
    HighDegreeTail.EventuallyConnectedMinDegreeThree K := by
  rw [eventuallyConnectedMinDegreeThree_iff_exists_nonempty K hConnected]
  obtain ⟨Q, hQ⟩ := hGrowth 3
  exact ⟨Q, hQ Q (Nat.le_refl Q)⟩

/-- The final assembly's degree-three growth interface already implies the
full, nonvacuous minimum-degree-divergence statement.  The checked bound
`2 ^ r + 2` on the tail dominates every prescribed threshold once one waits
that many additional line steps. -/
theorem minimumDegreeTendsToInfinity_of_eventuallyConnectedMinDegreeThree
    (K : FiniteSimpleGraph.{u})
    (hEventually : HighDegreeTail.EventuallyConnectedMinDegreeThree K) :
    MinimumDegreeTendsToInfinity K := by
  obtain ⟨s, hConnectedS, hDegreeS⟩ := hEventually
  intro d
  refine ⟨s + d, ?_⟩
  intro q hq
  have hs : s ≤ q := by omega
  let r := q - s
  have hsr : s + r = q := Nat.add_sub_of_le hs
  obtain ⟨hConnectedR, _hEdgeR, hDegreeR⟩ :=
    HighDegreeTail.connected_tower_of_minDegree_three
      (K.iteratedLineGraph s) hConnectedS hDegreeS r
  have hdr : d ≤ r := by
    simp only [r]
    omega
  have hrPow : r ≤ 2 ^ r := Nat.le_of_lt r.lt_two_pow_self
  have hDegree :
      MinDegreeAtLeast
        ((K.iteratedLineGraph s).iteratedLineGraph r) d :=
    fun x ↦ le_trans (by omega) (hDegreeR x)
  constructor
  · rw [← hsr, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hConnectedR.nonempty
  · rw [← hsr, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hDegree

/-- For connected roots, the source-faithful divergence formulation and the
growth interface consumed by the final tower assembly are equivalent.  This
pinpoints the remaining Hartke--Higgins input as the existence of a single
connected degree-three line level, with no hidden asymptotic bookkeeping. -/
theorem minimumDegreeTendsToInfinity_iff_eventuallyConnectedMinDegreeThree
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected) :
    MinimumDegreeTendsToInfinity K ↔
      HighDegreeTail.EventuallyConnectedMinDegreeThree K := by
  constructor
  · exact eventuallyConnectedMinDegreeThree_of_minimumDegreeTendsToInfinity
      K hConnected
  · exact minimumDegreeTendsToInfinity_of_eventuallyConnectedMinDegreeThree K

/-- Universal adapter exposing the only remaining mathematical input: the
nonvacuous Hartke--Higgins minimum-degree-divergence theorem for connected
graphs outside the canonical path/cycle/claw families. -/
theorem prolificGrowth_of_minimumDegreeDivergence
    (hHartkeHiggins : ∀ K : FiniteSimpleGraph.{u},
      K.graph.Connected → ¬ IsCanonicalNonprolific K.graph →
        MinimumDegreeTendsToInfinity K) :
    ∀ K : FiniteSimpleGraph.{u},
      K.graph.Connected → ¬ IsCanonicalNonprolific K.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree K := by
  intro K hConnected hProlific
  exact eventuallyConnectedMinDegreeThree_of_minimumDegreeTendsToInfinity
    K hConnected (hHartkeHiggins K hConnected hProlific)

end ProlificGrowthReduction
end ILGTower
