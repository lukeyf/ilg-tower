import ILGTower.Graph.LineGeometry

/-!
# Minimum-degree growth along iterated line graphs

This file iterates the elementary one-step inequality

`2 * δ(G) - 2 ≤ δ(L(G))`.

The hypotheses state explicitly that every line-graph level at which the
one-step inequality is used has a vertex (equivalently, the preceding level
has an edge).  No eventual-structure theorem is used here.
-/

set_option autoImplicit false

namespace ILGTower
namespace DegreeGrowth

open FiniteSimpleGraph

universe u

/-- The minimum degree of a packaged finite graph.  Packaging the classical
finite decision procedures behind this definition keeps theorem statements
independent of arbitrary `DecidableRel` instances. -/
noncomputable def minimumDegree (G : FiniteSimpleGraph.{u}) : Nat := by
  classical
  exact G.graph.minDegree

set_option maxHeartbeats 800000 in
-- Extra budget is local to this bridge between proof-irrelevant finite instances.
private theorem two_mul_minimumDegree_sub_two_le_lineGraph_minimumDegree
    (G : FiniteSimpleGraph.{u})
    (hEdge : G.graph.edgeSet.Nonempty) :
    2 * minimumDegree G - 2 ≤ minimumDegree G.lineGraph := by
  classical
  have hDecision : Classical.decRel G.graph.lineGraph.Adj =
      ILGProof.PairRefinement.lineGraphAdjDecidable G.graph :=
    Subsingleton.elim _ _
  unfold minimumDegree
  change 2 * G.graph.minDegree - 2 ≤
    @SimpleGraph.minDegree G.graph.edgeSet G.graph.lineGraph
      G.graph.fintypeEdgeSet (Classical.decRel _)
  rw [hDecision]
  exact LineGeometry.two_mul_minDegree_sub_two_le_lineGraph_minDegree
    G.graph hEdge

/-- Closed-form iteration of the line-graph minimum-degree recurrence.

If the root has minimum degree at least two and levels `0, ..., r - 1` all
have an edge, then

`2^r * (δ(G) - 2) + 2 ≤ δ(L^r(G))`.

The lower bound `2 ≤ δ(G)` makes the natural-number subtraction exact.
-/
theorem pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (hMin : 2 ≤ minimumDegree G)
    (hEdges : ∀ i, i < r →
      (G.iteratedLineGraph i).graph.edgeSet.Nonempty) :
    2 ^ r * (minimumDegree G - 2) + 2 ≤
      minimumDegree (G.iteratedLineGraph r) := by
  classical
  induction r with
  | zero =>
      simp only [pow_zero, one_mul, iteratedLineGraph_zero]
      omega
  | succ r ih =>
      have hEdgesBefore : ∀ i, i < r →
          (G.iteratedLineGraph i).graph.edgeSet.Nonempty := by
        intro i hi
        exact hEdges i (Nat.lt_trans hi (Nat.lt_succ_self r))
      have hInd := ih hEdgesBefore
      have hEdgeR : (G.iteratedLineGraph r).graph.edgeSet.Nonempty :=
        hEdges r (Nat.lt_succ_self r)
      have hStep :
          2 * minimumDegree (G.iteratedLineGraph r) - 2 ≤
            minimumDegree (G.iteratedLineGraph (r + 1)) := by
        simpa only [iteratedLineGraph_succ] using
          two_mul_minimumDegree_sub_two_le_lineGraph_minimumDegree
            (G.iteratedLineGraph r) hEdgeR
      have hScaled :
          2 * (2 ^ r * (minimumDegree G - 2) + 2) - 2 ≤
            2 * minimumDegree (G.iteratedLineGraph r) - 2 := by
        omega
      calc
        2 ^ (r + 1) * (minimumDegree G - 2) + 2 =
            2 * (2 ^ r * (minimumDegree G - 2)) + 2 := by
              rw [Nat.pow_succ]
              ring
        _ = 2 * (2 ^ r * (minimumDegree G - 2) + 2) - 2 := by
              omega
        _ ≤ 2 * minimumDegree (G.iteratedLineGraph r) - 2 := hScaled
        _ ≤ minimumDegree (G.iteratedLineGraph (r + 1)) := hStep

/-- The recurrence keeps every reached level at minimum degree at least two. -/
theorem two_le_iteratedLineGraph_minDegree
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (hMin : 2 ≤ minimumDegree G)
    (hEdges : ∀ i, i < r →
      (G.iteratedLineGraph i).graph.edgeSet.Nonempty) :
    2 ≤ minimumDegree (G.iteratedLineGraph r) := by
  have h := pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree
    G r hMin hEdges
  omega

/-- A minimum-degree-three root has minimum degree at least six after two
line-graph steps.  Both edge-nonemptiness assumptions are exposed. -/
theorem six_le_iteratedLineGraph_two_minDegree
    (G : FiniteSimpleGraph.{u})
    (hMin : 3 ≤ minimumDegree G)
    (hEdge0 : G.graph.edgeSet.Nonempty)
    (hEdge1 : G.lineGraph.graph.edgeSet.Nonempty) :
    6 ≤ minimumDegree (G.iteratedLineGraph 2) := by
  have hEdges : ∀ i, i < 2 →
      (G.iteratedLineGraph i).graph.edgeSet.Nonempty := by
    intro i hi
    have hiCases : i = 0 ∨ i = 1 := by omega
    rcases hiCases with rfl | rfl
    · simpa using hEdge0
    · simpa using hEdge1
  have h :=
    pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree
      G 2 (by omega) hEdges
  norm_num at h
  have hSub : 1 ≤ minimumDegree G - 2 := by omega
  have hProd : 4 ≤ 4 * (minimumDegree G - 2) := by omega
  change 6 ≤ minimumDegree G.lineGraph.lineGraph
  omega

/-- Every level from depth two onward has minimum degree at least five (in
fact the closed form gives a stronger exponential bound), provided each
preceding level has an edge. -/
theorem five_le_iteratedLineGraph_minDegree_of_two_le
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (hMin : 3 ≤ minimumDegree G)
    (hTwo : 2 ≤ r)
    (hEdges : ∀ i, i < r →
      (G.iteratedLineGraph i).graph.edgeSet.Nonempty) :
    5 ≤ minimumDegree (G.iteratedLineGraph r) := by
  have h :=
    pow_mul_minDegree_sub_two_add_two_le_iteratedLineGraph_minDegree
      G r (by omega) hEdges
  have hPow : 4 ≤ 2 ^ r := by
    have hPowRaw := Nat.pow_le_pow_right (n := 2) (by norm_num) hTwo
    norm_num at hPowRaw ⊢
    exact hPowRaw
  have hSub : 1 ≤ minimumDegree G - 2 := by omega
  have hProd : 4 ≤ 2 ^ r * (minimumDegree G - 2) := by
    calc
      4 = 4 * 1 := by norm_num
      _ ≤ 2 ^ r * (minimumDegree G - 2) :=
        Nat.mul_le_mul hPow hSub
  omega

/-- Connectedness propagates through every requested line depth when the
levels at which a line graph is taken have nonempty edge sets. -/
theorem iteratedLineGraph_connected
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (hConnected : G.graph.Connected)
    (hEdges : ∀ i, i < r →
      (G.iteratedLineGraph i).graph.edgeSet.Nonempty) :
    (G.iteratedLineGraph r).graph.Connected := by
  induction r with
  | zero => simpa using hConnected
  | succ r ih =>
      rw [iteratedLineGraph_succ]
      exact LineGeometry.lineGraph_connected
        (ih (fun i hi => hEdges i (Nat.lt_trans hi (Nat.lt_succ_self r))))
        (hEdges r (Nat.lt_succ_self r))

end DegreeGrowth
end ILGTower
