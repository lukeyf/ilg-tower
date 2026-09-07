import ILGTower.Graph.DegreeGrowth
import ILGTower.Graph.NestedCenterBlocks

/-!
# Closed high-degree tails of connected line towers

The published prolific-graph theorem enters the paper by producing some
connected line level of minimum degree at least three.  From that point on,
only elementary line-graph geometry is needed.  This module closes that
elementary part without exposing a separate edge-nonemptiness assumption at
every depth:

* connectedness and edge nonemptiness persist;
* the pointwise lower bound at depth `r` is `2^r + 2`;
* two graphs that each eventually reach the degree-three regime have one
  common line depth where both have minimum degree at least five.

No eventual-structure theorem is asserted here.  Its exact output is isolated
in `EventuallyConnectedMinDegreeThree`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace HighDegreeTail

open scoped Sym2
open NestedCenterBlocks

universe u v

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- The numerical degree is independent of the finite enumeration of the
same neighbor subtype. -/
private theorem degree_eq_of_neighborFintypes
    {Z : Type u} (F : SimpleGraph Z) (z : Z)
    (i j : Fintype (F.neighborSet z)) :
    @SimpleGraph.degree Z F z i = @SimpleGraph.degree Z F z j := by
  calc
    @SimpleGraph.degree Z F z i = @Fintype.card (F.neighborSet z) i :=
      (@SimpleGraph.card_neighborSet_eq_degree Z F z i).symm
    _ = @Fintype.card (F.neighborSet z) j :=
      @Fintype.card_congr _ _ i j (Equiv.refl _)
    _ = @SimpleGraph.degree Z F z j :=
      @SimpleGraph.card_neighborSet_eq_degree Z F z j

/-- A local edge-degree-sum bound gives a pointwise minimum-degree bound on
the line graph.  This also handles roots with low-degree vertices provided
every edge compensates at its other endpoint. -/
theorem lineGraph_minDegreeAtLeast_of_edge_degree_sum
    (K : FiniteSimpleGraph.{u}) (d : Nat)
    (hDegreeSum : ∀ x y, K.graph.Adj x y →
      d + 2 ≤ K.graph.degree x + K.graph.degree y) :
    MinDegreeAtLeast K.lineGraph d := by
  intro e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ x y =>
      change K.graph.Adj x y at hedge
      let edgeVertex : K.graph.edgeSet := ⟨s(x, y), hedge⟩
      let sourceNeighborFintype :
          Fintype (K.graph.lineGraph.neighborSet edgeVertex) := by
        letI : DecidableRel K.graph.lineGraph.Adj :=
          ILGProof.PairRefinement.lineGraphAdjDecidable K.graph
        infer_instance
      have hRawFormula :
          @SimpleGraph.degree K.graph.edgeSet K.graph.lineGraph edgeVertex
              sourceNeighborFintype =
            K.graph.degree x + K.graph.degree y - 2 := by
        simpa only [edgeVertex, sourceNeighborFintype] using
          (LineGeometry.lineGraph_degree_mk K.graph hedge)
      have hFormula :
          K.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
            K.graph.degree x + K.graph.degree y - 2 := by
        calc
          K.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
              @SimpleGraph.degree K.graph.edgeSet K.graph.lineGraph edgeVertex
                sourceNeighborFintype := by
            apply degree_eq_of_neighborFintypes
          _ = K.graph.degree x + K.graph.degree y - 2 := hRawFormula
      rw [hFormula]
      have hsum := hDegreeSum x y hedge
      omega

/-- Pointwise form of the elementary line-degree recurrence. -/
theorem lineGraph_minDegreeAtLeast
    (K : FiniteSimpleGraph.{u}) (d : Nat)
    (hDegree : MinDegreeAtLeast K d) :
    MinDegreeAtLeast K.lineGraph (2 * d - 2) := by
  apply lineGraph_minDegreeAtLeast_of_edge_degree_sum K (2 * d - 2)
  intro x y hxy
  have hx := hDegree x
  have hy := hDegree y
  have hxpos : 0 < K.graph.degree x :=
    (K.graph.degree_pos_iff_exists_adj x).2 ⟨y, hxy⟩
  have hypos : 0 < K.graph.degree y :=
    (K.graph.degree_pos_iff_exists_adj y).2 ⟨x, hxy.symm⟩
  omega

/-- A nonempty finite graph of pointwise minimum degree at least one has an
edge. -/
theorem edgeSet_nonempty_of_minDegree_one
    (K : FiniteSimpleGraph.{u})
    (hVertex : Nonempty K.Vertex)
    (hDegree : MinDegreeAtLeast K 1) :
    K.graph.edgeSet.Nonempty := by
  obtain ⟨x⟩ := hVertex
  have hx : 0 < K.graph.degree x :=
    lt_of_lt_of_le Nat.zero_lt_one (hDegree x)
  obtain ⟨y, hxy⟩ := (K.graph.degree_pos_iff_exists_adj x).mp hx
  exact ⟨s(x, y), hxy⟩

/-- Starting from a connected degree-three graph, every line level is
connected, has an edge, and satisfies the closed pointwise lower bound
`2^r + 2`. -/
theorem connected_tower_of_minDegree_three
    (K : FiniteSimpleGraph.{u})
    (hConnected : K.graph.Connected)
    (hDegree : MinDegreeAtLeast K 3) :
    ∀ r,
      (K.iteratedLineGraph r).graph.Connected ∧
      (K.iteratedLineGraph r).graph.edgeSet.Nonempty ∧
      MinDegreeAtLeast (K.iteratedLineGraph r) (2 ^ r + 2) := by
  intro r
  induction r with
  | zero =>
      have hEdge : K.graph.edgeSet.Nonempty :=
        edgeSet_nonempty_of_minDegree_one K hConnected.nonempty
          (fun x ↦ le_trans (by omega) (hDegree x))
      simpa only [FiniteSimpleGraph.iteratedLineGraph_zero, pow_zero,
        Nat.reduceAdd] using And.intro hConnected (And.intro hEdge hDegree)
  | succ r ih =>
      rcases ih with ⟨hConnectedR, hEdgeR, hDegreeR⟩
      have hConnectedNext :
          (K.iteratedLineGraph (r + 1)).graph.Connected := by
        rw [FiniteSimpleGraph.iteratedLineGraph_succ]
        exact LineGeometry.FiniteSimpleGraph.lineGraph_connected
          (K.iteratedLineGraph r) hConnectedR hEdgeR
      have hDegreeStep :
          MinDegreeAtLeast (K.iteratedLineGraph r).lineGraph
            (2 * (2 ^ r + 2) - 2) :=
        lineGraph_minDegreeAtLeast (K.iteratedLineGraph r)
          (2 ^ r + 2) hDegreeR
      have hBoundEq :
          2 * (2 ^ r + 2) - 2 = 2 ^ (r + 1) + 2 := by
        rw [Nat.pow_succ]
        omega
      have hDegreeNext :
          MinDegreeAtLeast (K.iteratedLineGraph (r + 1))
            (2 ^ (r + 1) + 2) := by
        simpa only [FiniteSimpleGraph.iteratedLineGraph_succ, hBoundEq] using
          hDegreeStep
      have hVertexNext :
          Nonempty (K.iteratedLineGraph (r + 1)).Vertex := by
        rw [FiniteSimpleGraph.iteratedLineGraph_succ]
        exact hEdgeR.to_subtype
      have hEdgeNext :
          (K.iteratedLineGraph (r + 1)).graph.edgeSet.Nonempty :=
        edgeSet_nonempty_of_minDegree_one
          (K.iteratedLineGraph (r + 1)) hVertexNext
          (fun x ↦ le_trans (Nat.one_le_iff_ne_zero.mpr (by simp))
            (hDegreeNext x))
      exact ⟨hConnectedNext, hEdgeNext, hDegreeNext⟩

/-- Two line steps from a connected degree-three root reach the paper's
minimum-degree-five regime (in fact the checked bound is six). -/
theorem connected_minDegree_five_after_two
    (K : FiniteSimpleGraph.{u})
    (hConnected : K.graph.Connected)
    (hDegree : MinDegreeAtLeast K 3) :
    (K.iteratedLineGraph 2).graph.Connected ∧
      MinDegreeAtLeast (K.iteratedLineGraph 2) 5 := by
  obtain ⟨hConn, _hEdge, hDeg⟩ :=
    connected_tower_of_minDegree_three K hConnected hDegree 2
  refine ⟨hConn, fun x ↦ ?_⟩
  exact le_trans (by norm_num) (hDeg x)

/-- Pointwise minimum degree at least five is closed under every line step. -/
theorem minDegree_five_iteratedLineGraph
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) :
    ∀ r, MinDegreeAtLeast (K.iteratedLineGraph r) 5 := by
  intro r
  induction r with
  | zero => simpa using hDegree
  | succ r ih =>
      have hStep := lineGraph_minDegreeAtLeast
        (K.iteratedLineGraph r) 5 ih
      rw [FiniteSimpleGraph.iteratedLineGraph_succ]
      intro x
      exact le_trans (by norm_num) (hStep x)

/-- A connected minimum-degree-five root stays connected, edgeful, and of
minimum degree at least five at every line depth. -/
theorem connected_tower_of_minDegree_five
    (K : FiniteSimpleGraph.{u})
    (hConnected : K.graph.Connected)
    (hDegree : MinDegreeAtLeast K 5) :
    ∀ r,
      (K.iteratedLineGraph r).graph.Connected ∧
      (K.iteratedLineGraph r).graph.edgeSet.Nonempty ∧
      MinDegreeAtLeast (K.iteratedLineGraph r) 5 := by
  intro r
  obtain ⟨hConn, hEdge, _hDegreeThree⟩ :=
    connected_tower_of_minDegree_three K hConnected
      (fun x ↦ le_trans (by omega) (hDegree x)) r
  exact ⟨hConn, hEdge, minDegree_five_iteratedLineGraph K hDegree r⟩

/-- Exact interface expected from the published eventual-growth theorem: a
line tower eventually reaches a connected level of minimum degree at least
three. -/
def EventuallyConnectedMinDegreeThree
    (K : FiniteSimpleGraph.{u}) : Prop :=
  ∃ s, (K.iteratedLineGraph s).graph.Connected ∧
    MinDegreeAtLeast (K.iteratedLineGraph s) 3

/-- An edgeful connected graph whose every edge has endpoint-degree sum at
least five enters the degree-three regime after one line step.  This is an
unconditional, checkable growth criterion covering roots with leaves or
degree-two vertices when their adjacent endpoint is sufficiently large. -/
theorem eventuallyConnectedMinDegreeThree_of_edge_degree_sum_five
    (K : FiniteSimpleGraph.{u})
    (hConnected : K.graph.Connected)
    (hEdge : K.graph.edgeSet.Nonempty)
    (hDegreeSum : ∀ x y, K.graph.Adj x y →
      5 ≤ K.graph.degree x + K.graph.degree y) :
    EventuallyConnectedMinDegreeThree K := by
  refine ⟨1, ?_, ?_⟩
  · simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using
      LineGeometry.FiniteSimpleGraph.lineGraph_connected
        K hConnected hEdge
  · simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
      FiniteSimpleGraph.iteratedLineGraph_zero] using
      lineGraph_minDegreeAtLeast_of_edge_degree_sum K 3 (by
        intro x y hxy
        simpa using hDegreeSum x y hxy)

/-- A useful structural specialization: minimum degree two and the absence
of a degree-two--degree-two edge imply entry into the degree-three regime in
one step. -/
theorem eventuallyConnectedMinDegreeThree_of_no_adjacent_degree_two
    (K : FiniteSimpleGraph.{u})
    (hConnected : K.graph.Connected)
    (hEdge : K.graph.edgeSet.Nonempty)
    (hDegreeTwo : MinDegreeAtLeast K 2)
    (hNoAdjacentTwo : ∀ x y, K.graph.Adj x y →
      3 ≤ K.graph.degree x ∨ 3 ≤ K.graph.degree y) :
    EventuallyConnectedMinDegreeThree K := by
  apply eventuallyConnectedMinDegreeThree_of_edge_degree_sum_five
    K hConnected hEdge
  intro x y hxy
  rcases hNoAdjacentTwo x y hxy with hx | hy
  · exact Nat.add_le_add hx (hDegreeTwo y)
  · exact Nat.add_le_add (hDegreeTwo x) hy

/-- Once two finite towers each reach the connected degree-three regime, one
common line depth places both in the connected minimum-degree-five regime.
This is the synchronization step needed after applying eventual growth to
finitely many components. -/
theorem exists_common_connected_minDegree_five_tail
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : EventuallyConnectedMinDegreeThree G)
    (hH : EventuallyConnectedMinDegreeThree H) :
    ∃ S,
      (G.iteratedLineGraph S).graph.Connected ∧
      (H.iteratedLineGraph S).graph.Connected ∧
      MinDegreeAtLeast (G.iteratedLineGraph S) 5 ∧
      MinDegreeAtLeast (H.iteratedLineGraph S) 5 := by
  obtain ⟨sG, hConnectedG, hDegreeG⟩ := hG
  obtain ⟨sH, hConnectedH, hDegreeH⟩ := hH
  let S := max sG sH + 2
  let dG := S - sG
  let dH := S - sH
  have hsG : sG ≤ S := by
    have h := Nat.le_max_left sG sH
    simp only [S]
    omega
  have hsH : sH ≤ S := by
    have h := Nat.le_max_right sG sH
    simp only [S]
    omega
  have hSG : sG + dG = S := Nat.add_sub_of_le hsG
  have hSH : sH + dH = S := Nat.add_sub_of_le hsH
  have hdG : 2 ≤ dG := by simp [dG, S]; omega
  have hdH : 2 ≤ dH := by simp [dH, S]; omega
  obtain ⟨hConnG, _hEdgeG, hDegG⟩ :=
    connected_tower_of_minDegree_three (G.iteratedLineGraph sG)
      hConnectedG hDegreeG dG
  obtain ⟨hConnH, _hEdgeH, hDegH⟩ :=
    connected_tower_of_minDegree_three (H.iteratedLineGraph sH)
      hConnectedH hDegreeH dH
  have hPowG : 4 ≤ 2 ^ dG := by
    have h := Nat.pow_le_pow_right (n := 2) (by norm_num) hdG
    norm_num at h ⊢
    exact h
  have hPowH : 4 ≤ 2 ^ dH := by
    have h := Nat.pow_le_pow_right (n := 2) (by norm_num) hdH
    norm_num at h ⊢
    exact h
  have hFiveG :
      MinDegreeAtLeast ((G.iteratedLineGraph sG).iteratedLineGraph dG) 5 :=
    fun x ↦ le_trans (by omega) (hDegG x)
  have hFiveH :
      MinDegreeAtLeast ((H.iteratedLineGraph sH).iteratedLineGraph dH) 5 :=
    fun x ↦ le_trans (by omega) (hDegH x)
  refine ⟨S, ?_, ?_, ?_, ?_⟩
  · rw [← hSG, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hConnG
  · rw [← hSH, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hConnH
  · rw [← hSG, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hFiveG
  · rw [← hSH, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hFiveH

/-- Finite-family synchronization.  If every member of a finite family has
some connected degree-three line level, one common depth places the entire
family in the connected degree-five regime.  The empty family is handled
vacuously. -/
theorem exists_common_connected_minDegree_five_tail_family
    {A : Type*} [Finite A] (K : A → FiniteSimpleGraph.{u})
    (hEventually : ∀ i, EventuallyConnectedMinDegreeThree (K i)) :
    ∃ S, ∀ i,
      ((K i).iteratedLineGraph S).graph.Connected ∧
      MinDegreeAtLeast ((K i).iteratedLineGraph S) 5 := by
  classical
  letI : Fintype A := Fintype.ofFinite A
  let stage : A → Nat := fun i ↦ (hEventually i).choose
  let bound : Nat := Finset.univ.sup stage
  let S := bound + 2
  refine ⟨S, fun i ↦ ?_⟩
  have hStageSpec := (hEventually i).choose_spec
  have hStageLeBound : stage i ≤ bound := by
    exact Finset.le_sup (f := stage) (Finset.mem_univ i)
  let d := S - stage i
  have hStageLeS : stage i ≤ S := by
    simp only [S]
    omega
  have hStageAdd : stage i + d = S := Nat.add_sub_of_le hStageLeS
  have hd : 2 ≤ d := by
    simp only [d, S]
    omega
  obtain ⟨hConn, _hEdge, hDeg⟩ :=
    connected_tower_of_minDegree_three
      ((K i).iteratedLineGraph (stage i))
      hStageSpec.1 hStageSpec.2 d
  have hPow : 4 ≤ 2 ^ d := by
    have h := Nat.pow_le_pow_right (n := 2) (by norm_num) hd
    norm_num at h ⊢
    exact h
  have hFive :
      MinDegreeAtLeast
        (((K i).iteratedLineGraph (stage i)).iteratedLineGraph d) 5 :=
    fun x ↦ le_trans (by omega) (hDeg x)
  constructor
  · rw [← hStageAdd, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hConn
  · rw [← hStageAdd, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hFive

end HighDegreeTail
end ILGTower
