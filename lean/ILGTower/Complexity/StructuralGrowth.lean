import ILGTower.Theorem.RegularDepthHierarchy
import Mathlib.Combinatorics.SimpleGraph.DegreeSum
import Mathlib.Data.Nat.Choose.Basic

/-!
# Literal sizes of iterated line graphs

These are exact counts for the represented graphs, not memory lower bounds
for symmetry-compressed implementations. The product identities are written
without division so they also hold for empty roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Complexity

open scoped BigOperators Sym2

universe u

local instance structuralDecidableEq (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance structuralDecidableAdj (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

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

/-- Number of vertices in a represented graph. -/
def order (G : FiniteSimpleGraph.{u}) : Nat := Fintype.card G.Vertex

/-- Number of vertices after exactly `r` line transformations. -/
def lineOrder (G : FiniteSimpleGraph.{u}) (r : Nat) : Nat := order (G.iteratedLineGraph r)

@[simp] theorem lineOrder_zero (G : FiniteSimpleGraph.{u}) : lineOrder G 0 = order G := rfl

/-- One line vertex for each root edge. -/
theorem order_lineGraph (G : FiniteSimpleGraph.{u}) :
    order G.lineGraph = G.graph.edgeFinset.card := by
  classical
  unfold order
  have hcard : Fintype.card G.lineGraph.Vertex = Fintype.card G.graph.edgeSet :=
    Fintype.card_congr (Equiv.refl _)
  exact hcard.trans G.graph.card_edgeSet

/-- The handshake identity applies at every represented depth. -/
theorem two_mul_lineOrder_succ (G : FiniteSimpleGraph.{u}) (r : Nat) :
    2 * lineOrder G (r + 1) = ∑ v, (G.iteratedLineGraph r).graph.degree v := by
  rw [lineOrder, FiniteSimpleGraph.iteratedLineGraph_succ, order_lineGraph]
  exact (G.iteratedLineGraph r).graph.sum_degrees_eq_twice_card_edges.symm

/-- The complement retains the same carrier. -/
abbrev complement (G : FiniteSimpleGraph.{u}) : FiniteSimpleGraph.{u} :=
  ⟨G.Vertex, G.graphᶜ, G.vertexFintype⟩

/-- Complementation changes one-step line order from `m` to `choose(n,2)-m`. -/
theorem order_lineGraph_add_complement (G : FiniteSimpleGraph.{u}) :
    order G.lineGraph + order (complement G).lineGraph = (order G).choose 2 := by
  classical
  have hc : order (complement G).lineGraph = G.graphᶜ.edgeFinset.card := by
    unfold order
    calc
      Fintype.card (complement G).lineGraph.Vertex = Fintype.card G.graphᶜ.edgeSet :=
        Fintype.card_congr (Equiv.refl _)
      _ = _ := G.graphᶜ.card_edgeSet
  rw [order_lineGraph G, hc]
  have hu : G.graph.edgeFinset ∪ G.graphᶜ.edgeFinset =
      (⊤ : SimpleGraph G.Vertex).edgeFinset := by
    ext e
    simp only [Finset.mem_union, SimpleGraph.mem_edgeFinset]
    change e ∈ G.graph.edgeSet ∪ G.graphᶜ.edgeSet ↔ _
    rw [← SimpleGraph.edgeSet_sup, sup_compl_eq_top]
  have hi : G.graph.edgeFinset ∩ G.graphᶜ.edgeFinset = ∅ := by
    ext e
    simp only [Finset.mem_inter, SimpleGraph.mem_edgeFinset, Finset.notMem_empty, iff_false]
    change e ∉ G.graph.edgeSet ∩ G.graphᶜ.edgeSet
    rw [← SimpleGraph.edgeSet_inf, inf_compl_eq_bot]
    simp
  rw [← Finset.card_union_add_card_inter, hu, hi]
  simp only [Finset.card_empty, Nat.add_zero,
    SimpleGraph.card_edgeFinset_top_eq_card_choose_two, order]

/-- The exact regular degree at depth `r`, for roots of degree at least two. -/
def regularDegree (d r : Nat) : Nat := 2 ^ r * (d - 2) + 2

@[simp] theorem regularDegree_zero (d : Nat) (hd : 2 ≤ d) : regularDegree d 0 = d := by
  simp only [regularDegree, pow_zero, one_mul]
  omega

theorem regularDegree_succ (d r : Nat) :
    regularDegree d (r + 1) = 2 * regularDegree d r - 2 := by
  unfold regularDegree
  rw [pow_succ]
  have h : 2 ^ r * 2 * (d - 2) = 2 * (2 ^ r * (d - 2)) := by ring
  rw [h]
  omega

/-- The graph bridge for the regular-degree formula. -/
theorem iteratedLineGraph_regular (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : G.graph.IsRegularOfDegree d) (r : Nat) :
    (G.iteratedLineGraph r).graph.IsRegularOfDegree (regularDegree d r) := by
  induction r with
  | zero =>
      intro x
      calc
        (G.iteratedLineGraph 0).graph.degree x = G.graph.degree x :=
          degree_eq_of_neighborFintypes _ _ _ _
        _ = d := hG x
        _ = regularDegree d 0 := (regularDegree_zero d hd).symm
  | succ r ih =>
      rw [FiniteSimpleGraph.iteratedLineGraph_succ, regularDegree_succ]
      exact RegularDepthHierarchy.lineGraph_isRegularOfDegree _ _ ih

/-- Denominator-free regular order recurrence: `2 n_(r+1) = n_r d_r`. -/
theorem regular_order_recurrence (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : G.graph.IsRegularOfDegree d) (r : Nat) :
    2 * lineOrder G (r + 1) = lineOrder G r * regularDegree d r := by
  rw [two_mul_lineOrder_succ]
  have hreg := iteratedLineGraph_regular G d hd hG r
  change ∀ v, _ = _ at hreg
  simp_rw [hreg]
  simp only [Finset.sum_const, Finset.card_univ, smul_eq_mul, lineOrder, order]

/-- Exact product formula. The factor `2^r` clears every handshake denominator. -/
theorem regular_order_product (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : G.graph.IsRegularOfDegree d) (r : Nat) :
    2 ^ r * lineOrder G r = order G * ∏ j ∈ Finset.range r, regularDegree d j := by
  induction r with
  | zero => simp
  | succ r ih =>
      rw [Finset.prod_range_succ, pow_succ]
      calc
        2 ^ r * 2 * lineOrder G (r + 1) =
            2 ^ r * (2 * lineOrder G (r + 1)) := by ring
        _ = 2 ^ r * (lineOrder G r * regularDegree d r) := by
          rw [regular_order_recurrence G d hd hG r]
        _ = (2 ^ r * lineOrder G r) * regularDegree d r := by ring
        _ = order G * (∏ j ∈ Finset.range r, regularDegree d j) * regularDegree d r := by rw [ih]
        _ = _ := by ring

/-- Graph size never decreases for a regular root of degree at least two. -/
theorem regular_lineOrder_mono (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : G.graph.IsRegularOfDegree d) : Monotone (lineOrder G) := by
  apply monotone_nat_of_le_succ
  intro r
  have h := regular_order_recurrence G d hd hG r
  have hh : 2 ≤ regularDegree d r := by unfold regularDegree; omega
  nlinarith

/-- A pointwise maximum-degree bound propagates through one line step. -/
theorem lineGraph_degree_le (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hG : ∀ v, G.graph.degree v ≤ d) :
    ∀ e, G.lineGraph.graph.degree e ≤ 2 * d - 2 := by
  intro e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ x y =>
      change G.graph.Adj x y at hedge
      let edgeVertex : G.graph.edgeSet := ⟨s(x, y), hedge⟩
      let sourceNeighbors : Fintype (G.graph.lineGraph.neighborSet edgeVertex) := by
        letI : DecidableRel G.graph.lineGraph.Adj :=
          ILGProof.PairRefinement.lineGraphAdjDecidable G.graph
        infer_instance
      have hf : G.lineGraph.graph.degree ⟨s(x, y), hedge⟩ =
          G.graph.degree x + G.graph.degree y - 2 := by
        calc
          _ = @SimpleGraph.degree G.graph.edgeSet G.graph.lineGraph edgeVertex
              sourceNeighbors := degree_eq_of_neighborFintypes _ _ _ _
          _ = _ := LineGeometry.lineGraph_degree_mk G.graph hedge
      rw [hf]
      have hx := hG x
      have hy := hG y
      omega

/-- The regular formula is also an upper bound for every root whose degrees
are bounded by `d`. -/
theorem iteratedLineGraph_degree_le (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : ∀ v, G.graph.degree v ≤ d) (r : Nat) :
    ∀ v, (G.iteratedLineGraph r).graph.degree v ≤ regularDegree d r := by
  induction r with
  | zero =>
      intro x
      calc
        (G.iteratedLineGraph 0).graph.degree x = G.graph.degree x :=
          degree_eq_of_neighborFintypes _ _ _ _
        _ ≤ d := hG x
        _ = regularDegree d 0 := (regularDegree_zero d hd).symm
  | succ r ih =>
      rw [FiniteSimpleGraph.iteratedLineGraph_succ, regularDegree_succ]
      exact lineGraph_degree_le _ _ ih

/-- Handshaking turns an upper degree bound into an upper order recurrence. -/
theorem bounded_order_recurrence (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : ∀ v, G.graph.degree v ≤ d) (r : Nat) :
    2 * lineOrder G (r + 1) ≤ lineOrder G r * regularDegree d r := by
  rw [two_mul_lineOrder_succ]
  calc
    _ ≤ ∑ _v : (G.iteratedLineGraph r).Vertex, regularDegree d r :=
      Finset.sum_le_sum (fun v _hv => iteratedLineGraph_degree_le G d hd hG r v)
    _ = _ := by simp [lineOrder, order]

/-- Maximum-degree size bound, with denominators cleared. Regular roots attain equality. -/
theorem bounded_order_product (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 2 ≤ d) (hG : ∀ v, G.graph.degree v ≤ d) (r : Nat) :
    2 ^ r * lineOrder G r ≤ order G * ∏ j ∈ Finset.range r, regularDegree d j := by
  induction r with
  | zero => simp
  | succ r ih =>
      rw [Finset.prod_range_succ, pow_succ]
      calc
        2 ^ r * 2 * lineOrder G (r + 1) =
            2 ^ r * (2 * lineOrder G (r + 1)) := by ring
        _ ≤ 2 ^ r * (lineOrder G r * regularDegree d r) :=
          Nat.mul_le_mul_left _ (bounded_order_recurrence G d hd hG r)
        _ = (2 ^ r * lineOrder G r) * regularDegree d r := by ring
        _ ≤ (order G * ∏ j ∈ Finset.range r, regularDegree d j) * regularDegree d r :=
          Nat.mul_le_mul_right _ ih
        _ = _ := by ring

/-- Every line step costs at most a complete graph on the current vertices. -/
theorem lineOrder_succ_le_choose (G : FiniteSimpleGraph.{u}) (r : Nat) :
    lineOrder G (r + 1) ≤ (lineOrder G r).choose 2 := by
  rw [lineOrder, FiniteSimpleGraph.iteratedLineGraph_succ, order_lineGraph]
  exact (G.iteratedLineGraph r).graph.card_edgeFinset_le_card_choose_two

/-- Roots regular of degree at least three expand order by a factor at least `3/2`. -/
theorem regular_order_step_three (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 3 ≤ d) (hG : G.graph.IsRegularOfDegree d) (r : Nat) :
    3 * lineOrder G r ≤ 2 * lineOrder G (r + 1) := by
  have hrec := regular_order_recurrence G d (by omega) hG r
  have hp : 1 ≤ 2 ^ r := Nat.one_le_pow r 2 (by decide)
  have hsub : 1 ≤ d - 2 := by omega
  have hh : 3 ≤ regularDegree d r := by
    unfold regularDegree
    nlinarith
  nlinarith

/-- The cumulative cubic enumeration through depth `R` is at most `27/19`
times the final enumeration, when each level uses the same round count. -/
theorem regular_cumulative_cubic_bound (G : FiniteSimpleGraph.{u}) (d : Nat)
    (hd : 3 ≤ d) (hG : G.graph.IsRegularOfDegree d) (R : Nat) :
    19 * (∑ j ∈ Finset.range (R + 1), lineOrder G j ^ 3) ≤
      27 * lineOrder G R ^ 3 := by
  induction R with
  | zero => simp; omega
  | succ r ih =>
      have hstep := regular_order_step_three G d hd hG r
      have hcube := Nat.pow_le_pow_left hstep 3
      rw [Finset.sum_range_succ]
      nlinarith

/-- The cubic recurrence, without an assumed numerical sequence. -/
theorem cubic_order_recurrence (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) :
    2 * lineOrder G (r + 1) = lineOrder G r * (2 ^ r + 2) := by
  simpa [regularDegree] using regular_order_recurrence G 3 (by decide) hG r

/-- A cubic line graph grows by at least `2^r` between depths `r+1` and `r+2`. -/
theorem cubic_order_step_lower (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) :
    lineOrder G (r + 1) * 2 ^ r ≤ lineOrder G (r + 2) := by
  have h := cubic_order_recurrence G hG (r + 1)
  rw [pow_succ] at h
  nlinarith

/-- Quadratic-exponent lower bound for the explicit graph order. -/
theorem cubic_order_lower_shift (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) :
    order G * 2 ^ (r.choose 2) ≤ lineOrder G (r + 1) := by
  induction r with
  | zero =>
      simpa using regular_lineOrder_mono G 3 (by decide) hG (show 0 ≤ 1 by omega)
  | succ r ih =>
      have hstep := cubic_order_step_lower G hG r
      have hmul := Nat.mul_le_mul_right (2 ^ r) ih
      rw [Nat.choose_succ_succ, Nat.choose_one_right, pow_add]
      nlinarith

/-- The exponent in the paper is `(r-1)(r-2)/2`, equivalently `choose(r-1,2)`. -/
theorem cubic_order_lower (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) (hr : 1 ≤ r) :
    order G * 2 ^ ((r - 1).choose 2) ≤ lineOrder G r := by
  simpa only [Nat.sub_add_cancel hr] using cubic_order_lower_shift G hG (r - 1)

/-- The paper's elementary exponent spelling. -/
theorem cubic_order_lower_paper (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) (hr : 2 ≤ r) :
    order G * 2 ^ ((r - 1) * (r - 2) / 2) ≤ lineOrder G r := by
  have h := cubic_order_lower G hG r (by omega)
  simpa only [Nat.choose_two_right, Nat.sub_sub] using h

/-- A convenient explicit quadratic exponent, avoiding asymptotic notation. -/
theorem cubic_order_quadratic_lower (G : FiniteSimpleGraph.{u})
    (hG : G.graph.IsRegularOfDegree 3) (r : Nat) (hr : 4 ≤ r) :
    order G * 2 ^ (r ^ 2 / 8) ≤ lineOrder G r := by
  have hchoose : 2 * (r - 1).choose 2 = (r - 1) * (r - 2) := by
    have h := Nat.add_one_mul_choose_eq (r - 2) 1
    rw [Nat.choose_one_right, show r - 2 + 1 = r - 1 by omega] at h
    simpa only [Nat.reduceAdd, Nat.mul_comm] using h.symm
  have hexp : r ^ 2 / 8 ≤ (r - 1).choose 2 := by
    have h1 : r - 1 + 1 = r := by omega
    have h2 : r - 2 + 2 = r := by omega
    have h8 : r ^ 2 ≤ 8 * (r - 1).choose 2 := by nlinarith
    omega
  exact (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hexp)).trans
    (cubic_order_lower G hG r (by omega))

end ILGTower.Complexity
