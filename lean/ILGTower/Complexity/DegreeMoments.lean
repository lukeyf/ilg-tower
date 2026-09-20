import ILGTower.Complexity.StructuralGrowth
import Mathlib.Algebra.Ring.Parity

/-!
# Degree moments and the first line-graph orders

The graph identities are obtained by double-counting weighted incidences.
No regularity, connectedness, or nonempty-carrier assumption is needed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Complexity

open scoped BigOperators Sym2
universe u

private theorem incidence_subtype_card {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (v : V) :
    Fintype.card {e : G.edgeSet // v ∈ (e : Sym2 V)} = G.degree v := by
  classical
  let equiv : {e : G.edgeSet // v ∈ (e : Sym2 V)} ≃ G.incidenceSet v :=
    { toFun := fun e => ⟨e.1.1, G.edge_mem_incidenceSet_iff.mpr e.2⟩
      invFun := fun e => ⟨⟨e.1, G.incidenceSet_subset v e.2⟩,
        G.edge_mem_incidenceSet_iff.mp e.2⟩
      left_inv := by intro e; rfl
      right_inv := by intro e; rfl }
  exact (Fintype.card_congr equiv).trans (G.card_incidenceSet_eq_degree v)

/-- A weighted degree sum over edges can be regrouped by the incident vertex. -/
theorem sum_edge_endpoint_weights {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (w : V → Nat) :
    (∑ e : G.edgeSet, ∑ v : V, if v ∈ (e : Sym2 V) then w v else 0) =
      ∑ v : V, G.degree v * w v := by
  classical
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro v _hv
  rw [← Finset.sum_filter]
  simp only [Finset.sum_const, smul_eq_mul]
  rw [← Fintype.card_subtype, incidence_subtype_card]

private theorem line_degree_add_two {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (e : G.edgeSet) :
    G.lineGraph.degree e + 2 =
      ∑ v : V, if v ∈ (e : Sym2 V) then G.degree v else 0 := by
  classical
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ a b =>
      change G.Adj a b at hedge
      rw [LineGeometry.lineGraph_degree_mk G hedge]
      have ha : 0 < G.degree a := (G.degree_pos_iff_exists_adj a).mpr ⟨b, hedge⟩
      have hb : 0 < G.degree b := (G.degree_pos_iff_exists_adj b).mpr ⟨a, hedge.symm⟩
      have hf : Finset.univ.filter (fun v : V => v ∈ s(a, b)) = {a, b} := by
        ext v
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Sym2.mem_iff,
          Finset.mem_insert, Finset.mem_singleton]
      rw [← Finset.sum_filter, hf, Finset.sum_pair hedge.ne]
      omega

/-- The second degree moment counts line edges and root edges. -/
theorem twice_line_edges_add_twice_edges_eq_degree_square_sum
    {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] :
    2 * G.lineGraph.edgeFinset.card + 2 * G.edgeFinset.card =
      ∑ v : V, G.degree v ^ 2 := by
  classical
  have h := Finset.sum_congr (s₁ := Finset.univ) (s₂ := Finset.univ) rfl
    (fun (e : G.edgeSet) _he => line_degree_add_two G e)
  rw [Finset.sum_add_distrib, G.lineGraph.sum_degrees_eq_twice_card_edges,
    Finset.sum_const, Finset.card_univ, smul_eq_mul, G.card_edgeSet,
    sum_edge_endpoint_weights] at h
  simpa only [pow_two, Nat.mul_comm] using h

private theorem twice_choose_two_add (d : Nat) : 2 * d.choose 2 + d = d ^ 2 := by
  cases d with
  | zero => simp
  | succ d =>
      have h := Nat.add_one_mul_choose_eq d 1
      simp only [Nat.choose_one_right] at h
      nlinarith

/-- Each root vertex contributes one line edge for each pair of its incident edges. -/
theorem line_edges_eq_sum_choose_degree {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] :
    G.lineGraph.edgeFinset.card = ∑ v : V, (G.degree v).choose 2 := by
  classical
  have h := twice_line_edges_add_twice_edges_eq_degree_square_sum G
  have hs := Finset.sum_congr (s₁ := Finset.univ) (s₂ := Finset.univ) rfl
    (fun (v : V) _hv => twice_choose_two_add (G.degree v))
  rw [Finset.sum_add_distrib, ← Finset.mul_sum,
    G.sum_degrees_eq_twice_card_edges] at hs
  omega

local instance momentDecidableEq (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _
local instance momentDecidableAdj (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- Exact second line order on the packaged graph. -/
theorem lineOrder_two (G : FiniteSimpleGraph.{u}) :
    lineOrder G 2 = ∑ v : G.Vertex, (G.graph.degree v).choose 2 := by
  classical
  calc
    lineOrder G 2 = Fintype.card G.graph.lineGraph.edgeSet :=
      Fintype.card_congr (Equiv.refl _)
    _ = G.graph.lineGraph.edgeFinset.card := G.graph.lineGraph.card_edgeSet
    _ = _ := line_edges_eq_sum_choose_degree G.graph

/-- Sum of the two endpoint degrees, independent of an orientation of the edge. -/
def endpointDegreeSum {V : Type u} [Fintype V] [DecidableEq V] (G : SimpleGraph V)
    [DecidableRel G.Adj] (e : G.edgeSet) : Nat :=
  ∑ v : V, if v ∈ (e : Sym2 V) then G.degree v else 0

/-- At a displayed edge, the orientation-free sum is the familiar `d(u)+d(v)`. -/
theorem endpointDegreeSum_mk {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] {a b : V} (hab : G.Adj a b) :
    endpointDegreeSum G ⟨s(a, b), hab⟩ = G.degree a + G.degree b := by
  have h := line_degree_add_two G ⟨s(a, b), hab⟩
  rw [LineGeometry.lineGraph_degree_mk G hab] at h
  have ha : 0 < G.degree a := (G.degree_pos_iff_exists_adj a).mpr ⟨b, hab⟩
  have hb : 0 < G.degree b := (G.degree_pos_iff_exists_adj b).mpr ⟨a, hab.symm⟩
  change G.degree a + G.degree b - 2 + 2 = endpointDegreeSum G ⟨s(a, b), hab⟩ at h
  omega

/-- The third line order is the sum of `choose(d(u)+d(v)-2,2)` over root edges. -/
theorem lineOrder_three (G : FiniteSimpleGraph.{u}) :
    lineOrder G 3 = ∑ e : G.graph.edgeSet, (endpointDegreeSum G.graph e - 2).choose 2 := by
  classical
  calc
    lineOrder G 3 = Fintype.card G.graph.lineGraph.lineGraph.edgeSet :=
      Fintype.card_congr (Equiv.refl _)
    _ = G.graph.lineGraph.lineGraph.edgeFinset.card := G.graph.lineGraph.lineGraph.card_edgeSet
    _ = ∑ e : G.graph.edgeSet, (G.graph.lineGraph.degree e).choose 2 :=
      line_edges_eq_sum_choose_degree G.graph.lineGraph
    _ = _ := by
      apply Finset.sum_congr rfl
      intro e _he
      congr 1
      have h := line_degree_add_two G.graph e
      change G.graph.lineGraph.degree e + 2 = endpointDegreeSum G.graph e at h
      omega

/-- The endpoint-degree product is well-defined on unoriented edges. -/
def endpointDegreeProduct {V : Type u} [Fintype V] (G : SimpleGraph V)
    [DecidableRel G.Adj] (e : G.edgeSet) : Nat :=
  Sym2.lift ⟨fun a b => G.degree a * G.degree b,
    fun a b => Nat.mul_comm (G.degree a) (G.degree b)⟩ e.1

private theorem sum_endpoint_mk {V : Type u} [Fintype V] [DecidableEq V]
    {a b : V} (hab : a ≠ b) (w : V → Nat) :
    (∑ v : V, if v ∈ s(a, b) then w v else 0) = w a + w b := by
  classical
  have hf : Finset.univ.filter (fun v : V => v ∈ s(a, b)) = {a, b} := by
    ext v
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Sym2.mem_iff,
      Finset.mem_insert, Finset.mem_singleton]
  rw [← Finset.sum_filter, hf, Finset.sum_pair hab]

private theorem line_degree_square_expansion {V : Type u} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (e : G.edgeSet) :
    G.lineGraph.degree e ^ 2 + 4 * G.lineGraph.degree e + 4 =
      (∑ v : V, if v ∈ (e : Sym2 V) then G.degree v ^ 2 else 0) +
        2 * endpointDegreeProduct G e := by
  classical
  have h := line_degree_add_two G e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ a b =>
      change G.Adj a b at hedge
      rw [sum_endpoint_mk hedge.ne] at h ⊢
      simp only [endpointDegreeProduct, Sym2.lift_mk]
      nlinarith

/-- Degree cubes and adjacent degree products give the third line order.
All coefficients are integral, so the identity also covers empty graphs. -/
theorem lineOrder_three_degree_moments (G : FiniteSimpleGraph.{u}) :
    2 * lineOrder G 3 + 5 * (∑ v : G.Vertex, G.graph.degree v ^ 2) =
      (∑ v : G.Vertex, G.graph.degree v ^ 3) +
        2 * (∑ e : G.graph.edgeSet, endpointDegreeProduct G.graph e) +
        6 * lineOrder G 1 := by
  classical
  have hlocal := Finset.sum_congr (s₁ := Finset.univ) (s₂ := Finset.univ) rfl
    (fun (e : G.graph.edgeSet) _he => line_degree_square_expansion G.graph e)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, smul_eq_mul, G.graph.card_edgeSet,
    sum_edge_endpoint_weights] at hlocal
  have hcube : (∑ v : G.Vertex, G.graph.degree v * G.graph.degree v ^ 2) =
      ∑ v : G.Vertex, G.graph.degree v ^ 3 := by
    apply Finset.sum_congr rfl
    intro v _hv
    ring
  rw [hcube] at hlocal
  have hm0 := twice_line_edges_add_twice_edges_eq_degree_square_sum G.graph
  have hm1 := twice_line_edges_add_twice_edges_eq_degree_square_sum G.graph.lineGraph
  have hs := G.graph.lineGraph.sum_degrees_eq_twice_card_edges
  have hc1 : lineOrder G 1 = G.graph.edgeFinset.card := order_lineGraph G
  have hc2 : lineOrder G 2 = G.graph.lineGraph.edgeFinset.card := by
    calc
      lineOrder G 2 = Fintype.card G.graph.lineGraph.edgeSet :=
        Fintype.card_congr (Equiv.refl _)
      _ = _ := G.graph.lineGraph.card_edgeSet
  have hc3 : lineOrder G 3 = G.graph.lineGraph.lineGraph.edgeFinset.card := by
    calc
      lineOrder G 3 = Fintype.card G.graph.lineGraph.lineGraph.edgeSet :=
        Fintype.card_congr (Equiv.refl _)
      _ = _ := G.graph.lineGraph.lineGraph.card_edgeSet
  rw [← hc1] at hlocal hm0
  rw [← hc2] at hm0
  rw [← hc3, ← hc2] at hm1
  rw [← hc2] at hs
  omega

/-- The degree sequence as an unordered multiset, independent of vertex names. -/
def degreeProfile (G : FiniteSimpleGraph.{u}) : Multiset Nat :=
  (Finset.univ : Finset G.Vertex).val.map (fun v => G.graph.degree v)

private theorem degreeProfile_moment (G : FiniteSimpleGraph.{u}) (k : Nat) :
    ((degreeProfile G).map (fun d => d ^ k)).sum = ∑ v : G.Vertex, G.graph.degree v ^ k := by
  simp only [degreeProfile, Multiset.map_map, Function.comp_apply]
  rfl

/-- With the degree sequence fixed, only the adjacent degree-product sum can
change the third line order. This is the graph-level wiring comparison. -/
theorem lineOrder_three_of_same_degreeProfile
    (G H : FiniteSimpleGraph.{u}) (hProfile : degreeProfile G = degreeProfile H) :
    lineOrder H 3 + (∑ e : G.graph.edgeSet, endpointDegreeProduct G.graph e) =
      lineOrder G 3 + (∑ e : H.graph.edgeSet, endpointDegreeProduct H.graph e) := by
  have hm (k : Nat) : (∑ v : G.Vertex, G.graph.degree v ^ k) =
      ∑ v : H.Vertex, H.graph.degree v ^ k := by
    simpa only [degreeProfile_moment] using
      congrArg (fun p : Multiset Nat => (p.map (fun d => d ^ k)).sum) hProfile
  have hedge : lineOrder G 1 = lineOrder H 1 := by
    have hsumG := G.graph.sum_degrees_eq_twice_card_edges
    have hsumH := H.graph.sum_degrees_eq_twice_card_edges
    have h1 := hm 1
    simp only [pow_one] at h1
    have hcG : lineOrder G 1 = G.graph.edgeFinset.card := order_lineGraph G
    have hcH : lineOrder H 1 = H.graph.edgeFinset.card := order_lineGraph H
    omega
  have hG := lineOrder_three_degree_moments G
  have hH := lineOrder_three_degree_moments H
  rw [hm 2, hm 3, hedge] at hG
  omega

/-- The edge-product change caused by a valid degree-preserving switch.
The graph identities above supply its interpretation as the change in `n3`. -/
theorem edge_product_switch (a b x y : Int) :
    (a * b + x * y) - (a * x + b * y) = (a - y) * (b - x) := by ring

/-- Average root degree, expressed over the rationals. -/
def meanDegree (G : FiniteSimpleGraph.{u}) : ℚ :=
  (∑ v : G.Vertex, (G.graph.degree v : ℚ)) / order G

/-- Population variance of the root degrees. -/
def degreeVariance (G : FiniteSimpleGraph.{u}) : ℚ :=
  (∑ v : G.Vertex, ((G.graph.degree v : ℚ) - meanDegree G) ^ 2) / order G

/-- Mean degree is twice the root edge count divided by root order. -/
theorem meanDegree_eq (G : FiniteSimpleGraph.{u}) :
    meanDegree G = 2 * (lineOrder G 1 : ℚ) / order G := by
  unfold meanDegree
  congr 1
  have h := G.graph.sum_degrees_eq_twice_card_edges
  have hc : lineOrder G 1 = G.graph.edgeFinset.card := order_lineGraph G
  rw [hc]
  exact_mod_cast h

/-- The exact size at depth two separates average degree and degree variance. -/
theorem lineOrder_two_mean_variance (G : FiniteSimpleGraph.{u}) (hn : 0 < order G) :
    (lineOrder G 2 : ℚ) = (order G : ℚ) / 2 *
      ((meanDegree G) ^ 2 - meanDegree G + degreeVariance G) := by
  have hnq : (order G : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hmomentNat : 2 * lineOrder G 2 + ∑ v : G.Vertex, G.graph.degree v =
      ∑ v : G.Vertex, G.graph.degree v ^ 2 := by
    rw [lineOrder_two, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun v _hv => twice_choose_two_add (G.graph.degree v))
  have hmoment : 2 * (lineOrder G 2 : ℚ) + ∑ v : G.Vertex, (G.graph.degree v : ℚ) =
      ∑ v : G.Vertex, (G.graph.degree v : ℚ) ^ 2 := by exact_mod_cast hmomentNat
  have hmean : meanDegree G * (order G : ℚ) =
      ∑ v : G.Vertex, (G.graph.degree v : ℚ) := by
    unfold meanDegree
    exact div_mul_cancel₀ _ hnq
  have hexpand : (∑ v : G.Vertex, ((G.graph.degree v : ℚ) - meanDegree G) ^ 2) =
      (∑ v : G.Vertex, (G.graph.degree v : ℚ) ^ 2) -
        2 * meanDegree G * (∑ v : G.Vertex, (G.graph.degree v : ℚ)) +
        (order G : ℚ) * (meanDegree G) ^ 2 := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul, order]
    rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  have hvar : degreeVariance G * (order G : ℚ) =
      (∑ v : G.Vertex, (G.graph.degree v : ℚ) ^ 2) -
        2 * meanDegree G * (∑ v : G.Vertex, (G.graph.degree v : ℚ)) +
        (order G : ℚ) * (meanDegree G) ^ 2 := by
    unfold degreeVariance
    rw [div_mul_cancel₀ _ hnq, hexpand]
  rw [← hmean] at hvar hmoment
  nlinarith

/-- The exact expansion factor from line depth one to two. -/
theorem lineOrder_two_div_one (G : FiniteSimpleGraph.{u})
    (hn : 0 < order G) (hm : 0 < lineOrder G 1) :
    (lineOrder G 2 : ℚ) / lineOrder G 1 =
      meanDegree G - 1 + degreeVariance G / meanDegree G := by
  have hnq : (order G : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hmq : (lineOrder G 1 : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hm)
  rw [lineOrder_two_mean_variance G hn, meanDegree_eq]
  field_simp

/-- At fixed positive root order and mean degree, the depth-two order
increases exactly by half the order times the variance increase. -/
theorem lineOrder_two_variance_difference
    (G H : FiniteSimpleGraph.{u}) (hn : 0 < order G)
    (horder : order G = order H) (hmean : meanDegree G = meanDegree H) :
    (lineOrder H 2 : ℚ) - lineOrder G 2 =
      (order G : ℚ) / 2 * (degreeVariance H - degreeVariance G) := by
  rw [lineOrder_two_mean_variance G hn,
    lineOrder_two_mean_variance H (by omega), ← horder, ← hmean]
  ring

end ILGTower.Complexity
