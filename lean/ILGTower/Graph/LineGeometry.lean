import ILGProof.PairRefinement.LineGraphInvariants
import ILGProof.PairRefinement.NamedRoots
import ILGTower.Graph.IteratedLineGraph
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Elementary geometry of finite line graphs

This module records the graph-theoretic facts about one line-graph step that
are used by the Line-WL Tower development.  In particular, it proves the
exact degree formula at a root edge and its minimum-degree consequence.
-/

set_option autoImplicit false

namespace ILGTower
namespace LineGeometry

open scoped Finset Sym2

universe u

variable {V : Type u}

/-- Root edges incident to either endpoint of `uv`, with `uv` itself removed.
These are exactly the neighbors of `uv` in the line graph. -/
private def lineNeighborEdges [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (u v : V) : Finset (Sym2 V) :=
  (G.incidenceFinset u ∪ G.incidenceFinset v).erase s(u, v)

/-- The neighbors of a line vertex `uv` are exactly the other root edges
incident to `u` or `v`, at the level of cardinality. -/
private theorem lineGraph_degree_eq_card_lineNeighborEdges
    [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    {u v : V} (huv : G.Adj u v) :
    G.lineGraph.degree (⟨s(u, v), huv⟩ : G.edgeSet) =
      #(lineNeighborEdges G u v) := by
  classical
  let e : G.edgeSet := ⟨s(u, v), huv⟩
  change #(G.lineGraph.neighborFinset e) = #(lineNeighborEdges G u v)
  apply Finset.card_bij (fun f _hf => f.1)
  · intro f hf
    have hadj : G.lineGraph.Adj e f :=
      (SimpleGraph.mem_neighborFinset G.lineGraph e f).mp hf
    rcases (SimpleGraph.lineGraph_adj_iff_exists.mp hadj) with
      ⟨hne, z, hze, hzf⟩
    have hinc : f.1 ∈ G.incidenceFinset u ∪ G.incidenceFinset v := by
      rw [Finset.mem_union]
      rcases (Sym2.mem_iff.mp hze) with rfl | rfl
      · exact Or.inl ((G.mem_incidenceFinset (v := z) f.1).mpr
          ((G.edge_mem_incidenceSet_iff (e := f)).mpr hzf))
      · exact Or.inr ((G.mem_incidenceFinset (v := z) f.1).mpr
          ((G.edge_mem_incidenceSet_iff (e := f)).mpr hzf))
    rw [lineNeighborEdges, Finset.mem_erase]
    exact ⟨fun heq => hne (Subtype.ext heq.symm), hinc⟩
  · intro a ha b hb hab
    exact Subtype.ext hab
  · intro f hf
    rw [lineNeighborEdges, Finset.mem_erase, Finset.mem_union] at hf
    rcases hf with ⟨hne, hfu | hfv⟩
    · have hfEdge : f ∈ G.edgeSet :=
        G.incidenceSet_subset u ((G.mem_incidenceFinset (v := u) f).mp hfu)
      let f' : G.edgeSet := ⟨f, hfEdge⟩
      refine ⟨f', ?_, rfl⟩
      apply (SimpleGraph.mem_neighborFinset G.lineGraph e f').mpr
      apply SimpleGraph.lineGraph_adj_iff_exists.mpr
      refine ⟨fun heq => hne (congrArg Subtype.val heq).symm, u, ?_, ?_⟩
      · exact Sym2.mem_mk_left u v
      · exact (G.edge_mem_incidenceSet_iff (e := f')).mp
          ((G.mem_incidenceFinset (v := u) f).mp hfu)
    · have hfEdge : f ∈ G.edgeSet :=
        G.incidenceSet_subset v ((G.mem_incidenceFinset (v := v) f).mp hfv)
      let f' : G.edgeSet := ⟨f, hfEdge⟩
      refine ⟨f', ?_, rfl⟩
      apply (SimpleGraph.mem_neighborFinset G.lineGraph e f').mpr
      apply SimpleGraph.lineGraph_adj_iff_exists.mpr
      refine ⟨fun heq => hne (congrArg Subtype.val heq).symm, v, ?_, ?_⟩
      · exact Sym2.mem_mk_right u v
      · exact (G.edge_mem_incidenceSet_iff (e := f')).mp
          ((G.mem_incidenceFinset (v := v) f).mp hfv)

/-- **Line-vertex degree formula.**  If `uv` is a root edge, its degree in
the line graph is `d(u) + d(v) - 2`. -/
theorem lineGraph_degree_mk
    [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    {u v : V} (huv : G.Adj u v) :
    G.lineGraph.degree (⟨s(u, v), huv⟩ : G.edgeSet) =
      G.degree u + G.degree v - 2 := by
  classical
  rw [lineGraph_degree_eq_card_lineNeighborEdges G huv]
  unfold lineNeighborEdges
  have hedgeMemU : s(u, v) ∈ G.incidenceFinset u :=
    (G.mem_incidenceFinset (v := u) s(u, v)).mpr
      (G.mk'_mem_incidenceSet_left_iff.mpr huv)
  have hedgeMemV : s(u, v) ∈ G.incidenceFinset v :=
    (G.mem_incidenceFinset (v := v) s(u, v)).mpr
      (G.mk'_mem_incidenceSet_right_iff.mpr huv)
  have hinter : G.incidenceFinset u ∩ G.incidenceFinset v = {s(u, v)} := by
    ext e
    simp only [Finset.mem_inter, G.mem_incidenceFinset, Finset.mem_singleton]
    rw [← Set.mem_inter_iff,
      G.incidenceSet_inter_incidenceSet_of_adj huv, Set.mem_singleton_iff]
  rw [Finset.card_erase_of_mem (Finset.mem_union_left _ hedgeMemU),
    Finset.card_union, hinter, Finset.card_singleton,
    G.card_incidenceFinset_eq_degree, G.card_incidenceFinset_eq_degree]
  omega

/-- **Minimum-degree growth under one line step.**  The nonempty-edge
hypothesis is exactly what is needed to make the line graph have a vertex;
mathlib defines the minimum degree of an empty-carrier graph to be zero. -/
theorem two_mul_minDegree_sub_two_le_lineGraph_minDegree
    [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    (hEdge : G.edgeSet.Nonempty) :
    2 * G.minDegree - 2 ≤ G.lineGraph.minDegree := by
  classical
  letI : Nonempty G.edgeSet := hEdge.to_subtype
  apply G.lineGraph.le_minDegree_of_forall_le_degree
  intro e
  rcases e with ⟨edge, hedge⟩
  induction edge using Sym2.inductionOn with
  | _ u v =>
      change G.Adj u v at hedge
      rw [lineGraph_degree_mk G hedge]
      have hu := G.minDegree_le_degree u
      have hv := G.minDegree_le_degree v
      omega

/-- A convenient orientation of the preceding minimum-degree inequality. -/
theorem lineGraph_minDegree_ge
    [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    (hEdge : G.edgeSet.Nonempty) :
    G.lineGraph.minDegree ≥ 2 * G.minDegree - 2 :=
  two_mul_minDegree_sub_two_le_lineGraph_minDegree G hEdge

/-- Two root edges incident to a common vertex are reachable in the line
graph (they are either equal or adjacent). -/
theorem lineGraph_reachable_of_common_endpoint
    {G : SimpleGraph V} {e f : G.edgeSet} {v : V}
    (hve : v ∈ (e : Sym2 V)) (hvf : v ∈ (f : Sym2 V)) :
    G.lineGraph.Reachable e f := by
  by_cases hef : e = f
  · subst f
    exact SimpleGraph.Reachable.rfl
  · exact SimpleGraph.Adj.reachable
      (SimpleGraph.lineGraph_adj_iff_exists.mpr
        ⟨hef, v, hve, hvf⟩)

/-- A root walk joins every edge incident to its first vertex to every edge
incident to its last vertex in the line graph. -/
theorem lineGraph_reachable_of_walk
    {G : SimpleGraph V} {u v : V} (p : G.Walk u v)
    {e f : G.edgeSet}
    (hue : u ∈ (e : Sym2 V)) (hvf : v ∈ (f : Sym2 V)) :
    G.lineGraph.Reachable e f := by
  induction p generalizing e with
  | nil =>
      exact lineGraph_reachable_of_common_endpoint hue hvf
  | @cons u w v huw p ih =>
      let first : G.edgeSet := ⟨s(u, w), huw⟩
      exact (lineGraph_reachable_of_common_endpoint
          (e := e) (f := first) hue (Sym2.mem_mk_left u w)).trans
        (ih (e := first) (Sym2.mem_mk_right u w) hvf)

/-- **Connectedness is preserved by the line-graph operation** whenever the
root has at least one edge.  No finiteness hypothesis is required. -/
theorem lineGraph_connected
    {G : SimpleGraph V} (hG : G.Connected)
    (hEdge : G.edgeSet.Nonempty) : G.lineGraph.Connected := by
  letI : Nonempty G.edgeSet := hEdge.to_subtype
  refine ⟨?_⟩
  intro e f
  rcases e with ⟨edgeE, hEdgeE⟩
  induction edgeE using Sym2.inductionOn with
  | _ a b =>
      rcases f with ⟨edgeF, hEdgeF⟩
      induction edgeF using Sym2.inductionOn with
      | _ c d =>
          change G.Adj a b at hEdgeE
          change G.Adj c d at hEdgeF
          rcases hG a c with ⟨p⟩
          exact lineGraph_reachable_of_walk p
            (Sym2.mem_mk_left a b) (Sym2.mem_mk_left c d)

/-- Packaged form of connectedness preservation. -/
theorem FiniteSimpleGraph.lineGraph_connected
    (G : FiniteSimpleGraph.{u}) (hG : G.graph.Connected)
    (hEdge : G.graph.edgeSet.Nonempty) : G.lineGraph.graph.Connected := by
  classical
  unfold FiniteSimpleGraph.lineGraph
  exact ILGTower.LineGeometry.lineGraph_connected hG hEdge

open ILGProof.PairRefinement in
/-- The line graph of the concrete triangle is complete. -/
private theorem k3_lineGraph_eq_complete :
    k3Graph.lineGraph = SimpleGraph.completeGraph k3Graph.edgeSet := by
  have hAdj : ∀ e f : k3Graph.edgeSet,
      k3Graph.lineGraph.Adj e f ↔ e ≠ f := by
    decide
  ext e f
  exact hAdj e f

open ILGProof.PairRefinement in
/-- The line graph of the concrete claw is complete. -/
private theorem claw_lineGraph_eq_complete :
    clawGraph.lineGraph = SimpleGraph.completeGraph clawGraph.edgeSet := by
  have hAdj : ∀ e f : clawGraph.edgeSet,
      clawGraph.lineGraph.Adj e f ↔ e ≠ f := by
    decide
  ext e f
  exact hAdj e f

open ILGProof.PairRefinement in
/-- The two exceptional connected Whitney roots have isomorphic line graphs:
both the triangle and the claw become a triangle. -/
theorem k3_lineGraph_isomorphic_claw_lineGraph :
    Nonempty (k3Graph.lineGraph ≃g clawGraph.lineGraph) := by
  classical
  have hcard : Fintype.card k3Graph.edgeSet =
      Fintype.card clawGraph.edgeSet := by
    decide
  rw [k3_lineGraph_eq_complete, claw_lineGraph_eq_complete]
  exact ⟨SimpleGraph.Iso.completeGraph (Fintype.equivOfCardEq hcard)⟩

open ILGProof.PairRefinement in
/-- The line graph of the triangle is again a triangle. -/
theorem k3_lineGraph_isomorphic_k3 :
    Nonempty (k3Graph.lineGraph ≃g k3Graph) := by
  classical
  have hcard : Fintype.card k3Graph.edgeSet = Fintype.card (Fin 3) := by
    decide
  rw [k3_lineGraph_eq_complete]
  exact ⟨SimpleGraph.Iso.completeGraph (Fintype.equivOfCardEq hcard)⟩

open ILGProof.PairRefinement in
/-- The line graph of the claw is a triangle. -/
theorem claw_lineGraph_isomorphic_k3 :
    Nonempty (clawGraph.lineGraph ≃g k3Graph) := by
  classical
  have hcard : Fintype.card clawGraph.edgeSet = Fintype.card (Fin 3) := by
    decide
  rw [claw_lineGraph_eq_complete]
  exact ⟨SimpleGraph.Iso.completeGraph (Fintype.equivOfCardEq hcard)⟩

end LineGeometry
end ILGTower
