import ILGTower.WL.IsolatedVertexInvariant
import ILGProof.PairRefinement.SmallDegreeClassifications
import Mathlib.Combinatorics.SimpleGraph.CycleGraph
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite
import Mathlib.Combinatorics.SimpleGraph.Hamiltonian
import Mathlib.Combinatorics.SimpleGraph.Matching

/-!
# Rigidity of the nonprolific connected graphs

The final tower argument removes paths, cycles, and the claw before applying
eventual line-degree growth.  This file supplies the graph-theoretic rigidity
behind that removal.  The first lemma is useful independently: a bijective
graph homomorphism between finite graphs is an isomorphism as soon as it
preserves every vertex degree.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace NonprolificClassification

open ILGProof.PairRefinement

universe u v

/-- A bijective homomorphism of finite simple graphs that preserves every
vertex degree reflects adjacency and hence is a graph isomorphism. -/
theorem iso_of_bijective_hom_of_degree_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (f : G →g H) (hf : Function.Bijective f)
    (hDegree : ∀ x, H.degree (f x) = G.degree x) :
    Nonempty (G ≃g H) := by
  let e : X ≃ Y := Equiv.ofBijective f hf
  refine ⟨{ __ := e, map_rel_iff' := ?_ }⟩
  intro a b
  constructor
  · intro hab
    change H.Adj (f a) (f b) at hab
    let emb : X ↪ Y := ⟨f, hf.injective⟩
    have hSubset :
        (G.neighborFinset a).map emb ⊆ H.neighborFinset (f a) := by
      intro y hy
      simp only [Finset.mem_map] at hy
      obtain ⟨x, hx, rfl⟩ := hy
      rw [SimpleGraph.mem_neighborFinset]
      change H.Adj (f a) (f x)
      exact f.map_rel' <| by
        simpa only [SimpleGraph.mem_neighborFinset] using hx
    have hCard :
        ((G.neighborFinset a).map emb).card =
          (H.neighborFinset (f a)).card := by
      simp only [Finset.card_map, SimpleGraph.card_neighborFinset_eq_degree,
        hDegree]
    have hEq :
        (G.neighborFinset a).map emb = H.neighborFinset (f a) :=
      Finset.eq_of_subset_of_card_le hSubset hCard.ge
    have hfb : f b ∈ H.neighborFinset (f a) :=
      by simpa only [SimpleGraph.mem_neighborFinset] using hab
    rw [← hEq] at hfb
    simp only [Finset.mem_map] at hfb
    obtain ⟨c, hc, hcb⟩ := hfb
    have : c = b := hf.injective hcb
    simpa only [SimpleGraph.mem_neighborFinset, this] using hc
  · exact f.map_rel'

/-- Every vertex has degree exactly two. -/
def TwoRegular {X : Type u} [Finite X]
    (G : SimpleGraph X) : Prop :=
  ∀ x, (G.neighborSet x).ncard = 2

/-- Convert the enumeration-independent two-regular predicate to numerical
degree for any chosen finite enumeration. -/
theorem degree_eq_two_of_twoRegular
    {X : Type u} [Fintype X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (hRegular : TwoRegular G) (x : X) : G.degree x = 2 := by
  rw [← SimpleGraph.card_neighborSet_eq_degree,
    Set.fintypeCard_eq_ncard, hRegular x]

/-- The degree formulation of two-regularity implies mathlib's set-of-cycles
formulation. -/
theorem isCycles_of_twoRegular
    {X : Type u} [Finite X]
    (G : SimpleGraph X)
    (hRegular : TwoRegular G) : G.IsCycles := by
  intro x _hx
  exact hRegular x

/-- Every cycle graph of order at least three has degree two at each
vertex, in a form that does not expose dependent casts. -/
theorem cycleGraph_degree_eq_two_of_three_le
    {n : Nat} (hn : 3 ≤ n) (i : Fin n) :
    (SimpleGraph.cycleGraph n).degree i = 2 := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  exact SimpleGraph.cycleGraph_degree_three_le

/-- The degree pattern of a nontrivial finite path: two distinct endpoints
have degree one and every other vertex has degree two. -/
def PathDegreePattern
    {X : Type u} [Finite X] (G : SimpleGraph X)
    (a b : X) : Prop :=
  a ≠ b ∧ (G.neighborSet a).ncard = 1 ∧
    (G.neighborSet b).ncard = 1 ∧
      ∀ x, x ≠ a → x ≠ b → (G.neighborSet x).ncard = 2

/-- Closing the two endpoints of a path-degree graph by one missing edge
produces a two-regular graph. -/
theorem twoRegular_sup_edge_of_pathDegreePattern
    {X : Type u} [Finite X]
    (G : SimpleGraph X)
    {a b : X} (hPattern : PathDegreePattern G a b)
    (hNotAdj : ¬ G.Adj a b) :
    TwoRegular (G ⊔ SimpleGraph.edge a b) := by
  classical
  intro x
  rcases hPattern with ⟨hab, hDegreeA, hDegreeB, hDegreeOther⟩
  by_cases hxa : x = a
  · subst x
    have hNeighbor :
        (G ⊔ SimpleGraph.edge a b).neighborSet a =
          insert b (G.neighborSet a) := by
      ext y
      simp only [SimpleGraph.mem_neighborSet, SimpleGraph.sup_adj,
        SimpleGraph.edge_adj, Set.mem_insert_iff]
      aesop
    rw [hNeighbor, Set.ncard_insert_of_notMem]
    · omega
    · simpa only [SimpleGraph.mem_neighborSet] using hNotAdj
  · by_cases hxb : x = b
    · subst x
      have hNeighbor :
          (G ⊔ SimpleGraph.edge a b).neighborSet b =
            insert a (G.neighborSet b) := by
        ext y
        simp only [SimpleGraph.mem_neighborSet, SimpleGraph.sup_adj,
          SimpleGraph.edge_adj, Set.mem_insert_iff]
        aesop
      rw [hNeighbor, Set.ncard_insert_of_notMem]
      · omega
      · simpa only [SimpleGraph.mem_neighborSet, SimpleGraph.adj_comm] using
          hNotAdj
    · have hNeighbor :
          (G ⊔ SimpleGraph.edge a b).neighborSet x =
            G.neighborSet x := by
        ext y
        simp only [SimpleGraph.mem_neighborSet, SimpleGraph.sup_adj,
          SimpleGraph.edge_adj]
        aesop
      rw [hNeighbor, hDegreeOther x hxa hxb]

/-- Reversing a Hamiltonian path preserves Hamiltonicity. -/
theorem _root_.SimpleGraph.Walk.IsHamiltonian.reverse
    {X : Type u} [DecidableEq X]
    {G : SimpleGraph X} {a b : X} {p : G.Walk a b}
    (hp : p.IsHamiltonian) : p.reverse.IsHamiltonian := by
  intro x
  simpa only [SimpleGraph.Walk.support_reverse, List.count_reverse] using hp x

/-- A spanning simple cycle is Hamiltonian. -/
theorem hamiltonianCycle_of_isCycle_of_forall_mem
    {X : Type u} [DecidableEq X]
    {G : SimpleGraph X} {v : X} {p : G.Walk v v}
    (hpCycle : p.IsCycle) (hpMem : ∀ x, x ∈ p.support) :
    p.IsHamiltonianCycle := by
  have hpTailMem : ∀ x, x ∈ p.tail.support := by
    intro x
    have hx : x ∈ p.support.tail := by
      have hx' := hpMem x
      rw [← p.cons_tail_support] at hx'
      simp only [List.mem_cons] at hx'
      rcases hx' with rfl | hx'
      · exact p.end_mem_tail_support hpCycle.not_nil
      · exact hx'
    simpa only [p.support_tail_of_not_nil hpCycle.not_nil] using hx
  exact ⟨hpCycle, hpCycle.isPath_tail.isHamiltonian_of_mem hpTailMem⟩

/-- A finite connected two-regular graph contains a Hamiltonian cycle. -/
theorem exists_hamiltonianCycle_of_connected_twoRegular
    {X : Type u} [Finite X] [DecidableEq X]
    (G : SimpleGraph X)
    (hConnected : G.Connected) (hRegular : TwoRegular G) :
    ∃ (v : X) (p : G.Walk v v), p.IsHamiltonianCycle := by
  have hCycles : G.IsCycles := isCycles_of_twoRegular G hRegular
  obtain ⟨v⟩ := hConnected.nonempty
  let C : G.ConnectedComponent := G.connectedComponentMk v
  have hvC : v ∈ C.supp := by
    exact SimpleGraph.ConnectedComponent.connectedComponentMk_mem
  have hvNeighbor : (G.neighborSet v).Nonempty := by
    exact Set.nonempty_of_ncard_ne_zero (by simp only [hRegular v]; omega)
  obtain ⟨p, hpCycle, hpVerts⟩ :=
    hCycles.exists_cycle_toSubgraph_verts_eq_connectedComponentSupp
      hvC hvNeighbor
  have hCSupp : C.supp = Set.univ := by
    ext x
    simp only [Set.mem_univ, iff_true, SimpleGraph.ConnectedComponent.mem_supp_iff]
    apply SimpleGraph.ConnectedComponent.sound
    exact hConnected x v
  have hpMem : ∀ x, x ∈ p.support := by
    intro x
    rw [← p.mem_verts_toSubgraph, hpVerts, hCSupp]
    exact Set.mem_univ x
  exact ⟨v, p, hamiltonianCycle_of_isCycle_of_forall_mem hpCycle hpMem⟩

/-- A finite connected two-regular simple graph is isomorphic to the cycle
graph on its number of vertices.  The proof extracts the spanning cycle from
mathlib's checked `IsCycles` decomposition and upgrades its bijective
homomorphism to an isomorphism by degree preservation. -/
theorem cycleGraph_isomorphic_of_connected_twoRegular
    {X : Type u} [Fintype X]
    (G : SimpleGraph X)
    (hConnected : G.Connected) (hRegular : TwoRegular G) :
    Nonempty (SimpleGraph.cycleGraph (Fintype.card X) ≃g G) := by
  classical
  obtain ⟨v, p, hpHamiltonian⟩ :=
    exists_hamiltonianCycle_of_connected_twoRegular G hConnected hRegular
  have hpCycle := hpHamiltonian.isCycle
  have hCardThree : 2 < Fintype.card X := by
    have hlt := G.degree_lt_card_verts v
    rw [degree_eq_two_of_twoRegular G hRegular v] at hlt
    exact hlt
  have hpLength : p.length = Fintype.card X :=
    hpHamiltonian.length_eq
  obtain ⟨f⟩ :=
    (SimpleGraph.cycleGraph_isContained_iff hCardThree).2
      ⟨v, p, hpCycle, hpLength⟩
  have hfSurjective : Function.Surjective f :=
    f.injective.surjective_of_finite
      (Fintype.equivOfCardEq (Fintype.card_fin _))
  apply iso_of_bijective_hom_of_degree_eq f.toHom
    ⟨f.injective, hfSurjective⟩
  intro i
  rw [degree_eq_two_of_twoRegular G hRegular]
  exact (cycleGraph_degree_eq_two_of_three_le (by omega) i).symm

/-- Connected two-regular finite graphs of the same order are isomorphic. -/
theorem isomorphic_of_connected_twoRegular_of_card_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hConnectedG : G.Connected) (hConnectedH : H.Connected)
    (hRegularG : TwoRegular G) (hRegularH : TwoRegular H)
    (hCard : Fintype.card X = Fintype.card Y) :
    Nonempty (G ≃g H) := by
  obtain ⟨eG⟩ :=
    cycleGraph_isomorphic_of_connected_twoRegular G hConnectedG hRegularG
  obtain ⟨eH⟩ :=
    cycleGraph_isomorphic_of_connected_twoRegular H hConnectedH hRegularH
  rw [← hCard] at eH
  exact ⟨eH.comp eG.symm⟩

/-- Stable paper-3-WL transports two-regularity through its checked
degree-preserving vertex equivalence. -/
theorem twoRegular_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (hRegular : TwoRegular G.graph) :
    TwoRegular H.graph := by
  classical
  intro y
  let e := IsolatedVertexInvariant.degreePreservingVertexEquiv h
  obtain ⟨x, rfl⟩ := e.surjective y
  rw [← Set.fintypeCard_eq_ncard,
    SimpleGraph.card_neighborSet_eq_degree]
  exact (IsolatedVertexInvariant.degreePreservingVertexEquiv_degree_eq h x).trans
    (degree_eq_two_of_twoRegular G.graph hRegular x)

/-- A connected cycle component is completely determined by stable
paper-3-WL among connected components. -/
theorem isomorphic_of_threeWLEquivalent_of_connected_twoRegular
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hRegularG : TwoRegular G.graph) :
    G.Isomorphic H := by
  classical
  apply isomorphic_of_connected_twoRegular_of_card_eq
    G.graph H.graph hConnectedG hConnectedH hRegularG
    (twoRegular_of_threeWLEquivalent h hRegularG)
  exact Fintype.card_congr
    (IsolatedVertexInvariant.degreePreservingVertexEquiv h)

/-- The one-vertex path is determined by stable paper-3-WL.  Equal order
already forces the target graph on one vertex, so no connectedness premise is
needed on the target. -/
theorem isomorphic_of_threeWLEquivalent_of_isomorphic_k1
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hK1 : Nonempty (G.graph ≃g k1Graph)) :
    G.Isomorphic H := by
  classical
  obtain ⟨eG⟩ := hK1
  have hCardG : Fintype.card G.Vertex = 1 := by
    simpa using Fintype.card_congr eG.toEquiv
  have hCardH : Fintype.card H.Vertex = 1 := by
    rw [← hCardG]
    exact (Fintype.card_congr
      (IsolatedVertexInvariant.degreePreservingVertexEquiv h)).symm
  let eH0 : H.graph ≃g H.graph.overFin hCardH :=
    H.graph.overFinIso hCardH
  have hGraph : H.graph.overFin hCardH = k1Graph :=
    Subsingleton.elim _ _
  have eH : H.graph ≃g k1Graph := by
    simpa only [hGraph] using eH0
  exact ⟨eH.symm.comp eG⟩

/-- The two-vertex path is determined by stable paper-3-WL among connected
targets.  Equal order gives two vertices, and connectedness forces their
unique possible edge. -/
theorem isomorphic_of_threeWLEquivalent_of_isomorphic_k2
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hConnectedH : H.graph.Connected)
    (hK2 : Nonempty (G.graph ≃g k2Graph)) :
    G.Isomorphic H := by
  classical
  obtain ⟨eG⟩ := hK2
  have hCardG : Fintype.card G.Vertex = 2 := by
    simpa using Fintype.card_congr eG.toEquiv
  have hCardH : Fintype.card H.Vertex = 2 := by
    rw [← hCardG]
    exact (Fintype.card_congr
      (IsolatedVertexInvariant.degreePreservingVertexEquiv h)).symm
  letI : Nontrivial H.Vertex :=
    Fintype.one_lt_card_iff_nontrivial.mp (by omega)
  obtain ⟨x⟩ := hConnectedH.nonempty
  obtain ⟨y, hxy⟩ :=
    hConnectedH.preconnected.exists_adj_of_nontrivial x
  have hEdgeNonempty : H.graph.edgeFinset.Nonempty := by
    exact SimpleGraph.edgeFinset_nonempty.mpr
      (SimpleGraph.ne_bot_iff_exists_adj.mpr ⟨x, y, hxy⟩)
  have hEdgeBound := H.graph.card_edgeFinset_le_card_choose_two
  rw [hCardH] at hEdgeBound
  norm_num at hEdgeBound
  have hEdgeCard : H.graph.edgeFinset.card = 1 := by
    have hPositive : 0 < H.graph.edgeFinset.card :=
      Finset.card_pos.mpr hEdgeNonempty
    omega
  have hEdgeSetCard : Fintype.card H.graph.edgeSet = 1 := by
    simpa only [SimpleGraph.edgeFinset_card] using hEdgeCard
  obtain ⟨eH⟩ := connected_iso_k2_of_card_edgeSet_eq_one
    H.graph hConnectedH hEdgeSetCard
  exact ⟨eH.symm.comp eG⟩

/-- The claw is determined outright by stable paper-3-WL.  The proof uses
the checked degree-multiplicity transport and the kernel-checked four-vertex
claw classification already present in `ILGProof`. -/
theorem isomorphic_of_threeWLEquivalent_of_isomorphic_claw
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hClaw : Nonempty (G.graph ≃g clawGraph)) :
    G.Isomorphic H := by
  classical
  obtain ⟨eG⟩ := hClaw
  have hCardG : Fintype.card G.Vertex = 4 := by
    simpa using Fintype.card_congr eG.toEquiv
  have hCardH : Fintype.card H.Vertex = 4 := by
    rw [← hCardG]
    exact (Fintype.card_congr
      (IsolatedVertexInvariant.degreePreservingVertexEquiv h)).symm
  have hDegree3G : degreeMultiplicity G.graph 3 = 1 := by
    rw [degreeMultiplicity_eq_of_iso G.graph clawGraph eG 3]
    decide
  have hDegree1G : degreeMultiplicity G.graph 1 = 3 := by
    rw [degreeMultiplicity_eq_of_iso G.graph clawGraph eG 1]
    decide
  have hDegree3H : degreeMultiplicity H.graph 3 = 1 := by
    rw [← IsolatedVertexInvariant.degreeMultiplicity_eq_of_threeWLEquivalent h]
    exact hDegree3G
  have hDegree1H : degreeMultiplicity H.graph 1 = 3 := by
    rw [← IsolatedVertexInvariant.degreeMultiplicity_eq_of_threeWLEquivalent h]
    exact hDegree1G
  obtain ⟨eH⟩ := iso_claw_of_card_degreeMultiplicities
    H.graph hCardH hDegree3H hDegree1H
  exact ⟨eH.symm.comp eG⟩

end NonprolificClassification
end ILGTower
