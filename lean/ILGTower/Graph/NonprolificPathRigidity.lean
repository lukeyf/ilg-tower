import ILGTower.Graph.NonprolificClassification

/-!
# Rigidity of the nonprolific path branch

This module closes the path case left separate from the cycle and claw
classifications.  The key construction closes the two degree-one endpoints,
extracts a spanning cycle, and removes the closing edge again.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace NonprolificClassification

universe u v

/-- If the two degree-one endpoints are already adjacent, connectedness forces
the graph to consist of those two vertices. -/
lemma eq_endpoint_or_endpoint_of_connected_pathDegreePattern_of_adj
    {X : Type u} [Finite X]
    (G : SimpleGraph X) {a b x : X}
    (hConnected : G.Connected)
    (hPattern : PathDegreePattern G a b)
    (hab : G.Adj a b) : x = a ∨ x = b := by
  rcases hPattern with ⟨hne, hDegreeA, hDegreeB, _hDegreeOther⟩
  by_cases hxa : x = a
  · exact Or.inl hxa
  by_cases hxb : x = b
  · exact Or.inr hxb
  exfalso
  obtain ⟨p, hp⟩ := (hConnected a x).exists_isPath
  have hpNotNil : ¬ p.Nil := SimpleGraph.Walk.not_nil_of_ne (Ne.symm hxa)
  have hpSndAdj : G.Adj a p.snd := p.adj_snd hpNotNil
  have hpSndEq : p.snd = b := by
    have hbMem : b ∈ G.neighborSet a := by
      simpa only [SimpleGraph.mem_neighborSet] using hab
    have hpSndMem : p.snd ∈ G.neighborSet a := by
      simpa only [SimpleGraph.mem_neighborSet] using hpSndAdj
    obtain ⟨y, hy⟩ := Set.ncard_eq_one.mp hDegreeA
    rw [hy] at hbMem hpSndMem
    simpa only [Set.mem_singleton_iff] using hpSndMem.trans hbMem.symm
  have hSubsingleton : (G.neighborSet b).Subsingleton := by
    obtain ⟨y, hy⟩ := Set.ncard_eq_one.mp hDegreeB
    rw [hy]
    exact Set.subsingleton_singleton
  have hbNotMem := hp.isTrail.not_mem_support_of_subsingleton_neighborSet
    hne.symm (Ne.symm hxb) hSubsingleton
  exact hbNotMem (hpSndEq ▸
    List.mem_of_mem_tail (p.snd_mem_tail_support hpNotNil))

/-- The adjacent-endpoint case has the obvious one-edge Hamiltonian path. -/
lemma exists_hamiltonianPath_of_connected_pathDegreePattern_of_adj
    {X : Type u} [Finite X] [DecidableEq X]
    (G : SimpleGraph X) {a b : X}
    (hConnected : G.Connected)
    (hPattern : PathDegreePattern G a b)
    (hab : G.Adj a b) :
    ∃ p : G.Walk a b, p.IsHamiltonian := by
  let p : G.Walk a b := hab.toWalk
  refine ⟨p, ?_⟩
  apply SimpleGraph.Walk.IsPath.isHamiltonian_of_mem
    (by simpa [p] using hPattern.1)
  intro x
  rcases eq_endpoint_or_endpoint_of_connected_pathDegreePattern_of_adj
      G hConnected hPattern hab (x := x) with rfl | rfl <;> simp [p]

/-- When the endpoints are not adjacent, close them by a new edge, take a
spanning cycle in the resulting connected two-regular graph, orient that
cycle along the new edge, and delete precisely that first edge. -/
lemma exists_hamiltonianPath_of_connected_pathDegreePattern_of_not_adj
    {X : Type u} [Finite X] [DecidableEq X]
    (G : SimpleGraph X) {a b : X}
    (hConnected : G.Connected)
    (hPattern : PathDegreePattern G a b)
    (hNotAdj : ¬ G.Adj a b) :
    ∃ p : G.Walk a b, p.IsHamiltonian := by
  classical
  let K : SimpleGraph X := G ⊔ SimpleGraph.edge a b
  have hConnectedK : K.Connected :=
    hConnected.mono (by exact le_sup_left)
  have hRegularK : TwoRegular K := by
    simpa only [K] using
      twoRegular_sup_edge_of_pathDegreePattern G hPattern hNotAdj
  have hCyclesK : K.IsCycles := isCycles_of_twoRegular K hRegularK
  letI : K.LocallyFinite := fun _ => Fintype.ofFinite _
  obtain ⟨v, c, hcHamiltonian⟩ :=
    exists_hamiltonianCycle_of_connected_twoRegular K hConnectedK hRegularK
  let cA : K.Walk a a := c.rotate a (hcHamiltonian.mem_support a)
  have hcAHamiltonian : cA.IsHamiltonianCycle := by
    exact hcHamiltonian.rotate (hcHamiltonian.mem_support a)
  have hcAAdj : cA.toSubgraph.Adj a b := by
    exact (hcAHamiltonian.isCycle.adj_toSubgraph_iff_of_isCycles
      hCyclesK cA.start_mem_verts_toSubgraph b).2 (by
        change G.Adj a b ∨ (SimpleGraph.edge a b).Adj a b
        right
        rw [SimpleGraph.edge_adj]
        exact ⟨Or.inl ⟨rfl, rfl⟩, hPattern.1⟩)
  obtain ⟨q, hqCycle, hqSnd, hqVerts⟩ :=
    hcAHamiltonian.isCycle.exists_isCycle_snd_verts_eq hcAAdj
  have hqHamiltonian : q.IsHamiltonianCycle := by
    apply hamiltonianCycle_of_isCycle_of_forall_mem hqCycle
    intro x
    rw [← q.mem_verts_toSubgraph, hqVerts, cA.mem_verts_toSubgraph]
    exact hcAHamiltonian.mem_support x
  have hClosingNotMemTail : s(a, b) ∉ q.tail.edges := by
    have hNodup := hqCycle.isCircuit.isTrail.edges_nodup
    rw [← q.cons_tail_eq hqCycle.not_nil,
      SimpleGraph.Walk.edges_cons, List.nodup_cons] at hNodup
    simpa only [hqSnd] using hNodup.1
  have hTailEdges : ∀ e ∈ q.tail.edges, e ∈ G.edgeSet := by
    intro e he
    have heK : e ∈ K.edgeSet := q.tail.edges_subset_edgeSet he
    change e ∈ (G ⊔ SimpleGraph.edge a b).edgeSet at heK
    rw [SimpleGraph.edgeSet_sup,
      SimpleGraph.edgeSet_edge_of_ne hPattern.1] at heK
    rcases heK with heG | heClosing
    · exact heG
    · rw [Set.mem_singleton_iff] at heClosing
      exact False.elim (hClosingNotMemTail (heClosing ▸ he))
  let t : G.Walk q.snd a := q.tail.transfer G hTailEdges
  have htHamiltonian : t.IsHamiltonian := by
    intro x
    simpa only [t, SimpleGraph.Walk.support_transfer] using
      hqHamiltonian.isHamiltonian_tail x
  let t' : G.Walk b a := t.copy hqSnd rfl
  have ht'Hamiltonian : t'.IsHamiltonian := by
    intro x
    simpa only [t', SimpleGraph.Walk.support_copy] using
      htHamiltonian x
  exact ⟨t'.reverse, ht'Hamiltonian.reverse⟩

/-- Every finite connected graph with the path degree pattern has a
Hamiltonian path between the distinguished endpoints. -/
theorem exists_hamiltonianPath_of_connected_pathDegreePattern
    {X : Type u} [Finite X] [DecidableEq X]
    (G : SimpleGraph X) {a b : X}
    (hConnected : G.Connected)
    (hPattern : PathDegreePattern G a b) :
    ∃ p : G.Walk a b, p.IsHamiltonian := by
  by_cases hab : G.Adj a b
  · exact exists_hamiltonianPath_of_connected_pathDegreePattern_of_adj
      G hConnected hPattern hab
  · exact exists_hamiltonianPath_of_connected_pathDegreePattern_of_not_adj
      G hConnected hPattern hab

/-- A Hamiltonian path with the prescribed endpoint/interior degrees contains
every edge of the ambient graph.  Thus its spanning graph is the whole graph,
not merely a spanning subgraph. -/
lemma spanningCoe_toSubgraph_eq_of_hamiltonian_pathDegreePattern
    {X : Type u} [Finite X] [DecidableEq X]
    {G : SimpleGraph X} {a b : X} {p : G.Walk a b}
    (hp : p.IsHamiltonian)
    (hPattern : PathDegreePattern G a b) :
    p.toSubgraph.spanningCoe = G := by
  have hpPath : p.IsPath := hp.isPath
  have hpNotNil : ¬ p.Nil :=
    SimpleGraph.Walk.not_nil_of_ne hPattern.1
  have hNeighborNcard : ∀ x,
      (p.toSubgraph.neighborSet x).ncard =
        (G.neighborSet x).ncard := by
    intro x
    by_cases hxa : x = a
    · subst x
      rw [hpPath.neighborSet_toSubgraph_startpoint hpNotNil,
        Set.ncard_singleton, hPattern.2.1]
    by_cases hxb : x = b
    · subst x
      rw [hpPath.neighborSet_toSubgraph_endpoint hpNotNil,
        Set.ncard_singleton, hPattern.2.2.1]
    · obtain ⟨i, hi, hiLe⟩ :=
        SimpleGraph.Walk.mem_support_iff_exists_getVert.mp
          (hp.mem_support x)
      have hiNeZero : i ≠ 0 := by
        intro hiZero
        apply hxa
        rw [← hi, hiZero, p.getVert_zero]
      have hiLt : i < p.length := by
        apply lt_of_le_of_ne hiLe
        intro hiLength
        apply hxb
        rw [← hi, hiLength, p.getVert_length]
      rw [← hi,
        hpPath.ncard_neighborSet_toSubgraph_internal_eq_two hiNeZero hiLt]
      simpa only [hi] using (hPattern.2.2.2 x hxa hxb).symm
  ext x y
  have hEquiv : G.neighborSet x ≃ p.toSubgraph.neighborSet x := by
    refine @Classical.ofNonempty _ ?_
    rw [← Cardinal.eq,
      ← Set.cast_ncard (Set.toFinite (G.neighborSet x)),
      ← Set.cast_ncard (SimpleGraph.Walk.finite_neighborSet_toSubgraph p),
      hNeighborNcard]
  simpa only [SimpleGraph.Subgraph.spanningCoe_adj] using
    (SimpleGraph.Subgraph.adj_iff_of_neighborSet_equiv
      hEquiv (Set.toFinite (G.neighborSet x)) (w := y))

/-- A connected graph with the path degree pattern is canonically of path
type: it is isomorphic to the path graph on its number of vertices. -/
theorem pathGraph_isomorphic_of_connected_pathDegreePattern
    {X : Type u} [Fintype X]
    (G : SimpleGraph X) {a b : X}
    (hConnected : G.Connected)
    (hPattern : PathDegreePattern G a b) :
    Nonempty (SimpleGraph.pathGraph (Fintype.card X) ≃g G) := by
  classical
  obtain ⟨p, hpHamiltonian⟩ :=
    exists_hamiltonianPath_of_connected_pathDegreePattern
      G hConnected hPattern
  have hSpanning : p.toSubgraph.IsSpanning := by
    intro x
    rw [p.mem_verts_toSubgraph]
    exact hpHamiltonian.mem_support x
  let e : SimpleGraph.pathGraph (p.length + 1) ≃g
      p.toSubgraph.spanningCoe :=
    (p.toSubgraph.spanningCoeEquivCoeOfSpanning hSpanning).symm.comp
      hpHamiltonian.isPath.pathGraphIsoToSubgraph
  have hWhole : p.toSubgraph.spanningCoe = G :=
    spanningCoe_toSubgraph_eq_of_hamiltonian_pathDegreePattern
      hpHamiltonian hPattern
  rw [hWhole] at e
  have hLength : p.length + 1 = Fintype.card X := by
    rw [hpHamiltonian.length_eq]
    have hCardPos : 0 < Fintype.card X := Fintype.card_pos_iff.mpr ⟨a⟩
    omega
  rw [hLength] at e
  exact ⟨e⟩

/-- Connected finite graphs with the path degree pattern and the same number
of vertices are isomorphic. -/
theorem isomorphic_of_connected_pathDegreePattern_of_card_eq
    {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {aG bG : X} {aH bH : Y}
    (hConnectedG : G.Connected) (hConnectedH : H.Connected)
    (hPatternG : PathDegreePattern G aG bG)
    (hPatternH : PathDegreePattern H aH bH)
    (hCard : Fintype.card X = Fintype.card Y) :
    Nonempty (G ≃g H) := by
  obtain ⟨eG⟩ := pathGraph_isomorphic_of_connected_pathDegreePattern
    G hConnectedG hPatternG
  obtain ⟨eH⟩ := pathGraph_isomorphic_of_connected_pathDegreePattern
    H hConnectedH hPatternH
  rw [← hCard] at eH
  exact ⟨eH.comp eG.symm⟩

/-- Stable paper-3-WL transports the complete path degree pattern through
its checked degree-preserving vertex equivalence. -/
theorem pathDegreePattern_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) {a b : G.Vertex}
    (hPattern : PathDegreePattern G.graph a b) :
    PathDegreePattern H.graph
      (IsolatedVertexInvariant.degreePreservingVertexEquiv h a)
      (IsolatedVertexInvariant.degreePreservingVertexEquiv h b) := by
  classical
  let e := IsolatedVertexInvariant.degreePreservingVertexEquiv h
  have hNcard : ∀ x,
      (H.graph.neighborSet (e x)).ncard =
        (G.graph.neighborSet x).ncard := by
    intro x
    rw [← Set.fintypeCard_eq_ncard,
      SimpleGraph.card_neighborSet_eq_degree,
      IsolatedVertexInvariant.degreePreservingVertexEquiv_degree_eq h,
      ← SimpleGraph.card_neighborSet_eq_degree,
      Set.fintypeCard_eq_ncard]
  refine ⟨(fun hab => hPattern.1 (e.injective hab)),
    hNcard a |>.trans hPattern.2.1,
    hNcard b |>.trans hPattern.2.2.1, ?_⟩
  intro y hya hyb
  obtain ⟨x, rfl⟩ := e.surjective y
  apply (hNcard x).trans
  apply hPattern.2.2.2 x
  · intro hxa
    exact hya (congrArg e hxa)
  · intro hxb
    exact hyb (congrArg e hxb)

/-- A connected path component is completely determined by stable
paper-3-WL among connected graphs. -/
theorem isomorphic_of_threeWLEquivalent_of_connected_pathDegreePattern
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    {a b : G.Vertex}
    (hPatternG : PathDegreePattern G.graph a b) :
    G.Isomorphic H := by
  classical
  let e := IsolatedVertexInvariant.degreePreservingVertexEquiv h
  apply isomorphic_of_connected_pathDegreePattern_of_card_eq
    G.graph H.graph hConnectedG hConnectedH hPatternG
    (pathDegreePattern_of_threeWLEquivalent h hPatternG)
  exact Fintype.card_congr e

end NonprolificClassification
end ILGTower
