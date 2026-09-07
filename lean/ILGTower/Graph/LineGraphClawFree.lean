import ILGTower.WL.ExceptionalComponentMultiplicity

/-!
# No claw components at positive line depth

Three distinct neighbors of a line vertex share only its two root
endpoints.  Two of those neighbors therefore meet.  This elementary
pigeonhole argument rules out every induced claw, in particular a claw
connected component, without a graph-recognition assumption.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.LineGraphClawFree

open ILGProof.PairRefinement ExceptionalComponentMultiplicity

universe u

theorem adjacent_pair_among_three_line_neighbors
    {V : Type u} (G : SimpleGraph V) (e a b c : G.edgeSet)
    (ha : G.lineGraph.Adj e a) (hb : G.lineGraph.Adj e b) (hc : G.lineGraph.Adj e c)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    G.lineGraph.Adj a b ∨ G.lineGraph.Adj a c ∨ G.lineGraph.Adj b c := by
  let x := e.1.out.1
  let y := e.1.out.2
  have hxy : s(x, y) = e.1 := e.1.out_eq
  obtain ⟨_, z, hze, hza⟩ := SimpleGraph.lineGraph_adj_iff_exists.mp ha
  obtain ⟨_, w, hwe, hwb⟩ := SimpleGraph.lineGraph_adj_iff_exists.mp hb
  obtain ⟨_, t, hte, htc⟩ := SimpleGraph.lineGraph_adj_iff_exists.mp hc
  rw [← hxy] at hze hwe hte
  simp only [Sym2.mem_iff] at hze hwe hte
  rcases hze with rfl | rfl <;>
    rcases hwe with rfl | rfl <;> rcases hte with rfl | rfl
  all_goals
    first
    | exact Or.inl (SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨hab, _, hza, hwb⟩)
    | exact Or.inr (Or.inl (SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨hac, _, hza, htc⟩))
    | exact Or.inr (Or.inr (SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨hbc, _, hwb, htc⟩))

/-- No connected component of a line graph is a claw. -/
theorem component_not_isomorphic_claw
    (G : FiniteSimpleGraph.{u}) (K : G.lineGraph.graph.ConnectedComponent) :
    ¬Nonempty (K.toSimpleGraph ≃g clawGraph) := by
  rintro ⟨e⟩
  let f : Fin 4 → G.graph.edgeSet := fun i ↦ (e.symm i).1
  have hf : Function.Injective f := fun _ _ h ↦
    e.symm.injective (Subtype.ext h)
  have hAdj : ∀ i j, G.graph.lineGraph.Adj (f i) (f j) ↔ clawGraph.Adj i j := by
    intro i j
    exact e.symm.map_rel_iff
  have h := adjacent_pair_among_three_line_neighbors G.graph
    (f 0) (f 1) (f 2) (f 3)
    ((hAdj 0 1).mpr (by decide)) ((hAdj 0 2).mpr (by decide))
    ((hAdj 0 3).mpr (by decide))
    (fun h ↦ (by decide : (1 : Fin 4) ≠ 2) (hf h))
    (fun h ↦ (by decide : (1 : Fin 4) ≠ 3) (hf h))
    (fun h ↦ (by decide : (2 : Fin 4) ≠ 3) (hf h))
  rcases h with h | h | h
  · exact (by decide : ¬clawGraph.Adj 1 2) ((hAdj 1 2).mp h)
  · exact (by decide : ¬clawGraph.Adj 1 3) ((hAdj 1 3).mp h)
  · exact (by decide : ¬clawGraph.Adj 2 3) ((hAdj 2 3).mp h)

theorem clawComponentMultiplicity_lineGraph_eq_zero (G : FiniteSimpleGraph.{u}) :
    clawComponentMultiplicity G.lineGraph = 0 := by
  apply Fintype.card_eq_zero_iff.mpr
  exact ⟨fun K ↦ component_not_isomorphic_claw G K.1 K.2⟩

theorem clawComponentMultiplicity_iteratedLineGraph_succ_eq_zero
    (G : FiniteSimpleGraph.{u}) (n : Nat) :
    clawComponentMultiplicity (G.iteratedLineGraph (n + 1)) = 0 :=
  clawComponentMultiplicity_lineGraph_eq_zero (G.iteratedLineGraph n)

end ILGTower.LineGraphClawFree
