import ILGTower.Logic.Interpretation
import ILGTower.Logic.PublishedCountingInputs
import Mathlib.Tactic.FinCases

/-! Complementation preserves counting equivalence without increasing the
variable budget. The edge translation includes definedness guards, so it is
correct even for partial valuations and empty graphs. -/

namespace ILGTower

abbrev FiniteSimpleGraph.complement (G : FiniteSimpleGraph.{0}) : FiniteSimpleGraph.{0} :=
  ⟨G.Vertex, G.graphᶜ, G.vertexFintype⟩

@[simp] theorem FiniteSimpleGraph.complement_complement (G : FiniteSimpleGraph.{0}) :
    G.complement.complement = G := by
  cases G
  simp [FiniteSimpleGraph.complement]

namespace Counting.Formula

variable {k : ℕ}

theorem eval_graph_edge (G : FiniteSimpleGraph.{0}) (v : Fin k → Option G.Vertex)
    (xs : Fin 2 → Fin k) :
    (Formula.relation GraphRelation.edge xs).eval (graphStructure G) v ↔
      ∃ a b, v (xs 0) = some a ∧ v (xs 1) = some b ∧ G.graph.Adj a b := by
  constructor
  · rintro ⟨as, hv, ha⟩
    exact ⟨as 0, as 1, hv 0, hv 1, ha⟩
  · rintro ⟨a, b, ha, hb, hab⟩
    refine ⟨(fun j : Fin 2 => if j = 0 then a else b), ?_, hab⟩
    intro j
    fin_cases j
    · exact ha
    · exact hb

def complementEdge (xs : Fin 2 → Fin k) : Formula GraphRelation k :=
  .conj (.equal (xs 0) (xs 0))
    (.conj (.equal (xs 1) (xs 1))
      (.conj (.neg (.equal (xs 0) (xs 1))) (.neg (.relation .edge xs))))

theorem eval_complementEdge (G : FiniteSimpleGraph.{0})
    (v : Fin k → Option G.Vertex) (xs : Fin 2 → Fin k) :
    (complementEdge xs).eval (graphStructure G) v ↔
      (Formula.relation GraphRelation.edge xs).eval (graphStructure G.complement) v := by
  rw [eval_graph_edge]
  change ((∃ a, v (xs 0) = some a ∧ v (xs 0) = some a) ∧
    (∃ b, v (xs 1) = some b ∧ v (xs 1) = some b) ∧
    (¬ ∃ a, v (xs 0) = some a ∧ v (xs 1) = some a) ∧
    ¬ (Formula.relation GraphRelation.edge xs).eval (graphStructure G) v) ↔ _
  constructor
  · rintro ⟨⟨a, ha, _⟩, ⟨b, hb, _⟩, hne, he⟩
    refine ⟨a, b, ha, hb, ?_, ?_⟩
    · intro hab
      exact hne ⟨a, ha, hb.trans (congrArg some hab.symm)⟩
    · intro hab
      exact he ((eval_graph_edge G v xs).mpr ⟨a, b, ha, hb, hab⟩)
  · rintro ⟨a, b, ha, hb, hne, he⟩
    refine ⟨⟨a, ha, ha⟩, ⟨b, hb, hb⟩, ?_, ?_⟩
    · rintro ⟨c, hac, hbc⟩
      have hca : a = c := Option.some.inj (ha.symm.trans hac)
      have hcb : b = c := Option.some.inj (hb.symm.trans hbc)
      exact hne (hca.trans hcb.symm)
    · intro h
      obtain ⟨c, d, hc, hd, hcd⟩ := (eval_graph_edge G v xs).mp h
      have hac : a = c := Option.some.inj (ha.symm.trans hc)
      have hbd : b = d := Option.some.inj (hb.symm.trans hd)
      exact he (hac.symm ▸ hbd.symm ▸ hcd)

def complement : Formula GraphRelation k → Formula GraphRelation k
  | .falsum => .falsum
  | .equal i j => .equal i j
  | .relation .edge xs => complementEdge xs
  | .neg p => .neg p.complement
  | .conj p q => .conj p.complement q.complement
  | .atLeast i n p => .atLeast i n p.complement

theorem eval_complement (G : FiniteSimpleGraph.{0}) (p : Formula GraphRelation k)
    (v : Fin k → Option G.Vertex) :
    p.complement.eval (graphStructure G) v ↔ p.eval (graphStructure G.complement) v := by
  induction p generalizing v with
  | falsum => rfl
  | equal i j => rfl
  | relation r xs => cases r; exact eval_complementEdge G v xs
  | neg p ih => exact not_congr (ih v)
  | conj p q ihp ihq => exact and_congr (ihp v) (ihq v)
  | atLeast i n p ih =>
    have hc : Nat.card {a : G.Vertex // p.complement.eval (graphStructure G)
        (Function.update v i (some a))} =
        Nat.card {a : G.Vertex // p.eval (graphStructure G.complement)
        (Function.update v i (some a))} :=
      Nat.card_congr (Equiv.subtypeEquivRight fun a => ih (Function.update v i (some a)))
    change (_ ≤ _) ↔ (_ ≤ _)
    exact ⟨fun h => hc ▸ h, fun h => hc.symm ▸ h⟩

theorem freeVars_complementEdge_subset (xs : Fin 2 → Fin k) :
    (complementEdge xs).freeVars ⊆ Finset.univ.image xs := by
  have h (i j : Fin 2) : {xs i, xs j} ⊆ Finset.univ.image xs := by
    intro a ha
    simp only [Finset.mem_insert, Finset.mem_singleton] at ha
    rcases ha with rfl | rfl
    · exact Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩
    · exact Finset.mem_image.mpr ⟨j, Finset.mem_univ _, rfl⟩
  exact Finset.union_subset (h 0 0)
    (Finset.union_subset (h 1 1) (Finset.union_subset (h 0 1) (Finset.Subset.refl _)))

theorem freeVars_complement_subset (p : Formula GraphRelation k) :
    p.complement.freeVars ⊆ p.freeVars := by
  induction p with
  | falsum => exact Finset.Subset.refl _
  | equal i j => exact Finset.Subset.refl _
  | relation r xs => cases r; exact freeVars_complementEdge_subset xs
  | neg p ih => exact ih
  | conj p q ihp ihq => exact Finset.union_subset_union ihp ihq
  | atLeast i n p ih => exact Finset.erase_subset_erase i ih

theorem closed_complement (p : Formula GraphRelation k) (hp : p.Closed) :
    p.complement.Closed := by
  change p.freeVars = ∅ at hp
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro i hi
  have := freeVars_complement_subset p hi
  simp [hp] at this

end Counting.Formula

namespace Counting

theorem GraphEquivalent.complement {k : ℕ} {G H : FiniteSimpleGraph.{0}}
    (h : GraphEquivalent k G H) : GraphEquivalent k G.complement H.complement := by
  intro p hp
  exact (Formula.eval_complement G p _).symm.trans
    ((h p.complement (p.closed_complement hp)).trans (Formula.eval_complement H p _))

theorem graphEquivalent_complement_iff (k : ℕ) (G H : FiniteSimpleGraph.{0}) :
    GraphEquivalent k G H ↔ GraphEquivalent k G.complement H.complement := by
  constructor
  · exact GraphEquivalent.complement
  · intro h
    simpa using h.complement

/-- The paper's actual 3-WL relation is preserved by complementation, using
only its explicitly supplied standard counting-logic characterization. -/
theorem threeWL_complement_iff (hWL : ThreeWLCharacterization)
    (G H : FiniteSimpleGraph.{0}) :
    ThreeWLEquivalent G H ↔ ThreeWLEquivalent G.complement H.complement :=
  (hWL G H).symm.trans ((graphEquivalent_complement_iff 3 G H).trans
    (hWL G.complement H.complement))

end Counting
end ILGTower
