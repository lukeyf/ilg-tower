import Mathlib.Combinatorics.SimpleGraph.Metric
import Mathlib.Data.Finset.Powerset

/-!
# The Kneser graph on pairs

This file isolates the elementary graph-theoretic core used by the
high-degree part of the line-graph argument.  Its vertices are the
two-element subsets of a finite carrier, with adjacency given by
disjointness.

For a carrier of size at least five, two vertices are either equal,
adjacent, or have a common neighbour.  Consequently the graph is connected
and every two vertices have graph distance at most two.
-/

set_option autoImplicit false

namespace ILGTower

universe u

namespace KneserPairs

/-- A vertex of the Kneser graph on pairs is a two-element finite subset. -/
abbrev Pair (α : Type u) := {s : Finset α // s.card = 2}

noncomputable instance pairFintype (α : Type u) [Fintype α] :
    Fintype (Pair α) := by
  classical
  exact Fintype.ofFinset
    ((Finset.univ : Finset α).powersetCard 2)
    (fun A => by
      change A ∈ (Finset.univ : Finset α).powersetCard 2 ↔ A.card = 2
      simp)

/-- The Kneser graph `KG(α, 2)`: two pairs are adjacent exactly when they
are disjoint. -/
def graph (α : Type u) : SimpleGraph (Pair α) where
  Adj A B := Disjoint A.1 B.1
  symm := ⟨fun _ _ h => h.symm⟩
  loopless := ⟨fun A h => by
    have hEmpty : A.1 = ∅ := disjoint_self.mp h
    have : A.1.card = 0 := by simp [hEmpty]
    omega⟩

@[simp]
theorem graph_adj_iff {α : Type u} (A B : Pair α) :
    (graph α).Adj A B ↔ Disjoint A.1 B.1 :=
  Iff.rfl

/-- Two intersecting pairs in a carrier with at least five points have a
pair disjoint from both. -/
theorem exists_pair_disjoint_from_both_of_not_disjoint
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α)
    (hintersect : ¬ Disjoint A.1 B.1) :
    ∃ C : Pair α, Disjoint A.1 C.1 ∧ Disjoint B.1 C.1 := by
  classical
  let forbidden : Finset α := A.1 ∪ B.1
  have hInterNonempty : (A.1 ∩ B.1).Nonempty := by
    rw [Finset.not_disjoint_iff] at hintersect
    obtain ⟨x, hxA, hxB⟩ := hintersect
    exact ⟨x, Finset.mem_inter.mpr ⟨hxA, hxB⟩⟩
  have hInterCard : 1 ≤ (A.1 ∩ B.1).card :=
    Finset.one_le_card.mpr hInterNonempty
  have hForbiddenCard : forbidden.card ≤ 3 := by
    have hCount := Finset.card_union_add_card_inter A.1 B.1
    dsimp only [forbidden]
    omega
  let available : Finset α := Finset.univ \ forbidden
  have hForbiddenSubset : forbidden ⊆ (Finset.univ : Finset α) :=
    Finset.subset_univ forbidden
  have hAvailableCard : 2 ≤ available.card := by
    have hDiff := Finset.card_sdiff_of_subset hForbiddenSubset
    simp only [Finset.card_univ] at hDiff
    dsimp only [available]
    omega
  obtain ⟨C, hCAvailable, hCCard⟩ :=
    Finset.exists_subset_card_eq hAvailableCard
  have hCForbidden : Disjoint C forbidden := by
    refine Finset.disjoint_left.mpr ?_
    intro x hxC hxForbidden
    have hxAvailable : x ∈ available := hCAvailable hxC
    exact (Finset.mem_sdiff.mp hxAvailable).2 hxForbidden
  refine ⟨⟨C, hCCard⟩, ?_, ?_⟩
  · exact (hCForbidden.mono_right Finset.subset_union_left).symm
  · exact (hCForbidden.mono_right Finset.subset_union_right).symm

/-- **Kneser-pair trichotomy.**  On at least five points, any two pairs are
equal, disjoint, or have a third pair disjoint from both. -/
theorem eq_or_disjoint_or_exists_pair_disjoint_from_both
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    A = B ∨ Disjoint A.1 B.1 ∨
      ∃ C : Pair α, Disjoint A.1 C.1 ∧ Disjoint B.1 C.1 := by
  by_cases hEq : A = B
  · exact Or.inl hEq
  by_cases hDisjoint : Disjoint A.1 B.1
  · exact Or.inr (Or.inl hDisjoint)
  · exact Or.inr (Or.inr <|
      exists_pair_disjoint_from_both_of_not_disjoint hcard A B hDisjoint)

/-- Graph-theoretic form of the Kneser-pair trichotomy. -/
theorem eq_or_adj_or_exists_common_neighbor
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    A = B ∨ (graph α).Adj A B ∨
      ∃ C : Pair α, (graph α).Adj A C ∧ (graph α).Adj C B := by
  rcases eq_or_disjoint_or_exists_pair_disjoint_from_both hcard A B with
    hEq | hAdj | ⟨C, hAC, hBC⟩
  · exact Or.inl hEq
  · exact Or.inr (Or.inl hAdj)
  · exact Or.inr (Or.inr ⟨C, hAC, hBC.symm⟩)

/-- At least five carrier points in particular supply a vertex of the
Kneser-pair graph. -/
theorem pair_nonempty {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) : Nonempty (Pair α) := by
  classical
  have hTwo : 2 ≤ (Finset.univ : Finset α).card := by
    simpa using (le_trans (by omega : 2 ≤ 5) hcard)
  obtain ⟨A, _, hACard⟩ := Finset.exists_subset_card_eq hTwo
  exact ⟨⟨A, hACard⟩⟩

/-- Any two vertices of the Kneser-pair graph are joined by a walk of length
at most two.  This is the constructive form of the diameter bound. -/
theorem exists_walk_length_le_two
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    ∃ p : (graph α).Walk A B, p.length ≤ 2 := by
  rcases eq_or_adj_or_exists_common_neighbor hcard A B with
    hEq | hAdj | ⟨C, hAC, hCB⟩
  · subst B
    exact ⟨.nil, by simp⟩
  · exact ⟨hAdj.toWalk, by simp⟩
  · exact ⟨.cons hAC (.cons hCB .nil), by simp⟩

/-- The Kneser-pair graph is reachable between every two vertices. -/
theorem reachable
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    (graph α).Reachable A B := by
  obtain ⟨p, _⟩ := exists_walk_length_le_two hcard A B
  exact p.reachable

/-- The Kneser graph on pairs is connected once the carrier has at least
five points. -/
theorem connected
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) : (graph α).Connected := by
  letI : Nonempty (Pair α) := pair_nonempty hcard
  exact ⟨fun A B => reachable hcard A B⟩

/-- Every two vertices of the Kneser-pair graph have graph distance at most
two. -/
theorem dist_le_two
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    (graph α).dist A B ≤ 2 := by
  obtain ⟨p, hp⟩ := exists_walk_length_le_two hcard A B
  exact (SimpleGraph.dist_le p).trans hp

/-- Extended graph distance is also at most two; unlike the natural-valued
distance, this statement by itself records reachability. -/
theorem edist_le_two
    {α : Type u} [Fintype α]
    (hcard : 5 ≤ Fintype.card α) (A B : Pair α) :
    (graph α).edist A B ≤ 2 := by
  obtain ⟨p, hp⟩ := exists_walk_length_le_two hcard A B
  exact (SimpleGraph.edist_le p).trans (by exact_mod_cast hp)

end KneserPairs

end ILGTower
