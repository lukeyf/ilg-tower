import ILGTower.Algebra.IteratedForwardIncidence

/-!
# Root support of an iterated line-graph history

The ancestry matrix assigns a nonnegative root weight to every vertex of an
iterated line graph.  This file takes its positive support and proves the
exact parent-union recursion: the root support of a vertex of `L^(r+1)(G)`
is the union of the supports of the two depth-`r` histories which form that
line vertex.

This is the semantic bridge needed by the compact-history argument.  We prove
that adjacent histories differ by at most one supported root vertex and that
a depth-`r` history has at most `r + 1` supported roots.  Connectedness and a
shortest-path selector are developed separately.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.LineHistorySupport

open scoped BigOperators
open ILGTower.Algebra.IteratedForwardIncidence

universe u

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- Root vertices with positive ancestry weight in a line history. -/
noncomputable def rootSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) : Finset G.Vertex :=
  Finset.univ.filter fun x ↦ 0 < ancestryMatrix G r x h

@[simp]
theorem mem_rootSupport_iff
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) (x : G.Vertex) :
    x ∈ rootSupport G r h ↔ 0 < ancestryMatrix G r x h := by
  simp [rootSupport]

/-- At depth zero, a history supports exactly its single root vertex. -/
theorem mem_rootSupport_zero_iff
    (G : FiniteSimpleGraph.{u}) (x : LevelVertex G 0)
    (y : G.Vertex) :
    y ∈ rootSupport G 0 x ↔ y = x := by
  rw [mem_rootSupport_iff]
  change (0 < if y = x then (1 : ℝ) else 0) ↔ y = x
  by_cases hxy : y = x <;> simp [hxy]

/-- A one-step incidence entry is positive exactly at a parent endpoint of
the new line vertex. -/
theorem levelIncidence_pos_iff
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (y : LevelVertex G r) (h : LevelVertex G (r + 1)) :
    0 < levelIncidence G r y h ↔
      y ∈ (h.1 : Sym2 (LevelVertex G r)) := by
  rw [levelIncidence_apply]
  by_cases hy : y ∈ (h.1 : Sym2 (LevelVertex G r)) <;> simp [hy]

/-- Positive ancestry at the next line depth comes from at least one of the
two parent histories. -/
theorem ancestryMatrix_succ_pos_iff
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (x : G.Vertex) (h : LevelVertex G (r + 1)) :
    0 < ancestryMatrix G (r + 1) x h ↔
      ∃ y : LevelVertex G r,
        y ∈ (h.1 : Sym2 (LevelVertex G r)) ∧
          0 < ancestryMatrix G r x y := by
  rw [ancestryMatrix_succ_apply]
  rw [Finset.sum_pos_iff_of_nonneg]
  · constructor
    · rintro ⟨y, _, hy⟩
      have hyParent : y ∈ (h.1 : Sym2 (LevelVertex G r)) := by
        by_contra hyn
        have hzero : levelIncidence G r y h = 0 := by
          rw [levelIncidence_apply]
          simp [hyn]
        rw [hzero, mul_zero] at hy
        exact (lt_irrefl 0) hy
      have hyWeight : 0 < ancestryMatrix G r x y := by
        have hone : levelIncidence G r y h = 1 := by
          rw [levelIncidence_apply]
          simp [hyParent]
        rw [hone, mul_one] at hy
        exact hy
      exact ⟨y, hyParent, hyWeight⟩
    · rintro ⟨y, hyParent, hyWeight⟩
      refine ⟨y, Finset.mem_univ y, ?_⟩
      exact mul_pos hyWeight
        ((levelIncidence_pos_iff G r y h).2 hyParent)
  · intro y _
    exact mul_nonneg (ancestryMatrix_nonneg G r x y)
      (levelIncidence_nonneg G r y h)

/-- **Parent-union support recurrence.**  The support of a new line vertex
is exactly the union of the root supports of its two parent histories. -/
theorem rootSupport_succ
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) :
    rootSupport G (r + 1) h =
      h.1.toFinset.biUnion (rootSupport G r) := by
  classical
  ext x
  rw [mem_rootSupport_iff, ancestryMatrix_succ_pos_iff]
  simp only [Finset.mem_biUnion, Sym2.mem_toFinset]
  constructor
  · rintro ⟨y, hyParent, hyWeight⟩
    exact ⟨y, hyParent, (mem_rootSupport_iff G r y x).2 hyWeight⟩
  · rintro ⟨y, hyParent, hySupport⟩
    exact ⟨y, hyParent, (mem_rootSupport_iff G r y x).1 hySupport⟩

/-- When a line vertex is displayed as the unordered pair of its two
parents, its root support is their ordinary union. -/
theorem rootSupport_succ_of_eq_mk
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) (a b : LevelVertex G r)
    (hpair : h.1 = s(a, b)) :
    rootSupport G (r + 1) h =
      rootSupport G r a ∪ rootSupport G r b := by
  classical
  rw [rootSupport_succ, hpair, Sym2.toFinset_mk_eq]
  simp

/-- Adjacent histories can introduce at most one root vertex relative to one
another.  The statement is directed; symmetry of adjacency supplies the
reverse bound as a separate application. -/
theorem card_rootSupport_sdiff_le_one_of_adj
    (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (a b : LevelVertex G r),
      (levelGraph G r).Adj a b →
        (rootSupport G r a \ rootSupport G r b).card ≤ 1 := by
  intro r
  induction r with
  | zero =>
      intro a b _hab
      apply Finset.card_le_one.mpr
      intro x hx y hy
      have hxa : x = a :=
        (mem_rootSupport_zero_iff G a x).mp
          (Finset.mem_sdiff.mp hx).1
      have hya : y = a :=
        (mem_rootSupport_zero_iff G a y).mp
          (Finset.mem_sdiff.mp hy).1
      exact hxa.trans hya.symm
  | succ r ih =>
      intro a b hab
      rcases (SimpleGraph.lineGraph_adj_iff_exists.mp hab) with
        ⟨_habNe, c, hca, hcb⟩
      rcases Sym2.mem_iff_exists.mp hca with ⟨d, ha⟩
      rcases Sym2.mem_iff_exists.mp hcb with ⟨e, hb⟩
      have hacd : (levelGraph G r).Adj c d := by
        rw [← SimpleGraph.mem_edgeSet]
        rw [← ha]
        exact a.2
      have hsa : rootSupport G (r + 1) a =
          rootSupport G r c ∪ rootSupport G r d :=
        rootSupport_succ_of_eq_mk G r a c d ha
      have hsb : rootSupport G (r + 1) b =
          rootSupport G r c ∪ rootSupport G r e :=
        rootSupport_succ_of_eq_mk G r b c e hb
      rw [hsa, hsb]
      apply le_trans (Finset.card_le_card ?_)
        (ih d c hacd.symm)
      intro x hx
      rw [Finset.mem_sdiff] at hx ⊢
      rcases (Finset.mem_union.mp hx.1) with hxc | hxd
      · exact False.elim (hx.2 (Finset.mem_union_left _ hxc))
      · exact ⟨hxd, fun hxc ↦ hx.2 (Finset.mem_union_left _ hxc)⟩

/-- **Compact-history bound.**  A vertex at line depth `r` descends from at
most `r + 1` distinct root vertices.  Multiplicities in the ancestry matrix
may grow exponentially, but its set-theoretic support grows by at most one
at each line step. -/
theorem card_rootSupport_le_succ
    (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (h : LevelVertex G r),
      (rootSupport G r h).card ≤ r + 1 := by
  intro r
  induction r with
  | zero =>
      intro h
      apply Finset.card_le_one.mpr
      intro x hx y hy
      exact
        ((mem_rootSupport_zero_iff G h x).mp hx).trans
          ((mem_rootSupport_zero_iff G h y).mp hy).symm
  | succ r ih =>
      intro h
      let a : LevelVertex G r := h.1.out.1
      have haMem : a ∈ (h.1 : Sym2 (LevelVertex G r)) :=
        Sym2.out_fst_mem h.1
      rcases Sym2.mem_iff_exists.mp haMem with ⟨b, hpair⟩
      have hab : (levelGraph G r).Adj a b := by
        rw [← SimpleGraph.mem_edgeSet]
        rw [← hpair]
        exact h.2
      rw [rootSupport_succ_of_eq_mk G r h a b hpair,
        Finset.union_comm,
        ← Finset.card_sdiff_add_card]
      have haCard := ih a
      have hdiff :=
        card_rootSupport_sdiff_le_one_of_adj G r b a hab.symm
      omega

/-- Every line history has at least one root vertex in its ancestry support. -/
theorem rootSupport_nonempty
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) :
    (rootSupport G r h).Nonempty := by
  have hmass : 0 < ∑ x : G.Vertex, ancestryMatrix G r x h := by
    rw [sum_ancestryMatrix_column]
    positivity
  have hexists := (Finset.sum_pos_iff_of_nonneg
    (fun x _ ↦ ancestryMatrix_nonneg G r x h)).1 hmass
  rcases hexists with ⟨x, _, hx⟩
  exact ⟨x, (mem_rootSupport_iff G r h x).2 hx⟩

end ILGTower.LineHistorySupport
