import Mathlib.Combinatorics.SimpleGraph.Connectivity.Subgraph
import ILGTower.Graph.LineHistorySupport

/-!
# Connected root support of an iterated line-graph history

The positive ancestry support of every vertex of `L^r(G)` induces a
connected subgraph of the root graph.  At depth one this is the original
root edge.  At every later depth the two parent histories share a parent at
the preceding line level, so their already-connected root supports have a
nonempty intersection.

Together with the compact cardinality bound in `LineHistorySupport`, this is
the semantic ingredient which turns a depth-`r` history containing two root
vertices at distance `r` into a shortest-path carrier.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.LineHistorySupport

open ILGTower.Algebra.IteratedForwardIncidence

universe u

local instance connectedVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance connectedAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- Writing a new line vertex with its canonical two parents turns the
parent-union recurrence into a literal binary union. -/
theorem rootSupport_succ_eq_union_out
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) :
    rootSupport G (r + 1) h =
      rootSupport G r h.1.out.1 ∪ rootSupport G r h.1.out.2 := by
  rw [rootSupport_succ, ← h.1.out_eq, Sym2.toFinset_mk_eq]
  simp

/-- Each canonical parent pair of an actual line vertex is adjacent in the
preceding line graph. -/
theorem out_parents_adj
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) :
    (levelGraph G r).Adj h.1.out.1 h.1.out.2 := by
  have hedge : s(h.1.out.1, h.1.out.2) ∈
      (levelGraph G r).edgeSet := by
    simpa only [h.1.out_eq] using h.2
  exact (levelGraph G r).mem_edgeSet.mp hedge

/-- If a depth-`r` history is a parent of a depth-`r+1` history, its root
support is contained in the child's root support. -/
theorem rootSupport_subset_of_mem_parent
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    {p : LevelVertex G r} {h : LevelVertex G (r + 1)}
    (hp : p ∈ (h.1 : Sym2 (LevelVertex G r))) :
    rootSupport G r p ⊆ rootSupport G (r + 1) h := by
  intro x hx
  rw [rootSupport_succ]
  exact Finset.mem_biUnion.mpr
    ⟨p, Sym2.mem_toFinset.mpr hp, hx⟩

/-- **Connected-history theorem.**  The root vertices appearing with
positive ancestry weight in any iterated line-graph history induce a
connected root subgraph. -/
theorem rootSupport_induce_connected
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) :
    (G.graph.induce (rootSupport G r h : Set G.Vertex)).Connected := by
  induction r with
  | zero =>
      rw [SimpleGraph.connected_iff_exists_forall_reachable]
      refine ⟨⟨h, (mem_rootSupport_zero_iff G h h).2 rfl⟩, ?_⟩
      rintro ⟨y, hy⟩
      have hyh : y = h :=
        (mem_rootSupport_zero_iff G h y).1 hy
      subst y
      exact SimpleGraph.Reachable.refl _
  | succ r ih =>
      let a : LevelVertex G r := h.1.out.1
      let b : LevelVertex G r := h.1.out.2
      have hab : (levelGraph G r).Adj a b := out_parents_adj G r h
      have hsupp : rootSupport G (r + 1) h =
          rootSupport G r a ∪ rootSupport G r b := by
        exact rootSupport_succ_eq_union_out G r h
      rw [hsupp]
      cases r with
      | zero =>
          change G.graph.Adj a b at hab
          have ha : a ∈ rootSupport G 0 a :=
            (mem_rootSupport_zero_iff G a a).2 rfl
          have hb : b ∈ rootSupport G 0 b :=
            (mem_rootSupport_zero_iff G b b).2 rfl
          rw [show
            ((rootSupport G 0 a ∪ rootSupport G 0 b : Finset G.Vertex) :
                Set G.Vertex) =
              (rootSupport G 0 a : Set G.Vertex) ∪
                (rootSupport G 0 b : Set G.Vertex) by
              ext x
              simp]
          exact SimpleGraph.connected_induce_union
            (ih a).preconnected (ih b).preconnected ha hb hab
      | succ r =>
          change (levelGraph G r).lineGraph.Adj a b at hab
          rcases (SimpleGraph.lineGraph_adj_iff_exists.mp hab) with
            ⟨_, p, hpa, hpb⟩
          obtain ⟨x, hx⟩ := rootSupport_nonempty G r p
          have hxa : x ∈ rootSupport G (r + 1) a :=
            rootSupport_subset_of_mem_parent G r hpa hx
          have hxb : x ∈ rootSupport G (r + 1) b :=
            rootSupport_subset_of_mem_parent G r hpb hx
          rw [show
            ((rootSupport G (r + 1) a ∪ rootSupport G (r + 1) b :
                Finset G.Vertex) : Set G.Vertex) =
              (rootSupport G (r + 1) a : Set G.Vertex) ∪
                (rootSupport G (r + 1) b : Set G.Vertex) by
              ext y
              simp]
          exact SimpleGraph.induce_union_connected
            (ih a).preconnected (ih b).preconnected
            ⟨x, hxa, hxb⟩

end ILGTower.LineHistorySupport
