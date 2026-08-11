import Mathlib.Combinatorics.SimpleGraph.Metric
import ILGTower.Graph.LineHistoryConnected

/-!
# Shortest-path histories in iterated line graphs

Every line history has connected root support and a depth-`r` history uses at
most `r + 1` root vertices.  This file combines those two facts with the
ordinary graph metric.  Any two vertices in the support are at root distance
at most `r`; if their distance is exactly `r`, a path inside the support is
forced to use all of it.  Thus the history support is exactly the vertex set
of a shortest root path.

No connectedness hypothesis on the whole root graph is needed.  Connectedness
of the induced history support supplies the relevant reachability, including
at distance zero where `SimpleGraph.dist` otherwise has a junk value on
unreachable pairs.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.LineHistorySupport

open ILGTower.Algebra.IteratedForwardIncidence

universe u

local instance shortestPathVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance shortestPathAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- Two vertices in one depth-`r` history are joined inside its root support
by a simple root path of length at most `r`. -/
theorem exists_path_in_rootSupport_length_le
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) {x y : G.Vertex}
    (hx : x ∈ rootSupport G r h)
    (hy : y ∈ rootSupport G r h) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length ≤ r ∧
        p.support.toFinset ⊆ rootSupport G r h := by
  classical
  let S : Finset G.Vertex := rootSupport G r h
  let xS : (S : Set G.Vertex) := ⟨x, hx⟩
  let yS : (S : Set G.Vertex) := ⟨y, hy⟩
  have hConnected :
      (G.graph.induce (S : Set G.Vertex)).Connected := by
    simpa only [S] using rootSupport_induce_connected G r h
  obtain ⟨q, hqPath⟩ := (hConnected xS yS).exists_isPath
  let inclusion : G.graph.induce (S : Set G.Vertex) →g G.graph :=
    (SimpleGraph.Embedding.induce (S : Set G.Vertex)).toHom
  let p : G.graph.Walk x y := q.map inclusion
  have hpPath : p.IsPath := by
    dsimp only [p]
    exact hqPath.map Subtype.val_injective
  have hpLengthEq : p.length = q.length := by
    change (q.map inclusion).length = q.length
    exact SimpleGraph.Walk.length_map inclusion q
  have hSubtypeCard : Fintype.card (S : Set G.Vertex) = S.card :=
    Fintype.card_of_finset' S (fun _ ↦ Iff.rfl)
  have hqLengthLt : q.length < S.card := by
    exact hqPath.length_lt.trans_eq hSubtypeCard
  have hSCard : S.card ≤ r + 1 := by
    simpa only [S] using card_rootSupport_le_succ G r h
  have hpLengthLe : p.length ≤ r := by
    omega
  refine ⟨p, hpPath, hpLengthLe, ?_⟩
  intro z hz
  have hzSupport : z ∈ p.support := List.mem_toFinset.mp hz
  have hpSupport : p.support = q.support.map inclusion := by
    change (q.map inclusion).support = q.support.map inclusion
    exact SimpleGraph.Walk.support_map inclusion q
  rw [hpSupport, List.mem_map] at hzSupport
  obtain ⟨zS, _hzS, hzEq⟩ := hzSupport
  have hcoe : (zS : G.Vertex) = z := hzEq
  change z ∈ S
  rw [← hcoe]
  exact zS.property

/-- The root distance between two vertices in a depth-`r` history is at most
the history depth. -/
theorem dist_le_depth_of_mem_rootSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) {x y : G.Vertex}
    (hx : x ∈ rootSupport G r h)
    (hy : y ∈ rootSupport G r h) :
    G.graph.dist x y ≤ r := by
  obtain ⟨p, _hpPath, hpLength, _hpSupport⟩ :=
    exists_path_in_rootSupport_length_le G r h hx hy
  exact (SimpleGraph.dist_le p).trans hpLength

/-- **Shortest-path history theorem.**  If a depth-`r` line history contains
two root vertices at root distance `r`, its root support is exactly the
vertex support of a shortest path between them. -/
theorem exists_shortestPath_support_eq_rootSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) {x y : G.Vertex}
    (hx : x ∈ rootSupport G r h)
    (hy : y ∈ rootSupport G r h)
    (hDist : G.graph.dist x y = r) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = r ∧
        p.support.toFinset = rootSupport G r h := by
  obtain ⟨p, hpPath, hpLengthLe, hpSupport⟩ :=
    exists_path_in_rootSupport_length_le G r h hx hy
  have hpLengthGe : r ≤ p.length := by
    rw [← hDist]
    exact SimpleGraph.dist_le p
  have hpLength : p.length = r :=
    Nat.le_antisymm hpLengthLe hpLengthGe
  have hpCard : p.support.toFinset.card = r + 1 := by
    rw [List.toFinset_card_of_nodup hpPath.support_nodup,
      SimpleGraph.Walk.length_support, hpLength]
  have hRootCard : (rootSupport G r h).card ≤
      p.support.toFinset.card :=
    (card_rootSupport_le_succ G r h).trans_eq hpCard.symm
  exact ⟨p, hpPath, hpLength,
    Finset.eq_of_subset_of_card_le hpSupport hRootCard⟩

/-- Saturating the depth bound forces the history support to have the
maximum possible cardinality. -/
theorem card_rootSupport_eq_succ_of_dist_eq_depth
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) {x y : G.Vertex}
    (hx : x ∈ rootSupport G r h)
    (hy : y ∈ rootSupport G r h)
    (hDist : G.graph.dist x y = r) :
    (rootSupport G r h).card = r + 1 := by
  obtain ⟨p, hpPath, hpLength, hpSupport⟩ :=
    exists_shortestPath_support_eq_rootSupport G r h hx hy hDist
  rw [← hpSupport, List.toFinset_card_of_nodup hpPath.support_nodup,
    SimpleGraph.Walk.length_support, hpLength]

/-- Endpoint-pair form of the shortest-path selector: a history contains a
pair at distance exactly its depth iff its whole support is the vertex set
of a shortest path of that length. -/
theorem exists_support_pair_dist_eq_depth_iff_exists_shortestPath
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) :
    (∃ x ∈ rootSupport G r h,
        ∃ y ∈ rootSupport G r h, G.graph.dist x y = r) ↔
      ∃ x y : G.Vertex, ∃ p : G.graph.Walk x y,
        p.IsPath ∧ p.length = r ∧ G.graph.dist x y = r ∧
          p.support.toFinset = rootSupport G r h := by
  constructor
  · rintro ⟨x, hx, y, hy, hDist⟩
    obtain ⟨p, hpPath, hpLength, hpSupport⟩ :=
      exists_shortestPath_support_eq_rootSupport G r h hx hy hDist
    exact ⟨x, y, p, hpPath, hpLength, hDist, hpSupport⟩
  · rintro ⟨x, y, p, _hpPath, _hpLength, hDist, hpSupport⟩
    refine ⟨x, ?_, y, ?_, hDist⟩
    · rw [← hpSupport, List.mem_toFinset]
      exact p.start_mem_support
    · rw [← hpSupport, List.mem_toFinset]
      exact p.end_mem_support

end ILGTower.LineHistorySupport
