import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Small connectivity tools for exhausted configurations

Several exceptional-case arguments identify a finite vertex set containing
all neighbors of each of its vertices.  In a connected graph such a
nonempty adjacency-closed set is the entire vertex set.  The lemmas here
package that elementary propagation and a companion degree/cardinality
criterion for proving that a displayed neighbor set is exhaustive.
-/

set_option autoImplicit false

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u}

/-- A nonempty set closed under taking graph neighbors is all vertices of a
connected graph. -/
theorem connected_set_eq_univ_of_adj_closed
    {G : SimpleGraph X} (hconnected : G.Connected)
    {S : Set X} (hnonempty : S.Nonempty)
    (hclosed : ∀ {x y : X}, x ∈ S → G.Adj x y → y ∈ S) :
    S = Set.univ := by
  apply Set.eq_univ_iff_forall.mpr
  intro y
  obtain ⟨x, hx⟩ := hnonempty
  have hreach := (SimpleGraph.reachable_iff_reflTransGen x y).mp
    (hconnected x y)
  induction hreach with
  | refl => exact hx
  | tail hxy hyz ih => exact hclosed ih hyz

/-- Finset form of adjacency-closed propagation. -/
theorem connected_finset_eq_univ_of_adj_closed
    [Fintype X]
    {G : SimpleGraph X} (hconnected : G.Connected)
    {S : Finset X} (hnonempty : S.Nonempty)
    (hclosed : ∀ {x y : X}, x ∈ S → G.Adj x y → y ∈ S) :
    S = Finset.univ := by
  classical
  apply Finset.coe_injective
  rw [Finset.coe_univ]
  apply connected_set_eq_univ_of_adj_closed hconnected
  · obtain ⟨x, hx⟩ := hnonempty
    exact ⟨x, by simpa using hx⟩
  · intro x y hx hxy
    exact hclosed (by simpa using hx) hxy

/-- A displayed subset of a neighbor finset is exhaustive once its
cardinality equals the vertex degree. -/
theorem neighborFinset_eq_of_subset_of_card_eq_degree
    [Fintype X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (x : X) (S : Finset X)
    (hsubset : S ⊆ G.neighborFinset x)
    (hcard : S.card = G.degree x) :
    G.neighborFinset x = S := by
  symm
  apply Finset.eq_of_subset_of_card_le hsubset
  rw [G.card_neighborFinset_eq_degree, hcard]

/-- Consequently every neighbor of `x` lies in the displayed exhaustive
set. -/
theorem mem_of_adj_of_subset_of_card_eq_degree
    [Fintype X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (x : X) (S : Finset X)
    (hsubset : S ⊆ G.neighborFinset x)
    (hcard : S.card = G.degree x)
    {y : X} (hxy : G.Adj x y) :
    y ∈ S := by
  rw [← neighborFinset_eq_of_subset_of_card_eq_degree
    G x S hsubset hcard]
  exact (SimpleGraph.mem_neighborFinset G x y).2 hxy

end ILGProof.BackwardTransfer
