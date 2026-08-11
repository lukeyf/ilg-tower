import ILGProof.BackwardTransfer.Incidence
import ILGProof.BackwardTransfer.ResidualContext
import Mathlib.Combinatorics.SimpleGraph.Metric

/-!
# Root-distance matrices and endpoint-pair counts

This file provides the elementary distance objects used in the
unique-far-endpoint induction. Distances are the natural-valued graph
distances from SimpleGraph; the later concrete application supplies
connectedness through ResidualContext, so distance zero has its usual
meaning.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- The 0--1 matrix of ordered root pairs at distance exactly d. -/
def rootDistanceMatrix (d : Nat) : Matrix X X Real :=
  fun u v => if G.dist u v = d then 1 else 0

@[simp]
theorem rootDistanceMatrix_apply (d : Nat) (u v : X) :
    rootDistanceMatrix G d u v =
      if G.dist u v = d then 1 else 0 :=
  rfl

/-- The 0--1 matrix of ordered root pairs at distance at least d. -/
def rootDistanceAtLeastMatrix (d : Nat) : Matrix X X Real :=
  fun u v => if d ≤ G.dist u v then 1 else 0

@[simp]
theorem rootDistanceAtLeastMatrix_apply (d : Nat) (u v : X) :
    rootDistanceAtLeastMatrix G d u v =
      if d ≤ G.dist u v then 1 else 0 :=
  rfl

/-- On a connected graph the distance-zero matrix is the identity. -/
theorem rootDistanceMatrix_zero_eq_one (hconn : G.Connected) :
    rootDistanceMatrix G 0 = (1 : Matrix X X Real) := by
  ext u v
  simp only [rootDistanceMatrix_apply, Matrix.one_apply,
    hconn.dist_eq_zero_iff]

/-- The distance-one matrix is the ordinary adjacency matrix. -/
theorem rootDistanceMatrix_one_eq_adjMatrix :
    rootDistanceMatrix G 1 = G.adjMatrix Real := by
  ext u v
  simp only [rootDistanceMatrix_apply, SimpleGraph.adjMatrix_apply,
    G.dist_eq_one_iff_adj]

/-- The transpose of a distance cell is itself. -/
@[simp]
theorem rootDistanceMatrix_transpose (d : Nat) :
    Matrix.transpose (rootDistanceMatrix G d) = rootDistanceMatrix G d := by
  ext u v
  simp only [Matrix.transpose_apply, rootDistanceMatrix_apply]
  rw [G.dist_comm]

/-- The transpose of an at-least-distance cell is itself. -/
@[simp]
theorem rootDistanceAtLeastMatrix_transpose (d : Nat) :
    Matrix.transpose (rootDistanceAtLeastMatrix G d) =
      rootDistanceAtLeastMatrix G d := by
  ext u v
  simp only [Matrix.transpose_apply, rootDistanceAtLeastMatrix_apply]
  rw [G.dist_comm]

/-- The at-least-distance matrix is all-ones minus the already lower
distance layers. -/
theorem rootDistanceAtLeastMatrix_eq_allOnes_sub_lower
    (d : Nat) :
    rootDistanceAtLeastMatrix G d =
      (ILGProof.PairRefinement.StablePairPartition.allOnesMatrix :
          Matrix X X Real) -
        ∑ s ∈ Finset.range d, rootDistanceMatrix G s := by
  classical
  ext u v
  simp only [rootDistanceAtLeastMatrix_apply, Matrix.sub_apply,
    Matrix.sum_apply,
    ILGProof.PairRefinement.StablePairPartition.allOnesMatrix]
  by_cases hdk : d ≤ G.dist u v
  · rw [if_pos hdk]
    have hzero :
        ∑ s ∈ Finset.range d, rootDistanceMatrix G s u v = 0 := by
      apply Finset.sum_eq_zero
      intro s hs
      rw [rootDistanceMatrix_apply, if_neg]
      have hsd : s < d := Finset.mem_range.mp hs
      omega
    rw [hzero]
    ring
  · rw [if_neg hdk]
    have hkd : G.dist u v < d := by omega
    have hsum :
        ∑ s ∈ Finset.range d, rootDistanceMatrix G s u v = 1 := by
      rw [Finset.sum_eq_single (G.dist u v)]
      · rw [rootDistanceMatrix_apply, if_pos rfl]
      · intro s hs hne
        rw [rootDistanceMatrix_apply, if_neg]
        exact Ne.symm hne
      · intro hnot
        exact (hnot (Finset.mem_range.mpr hkd)).elim
    rw [hsum]
    ring

/-- The finite set of ordered endpoint pairs of two root edges. -/
def edgeEndpointPairs (edge other : G.edgeSet) : Finset (X × X) :=
  edge.1.toFinset ×ˢ other.1.toFinset

@[simp]
theorem mem_edgeEndpointPairs_iff
    (edge other : G.edgeSet) (u v : X) :
    (u, v) ∈ edgeEndpointPairs G edge other ↔
      u ∈ edge.1 ∧ v ∈ other.1 := by
  simp [edgeEndpointPairs]

/-- Number of endpoint pairs of edge,other at distance exactly d. -/
def endpointDistanceCount
    (edge other : G.edgeSet) (d : Nat) : Nat :=
  ((edgeEndpointPairs G edge other).filter fun p =>
    G.dist p.1 p.2 = d).card

/-- Number of endpoint pairs of edge,other at distance at least d. -/
def endpointDistanceAtLeastCount
    (edge other : G.edgeSet) (d : Nat) : Nat :=
  ((edgeEndpointPairs G edge other).filter fun p =>
    d ≤ G.dist p.1 p.2).card

@[simp]
theorem endpointDistanceCount_pos_iff
    (edge other : G.edgeSet) (d : Nat) :
    0 < endpointDistanceCount G edge other d ↔
      ∃ u ∈ edge.1, ∃ v ∈ other.1, G.dist u v = d := by
  classical
  rw [endpointDistanceCount, Finset.card_pos]
  constructor
  · rintro ⟨p, hp⟩
    have hdata := Finset.mem_filter.mp hp
    have hendpoints :=
      (mem_edgeEndpointPairs_iff G edge other p.1 p.2).mp hdata.1
    exact ⟨p.1, hendpoints.1, p.2, hendpoints.2, hdata.2⟩
  · rintro ⟨u, hu, v, hv, hd⟩
    exact ⟨(u, v), Finset.mem_filter.mpr
      ⟨(mem_edgeEndpointPairs_iff G edge other u v).mpr ⟨hu, hv⟩, hd⟩⟩

@[simp]
theorem endpointDistanceAtLeastCount_pos_iff
    (edge other : G.edgeSet) (d : Nat) :
    0 < endpointDistanceAtLeastCount G edge other d ↔
      ∃ u ∈ edge.1, ∃ v ∈ other.1, d ≤ G.dist u v := by
  classical
  rw [endpointDistanceAtLeastCount, Finset.card_pos]
  constructor
  · rintro ⟨p, hp⟩
    have hdata := Finset.mem_filter.mp hp
    have hendpoints :=
      (mem_edgeEndpointPairs_iff G edge other p.1 p.2).mp hdata.1
    exact ⟨p.1, hendpoints.1, p.2, hendpoints.2, hdata.2⟩
  · rintro ⟨u, hu, v, hv, hd⟩
    exact ⟨(u, v), Finset.mem_filter.mpr
      ⟨(mem_edgeEndpointPairs_iff G edge other u v).mpr ⟨hu, hv⟩, hd⟩⟩

/-- Two vertices lying on one root edge are equal or adjacent. -/
theorem eq_or_adj_of_mem_edge
    (edge : G.edgeSet) {u v : X}
    (hu : u ∈ edge.1) (hv : v ∈ edge.1) :
    u = v ∨ G.Adj u v := by
  by_cases huv : u = v
  · exact Or.inl huv
  · right
    have hedge : edge.1 = s(u, v) :=
      (Sym2.mem_and_mem_iff huv).mp ⟨hu, hv⟩
    rw [← G.mem_edgeSet, ← hedge]
    exact edge.2

/-- Endpoints of one root edge are at graph distance at most one. -/
theorem dist_le_one_of_mem_edge
    (edge : G.edgeSet) {u v : X}
    (hu : u ∈ edge.1) (hv : v ∈ edge.1) :
    G.dist u v ≤ 1 := by
  rcases eq_or_adj_of_mem_edge G edge hu hv with rfl | huv
  · simp
  · rw [G.dist_eq_one_iff_adj.mpr huv]

/-- Changing either endpoint across its incident root edge changes a
connected-graph distance by at most two in total. -/
theorem dist_le_add_two_of_mem_edges
    (hconn : G.Connected)
    (edge other : G.edgeSet)
    {u u' v v' : X}
    (hu : u ∈ edge.1) (hu' : u' ∈ edge.1)
    (hv : v ∈ other.1) (hv' : v' ∈ other.1) :
    G.dist u v ≤ G.dist u' v' + 2 := by
  calc
    G.dist u v ≤ G.dist u u' + G.dist u' v :=
      hconn.dist_triangle
    _ ≤ G.dist u u' + (G.dist u' v' + G.dist v' v) := by
      gcongr
      exact hconn.dist_triangle
    _ ≤ 1 + (G.dist u' v' + 1) := by
      gcongr
      · exact dist_le_one_of_mem_edge G edge hu hu'
      · exact dist_le_one_of_mem_edge G other hv' hv
    _ = G.dist u' v' + 2 := by omega

/-- Carrier geometry without line-graph distance: if some endpoint pair of
two root edges has distance d - 2, while exactly one endpoint pair has
distance at least d, then that latter pair is the unique distance-d
endpoint pair. -/
theorem existsUnique_far_endpoint_of_counts
    (hconn : G.Connected) (edge other : G.edgeSet)
    (d : Nat) (hd : 2 ≤ d)
    (hnear : 0 < endpointDistanceCount G edge other (d - 2))
    (hfar : endpointDistanceAtLeastCount G edge other d = 1) :
    ∃! p : X × X,
      p ∈ edgeEndpointPairs G edge other ∧ G.dist p.1 p.2 = d := by
  classical
  obtain ⟨u', hu', v', hv', hnearDist⟩ :=
    (endpointDistanceCount_pos_iff G edge other (d - 2)).mp hnear
  have hcard :
      ((edgeEndpointPairs G edge other).filter fun p =>
        d ≤ G.dist p.1 p.2).card = 1 := hfar
  obtain ⟨p, hpfilter⟩ := Finset.card_eq_one.mp hcard
  have hpMem :
      p ∈ (edgeEndpointPairs G edge other).filter fun q =>
        d ≤ G.dist q.1 q.2 := by
    rw [hpfilter]
    exact Finset.mem_singleton_self p
  have hpData := Finset.mem_filter.mp hpMem
  have hpEndpoints :=
    (mem_edgeEndpointPairs_iff G edge other p.1 p.2).mp hpData.1
  have hpUpper : G.dist p.1 p.2 ≤ d := by
    calc
      G.dist p.1 p.2 ≤ G.dist u' v' + 2 :=
        dist_le_add_two_of_mem_edges G hconn edge other
          hpEndpoints.1 hu' hpEndpoints.2 hv'
      _ = (d - 2) + 2 := by rw [hnearDist]
      _ = d := Nat.sub_add_cancel hd
  have hpDist : G.dist p.1 p.2 = d := by omega
  refine ⟨p, ⟨hpData.1, hpDist⟩, ?_⟩
  intro q hq
  have hqMem :
      q ∈ (edgeEndpointPairs G edge other).filter fun r =>
        d ≤ G.dist r.1 r.2 :=
    Finset.mem_filter.mpr ⟨hq.1, by omega⟩
  rw [hpfilter, Finset.mem_singleton] at hqMem
  exact hqMem

end ILGProof.BackwardTransfer
