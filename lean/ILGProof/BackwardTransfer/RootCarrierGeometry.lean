import ILGProof.BackwardTransfer.RootDistanceMatrices

/-!
# Root carrier geometry

This module proves the shortest-walk construction used in the backward
root-distance induction.  A root pair at distance `d ≥ 2` determines two
incident root edges with an internal endpoint pair at distance `d - 2`; among
the four ordered endpoint pairs of those edges, the original root pair is the
unique pair at distance at least `d`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Sym2

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- A shortest root walk from `u` to `v`, at distance `d ≥ 2`, supplies two
incident root edges whose internal endpoints are at distance `d - 2`, while
`(u, v)` is their sole endpoint pair at distance at least `d`.

The final equivalence records more than abstract uniqueness: it identifies
`(u, v)` as the unique far endpoint pair, which is the orientation datum needed
by the carrier argument. -/
theorem exists_carrier_edges_of_dist
    (hconn : G.Connected) {u v : X} {d : Nat}
    (hd : 2 ≤ d) (huv : G.dist u v = d) :
    ∃ edge other : G.edgeSet,
      u ∈ edge.1 ∧ v ∈ other.1 ∧
      0 < endpointDistanceCount G edge other (d - 2) ∧
      endpointDistanceAtLeastCount G edge other d = 1 ∧
      ∀ pair : X × X,
        (pair ∈ edgeEndpointPairs G edge other ∧
          G.dist pair.1 pair.2 = d) ↔ pair = (u, v) := by
  classical
  obtain ⟨p, hpShortest⟩ := hconn.exists_walk_length_eq_dist u v
  have hpLength : p.length = d := hpShortest.trans huv
  have hpNotNil : ¬p.Nil := by
    rw [SimpleGraph.Walk.not_nil_iff_lt_length]
    omega
  let q : G.Walk p.snd v := p.tail
  have hqLength : q.length + 1 = d := by
    simpa [q, hpLength] using p.length_tail_add_one hpNotNil
  have hqNotNil : ¬q.Nil := by
    rw [SimpleGraph.Walk.not_nil_iff_lt_length]
    omega
  let edge : G.edgeSet :=
    ⟨s(u, p.snd), G.mem_edgeSet.mpr (p.adj_snd hpNotNil)⟩
  let other : G.edgeSet :=
    ⟨s(q.penultimate, v),
      G.mem_edgeSet.mpr (q.adj_penultimate hqNotNil)⟩
  have hqSubwalk : q.IsSubwalk p := by
    simpa [q] using (SimpleGraph.Walk.isSubwalk_rfl p).tail
  have hqShortest : q.length = G.dist p.snd v :=
    SimpleGraph.length_eq_dist_of_subwalk hpShortest hqSubwalk
  have hmiddleSubwalk : q.dropLast.IsSubwalk p := by
    simpa [q] using
      ((SimpleGraph.Walk.isSubwalk_rfl p).tail).dropLast
  have hmiddleShortest :
      q.dropLast.length = G.dist p.snd q.penultimate :=
    SimpleGraph.length_eq_dist_of_subwalk hpShortest hmiddleSubwalk
  have hmiddleLength : q.dropLast.length + 2 = d := by
    have hdrop := q.length_dropLast_add_one hqNotNil
    omega
  have hsndDist : G.dist p.snd v = d - 1 := by
    rw [← hqShortest]
    omega
  have hmiddleDist : G.dist p.snd q.penultimate = d - 2 := by
    rw [← hmiddleShortest]
    omega
  have hstartPenultimateDist : G.dist u q.penultimate = d - 1 := by
    have hupper : G.dist u q.penultimate ≤ d - 1 := by
      calc
        G.dist u q.penultimate ≤ G.dist u p.snd +
            G.dist p.snd q.penultimate := hconn.dist_triangle
        _ = 1 + (d - 2) := by
          rw [G.dist_eq_one_iff_adj.mpr (p.adj_snd hpNotNil), hmiddleDist]
        _ = d - 1 := by omega
    have hlower : d ≤ G.dist u q.penultimate + 1 := by
      calc
        d = G.dist u v := huv.symm
        _ ≤ G.dist u q.penultimate + G.dist q.penultimate v :=
          hconn.dist_triangle
        _ = G.dist u q.penultimate + 1 := by
          rw [G.dist_eq_one_iff_adj.mpr (q.adj_penultimate hqNotNil)]
    omega
  have huEdge : u ∈ edge.1 := by simp [edge]
  have hsndEdge : p.snd ∈ edge.1 := by simp [edge]
  have hpenultimateOther : q.penultimate ∈ other.1 := by simp [other]
  have hvOther : v ∈ other.1 := by simp [other]
  have hnear :
      0 < endpointDistanceCount G edge other (d - 2) :=
    (endpointDistanceCount_pos_iff G edge other (d - 2)).mpr
      ⟨p.snd, hsndEdge, q.penultimate, hpenultimateOther,
        hmiddleDist⟩
  have hfarFilter :
      ((edgeEndpointPairs G edge other).filter fun pair =>
        d ≤ G.dist pair.1 pair.2) = {(u, v)} := by
    ext pair
    rcases pair with ⟨x, y⟩
    simp only [Finset.mem_filter, Finset.mem_singleton,
      mem_edgeEndpointPairs_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨hx, hy⟩, hxy⟩
      have hxCases : x = u ∨ x = p.snd := by
        simpa [edge] using (Sym2.mem_iff.mp hx)
      have hyCases : y = q.penultimate ∨ y = v := by
        simpa [other] using (Sym2.mem_iff.mp hy)
      rcases hxCases with rfl | rfl
      · rcases hyCases with rfl | rfl
        · rw [hstartPenultimateDist] at hxy
          omega
        · exact ⟨rfl, rfl⟩
      · rcases hyCases with rfl | rfl
        · rw [hmiddleDist] at hxy
          omega
        · rw [hsndDist] at hxy
          omega
    · rintro ⟨rfl, rfl⟩
      exact ⟨⟨huEdge, hvOther⟩, huv.ge⟩
  have hfar : endpointDistanceAtLeastCount G edge other d = 1 := by
    rw [endpointDistanceAtLeastCount, hfarFilter, Finset.card_singleton]
  refine ⟨edge, other, huEdge, hvOther, hnear, hfar, ?_⟩
  intro pair
  constructor
  · rintro ⟨hpairEndpoints, hpairDist⟩
    have hpairFilter :
        pair ∈ (edgeEndpointPairs G edge other).filter fun candidate =>
          d ≤ G.dist candidate.1 candidate.2 :=
      Finset.mem_filter.mpr ⟨hpairEndpoints, hpairDist.ge⟩
    rw [hfarFilter, Finset.mem_singleton] at hpairFilter
    exact hpairFilter
  · rintro rfl
    exact ⟨(mem_edgeEndpointPairs_iff G edge other u v).mpr
      ⟨huEdge, hvOther⟩, huv⟩

end ILGProof.BackwardTransfer
