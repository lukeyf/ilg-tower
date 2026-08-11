import ILGProof.BackwardTransfer.LocalSignature
import ILGProof.PairRefinement.LineGraphInvariants

/-!
# Root data encoded by one line-graph neighbourhood

This file formalizes equation (A.2).  If `e = s(u,v)` is a root edge, then
the multiset of common-neighbour counts between `e` and its neighbours in the
line graph is the local signature determined by the two endpoint excess
degrees and the number of common root neighbours of `u` and `v`.

The proof keeps the two endpoint wings separate.  An edge in the `u`-wing has
the form `s(u,x)` with `x ≠ v`.  Its common line-graph neighbours with
`s(u,v)` are all the other edges at `u`, together with the closing edge
`s(v,x)` exactly when `x` is also adjacent to `v`.
-/

set_option autoImplicit false

open scoped Sym2

namespace ILGProof.BackwardTransfer

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]

/-- The excess degree `d(u)-1` used in (A.2). -/
def endpointExcess (G : SimpleGraph X) [DecidableRel G.Adj] (u : X) : Nat :=
  G.degree u - 1

/-- The number of common root neighbours of `u` and `v`. -/
def rootCommonNeighborCount
    (G : SimpleGraph X) [DecidableRel G.Adj] (u v : X) : Nat :=
  (G.neighborFinset u ∩ G.neighborFinset v).card

/-- Common-root-neighbour count is symmetric in its endpoints. -/
theorem rootCommonNeighborCount_comm
    (G : SimpleGraph X) [DecidableRel G.Adj] (u v : X) :
    rootCommonNeighborCount G u v = rootCommonNeighborCount G v u := by
  unfold rootCommonNeighborCount
  rw [Finset.inter_comm]

/-- For an edge `uv`, its common-neighbour count is at most the excess degree
at `u`.  The missing unit is the neighbour `v` itself, which cannot be a
common neighbour because the graph is loopless. -/
theorem rootCommonNeighborCount_le_endpointExcess_left
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rootCommonNeighborCount G u v ≤ endpointExcess G u := by
  have hv : v ∈ G.neighborFinset u :=
    (SimpleGraph.mem_neighborFinset G u v).2 huv
  have hsubset :
      G.neighborFinset u ∩ G.neighborFinset v ⊆
        (G.neighborFinset u).erase v := by
    intro x hx
    rw [Finset.mem_inter] at hx
    rw [Finset.mem_erase]
    have hvx := (SimpleGraph.mem_neighborFinset G v x).1 hx.2
    exact ⟨hvx.ne.symm, hx.1⟩
  have hcard := Finset.card_le_card hsubset
  rw [Finset.card_erase_of_mem hv, G.card_neighborFinset_eq_degree] at hcard
  exact hcard

/-- Symmetric endpoint-excess bound at `v`. -/
theorem rootCommonNeighborCount_le_endpointExcess_right
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rootCommonNeighborCount G u v ≤ endpointExcess G v := by
  rw [rootCommonNeighborCount_comm G u v]
  exact rootCommonNeighborCount_le_endpointExcess_left G huv.symm

/-- The common-neighbour parameter in (A.2) satisfies both endpoint bounds. -/
theorem rootCommonNeighborCount_le_min_endpointExcess
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rootCommonNeighborCount G u v ≤
      min (endpointExcess G u) (endpointExcess G v) :=
  Nat.le_min.mpr ⟨rootCommonNeighborCount_le_endpointExcess_left G huv,
    rootCommonNeighborCount_le_endpointExcess_right G huv⟩

/-- The number `λ_e(f)` of common line-graph neighbours of `e` and `f`. -/
def lineCommonNeighborCount
    (G : SimpleGraph X) [DecidableRel G.Adj] (e f : G.edgeSet) : Nat :=
  (G.lineGraph.neighborFinset e ∩ G.lineGraph.neighborFinset f).card

/-- The line-local multiset `LD_G(e)` from (A.2). -/
def lineLocalDegreeMultiset
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : G.edgeSet) : Multiset Nat :=
  (G.lineGraph.neighborFinset e).1.map (lineCommonNeighborCount G e)

/-- Adjacency of two raw root edges, before packaging them as members of
`G.edgeSet`. -/
def rawLineAdjacent (e f : Sym2 X) : Prop :=
  e ≠ f ∧ ∃ x, x ∈ e ∧ x ∈ f

/-- The root edges that are line-neighbours of a raw root edge. -/
noncomputable def rawLineNeighborFinset
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) : Finset (Sym2 X) :=
  by
    classical
    exact G.edgeFinset.filter (rawLineAdjacent e)

/-- Raw-edge presentation of `λ_e(f)`, used to avoid proof-bearing edge
subtypes in the endpoint-wing calculation. -/
noncomputable def rawLineCommonNeighborCount
    (G : SimpleGraph X) [DecidableRel G.Adj] (e f : Sym2 X) : Nat :=
  (rawLineNeighborFinset G e ∩ rawLineNeighborFinset G f).card

/-- Raw-edge presentation of the complete local multiset `LD_G(e)`. -/
noncomputable def rawLineLocalDegreeMultiset
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) : Multiset Nat :=
  (rawLineNeighborFinset G e).1.map (rawLineCommonNeighborCount G e)

/-- The edges at `u`, except for `e` itself. -/
def endpointWingFinset
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) (u : X) :
    Finset (Sym2 X) :=
  (G.incidenceFinset u).erase e

/-- Raw-edge presentation of the contribution of one endpoint to
`LD_G(e)`. -/
noncomputable def rawEndpointWingMultiset
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : Sym2 X) (u : X) :
    Multiset Nat :=
  (endpointWingFinset G e u).1.map (rawLineCommonNeighborCount G e)

private def edgeValueEmbedding (G : SimpleGraph X) : G.edgeSet ↪ Sym2 X :=
  ⟨Subtype.val, Subtype.val_injective⟩

private def incidentEdgeEmbedding (u : X) : X ↪ Sym2 X :=
  ⟨fun x ↦ s(u, x), fun _ _ h ↦ Sym2.congr_right.mp h⟩

omit [Fintype X] [DecidableEq X] in
/-- Raw line adjacency agrees with adjacency in Mathlib's line graph. -/
theorem rawLineAdjacent_iff_lineGraphAdj
    (G : SimpleGraph X) (e f : G.edgeSet) :
    rawLineAdjacent e.1 f.1 ↔ G.lineGraph.Adj e f := by
  rw [SimpleGraph.lineGraph_adj_iff_exists]
  constructor
  · rintro ⟨hne, hcommon⟩
    refine ⟨?_, hcommon⟩
    intro hef
    apply hne
    exact congrArg Subtype.val hef
  · rintro ⟨hne, hcommon⟩
    refine ⟨?_, hcommon⟩
    intro hval
    apply hne
    exact Subtype.ext hval

/-- Forgetting the proof that an edge belongs to `G` sends the actual
line-neighbour finset to its raw-edge presentation. -/
theorem lineNeighborFinset_map_value
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : G.edgeSet) :
    (G.lineGraph.neighborFinset e).map (edgeValueEmbedding G) =
      rawLineNeighborFinset G e.1 := by
  classical
  ext f
  rw [Finset.mem_map, rawLineNeighborFinset, Finset.mem_filter,
    SimpleGraph.mem_edgeFinset]
  constructor
  · rintro ⟨a, ha, rfl⟩
    exact ⟨a.2, (rawLineAdjacent_iff_lineGraphAdj G e a).2
      ((SimpleGraph.mem_neighborFinset G.lineGraph e a).1 ha)⟩
  · rintro ⟨hf, hraw⟩
    let a : G.edgeSet := ⟨f, hf⟩
    refine ⟨a, ?_, rfl⟩
    exact (SimpleGraph.mem_neighborFinset G.lineGraph e a).2
      ((rawLineAdjacent_iff_lineGraphAdj G e a).1 hraw)

/-- The raw and subtype presentations of `λ_e(f)` agree. -/
theorem rawLineCommonNeighborCount_eq
    (G : SimpleGraph X) [DecidableRel G.Adj] (e f : G.edgeSet) :
    rawLineCommonNeighborCount G e.1 f.1 = lineCommonNeighborCount G e f := by
  unfold rawLineCommonNeighborCount lineCommonNeighborCount
  rw [← lineNeighborFinset_map_value G e,
    ← lineNeighborFinset_map_value G f, ← Finset.map_inter]
  exact Finset.card_map _

/-- The raw and subtype presentations of the complete local multiset agree. -/
theorem rawLineLocalDegreeMultiset_eq
    (G : SimpleGraph X) [DecidableRel G.Adj] (e : G.edgeSet) :
    rawLineLocalDegreeMultiset G e.1 = lineLocalDegreeMultiset G e := by
  classical
  unfold rawLineLocalDegreeMultiset lineLocalDegreeMultiset
  rw [← lineNeighborFinset_map_value G e, Finset.map_val, Multiset.map_map]
  apply Multiset.map_congr rfl
  intro f _
  change rawLineCommonNeighborCount G e.1 f.1 =
    lineCommonNeighborCount G e f
  exact rawLineCommonNeighborCount_eq G e f

/-- The common line-neighbours of `s(u,v)` and the `u`-wing edge `s(u,x)`
are the other edges at `u`, plus the closing edge `s(v,x)` when it exists. -/
theorem rawLineCommonNeighborFinset_wing
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v x : X} (huv : G.Adj u v) (hux : G.Adj u x) (hxv : x ≠ v) :
    rawLineNeighborFinset G s(u, v) ∩ rawLineNeighborFinset G s(u, x) =
      (((G.incidenceFinset u).erase s(u, v)).erase s(u, x)) ∪
        if G.Adj v x then {s(v, x)} else ∅ := by
  classical
  have huvne : u ≠ v := huv.ne
  have huxne : u ≠ x := hux.ne
  have hsymmetric : ∀ {a b : X}, G.Adj a b → G.Adj b a :=
    fun {_ _} h ↦ h.symm
  ext g
  induction g using Sym2.inductionOn with
  | _ a b =>
      simp [rawLineNeighborFinset, rawLineAdjacent,
        SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet,
        Sym2.mem_iff]
      aesop

/-- Transparent form of the local line-degree count on one endpoint wing.
There are `d(u)-2` other edges at the common endpoint, and the closing edge
contributes one precisely for a root triangle. -/
theorem rawLineCommonNeighborCount_wing
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v x : X} (huv : G.Adj u v) (hux : G.Adj u x) (hxv : x ≠ v) :
    rawLineCommonNeighborCount G s(u, v) s(u, x) =
      G.degree u - 2 + if G.Adj v x then 1 else 0 := by
  classical
  have huvne : u ≠ v := huv.ne
  have huxne : u ≠ x := hux.ne
  have he : s(u, v) ∈ G.incidenceFinset u := by
    simp [SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet, huv]
  have hfe : s(u, x) ∈ (G.incidenceFinset u).erase s(u, v) := by
    simp [SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet, hux,
      hxv, huvne, huxne]
  have hbase :
      ((((G.incidenceFinset u).erase s(u, v)).erase s(u, x)).card) =
        G.degree u - 2 := by
    rw [Finset.card_erase_of_mem hfe, Finset.card_erase_of_mem he,
      G.card_incidenceFinset_eq_degree]
    omega
  unfold rawLineCommonNeighborCount
  rw [rawLineCommonNeighborFinset_wing G huv hux hxv]
  by_cases hvx : G.Adj v x
  · have hclosing :
        s(v, x) ∉ ((G.incidenceFinset u).erase s(u, v)).erase s(u, x) := by
      simp [SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet,
        huvne, huxne]
    simp [hvx, hclosing, hbase]
  · simp [hvx, hbase]

private theorem endpointWingFinset_mk
    (G : SimpleGraph X) [DecidableRel G.Adj] (u v : X) :
    endpointWingFinset G s(u, v) u =
      ((G.neighborFinset u).erase v).map (incidentEdgeEmbedding u) := by
  classical
  ext f
  rw [endpointWingFinset, Finset.mem_erase,
    SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet, Finset.mem_map]
  constructor
  · rintro ⟨hne, hedge, huf⟩
    obtain ⟨x, rfl⟩ := Sym2.mem_iff_exists.mp huf
    have hux : G.Adj u x := by simpa using hedge
    refine ⟨x, ?_, rfl⟩
    rw [Finset.mem_erase, SimpleGraph.mem_neighborFinset]
    exact ⟨fun hxv ↦ hne (congrArg (fun y ↦ s(u, y)) hxv), hux⟩
  · rintro ⟨x, hx, rfl⟩
    rw [Finset.mem_erase, SimpleGraph.mem_neighborFinset] at hx
    refine ⟨?_, ?_⟩
    · intro heq
      exact hx.1 (Sym2.congr_right.mp heq)
    · exact ⟨by simpa [incidentEdgeEmbedding] using hx.2,
        Sym2.mem_mk_left u x⟩

private theorem map_ite_multiset
    {Y : Type*} (q : Y → Prop) [DecidablePred q]
    (a b : Nat) (S : Finset Y) :
    S.1.map (fun x ↦ if q x then a else b) =
      Multiset.replicate (S.filter q).card a +
        Multiset.replicate (S.filter fun x ↦ ¬q x).card b := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert x S hx ih =>
      by_cases hqx : q x
      · simp [Finset.filter_insert, hx, hqx, ih,
          Multiset.replicate_succ]
      · simp [Finset.filter_insert, hx, hqx, ih,
          Multiset.replicate_succ, Multiset.add_cons]

/-- **One-wing form of (A.2).**  The `u`-wing contributes `t` copies of
`d(u)-1` (one for each root triangle through `uv`) and the remaining copies
of `d(u)-2`. -/
theorem rawEndpointWingMultiset_mk_eq_localWing
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rawEndpointWingMultiset G s(u, v) u =
      localWing (endpointExcess G u) (rootCommonNeighborCount G u v) := by
  classical
  let S := (G.neighborFinset u).erase v
  have hwing : endpointWingFinset G s(u, v) u =
      S.map (incidentEdgeEmbedding u) := endpointWingFinset_mk G u v
  have htriangle :
      S.filter (fun x ↦ G.Adj v x) =
        G.neighborFinset u ∩ G.neighborFinset v := by
    ext x
    dsimp [S]
    rw [Finset.mem_filter, Finset.mem_inter, Finset.mem_erase]
    constructor
    · rintro ⟨⟨_, hux⟩, hvx⟩
      exact ⟨hux, (SimpleGraph.mem_neighborFinset G v x).2 hvx⟩
    · rintro ⟨hux, hvx⟩
      have hvx' := (SimpleGraph.mem_neighborFinset G v x).1 hvx
      exact ⟨⟨hvx'.ne.symm, hux⟩, hvx'⟩
  have hScard : S.card = endpointExcess G u := by
    have hv : v ∈ G.neighborFinset u :=
      (SimpleGraph.mem_neighborFinset G u v).2 huv
    change ((G.neighborFinset u).erase v).card = endpointExcess G u
    rw [Finset.card_erase_of_mem hv, G.card_neighborFinset_eq_degree]
    rfl
  have hnotcard :
      (S.filter fun x ↦ ¬G.Adj v x).card =
        endpointExcess G u - rootCommonNeighborCount G u v := by
    have hpartition := Finset.card_filter_add_card_filter_not
      (s := S) (fun x ↦ G.Adj v x)
    rw [htriangle, hScard] at hpartition
    unfold rootCommonNeighborCount
    omega
  rw [rawEndpointWingMultiset, hwing, Finset.map_val, Multiset.map_map]
  have hvalues :
      S.1.map
          (rawLineCommonNeighborCount G s(u, v) ∘ incidentEdgeEmbedding u) =
        S.1.map (fun x ↦
          if G.Adj v x then endpointExcess G u else endpointExcess G u - 1) := by
    apply Multiset.map_congr rfl
    intro x hx
    have hxS : x ∈ S := hx
    change x ∈ (G.neighborFinset u).erase v at hxS
    rw [Finset.mem_erase, SimpleGraph.mem_neighborFinset] at hxS
    have hpairSubset : ({v, x} : Finset X) ⊆ G.neighborFinset u := by
      intro y hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with hy | hy
      · subst y
        exact (SimpleGraph.mem_neighborFinset G u v).2 huv
      · subst y
        exact (SimpleGraph.mem_neighborFinset G u x).2 hxS.2
    have hpairCard : ({v, x} : Finset X).card = 2 := by
      simp [hxS.1.symm]
    have hdegreeTwo : 2 ≤ G.degree u := by
      rw [← G.card_neighborFinset_eq_degree, ← hpairCard]
      exact Finset.card_le_card hpairSubset
    change rawLineCommonNeighborCount G s(u, v) s(u, x) = _
    rw [rawLineCommonNeighborCount_wing G huv hxS.2 hxS.1]
    unfold endpointExcess
    by_cases hvx : G.Adj v x <;> simp [hvx] <;> omega
  rw [hvalues, map_ite_multiset, htriangle, hnotcard]
  rfl

/-- The line-neighbourhood of `s(u,v)` is the union of its two endpoint
wings. -/
theorem rawLineNeighborFinset_mk_eq_wing_union
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rawLineNeighborFinset G s(u, v) =
      endpointWingFinset G s(u, v) u ∪ endpointWingFinset G s(u, v) v := by
  classical
  have huvne : u ≠ v := huv.ne
  have hsymmetric : ∀ {a b : X}, G.Adj a b → G.Adj b a :=
    fun {_ _} h ↦ h.symm
  ext f
  induction f using Sym2.inductionOn with
  | _ a b =>
      simp [rawLineNeighborFinset, rawLineAdjacent, endpointWingFinset,
        SimpleGraph.mem_incidenceFinset, SimpleGraph.incidenceSet,
        Sym2.mem_iff]
      aesop

/-- The two endpoint wings of a root edge are disjoint. -/
theorem endpointWingFinset_mk_disjoint
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    Disjoint (endpointWingFinset G s(u, v) u)
      (endpointWingFinset G s(u, v) v) := by
  classical
  rw [Finset.disjoint_left]
  intro f hfu hfv
  rw [endpointWingFinset, Finset.mem_erase,
    SimpleGraph.mem_incidenceFinset] at hfu hfv
  have hboth : f ∈ G.incidenceSet u ∩ G.incidenceSet v :=
    ⟨hfu.2, hfv.2⟩
  rw [G.incidenceSet_inter_incidenceSet_of_adj huv] at hboth
  exact hfu.1 (Set.mem_singleton_iff.mp hboth)

/-- Raw local data splits as the sum of the two endpoint-wing multisets. -/
theorem rawLineLocalDegreeMultiset_mk_eq_wing_add
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    rawLineLocalDegreeMultiset G s(u, v) =
      rawEndpointWingMultiset G s(u, v) u +
        rawEndpointWingMultiset G s(u, v) v := by
  classical
  have hdisjoint := endpointWingFinset_mk_disjoint G huv
  have hvalDisjoint :
      Disjoint (endpointWingFinset G s(u, v) u).1
        (endpointWingFinset G s(u, v) v).1 := by
    rw [Multiset.disjoint_left]
    intro f hfu hfv
    exact (Finset.disjoint_left.mp hdisjoint) hfu hfv
  have hadd := Multiset.add_eq_union_iff_disjoint.2 hvalDisjoint
  unfold rawLineLocalDegreeMultiset rawEndpointWingMultiset
  rw [rawLineNeighborFinset_mk_eq_wing_union G huv, Finset.union_val,
    ← hadd, Multiset.map_add]

/-- **Equation (A.2).**  For the explicit root edge `e = s(u,v)`, its
line-local common-neighbour multiset is exactly the local signature of the
two endpoint excess degrees and their common-root-neighbour count. -/
theorem lineLocalDegreeMultiset_mk_eq_localSignature
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {u v : X} (huv : G.Adj u v) :
    lineLocalDegreeMultiset G ⟨s(u, v), huv⟩ =
      localSignature (endpointExcess G u) (endpointExcess G v)
        (rootCommonNeighborCount G u v) := by
  let e : G.edgeSet := ⟨s(u, v), huv⟩
  have huwing := rawEndpointWingMultiset_mk_eq_localWing G huv
  have hvwingRaw := rawEndpointWingMultiset_mk_eq_localWing G huv.symm
  have hvwing :
      rawEndpointWingMultiset G s(u, v) v =
        localWing (endpointExcess G v) (rootCommonNeighborCount G u v) := by
    rw [rootCommonNeighborCount_comm G u v]
    simpa only [Sym2.eq_swap] using hvwingRaw
  calc
    lineLocalDegreeMultiset G ⟨s(u, v), huv⟩ =
        rawLineLocalDegreeMultiset G s(u, v) :=
      (rawLineLocalDegreeMultiset_eq G e).symm
    _ = rawEndpointWingMultiset G s(u, v) u +
          rawEndpointWingMultiset G s(u, v) v :=
      rawLineLocalDegreeMultiset_mk_eq_wing_add G huv
    _ = localWing (endpointExcess G u) (rootCommonNeighborCount G u v) +
          localWing (endpointExcess G v) (rootCommonNeighborCount G u v) := by
      rw [huwing, hvwing]
    _ = localSignature (endpointExcess G u) (endpointExcess G v)
          (rootCommonNeighborCount G u v) := rfl

end ILGProof.BackwardTransfer
