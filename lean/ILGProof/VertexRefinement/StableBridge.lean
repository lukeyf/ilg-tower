import ILGProof.VertexRefinement.Exact

/-!
# Stable-round bridge for exact ordinary vertex refinement

The all-round definition of exact `1`-WL equivalence can be evaluated at a
common stable round.  This file proves persistence and common stabilization,
and records the important cross-graph consequence: equality of the next-round
histograms forces vertices with the same stable color to have identical
neighbor-color multisets across the two graphs.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

namespace ILGProof.VertexRefinement

universe u v w q

variable {X : Type u} {Y : Type q} {C : Type v} {D : Type w}

/-- Neighbor-color multiplicity is invariant under a renaming that preserves
the current partition. -/
theorem neighborColorMultiplicity_eq_of_sameVertexPartition
    [Fintype X] [DecidableEq X] [DecidableEq C] [DecidableEq D]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {color : X -> C} {color' : X -> D}
    (h : SameVertexPartition color color') (u x : X) :
    neighborColorMultiplicity G color' (color' u) x =
      neighborColorMultiplicity G color (color u) x := by
  unfold neighborColorMultiplicity
  apply congrArg Finset.card
  ext z
  simp only [Finset.mem_filter, SimpleGraph.mem_neighborFinset]
  exact and_congr_right fun _ => h.symm

/-- A color absent from the graph has neighbor multiplicity zero. -/
theorem neighborColorMultiplicity_eq_zero_of_not_realized
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (c : C) (hnot : forall x, color x ≠ c) (u : X) :
    neighborColorMultiplicity G color c u = 0 := by
  unfold neighborColorMultiplicity
  rw [Finset.card_eq_zero]
  ext x
  simp only [Finset.mem_filter, Finset.notMem_empty, iff_false]
  exact fun h => hnot x h.2

/-- Equality after one exact round transports across any relabeling that
preserves the current vertex partition. -/
theorem exactVertexRefinement_eq_of_sameVertexPartition
    [Fintype X] [DecidableEq X] [DecidableEq C] [DecidableEq D]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {color : X -> C} {color' : X -> D}
    (h : SameVertexPartition color color') {x x' : X}
    (hrefined : exactVertexRefinement G color x =
      exactVertexRefinement G color x') :
    exactVertexRefinement G color' x = exactVertexRefinement G color' x' := by
  rw [exactVertexRefinement_eq_iff] at hrefined ⊢
  refine ⟨h.mp hrefined.1, Multiset.ext.mpr ?_⟩
  intro d
  rw [neighborColorMultiset_count, neighborColorMultiset_count]
  by_cases hd : exists u, color' u = d
  · obtain ⟨u, rfl⟩ := hd
    rw [neighborColorMultiplicity_eq_of_sameVertexPartition G h u x,
      neighborColorMultiplicity_eq_of_sameVertexPartition G h u x']
    have hcount := congrArg
      (fun m : Multiset C => m.count (color u)) hrefined.2
    simpa only [neighborColorMultiset_count] using hcount
  · have hnot : forall u, color' u ≠ d := by
      intro u hu
      exact hd ⟨u, hu⟩
    rw [neighborColorMultiplicity_eq_zero_of_not_realized G color' d hnot x,
      neighborColorMultiplicity_eq_zero_of_not_realized G color' d hnot x']

/-- Exact refinement depends only on the current partition, not its color
names. -/
theorem sameVertexPartition_exactVertexRefinement
    [Fintype X] [DecidableEq X] [DecidableEq C] [DecidableEq D]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    {color : X -> C} {color' : X -> D}
    (h : SameVertexPartition color color') :
    SameVertexPartition (exactVertexRefinement G color)
      (exactVertexRefinement G color') := by
  intro x x'
  constructor
  · exact exactVertexRefinement_eq_of_sameVertexPartition G h
  · exact exactVertexRefinement_eq_of_sameVertexPartition G h.symm

/-- A fixed partition remains fixed after one further exact round. -/
theorem isExactFixedPoint_exactVertexRefinement
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (hfixed : IsExactFixedPoint G color) :
    IsExactFixedPoint G (exactVertexRefinement G color) :=
  sameVertexPartition_exactVertexRefinement G hfixed

/-- Stabilization is the fixed-point property at the current round. -/
theorem exactRefinementStabilizesAt_iff
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (initial : X -> C) (t : Nat) :
    ExactRefinementStabilizesAt G initial t ↔
      IsExactFixedPoint G (iteratedExactRefinement G initial t) := by
  rfl

/-- Stabilization persists to the next round. -/
theorem ExactRefinementStabilizesAt.succ
    [Fintype X] [DecidableEq X] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {initial : X -> C} {t : Nat}
    (hstable : ExactRefinementStabilizesAt G initial t) :
    ExactRefinementStabilizesAt G initial (t + 1) := by
  apply (exactRefinementStabilizesAt_iff G initial (t + 1)).mpr
  exact isExactFixedPoint_exactVertexRefinement G
    (iteratedExactRefinement G initial t)
    ((exactRefinementStabilizesAt_iff G initial t).mp hstable)

/-- Stabilization persists through any finite number of later rounds. -/
theorem ExactRefinementStabilizesAt.add
    [Fintype X] [DecidableEq X] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {initial : X -> C} {t : Nat}
    (hstable : ExactRefinementStabilizesAt G initial t) (k : Nat) :
    ExactRefinementStabilizesAt G initial (t + k) := by
  induction k with
  | zero =>
      rw [Nat.add_zero]
      exact hstable
  | succ k ih =>
      rw [Nat.add_succ]
      exact ih.succ

/-- Stabilization persists to every later round. -/
theorem ExactRefinementStabilizesAt.of_le
    [Fintype X] [DecidableEq X] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {initial : X -> C} {t s : Nat}
    (hstable : ExactRefinementStabilizesAt G initial t) (hts : t ≤ s) :
    ExactRefinementStabilizesAt G initial s := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hts
  exact hstable.add k

/-- Two finite exact vertex refinements have a common stable round. -/
theorem exists_common_exactVertexRefinementStabilizesAt
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    [DecidableEq C] [DecidableEq D]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (initialG : X -> C) (initialH : Y -> D) :
    exists t,
      ExactRefinementStabilizesAt G initialG t ∧
        ExactRefinementStabilizesAt H initialH t := by
  obtain ⟨t, ht⟩ := exists_exactRefinementStabilizesAt G initialG
  obtain ⟨s, hs⟩ := exists_exactRefinementStabilizesAt H initialH
  exact ⟨max t s, ht.of_le (Nat.le_max_left _ _),
    hs.of_le (Nat.le_max_right _ _)⟩

/-- If the next-round histograms agree, a stable coloring on the right forces
the neighbor-color profiles of every cross-graph matched color to agree. -/
theorem neighborColorMultiset_eq_of_stable_histograms
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (colorG : X -> C) (colorH : Y -> C)
    (hfixedH : IsExactFixedPoint H colorH)
    (hnext : SameColorHistogram (exactVertexRefinement G colorG)
      (exactVertexRefinement H colorH))
    {x : X} {y : Y} (hcolor : colorG x = colorH y) :
    neighborColorMultiset G colorG x =
      neighborColorMultiset H colorH y := by
  let signature := exactVertexRefinement G colorG x
  have hmemG : signature ∈
      colorHistogram (exactVertexRefinement G colorG) := by
    unfold colorHistogram
    apply Multiset.mem_map.mpr
    exact ⟨x, by simp, rfl⟩
  have hmemH : signature ∈
      colorHistogram (exactVertexRefinement H colorH) := by
    rw [← hnext]
    exact hmemG
  unfold colorHistogram at hmemH
  obtain ⟨z, hz, hsignature⟩ := Multiset.mem_map.mp hmemH
  have hzcolor : colorH z = colorG x := by
    exact congrArg Prod.fst hsignature
  have hzy : colorH z = colorH y := hzcolor.trans hcolor
  have hrefined : exactVertexRefinement H colorH z =
      exactVertexRefinement H colorH y := hfixedH.mp hzy
  have hcross : exactVertexRefinement G colorG x =
      exactVertexRefinement H colorH y := hsignature.symm.trans hrefined
  exact congrArg Prod.snd hcross

/-- At any common stable round of all-round equivalent graphs, matching root
colors have matching root neighbor-color profiles. -/
theorem stableRound_neighborColorMultiset_eq
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (initialG : X -> C) (initialH : Y -> C)
    (hequiv : OneWLEquivalent G initialG H initialH)
    (t : Nat) (hstableH : ExactRefinementStabilizesAt H initialH t)
    {x : X} {y : Y}
    (hcolor : iteratedExactRefinement G initialG t x =
      iteratedExactRefinement H initialH t y) :
    neighborColorMultiset G (iteratedExactRefinement G initialG t) x =
      neighborColorMultiset H (iteratedExactRefinement H initialH t) y := by
  apply neighborColorMultiset_eq_of_stable_histograms G H
    (iteratedExactRefinement G initialG t)
    (iteratedExactRefinement H initialH t)
  · exact (exactRefinementStabilizesAt_iff H initialH t).mp hstableH
  · exact hequiv (t + 1)
  · exact hcolor

end ILGProof.VertexRefinement
