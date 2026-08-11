import ILGProof.BackwardTransfer.GraphConnectivityTools
import ILGProof.BackwardTransfer.WedgeGeometryCounts
import ILGProof.PairRefinement.SmallDegreeClassifications

/-!
# Exhausting the diamond configuration

This file isolates the final finite graph argument in the mixed-wedge case.
An open wedge with degree pattern `3--2, 3--2`, together with a degree-three
vertex adjacent to the center and both outer endpoints, displays the four
vertices of a diamond.  The degree constraints make every displayed neighbor
list exhaustive; connectedness then makes the displayed set the whole root.
The existing degree-multiplicity classification identifies the graph as the
diamond.

No coherent-algebra or transport argument occurs here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- The displayed four-vertex configuration forced by the exceptional open
mixed wedge.  The three adjacency fields say that `r` is a common neighbor
of the wedge center and its two outer endpoints. -/
structure OpenHighLowDiamondConfiguration
    (w : RootWedge G) (r : X) : Prop where
  pattern : OpenHighLowPattern G w 2
  rDegree : G.degree r = 3
  rCenter : G.Adj r w.center
  rSourceOuter : G.Adj r w.sourceOuter
  rTargetOuter : G.Adj r w.targetOuter

namespace OpenHighLowDiamondConfiguration

variable {G} {w : RootWedge G} {r : X}

/-- The common degree-three vertex differs from the wedge center. -/
theorem r_ne_center (C : OpenHighLowDiamondConfiguration G w r) :
    r ≠ w.center :=
  C.rCenter.ne

/-- The common degree-three vertex differs from the source outer endpoint. -/
theorem r_ne_sourceOuter (C : OpenHighLowDiamondConfiguration G w r) :
    r ≠ w.sourceOuter :=
  C.rSourceOuter.ne

/-- The common degree-three vertex differs from the target outer endpoint. -/
theorem r_ne_targetOuter (C : OpenHighLowDiamondConfiguration G w r) :
    r ≠ w.targetOuter :=
  C.rTargetOuter.ne

/-- The center has exactly the two wedge outers and `r` as neighbors. -/
theorem neighborFinset_center
    (C : OpenHighLowDiamondConfiguration G w r) :
    G.neighborFinset w.center = {w.sourceOuter, w.targetOuter, r} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G w.center
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.center w.sourceOuter).2
        w.center_adj_sourceOuter
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.center w.targetOuter).2
        w.center_adj_targetOuter
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.center r).2 C.rCenter.symm
  · have htarget : w.targetOuter ∉ ({r} : Finset X) := by
      simp only [Finset.mem_singleton]
      exact C.r_ne_targetOuter.symm
    have hsource : w.sourceOuter ∉ ({w.targetOuter, r} : Finset X) := by
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or]
      exact ⟨w.sourceOuter_ne_targetOuter, C.r_ne_sourceOuter.symm⟩
    rw [Finset.card_insert_of_notMem hsource,
      Finset.card_insert_of_notMem htarget]
    simpa using C.pattern.centerDegree.symm

/-- The degree-two source outer endpoint has exactly the center and `r` as
neighbors. -/
theorem neighborFinset_sourceOuter
    (C : OpenHighLowDiamondConfiguration G w r) :
    G.neighborFinset w.sourceOuter = {w.center, r} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G w.sourceOuter
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.sourceOuter w.center).2
        w.center_adj_sourceOuter.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.sourceOuter r).2
        C.rSourceOuter.symm
  · have hcenter : w.center ∉ ({r} : Finset X) := by
      simp only [Finset.mem_singleton]
      exact C.r_ne_center.symm
    rw [Finset.card_insert_of_notMem hcenter]
    simpa using C.pattern.sourceOuterDegree.symm

/-- The degree-two target outer endpoint has exactly the center and `r` as
neighbors. -/
theorem neighborFinset_targetOuter
    (C : OpenHighLowDiamondConfiguration G w r) :
    G.neighborFinset w.targetOuter = {w.center, r} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G w.targetOuter
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with hx | hx
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.targetOuter w.center).2
        w.center_adj_targetOuter.symm
    · subst x
      exact (SimpleGraph.mem_neighborFinset G w.targetOuter r).2
        C.rTargetOuter.symm
  · have hcenter : w.center ∉ ({r} : Finset X) := by
      simp only [Finset.mem_singleton]
      exact C.r_ne_center.symm
    rw [Finset.card_insert_of_notMem hcenter]
    simpa using C.pattern.targetOuterDegree.symm

/-- The degree-three common vertex has exactly the center and the two outer
endpoints as neighbors. -/
theorem neighborFinset_r
    (C : OpenHighLowDiamondConfiguration G w r) :
    G.neighborFinset r = {w.center, w.sourceOuter, w.targetOuter} := by
  apply neighborFinset_eq_of_subset_of_card_eq_degree G r
  · intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G r w.center).2 C.rCenter
    · exact (SimpleGraph.mem_neighborFinset G r w.sourceOuter).2
        C.rSourceOuter
    · exact (SimpleGraph.mem_neighborFinset G r w.targetOuter).2
        C.rTargetOuter
  · simp [C.rDegree, w.center_ne_sourceOuter, w.center_ne_targetOuter,
      w.sourceOuter_ne_targetOuter]

/-- The four displayed vertices. -/
def displayedVertices (_C : OpenHighLowDiamondConfiguration G w r) :
    Finset X :=
  {w.center, w.sourceOuter, w.targetOuter, r}

/-- All four displayed vertices are distinct, expressed as the exact
cardinality needed by the exhaustion argument. -/
@[simp]
theorem displayedVertices_card
    (C : OpenHighLowDiamondConfiguration G w r) :
    C.displayedVertices.card = 4 := by
  have htarget : w.targetOuter ∉ ({r} : Finset X) := by
    simp only [Finset.mem_singleton]
    exact C.r_ne_targetOuter.symm
  have hsource : w.sourceOuter ∉ ({w.targetOuter, r} : Finset X) := by
    simp only [Finset.mem_insert, Finset.mem_singleton, not_or]
    exact ⟨w.sourceOuter_ne_targetOuter, C.r_ne_sourceOuter.symm⟩
  have hcenter : w.center ∉
      ({w.sourceOuter, w.targetOuter, r} : Finset X) := by
    simp only [Finset.mem_insert, Finset.mem_singleton, not_or]
    exact ⟨w.center_ne_sourceOuter, w.center_ne_targetOuter,
      C.r_ne_center.symm⟩
  rw [displayedVertices, Finset.card_insert_of_notMem hcenter,
    Finset.card_insert_of_notMem hsource,
    Finset.card_insert_of_notMem htarget]
  simp

/-- In a connected graph, the displayed diamond configuration exhausts all
vertices. -/
theorem displayedVertices_eq_univ
    (C : OpenHighLowDiamondConfiguration G w r)
    (hconnected : G.Connected) :
    C.displayedVertices = Finset.univ := by
  apply connected_finset_eq_univ_of_adj_closed hconnected
  · exact ⟨w.center, by simp [displayedVertices]⟩
  · intro x y hx hxy
    simp only [displayedVertices, Finset.mem_insert,
      Finset.mem_singleton] at hx ⊢
    rcases hx with hx | hx | hx | hx
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G w.center y).2 hxy
      rw [C.neighborFinset_center] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G w.sourceOuter y).2 hxy
      rw [C.neighborFinset_sourceOuter] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G w.targetOuter y).2 hxy
      rw [C.neighborFinset_targetOuter] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inr (Or.inr rfl))
    · subst x
      have hy := (SimpleGraph.mem_neighborFinset G r y).2 hxy
      rw [C.neighborFinset_r] at hy
      simp only [Finset.mem_insert, Finset.mem_singleton] at hy
      rcases hy with rfl | rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))

/-- The exhausted configuration contains exactly four root vertices. -/
theorem card_eq_four
    (C : OpenHighLowDiamondConfiguration G w r)
    (hconnected : G.Connected) :
    Fintype.card X = 4 := by
  rw [← Finset.card_univ, ← C.displayedVertices_eq_univ hconnected]
  exact C.displayedVertices_card

/-- Exactly the center and `r` have degree three in the exhausted
configuration. -/
theorem degreeMultiplicity_three_eq_two
    (C : OpenHighLowDiamondConfiguration G w r)
    (hconnected : G.Connected) :
    degreeMultiplicity G 3 = 2 := by
  unfold degreeMultiplicity
  rw [← C.displayedVertices_eq_univ hconnected]
  rw [Finset.card_eq_two]
  refine ⟨w.center, r, C.r_ne_center.symm, ?_⟩
  ext x
  simp only [displayedVertices, Finset.mem_filter, Finset.mem_insert,
    Finset.mem_singleton]
  constructor
  · rintro ⟨hx, hdegree⟩
    rcases hx with hx | hx | hx | hx
    · exact Or.inl hx
    · subst x
      rw [C.pattern.sourceOuterDegree] at hdegree
      omega
    · subst x
      rw [C.pattern.targetOuterDegree] at hdegree
      omega
    · exact Or.inr hx
  · intro hx
    rcases hx with hx | hx
    · subst x
      exact ⟨Or.inl rfl, by simpa using C.pattern.centerDegree⟩
    · subst x
      exact ⟨Or.inr (Or.inr (Or.inr rfl)), C.rDegree⟩

/-- Exactly the two outer endpoints have degree two in the exhausted
configuration. -/
theorem degreeMultiplicity_two_eq_two
    (C : OpenHighLowDiamondConfiguration G w r)
    (hconnected : G.Connected) :
    degreeMultiplicity G 2 = 2 := by
  unfold degreeMultiplicity
  rw [← C.displayedVertices_eq_univ hconnected]
  rw [Finset.card_eq_two]
  refine ⟨w.sourceOuter, w.targetOuter,
    w.sourceOuter_ne_targetOuter, ?_⟩
  ext x
  simp only [displayedVertices, Finset.mem_filter, Finset.mem_insert,
    Finset.mem_singleton]
  constructor
  · rintro ⟨hx, hdegree⟩
    rcases hx with hx | hx | hx | hx
    · subst x
      rw [C.pattern.centerDegree] at hdegree
      omega
    · exact Or.inl hx
    · exact Or.inr hx
    · subst x
      rw [C.rDegree] at hdegree
      omega
  · intro hx
    rcases hx with hx | hx
    · subst x
      exact ⟨Or.inr (Or.inl rfl), C.pattern.sourceOuterDegree⟩
    · subst x
      exact ⟨Or.inr (Or.inr (Or.inl rfl)),
        C.pattern.targetOuterDegree⟩

/-- A connected root containing the displayed configuration is a diamond. -/
theorem iso_diamond
    (C : OpenHighLowDiamondConfiguration G w r)
    (hconnected : G.Connected) :
    Nonempty (G ≃g diamondGraph) :=
  iso_diamond_of_card_degreeMultiplicities G
    (C.card_eq_four hconnected)
    (C.degreeMultiplicity_three_eq_two hconnected)
    (C.degreeMultiplicity_two_eq_two hconnected)

end OpenHighLowDiamondConfiguration

/-- Direct form used by the mixed-wedge exclusion proof. -/
theorem OpenHighLowPattern.iso_diamond_of_commonDegreeThree
    {w : RootWedge G} (pattern : OpenHighLowPattern G w 2)
    (hconnected : G.Connected) (r : X)
    (hrDegree : G.degree r = 3)
    (hrCenter : G.Adj r w.center)
    (hrSourceOuter : G.Adj r w.sourceOuter)
    (hrTargetOuter : G.Adj r w.targetOuter) :
    Nonempty (G ≃g diamondGraph) := by
  let C : OpenHighLowDiamondConfiguration G w r :=
    { pattern := pattern
      rDegree := hrDegree
      rCenter := hrCenter
      rSourceOuter := hrSourceOuter
      rTargetOuter := hrTargetOuter }
  exact C.iso_diamond hconnected

end ILGProof.BackwardTransfer
