import ILGProof.Examples.ShrikhandeRookGraphs
import ILGProof.PairRefinement.FiniteRootEncoding
import ILGProof.PairRefinement.IsoInvariance

/-!
# Round-one Shrikhande-versus-rook separation infrastructure

This module reduces the intended line-graph separation certificate to a
bounded common-neighbor count on compact encoded line graphs and
kernel-checks the concrete finite counts needed by the final strict-gain
theorem.
-/

set_option autoImplicit false
set_option maxRecDepth 100000

namespace ILGProof.Examples

open ILGProof.PairRefinement
open scoped Sym2

/-- Computation-friendly line graph of the encoded Shrikhande edge set. -/
abbrev shrikhandeEncodedLineGraph :
    SimpleGraph {e : UpperEdge 16 // e ∈ upperEdgeSet shrikhandeGraph} :=
  encodedLineGraph (upperEdgeSet shrikhandeGraph)

/-- Computation-friendly line graph of the encoded rook edge set. -/
abbrev rook4x4EncodedLineGraph :
    SimpleGraph {e : UpperEdge 16 // e ∈ upperEdgeSet rook4x4Graph} :=
  encodedLineGraph (upperEdgeSet rook4x4Graph)

instance shrikhandeLineGraphAdjDecidable :
    DecidableRel shrikhandeGraph.lineGraph.Adj := by
  intro edge other
  rw [SimpleGraph.lineGraph_adj_iff_exists]
  infer_instance

instance rook4x4LineGraphAdjDecidable :
    DecidableRel rook4x4Graph.lineGraph.Adj := by
  intro edge other
  rw [SimpleGraph.lineGraph_adj_iff_exists]
  infer_instance

/-- The decoded upper-edge presentation is canonically isomorphic to the
original graph. -/
noncomputable def decodedUpperEdgeSetIso
    {n : Nat} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj] :
    graphOfUpperEdgeSet (upperEdgeSet G) ≃g G where
  toEquiv := Equiv.refl _
  map_rel_iff' := by
    intro x y
    rw [graphOfUpperEdgeSet_upperEdgeSet]
    rfl

/-- The compact Shrikhande encoding is isomorphic to the actual Mathlib line
graph used in the theorem statement. -/
noncomputable def shrikhandeEncodedLineGraphIso :
    shrikhandeEncodedLineGraph ≃g shrikhandeGraph.lineGraph :=
  (encodedLineGraphIso (upperEdgeSet shrikhandeGraph)).trans
    (decodedUpperEdgeSetIso shrikhandeGraph).lineGraph

/-- The compact rook encoding is isomorphic to the actual Mathlib line graph
used in the theorem statement. -/
noncomputable def rook4x4EncodedLineGraphIso :
    rook4x4EncodedLineGraph ≃g rook4x4Graph.lineGraph :=
  (encodedLineGraphIso (upperEdgeSet rook4x4Graph)).trans
    (decodedUpperEdgeSetIso rook4x4Graph).lineGraph

/-! ## Efficient indexed line graphs -/

/-- Whether two displayed two-endpoint edges meet. -/
def indexedEdgesMeet {I X : Type*}
    (left right : I → X) (e f : I) : Prop :=
  left e = left f ∨ left e = right f ∨
    right e = left f ∨ right e = right f

/-- A line graph on an explicit, duplicate-free index of root edges. -/
def indexedLineGraph {I X : Type*}
    (left right : I → X) : SimpleGraph I where
  Adj e f := e ≠ f ∧ indexedEdgesMeet left right e f
  symm.symm e f h := by
    refine ⟨h.1.symm, ?_⟩
    rcases h.2 with h | h | h | h
    · exact Or.inl h.symm
    · exact Or.inr <| Or.inr <| Or.inl h.symm
    · exact Or.inr <| Or.inl h.symm
    · exact Or.inr <| Or.inr <| Or.inr h.symm
  loopless.irrefl e h := h.1 rfl

instance indexedLineGraphAdjDecidable
    {I X : Type*} [DecidableEq I] [DecidableEq X]
    (left right : I → X) :
    DecidableRel (indexedLineGraph left right).Adj := by
  intro e f
  change Decidable (e ≠ f ∧ indexedEdgesMeet left right e f)
  unfold indexedEdgesMeet
  infer_instance

/-- The actual root edge represented by one explicit edge index. -/
def indexedEdge {I X : Type*} (G : SimpleGraph X)
    (left right : I → X) (hadj : ∀ e, G.Adj (left e) (right e))
    (e : I) : G.edgeSet :=
  ⟨s(left e, right e), hadj e⟩

/-- A bijective explicit edge index identifies its efficient line graph with
the actual Mathlib line graph. -/
noncomputable def indexedLineGraphIso
    {I X : Type*} [DecidableEq I]
    (G : SimpleGraph X) (left right : I → X)
    (hadj : ∀ e, G.Adj (left e) (right e))
    (hbij : Function.Bijective (indexedEdge G left right hadj)) :
    indexedLineGraph left right ≃g G.lineGraph where
  toEquiv := Equiv.ofBijective (indexedEdge G left right hadj) hbij
  map_rel_iff' := by
    intro e f
    simp only [SimpleGraph.lineGraph_adj_iff_exists, Equiv.coe_ofBijective,
      indexedEdge, indexedLineGraph]
    constructor
    · rintro ⟨hne, v, hvE, hvF⟩
      refine ⟨?_, ?_⟩
      · exact fun hef ↦ hne <| congrArg (indexedEdge G left right hadj) hef
      · simp only [Sym2.mem_iff] at hvE hvF
        rcases hvE with (rfl | rfl) <;> rcases hvF with (h | h)
        · exact Or.inl h
        · exact Or.inr <| Or.inl h
        · exact Or.inr <| Or.inr <| Or.inl h
        · exact Or.inr <| Or.inr <| Or.inr h
    · rintro ⟨hne, hmeet⟩
      refine ⟨fun hef ↦ hne <| hbij.1 hef, ?_⟩
      rcases hmeet with h | h | h | h
      · exact ⟨left e, by simp, by simp [h]⟩
      · exact ⟨left e, by simp, by simp [h]⟩
      · exact ⟨right e, by simp, by simp [h]⟩
      · exact ⟨right e, by simp, by simp [h]⟩

/-- Encode a pair of coordinates as the row-major vertex of `Fin 16`. -/
def gridVertex (row column : Fin 4) : Fin 16 :=
  ⟨row.val * 4 + column.val, by omega⟩

/-- Shift a row-major grid vertex modulo four in each coordinate. -/
def shiftedGridVertex (v : Fin 16) (deltaRow deltaColumn : Nat) : Fin 16 :=
  gridVertex
    ⟨(gridRow v + deltaRow) % 4, Nat.mod_lt _ (by omega)⟩
    ⟨(gridColumn v + deltaColumn) % 4, Nat.mod_lt _ (by omega)⟩

/-- A duplicate-free index of the 48 Shrikhande edges. -/
abbrev ShrikhandeLineIndex := Fin 16 × Fin 3

def shrikhandeIndexedLeft (e : ShrikhandeLineIndex) : Fin 16 := e.1

def shrikhandeIndexedRight (e : ShrikhandeLineIndex) : Fin 16 :=
  if e.2 = 0 then shiftedGridVertex e.1 1 0
  else if e.2 = 1 then shiftedGridVertex e.1 0 1
  else shiftedGridVertex e.1 1 1

theorem shrikhandeIndexedEdge_adj : ∀ e,
    shrikhandeGraph.Adj (shrikhandeIndexedLeft e)
      (shrikhandeIndexedRight e) := by
  decide +kernel

set_option maxHeartbeats 2000000 in
-- Splitting by the first edge keeps every finite injectivity check small.
theorem shrikhandeIndexedEdge_injective : Function.Injective
    (indexedEdge shrikhandeGraph shrikhandeIndexedLeft
      shrikhandeIndexedRight shrikhandeIndexedEdge_adj) := by
  rintro ⟨vertex, generator⟩
  fin_cases vertex <;> fin_cases generator <;> decide +kernel

theorem shrikhandeIndexedEdge_bijective : Function.Bijective
    (indexedEdge shrikhandeGraph shrikhandeIndexedLeft
      shrikhandeIndexedRight shrikhandeIndexedEdge_adj) := by
  apply (Fintype.bijective_iff_injective_and_card _).2
  refine ⟨shrikhandeIndexedEdge_injective, ?_⟩
  rw [shrikhande_rook_edge_counts.1]
  decide +kernel

/-- Efficient explicit presentation of the Shrikhande line graph. -/
abbrev shrikhandeIndexedLineGraph : SimpleGraph ShrikhandeLineIndex :=
  indexedLineGraph shrikhandeIndexedLeft shrikhandeIndexedRight

noncomputable def shrikhandeIndexedLineGraphIso :
    shrikhandeIndexedLineGraph ≃g shrikhandeGraph.lineGraph :=
  indexedLineGraphIso shrikhandeGraph shrikhandeIndexedLeft
    shrikhandeIndexedRight shrikhandeIndexedEdge_adj
    shrikhandeIndexedEdge_bijective

/-- A duplicate-free index of the 48 rook-graph edges: a direction, a fixed
coordinate, and an increasing pair in the other coordinate. -/
abbrev Rook4x4LineIndex := Bool × Fin 4 × UpperEdge 4

def rook4x4IndexedLeft (e : Rook4x4LineIndex) : Fin 16 :=
  match e.1 with
  | false => gridVertex e.2.1 e.2.2.1.1
  | true => gridVertex e.2.2.1.1 e.2.1

def rook4x4IndexedRight (e : Rook4x4LineIndex) : Fin 16 :=
  match e.1 with
  | false => gridVertex e.2.1 e.2.2.1.2
  | true => gridVertex e.2.2.1.2 e.2.1

theorem rook4x4IndexedEdge_adj : ∀ e,
    rook4x4Graph.Adj (rook4x4IndexedLeft e)
      (rook4x4IndexedRight e) := by
  decide +kernel

set_option maxHeartbeats 2000000 in
-- Splitting by the first edge keeps every finite injectivity check small.
theorem rook4x4IndexedEdge_injective : Function.Injective
    (indexedEdge rook4x4Graph rook4x4IndexedLeft
      rook4x4IndexedRight rook4x4IndexedEdge_adj) := by
  rintro ⟨direction, fixed, pair⟩
  fin_cases direction <;> fin_cases fixed <;> fin_cases pair <;>
    decide +kernel

theorem rook4x4IndexedEdge_bijective : Function.Bijective
    (indexedEdge rook4x4Graph rook4x4IndexedLeft
      rook4x4IndexedRight rook4x4IndexedEdge_adj) := by
  apply (Fintype.bijective_iff_injective_and_card _).2
  refine ⟨rook4x4IndexedEdge_injective, ?_⟩
  rw [shrikhande_rook_edge_counts.2]
  decide +kernel

/-- Efficient explicit presentation of the rook line graph. -/
abbrev rook4x4IndexedLineGraph : SimpleGraph Rook4x4LineIndex :=
  indexedLineGraph rook4x4IndexedLeft rook4x4IndexedRight

noncomputable def rook4x4IndexedLineGraphIso :
    rook4x4IndexedLineGraph ≃g rook4x4Graph.lineGraph :=
  indexedLineGraphIso rook4x4Graph rook4x4IndexedLeft
    rook4x4IndexedRight rook4x4IndexedEdge_adj
    rook4x4IndexedEdge_bijective

/-- A round-one exact color is the separating kind when it starts from a
nonadjacent pair and its replacement multiset contains four
`(adjacent,adjacent)` tokens, equivalently four common neighbors. -/
def RoundOneFourCommonNonadjacent
    (color : IteratedExactColor GraphInitialColor 1) : Prop :=
  color.1 = .distinctNonadjacent ∧
    color.2.count (.adjacent, .adjacent) = 4

instance roundOneFourCommonNonadjacentDecidable
    (color : IteratedExactColor GraphInitialColor 1) :
    Decidable (RoundOneFourCommonNonadjacent color) := by
  unfold RoundOneFourCommonNonadjacent
  infer_instance

/-- For graph initial colors, the multiplicity of the
`(adjacent, adjacent)` replacement token is exactly the number of common
neighbors. -/
theorem adjacentAdjacentTokenCount_eq_commonNeighborCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (x y : X) :
    (replacementTokenMultiset (decidableGraphInitialColor G) x y).count
        (.adjacent, .adjacent) = commonNeighborCount G x y := by
  rw [replacementTokenMultiset_count]
  unfold tokenMultiplicity commonNeighborCount
  apply congrArg Finset.card
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    decidableGraphInitialColor_eq_adjacent_iff, Finset.mem_inter,
    SimpleGraph.mem_neighborFinset]
  constructor
  · rintro ⟨hzy, hxz⟩
    exact ⟨hxz, hzy.symm⟩
  · rintro ⟨hxz, hyz⟩
    exact ⟨hyz.symm, hxz⟩

/-- The separating exact round-one property is precisely distinct
nonadjacency together with four common neighbors. -/
theorem roundOneFourCommonNonadjacent_iff
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (x y : X) :
    RoundOneFourCommonNonadjacent
        (iteratedExactRefinement (decidableGraphInitialColor G) 1 x y) ↔
      decidableGraphInitialColor G x y = .distinctNonadjacent ∧
        commonNeighborCount G x y = 4 := by
  unfold RoundOneFourCommonNonadjacent
  change
    (decidableGraphInitialColor G x y = .distinctNonadjacent ∧
      (replacementTokenMultiset
        (decidableGraphInitialColor G) x y).count
          (.adjacent, .adjacent) = 4) ↔ _
  rw [adjacentAdjacentTokenCount_eq_commonNeighborCount]

/-- A direct, small certificate count for the same graph property. -/
def fourCommonNonadjacentPairCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] : Nat :=
  ((Finset.univ : Finset (X × X)).filter fun p ↦
    decidableGraphInitialColor G p.1 p.2 = .distinctNonadjacent ∧
      commonNeighborCount G p.1 p.2 = 4).card

/-- One first-coordinate row of `fourCommonNonadjacentPairCount`.  Keeping
the bounded kernel certificates row-wise avoids constructing one large
reduction term. -/
def fourCommonNonadjacentRowCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (x : X) : Nat :=
  ((Finset.univ : Finset X).filter fun y ↦
    decidableGraphInitialColor G x y = .distinctNonadjacent ∧
      commonNeighborCount G x y = 4).card

/-- The complete ordered-pair count is the sum of its first-coordinate row
counts. -/
theorem fourCommonNonadjacentPairCount_eq_sum_rows
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] :
    fourCommonNonadjacentPairCount G =
      ∑ x, fourCommonNonadjacentRowCount G x := by
  classical
  simp only [fourCommonNonadjacentPairCount,
    fourCommonNonadjacentRowCount, Finset.card_eq_sum_ones,
    Finset.sum_filter, ← Finset.univ_product_univ, Finset.sum_product]

/-- Number of ordered pairs carrying the separating round-one property. -/
def roundOneFourCommonNonadjacentCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] : Nat :=
  pairColorPropertyCount
    (iteratedExactRefinement (decidableGraphInitialColor G) 1)
    RoundOneFourCommonNonadjacent

/-- The exact-color count reduces to the direct common-neighbor count. -/
theorem roundOneFourCommonNonadjacentCount_eq_direct
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] :
    roundOneFourCommonNonadjacentCount G =
      fourCommonNonadjacentPairCount G := by
  unfold roundOneFourCommonNonadjacentCount pairColorPropertyCount
  unfold fourCommonNonadjacentPairCount
  apply congrArg Finset.card
  ext p
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact roundOneFourCommonNonadjacent_iff G p.1 p.2

/-- The separating round-one count is invariant under graph isomorphism. -/
theorem roundOneFourCommonNonadjacentCount_eq_of_iso
    {X Y : Type*} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (e : G ≃g H) :
    roundOneFourCommonNonadjacentCount G =
      roundOneFourCommonNonadjacentCount H := by
  have hequiv := exactGraphPairRefinementEquivalent_of_iso e
  change PairFWLEquivalent (graphInitialColor G)
    (graphInitialColor H) at hequiv
  rw [← decidableGraphInitialColor_eq_graphInitialColor G,
    ← decidableGraphInitialColor_eq_graphInitialColor H] at hequiv
  have hhist := pairColorHistogram_eq_of_pairFWLEquivalent hequiv 1
  unfold roundOneFourCommonNonadjacentCount
  rw [pairColorPropertyCount_eq_histogram_filter_card,
    pairColorPropertyCount_eq_histogram_filter_card]
  exact congrArg
    (fun colors ↦ (colors.filter RoundOneFourCommonNonadjacent).card) hhist

/- Fast kernel certificate for the Shrikhande line count. -/
set_option maxHeartbeats 2000000 in
-- Each finite row needs more than the default reduction heartbeat allowance.
theorem shrikhandeIndexedLine_fourCommonNonadjacent_row : ∀ edge,
    fourCommonNonadjacentRowCount shrikhandeIndexedLineGraph edge = 0 := by
  rintro ⟨vertex, generator⟩
  fin_cases vertex <;> fin_cases generator <;> decide +kernel

theorem shrikhandeIndexedLine_fourCommonNonadjacent_count :
    fourCommonNonadjacentPairCount shrikhandeIndexedLineGraph = 0 := by
  rw [fourCommonNonadjacentPairCount_eq_sum_rows]
  simp [shrikhandeIndexedLine_fourCommonNonadjacent_row]

/- Fast kernel certificate for the rook line count. -/
set_option maxHeartbeats 2000000 in
-- Each finite row needs more than the default reduction heartbeat allowance.
theorem rook4x4IndexedLine_fourCommonNonadjacent_row : ∀ edge,
    fourCommonNonadjacentRowCount rook4x4IndexedLineGraph edge = 1 := by
  rintro ⟨direction, fixed, pair⟩
  fin_cases direction <;> fin_cases fixed <;> fin_cases pair <;>
    decide +kernel

theorem rook4x4IndexedLine_fourCommonNonadjacent_count :
    fourCommonNonadjacentPairCount rook4x4IndexedLineGraph = 48 := by
  rw [fourCommonNonadjacentPairCount_eq_sum_rows]
  simp_rw [rook4x4IndexedLine_fourCommonNonadjacent_row]
  decide +kernel

/-- No ordered nonadjacent pair in the compact Shrikhande line graph has
four common line neighbors. -/
theorem shrikhandeEncodedLine_fourCommonNonadjacent_count :
    fourCommonNonadjacentPairCount shrikhandeEncodedLineGraph = 0 := by
  calc
    fourCommonNonadjacentPairCount shrikhandeEncodedLineGraph =
        roundOneFourCommonNonadjacentCount shrikhandeEncodedLineGraph :=
      (roundOneFourCommonNonadjacentCount_eq_direct _).symm
    _ = roundOneFourCommonNonadjacentCount shrikhandeGraph.lineGraph :=
      roundOneFourCommonNonadjacentCount_eq_of_iso
        shrikhandeEncodedLineGraphIso
    _ = roundOneFourCommonNonadjacentCount shrikhandeIndexedLineGraph :=
      (roundOneFourCommonNonadjacentCount_eq_of_iso
        shrikhandeIndexedLineGraphIso).symm
    _ = fourCommonNonadjacentPairCount shrikhandeIndexedLineGraph :=
      roundOneFourCommonNonadjacentCount_eq_direct _
    _ = 0 := shrikhandeIndexedLine_fourCommonNonadjacent_count

/-- Exactly 48 ordered nonadjacent pairs in the compact rook line graph have
four common line neighbors. -/
theorem rook4x4EncodedLine_fourCommonNonadjacent_count :
    fourCommonNonadjacentPairCount rook4x4EncodedLineGraph = 48 := by
  calc
    fourCommonNonadjacentPairCount rook4x4EncodedLineGraph =
        roundOneFourCommonNonadjacentCount rook4x4EncodedLineGraph :=
      (roundOneFourCommonNonadjacentCount_eq_direct _).symm
    _ = roundOneFourCommonNonadjacentCount rook4x4Graph.lineGraph :=
      roundOneFourCommonNonadjacentCount_eq_of_iso rook4x4EncodedLineGraphIso
    _ = roundOneFourCommonNonadjacentCount rook4x4IndexedLineGraph :=
      (roundOneFourCommonNonadjacentCount_eq_of_iso
        rook4x4IndexedLineGraphIso).symm
    _ = fourCommonNonadjacentPairCount rook4x4IndexedLineGraph :=
      roundOneFourCommonNonadjacentCount_eq_direct _
    _ = 48 := rook4x4IndexedLine_fourCommonNonadjacent_count

/-- Exact pair refinement separates the compact encoded line graphs in the
first round. -/
theorem shrikhande_rook_encoded_line_pair_not_equivalent :
    ¬ExactGraphPairRefinementEquivalent
      shrikhandeEncodedLineGraph rook4x4EncodedLineGraph := by
  intro h
  change PairFWLEquivalent
    (graphInitialColor shrikhandeEncodedLineGraph)
    (graphInitialColor rook4x4EncodedLineGraph) at h
  rw [← decidableGraphInitialColor_eq_graphInitialColor
      shrikhandeEncodedLineGraph,
    ← decidableGraphInitialColor_eq_graphInitialColor
      rook4x4EncodedLineGraph] at h
  have hhist := pairColorHistogram_eq_of_pairFWLEquivalent h 1
  have hcount := congrArg
    (fun colors ↦ (colors.filter RoundOneFourCommonNonadjacent).card) hhist
  rw [← pairColorPropertyCount_eq_histogram_filter_card,
    ← pairColorPropertyCount_eq_histogram_filter_card] at hcount
  change roundOneFourCommonNonadjacentCount shrikhandeEncodedLineGraph =
      roundOneFourCommonNonadjacentCount rook4x4EncodedLineGraph at hcount
  rw [roundOneFourCommonNonadjacentCount_eq_direct,
    roundOneFourCommonNonadjacentCount_eq_direct,
    shrikhandeEncodedLine_fourCommonNonadjacent_count,
    rook4x4EncodedLine_fourCommonNonadjacent_count] at hcount
  omega

/-- Exact pair refinement therefore separates the two actual Mathlib line
graphs. -/
theorem shrikhande_rook_line_pair_not_equivalent :
    ¬ExactGraphPairRefinementEquivalent
      shrikhandeGraph.lineGraph rook4x4Graph.lineGraph := by
  intro hactual
  have hshr := exactGraphPairRefinementEquivalent_of_iso
    shrikhandeEncodedLineGraphIso
  have hrook := exactGraphPairRefinementEquivalent_of_iso
    rook4x4EncodedLineGraphIso
  exact shrikhande_rook_encoded_line_pair_not_equivalent
    (hshr.trans (hactual.trans hrook.symm))

/-- The concrete strict-gain witness: the Whitney-general strongly regular
roots are exactly pair/2-FWL equivalent, but their line graphs are not. -/
theorem shrikhande_rook_pair_refinement_strict_gain :
    WhitneyGeneral shrikhandeGraph ∧
    WhitneyGeneral rook4x4Graph ∧
    shrikhandeGraph.IsSRGWith 16 6 2 2 ∧
    rook4x4Graph.IsSRGWith 16 6 2 2 ∧
    Fintype.card shrikhandeGraph.edgeSet = 48 ∧
    Fintype.card rook4x4Graph.edgeSet = 48 ∧
    ExactGraphPairRefinementEquivalent shrikhandeGraph rook4x4Graph ∧
    ¬ExactGraphPairRefinementEquivalent
      shrikhandeGraph.lineGraph rook4x4Graph.lineGraph := by
  exact ⟨shrikhande_whitneyGeneral, rook4x4_whitneyGeneral,
    shrikhande_isSRG, rook4x4_isSRG,
    shrikhande_rook_edge_counts.1, shrikhande_rook_edge_counts.2,
    shrikhande_rook_root_pair_equivalent,
    shrikhande_rook_line_pair_not_equivalent⟩

end ILGProof.Examples
