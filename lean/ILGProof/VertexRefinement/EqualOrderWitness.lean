import ILGProof.VertexRefinement.EquitableCells
import ILGProof.VertexRefinement.IsoInvariance
import ILGProof.PairRefinement.FiniteRootEncoding

/-!
# The equal-order first-order witness

This file kernel-checks the eight-vertex witness from the paper.  The roots
are the graph6 graphs `G?`Drg` and `G?`vF?`, encoded here by their displayed
increasing endpoint pairs.  Exact ordinary `1`-WL separates the roots after
one round.  Their line graphs are represented canonically on the ten encoded
root edges; a three-cell equitable certificate proves equality of their exact
`1`-WL histograms at every round.
-/

set_option autoImplicit false
set_option maxRecDepth 100000

namespace ILGProof.VertexRefinement

open ILGProof.PairRefinement

/-- Test whether an encoded edge has the displayed numerical endpoints. -/
def hasEndpoints {n : Nat} (e : UpperEdge n) (a b : Nat) : Prop :=
  e.1.1.val = a ∧ e.1.2.val = b

instance hasEndpointsDecidable {n : Nat} (e : UpperEdge n) (a b : Nat) :
    Decidable (hasEndpoints e a b) := by
  unfold hasEndpoints
  infer_instance

/-- The ten edges of the graph6 root `G?`Drg`. -/
def equalOrderGEdges : Finset (UpperEdge 8) :=
  Finset.univ.filter fun e =>
    hasEndpoints e 0 4 ∨ hasEndpoints e 0 6 ∨ hasEndpoints e 4 6 ∨
    hasEndpoints e 2 6 ∨ hasEndpoints e 3 6 ∨ hasEndpoints e 2 7 ∨
    hasEndpoints e 3 7 ∨ hasEndpoints e 1 7 ∨ hasEndpoints e 5 7 ∨
    hasEndpoints e 1 5

/-- The ten edges of the graph6 root `G?`vF?`. -/
def equalOrderHEdges : Finset (UpperEdge 8) :=
  Finset.univ.filter fun e =>
    hasEndpoints e 0 4 ∨ hasEndpoints e 0 6 ∨ hasEndpoints e 0 7 ∨
    hasEndpoints e 1 5 ∨ hasEndpoints e 1 6 ∨ hasEndpoints e 1 7 ∨
    hasEndpoints e 2 5 ∨ hasEndpoints e 2 6 ∨ hasEndpoints e 2 7 ∨
    hasEndpoints e 3 5

/-- The left root of the equal-order witness. -/
abbrev equalOrderG : SimpleGraph (Fin 8) :=
  graphOfUpperEdgeSet equalOrderGEdges

/-- The right root of the equal-order witness. -/
abbrev equalOrderH : SimpleGraph (Fin 8) :=
  graphOfUpperEdgeSet equalOrderHEdges

/-- Exact root `1`-WL separates the witness in its first refinement round. -/
theorem equalOrderRoots_not_equivalentAt_one :
    ¬GraphEquivalentAt equalOrderG equalOrderH 1 := by
  unfold GraphEquivalentAt EquivalentAt SameColorHistogram
  decide +kernel

/-- Consequently the two roots are not ordinary `1`-WL equivalent. -/
theorem equalOrderRoots_not_oneWLEquivalent :
    ¬GraphOneWLEquivalent equalOrderG equalOrderH := by
  intro h
  exact equalOrderRoots_not_equivalentAt_one (h 1)

/-- Canonical edge-set representation of the left line graph. -/
abbrev equalOrderLineG := encodedLineGraph equalOrderGEdges

/-- Canonical edge-set representation of the right line graph. -/
abbrev equalOrderLineH := encodedLineGraph equalOrderHEdges

/-- The three stable cells `A,B,C` in the left line graph. -/
def equalOrderLineGCell
    (e : {e : UpperEdge 8 // e ∈ equalOrderGEdges}) : Fin 3 :=
  if hasEndpoints e.1 0 4 ∨ hasEndpoints e.1 1 5 then 0
  else if hasEndpoints e.1 0 6 ∨ hasEndpoints e.1 4 6 ∨
      hasEndpoints e.1 1 7 ∨ hasEndpoints e.1 5 7 then 1
  else 2

/-- The corresponding three stable cells `A,B,C` in the right line graph. -/
def equalOrderLineHCell
    (e : {e : UpperEdge 8 // e ∈ equalOrderHEdges}) : Fin 3 :=
  if hasEndpoints e.1 0 4 ∨ hasEndpoints e.1 3 5 then 0
  else if hasEndpoints e.1 0 6 ∨ hasEndpoints e.1 0 7 ∨
      hasEndpoints e.1 1 5 ∨ hasEndpoints e.1 2 5 then 1
  else 2

/-- Every one of the three named cells occurs on the left. -/
theorem equalOrderLineGCell_surjective :
    Function.Surjective equalOrderLineGCell := by
  decide +kernel

/-- Every one of the three named cells occurs on the right. -/
theorem equalOrderLineHCell_surjective :
    Function.Surjective equalOrderLineHCell := by
  decide +kernel

/-- The cell sizes agree: `|A|=2`, `|B|=4`, and `|C|=4`. -/
theorem equalOrderLine_cell_histograms :
    SameColorHistogram equalOrderLineGCell equalOrderLineHCell := by
  unfold SameColorHistogram
  decide +kernel

/-- The left line-graph cells have the displayed sizes
`|A|=2`, `|B|=4`, and `|C|=4`. -/
theorem equalOrderLineG_cell_sizes :
    colorMultiplicity equalOrderLineGCell 0 = 2 ∧
    colorMultiplicity equalOrderLineGCell 1 = 4 ∧
    colorMultiplicity equalOrderLineGCell 2 = 4 := by
  decide +kernel

/-- The right line-graph cells have the displayed sizes
`|A|=2`, `|B|=4`, and `|C|=4`. -/
theorem equalOrderLineH_cell_sizes :
    colorMultiplicity equalOrderLineHCell 0 = 2 ∧
    colorMultiplicity equalOrderLineHCell 1 = 4 ∧
    colorMultiplicity equalOrderLineHCell 2 = 4 := by
  decide +kernel

/-- Neighbor counts into the three cells, ordered as `(A,B,C)`. -/
def threeCellNeighborProfile
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (cell : X → Fin 3) (x : X) : Nat × Nat × Nat :=
  (neighborColorMultiplicity G cell 0 x,
    neighborColorMultiplicity G cell 1 x,
    neighborColorMultiplicity G cell 2 x)

/-- The literal left line-graph quotient is
`A:(0,2,0)`, `B:(1,1,2)`, `C:(0,2,2)`. -/
theorem equalOrderLineG_literal_quotient :
    (∀ x, equalOrderLineGCell x = 0 →
      threeCellNeighborProfile equalOrderLineG equalOrderLineGCell x =
        (0, 2, 0)) ∧
    (∀ x, equalOrderLineGCell x = 1 →
      threeCellNeighborProfile equalOrderLineG equalOrderLineGCell x =
        (1, 1, 2)) ∧
    (∀ x, equalOrderLineGCell x = 2 →
      threeCellNeighborProfile equalOrderLineG equalOrderLineGCell x =
        (0, 2, 2)) := by
  decide +kernel

/-- The literal right line-graph quotient is
`A:(0,2,0)`, `B:(1,1,2)`, `C:(0,2,2)`. -/
theorem equalOrderLineH_literal_quotient :
    (∀ x, equalOrderLineHCell x = 0 →
      threeCellNeighborProfile equalOrderLineH equalOrderLineHCell x =
        (0, 2, 0)) ∧
    (∀ x, equalOrderLineHCell x = 1 →
      threeCellNeighborProfile equalOrderLineH equalOrderLineHCell x =
        (1, 1, 2)) ∧
    (∀ x, equalOrderLineHCell x = 2 →
      threeCellNeighborProfile equalOrderLineH equalOrderLineHCell x =
        (0, 2, 2)) := by
  decide +kernel

/-- The two cell systems have the same neighbor-cell profiles.  This finite
certificate is the paper's common quotient
`A:(0,2,0)`, `B:(1,1,2)`, `C:(0,2,2)`. -/
theorem equalOrderLine_neighbor_cell_profiles :
    forall x y, equalOrderLineGCell x = equalOrderLineHCell y ->
      neighborColorMultiset equalOrderLineG equalOrderLineGCell x =
        neighborColorMultiset equalOrderLineH equalOrderLineHCell y := by
  decide +kernel

/-- The two encoded line graphs are ordinary exact `1`-WL equivalent at
every finite round. -/
theorem equalOrderLines_oneWLEquivalent :
    GraphOneWLEquivalent equalOrderLineG equalOrderLineH := by
  apply oneWLEquivalent_of_matched_equitable_cells
    equalOrderLineG equalOrderLineH
    equalOrderLineGCell equalOrderLineHCell
    equalOrderLineGCell_surjective equalOrderLineHCell_surjective
    equalOrderLine_cell_histograms equalOrderLine_neighbor_cell_profiles
    (uniformInitialColor _) (uniformInitialColor _)
  intro x y hcell
  rfl

/-- The paper's actual Mathlib line graphs, rather than only their encoded
edge-set representatives, are ordinary exact `1`-WL equivalent. -/
theorem equalOrderActualLines_oneWLEquivalent :
    GraphOneWLEquivalent equalOrderG.lineGraph equalOrderH.lineGraph := by
  have hG : GraphOneWLEquivalent equalOrderLineG equalOrderG.lineGraph :=
    graphOneWLEquivalent_of_iso (encodedLineGraphIso equalOrderGEdges)
  have hH : GraphOneWLEquivalent equalOrderLineH equalOrderH.lineGraph :=
    graphOneWLEquivalent_of_iso (encodedLineGraphIso equalOrderHEdges)
  exact hG.symm.trans (equalOrderLines_oneWLEquivalent.trans hH)

/-- Both roots have exactly eight vertices. -/
theorem equalOrder_root_orders :
    Fintype.card (Fin 8) = 8 ∧ Fintype.card (Fin 8) = 8 := by
  decide +kernel

/-- Both roots have exactly ten encoded edges. -/
theorem equalOrder_root_sizes :
    equalOrderGEdges.card = 10 ∧ equalOrderHEdges.card = 10 := by
  decide +kernel

/-- Both actual root edge types have cardinality ten. -/
theorem equalOrder_actual_root_sizes :
    Fintype.card equalOrderG.edgeSet = 10 ∧
      Fintype.card equalOrderH.edgeSet = 10 := by
  constructor
  · rw [card_edgeSet_graphOfUpperEdgeSet]
    exact equalOrder_root_sizes.1
  · rw [card_edgeSet_graphOfUpperEdgeSet]
    exact equalOrder_root_sizes.2

/-- The left eight-vertex witness root is Whitney-general. -/
theorem equalOrderG_whitneyGeneral : WhitneyGeneral equalOrderG := by
  refine ⟨by decide +kernel, ?_, ?_⟩
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard

/-- The right eight-vertex witness root is Whitney-general. -/
theorem equalOrderH_whitneyGeneral : WhitneyGeneral equalOrderH := by
  refine ⟨by decide +kernel, ?_, ?_⟩
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard

/-- Headline formal statement of the paper's equal-order first-order backward
failure: the roots are Whitney-general, each has eight vertices and ten edges,
their actual line graphs are `1`-WL equivalent, and the roots are not. -/
theorem equalOrder_first_order_backward_failure :
    WhitneyGeneral equalOrderG ∧
    WhitneyGeneral equalOrderH ∧
    Fintype.card (Fin 8) = 8 ∧
    Fintype.card equalOrderG.edgeSet = 10 ∧
    Fintype.card equalOrderH.edgeSet = 10 ∧
    GraphOneWLEquivalent equalOrderG.lineGraph equalOrderH.lineGraph ∧
    ¬GraphOneWLEquivalent equalOrderG equalOrderH := by
  exact ⟨equalOrderG_whitneyGeneral, equalOrderH_whitneyGeneral,
    by decide +kernel, equalOrder_actual_root_sizes.1,
    equalOrder_actual_root_sizes.2, equalOrderActualLines_oneWLEquivalent,
    equalOrderRoots_not_oneWLEquivalent⟩

end ILGProof.VertexRefinement
