import ILGProof.PairRefinement.GraphInvariants
import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Line-graph invariants visible to exact pair refinement

This file specializes the graph-order and degree-multiplicity consequences of
exact pair refinement to line graphs.  In particular, equivalence of the two
line graphs preserves the number of root edges and the multiplicity of every
line-graph degree.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}

/-- Adjacency in a finite line graph is decidable from its two finite endpoint
sets.  Mathlib deliberately leaves this instance out of the bare definition
of `SimpleGraph.lineGraph`; the explicit instance lets the numerical degree
invariants below compute as well as elaborate. -/
instance lineGraphAdjDecidable
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (G : SimpleGraph Z) [DecidableRel G.Adj] :
    DecidableRel G.lineGraph.Adj := by
  intro e₁ e₂
  let p := e₁ ≠ e₂ ∧
    ∃ z, z ∈ (e₁ : Sym2 Z) ∧ z ∈ (e₂ : Sym2 Z)
  haveI : Decidable p := inferInstance
  exact decidable_of_iff p (SimpleGraph.lineGraph_adj_iff_exists (G := G))

/-- Exact pair-refinement equivalence of the line graphs preserves the number
of root edges. -/
theorem card_edgeSet_eq_of_exactLineGraphPairRefinementEquivalent
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hWL : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph) :
    Fintype.card G.edgeSet = Fintype.card H.edgeSet :=
  card_eq_of_exactGraphPairRefinementEquivalent G.lineGraph H.lineGraph hWL

/-- Exact pair-refinement equivalence of the line graphs preserves the number
of root edges whose line-graph degree is `d`. -/
theorem lineDegreeMultiplicity_eq_of_exactLineGraphPairRefinementEquivalent
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hWL : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (d : Nat) :
    degreeMultiplicity G.lineGraph d = degreeMultiplicity H.lineGraph d :=
  degreeMultiplicity_eq_of_exactGraphPairRefinementEquivalent
    G.lineGraph H.lineGraph hWL d

end ILGProof.PairRefinement
