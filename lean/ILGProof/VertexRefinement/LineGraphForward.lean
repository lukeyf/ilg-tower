import ILGProof.VertexRefinement.LineGraphCells

/-!
# Ordinary exact `1`-WL transfers from roots to line graphs

This file packages the stable equitable-cell argument into the forward
line-graph theorem.  The statement uses the collision-free, canonical
all-round semantics from `VertexRefinement.Exact`.
-/

set_option autoImplicit false

namespace ILGProof.VertexRefinement

universe u v

variable {X : Type u} {Y : Type v}

/-- If two finite simple root graphs are equivalent under ordinary exact
`1`-WL at every round, then their line graphs are also equivalent under
ordinary exact `1`-WL at every round. -/
theorem graphOneWLEquivalent_lineGraph_of_graphOneWLEquivalent
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    [DecidableRel G.lineGraph.Adj] [DecidableRel H.lineGraph.Adj]
    (hequiv : GraphOneWLEquivalent G H) :
    GraphOneWLEquivalent G.lineGraph H.lineGraph := by
  obtain ⟨t, hstableH⟩ := exists_exactRefinementStabilizesAt H
    (uniformInitialColor Y)
  apply lineGraphs_oneWLEquivalent_of_matchedRootProfiles G H
    (iteratedExactRefinement G (uniformInitialColor X) t)
    (iteratedExactRefinement H (uniformInitialColor Y) t)
  · exact hequiv t
  · intro u x hcolor
    exact stableRound_neighborColorMultiset_eq G H
      (uniformInitialColor X) (uniformInitialColor Y)
      hequiv t hstableH hcolor

end ILGProof.VertexRefinement
