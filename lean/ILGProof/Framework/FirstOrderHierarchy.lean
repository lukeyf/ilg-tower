import ILGProof.Framework.ILGOneWL
import ILGProof.VertexRefinement.EqualOrderWitness
import ILGProof.VertexRefinement.LineGraphForward

/-!
# Strict first-order ILG hierarchy

This module packages the paper's first-order comparison in the exact,
collision-free semantics used by the verification project.  The universal
direction says that root `1`-WL equivalence implies direct ILG-`1`-WL
equivalence.  The already verified eight-vertex pair supplies the strict
witness in the reverse direction.
-/

set_option autoImplicit false

noncomputable section

namespace ILGProof.Framework

open ILGProof.PairRefinement
open ILGProof.VertexRefinement

universe u v

/-- Direct ILG-`1`-WL is no more discriminating than ordinary root `1`-WL:
any pair conflated on the roots is also conflated after passing to the line
graphs. -/
theorem directILGOneEquivalent_of_graphOneWLEquivalent
    {X : Type u} {Y : Type v}
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (hequiv : GraphOneWLEquivalent G H) :
    DirectILGOneEquivalent G H := by
  letI : DecidableRel G.lineGraph.Adj :=
    directILGOneLineGraphAdjDecidable G
  letI : DecidableRel H.lineGraph.Adj :=
    directILGOneLineGraphAdjDecidable H
  apply (directILGOneEquivalent_iff_lineGraph G H).2
  exact graphOneWLEquivalent_lineGraph_of_graphOneWLEquivalent G H hequiv

/-- On the paper's concrete equal-order witness, direct ILG-`1`-WL conflates
the roots although ordinary root `1`-WL separates them. -/
theorem equalOrder_directILGOne_strict_witness :
    WhitneyGeneral equalOrderG ∧
    WhitneyGeneral equalOrderH ∧
    DirectILGOneEquivalent equalOrderG equalOrderH ∧
    ¬GraphOneWLEquivalent equalOrderG equalOrderH := by
  letI : DecidableRel equalOrderG.lineGraph.Adj :=
    directILGOneLineGraphAdjDecidable equalOrderG
  letI : DecidableRel equalOrderH.lineGraph.Adj :=
    directILGOneLineGraphAdjDecidable equalOrderH
  refine ⟨equalOrderG_whitneyGeneral, equalOrderH_whitneyGeneral, ?_,
    equalOrderRoots_not_oneWLEquivalent⟩
  have hlines :
      GraphOneWLEquivalent equalOrderG.lineGraph equalOrderH.lineGraph := by
    convert equalOrderActualLines_oneWLEquivalent using 1
  exact (directILGOneEquivalent_iff_lineGraph equalOrderG equalOrderH).2
    hlines

end ILGProof.Framework
