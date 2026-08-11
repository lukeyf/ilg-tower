import ILGProof.BackwardTransfer.Theorem1
import ILGProof.Framework.StableTupleEquivalence
import ILGProof.PairRefinement.ArityShift

/-!
# Theorem 1 in literal separate-coordinate 3-WL form

Combining the pair-refinement core `backwardTransfer_pairRefinement` with
the exact arity-shift theorem
`exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent` yields the
paper's Theorem 1 in its literal separate-coordinate `3`-WL statement: for
Whitney-general finite graphs, all-round separate-coordinate `3`-tuple
refinement equivalence of the line graphs implies the same equivalence of
the root graphs.  No external arity-shift theorem is cited; the entire
statement is proved inside this development.

The paper phrases graph equivalence through stable signatures.  The theorem
`backwardTransfer_stableSeparateCoordinateThreeWL` below is that exact
paper-facing form.  Its bridge to the all-round internal statement is the
checked equivalence
`stableGraphTupleRefinementEquivalent_iff_exact`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement ILGProof.Framework

universe u v

/-- **Theorem 1, separate-coordinate 3-WL form.**  For Whitney-general
finite graphs, all-round separate-coordinate `3`-WL equivalence of the line
graphs implies all-round separate-coordinate `3`-WL equivalence of the root
graphs. -/
theorem backwardTransfer_separateCoordinateThreeWL
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hLine : ExactGraphTupleRefinementEquivalent (k := 3)
      G.lineGraph H.lineGraph) :
    ExactGraphTupleRefinementEquivalent (k := 3) G H :=
  tupleThreeEquivalent_of_pairRefinementEquivalent
    (backwardTransfer_pairRefinement G H hG hH
      (pairRefinementEquivalent_of_tupleThreeEquivalent hLine))

/-- **Theorem 1, stable-signature paper form.**  For Whitney-general finite
graphs, equality of the stable separate-coordinate `3`-WL graph signatures
of the line graphs implies equality of the stable signatures of the roots.
-/
theorem backwardTransfer_stableSeparateCoordinateThreeWL
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hLine : StableGraphTupleRefinementEquivalent (k := 3)
      G.lineGraph H.lineGraph) :
    StableGraphTupleRefinementEquivalent (k := 3) G H :=
  (stableGraphTupleRefinementEquivalent_iff_exact G H).2
    (backwardTransfer_separateCoordinateThreeWL G H hG hH
      ((stableGraphTupleRefinementEquivalent_iff_exact
        G.lineGraph H.lineGraph).1 hLine))

/-- **Theorem 1, direct ILG form.**  All-round direct ILG-`3` equivalence,
computed entirely on root edges without materializing the line graphs,
implies separate-coordinate `3`-WL equivalence of the root graphs. -/
theorem backwardTransfer_directILGThree
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hILG : DirectILGEquivalent (k := 3) G H) :
    ExactGraphTupleRefinementEquivalent (k := 3) G H :=
  backwardTransfer_separateCoordinateThreeWL G H hG hH
    ((directILGEquivalent_iff_lineGraph G H).1 hILG)

end ILGProof.BackwardTransfer
