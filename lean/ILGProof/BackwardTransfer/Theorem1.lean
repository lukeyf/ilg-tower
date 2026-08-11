import ILGProof.BackwardTransfer.StableRootConverse
import ILGProof.PairRefinement.IsoInvariance

/-!
# Exact pair-refinement backward-transfer core of Theorem 1

This file joins the directly resolved root cases to the uniform residual
construction and proves the exact pair/2-FWL implication underlying the
paper's Theorem 1. The separate-coordinate 3-WL conclusion is derived in
`Theorem1ThreeWL.lean` through the arity-shift theorem proved in
`ILGProof.PairRefinement.ArityShift`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

/-- **Pair-refinement core of Theorem 1.** For Whitney-general finite graphs,
exact pair refinement of the line graphs implies exact pair refinement of the
root graphs. Combined with the arity-shift theorem proved in
`ILGProof.PairRefinement.ArityShift`, this yields the paper's
separate-coordinate 3-WL implication; see `Theorem1ThreeWL.lean`. -/
theorem backwardTransfer_pairRefinement
    {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [DecidableRel G.Adj] [DecidableRel H.Adj]
    (hG : WhitneyGeneral G) (hH : WhitneyGeneral H)
    (hLine : ExactGraphPairRefinementEquivalent
      G.lineGraph H.lineGraph) :
    ExactGraphPairRefinementEquivalent G H := by
  classical
  by_cases hdirect :
      IsDirectlyResolvedRoot G ∨ IsDirectlyResolvedRoot H
  · exact exactGraphPairRefinementEquivalent_of_iso
      (Classical.choice
        (directlyResolvedRoots G H hG hH hLine hdirect))
  · let Ctxt := ResidualContext.of_not_direct G H hG hH hLine hdirect
    exact RecoveredConcreteRootTransport.residualExactGraphPairRefinementEquivalent
      G H Ctxt

@[deprecated backwardTransfer_pairRefinement (since := "2026-07-18")]
alias backwardTransfer_threeWL := backwardTransfer_pairRefinement

end ILGProof.BackwardTransfer
