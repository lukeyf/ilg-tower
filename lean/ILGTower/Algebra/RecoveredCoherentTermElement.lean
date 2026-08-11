import ILGProof.BackwardTransfer.StableRootConverse
import ILGTower.Algebra.CoherentTerm

/-!
# Recovered root-algebra elements from coherent syntax

A residual backward-transfer context recovers a linear equivalence between
the two stable root coherent algebras.  The stable-root converse identifies
that equivalence with the canonical relation-basis map and supplies all
named-matrix, multiplication, transpose, Hadamard, and relation-size data.
It therefore gives a `BasisAlgebraBridge`, so structural coherent-term
transport applies.

This file packages that route once: every `CoherentTerm` evaluation on the
left is an element of the recovered left root algebra, and its `Omega` image
is the evaluation of the same term on the right.  No graph-specific semantic
interpretation of the term is assumed here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.RecoveredCoherentTermElement

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-! ## The recovered stable-root operation bridge -/

/- The stable-root algebraic color equivalence, together with its recovered
initial-class, swap, and relation-size transports, is a full basis-algebra
bridge. -/
private theorem stableRootBasisAlgebraBridge
    (Ctxt : ResidualContext G H)
    (hAll : ∀ d lambda,
      RootProfileCellTransported G H Ctxt d lambda) :
    BasisAlgebraBridge
      (graphStablePairPartition G) (graphStablePairPartition H)
      G.Adj H.Adj (stableRootColorEquiv G H Ctxt hAll) :=
  BasisAlgebraBridge.ofAlgebraicColorEquiv
    (stableRootAlgebraicColorEquiv G H Ctxt hAll) rfl
    (stableRootEqualityTransport G H Ctxt hAll)
    (stableRootAdjacencyTransport G H Ctxt hAll)
    (stableRootSwapTransport G H Ctxt hAll)
    (stableRootRelationSizeTransport G H Ctxt hAll)

/-! ## Generic recovered coherent-term element -/

/-- **Recovered coherent-term element.**  Every finite coherent syntax term
has one recovered left root-algebra representative whose underlying matrix
is its evaluation on `G`, and whose `Omega` image is its evaluation on `H`.

The proof uses only the recovered residual context.  In particular, a term
may contain entrywise functional-calculus nodes: their transport comes from
the stable relation-basis bridge rather than from an unsupported bare
matrix-operation assertion. -/
theorem exists_recoveredCoherentTermElement
    (Ctxt : ResidualContext G H) (t : CoherentTerm) :
    ∃ Z : (leftFrame G H Ctxt).rootAlgebra
        (transportHypothesis G H Ctxt).leftClosure,
      (Z : Matrix X X ℝ) = CoherentTerm.matrixEval G.Adj t ∧
        (Omega G H Ctxt Z : Matrix Y Y ℝ) =
          CoherentTerm.matrixEval H.Adj t := by
  let hAll : ∀ d lambda,
      RootProfileCellTransported G H Ctxt d lambda :=
    rootProfileCellTransported_all_distances G H Ctxt
  let B := stableRootBasisAlgebraBridge G H Ctxt hAll
  let A : LeftStableRootAlgebra G :=
    CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B) t
  let hA : (A : Matrix X X ℝ) ∈ (leftFrame G H Ctxt).rootSpace :=
    graphStableCoherentAlgebra_le_leftRootSpace
      G H Ctxt hAll A.property
  let Z := leftRootElement G H Ctxt (A : Matrix X X ℝ) hA
  refine ⟨Z, ?_, ?_⟩
  · calc
      (Z : Matrix X X ℝ) = (A : Matrix X X ℝ) := rfl
      _ = CoherentTerm.matrixEval G.Adj t :=
        CoherentTerm.eval_coe
          (CoherentTerm.sourceEvaluationContext B) t
  · calc
      (Omega G H Ctxt Z : Matrix Y Y ℝ) =
          (stableRootLinearEquiv G H Ctxt hAll A :
            Matrix Y Y ℝ) := by
        simpa only [Z, hA] using
          (stableRootLinearEquiv_apply_coe G H Ctxt hAll A).symm
      _ = (basisLinearEquiv
            (graphStablePairPartition G) (graphStablePairPartition H)
            (stableRootColorEquiv G H Ctxt hAll) A :
          Matrix Y Y ℝ) := by
        rw [stableRootLinearEquiv_eq_basisLinearEquiv G H Ctxt hAll]
      _ = (CoherentTerm.eval
            (CoherentTerm.targetEvaluationContext B) t :
          Matrix Y Y ℝ) := by
        simpa only [A] using congrArg Subtype.val
          (CoherentTerm.BasisAlgebraBridge.map_eval B t)
      _ = CoherentTerm.matrixEval H.Adj t :=
        CoherentTerm.eval_coe
          (CoherentTerm.targetEvaluationContext B) t

end ILGTower.Algebra.RecoveredCoherentTermElement
