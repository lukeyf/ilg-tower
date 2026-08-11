import ILGProof.PairRefinement.BridgeConverse
import ILGProof.PairRefinement.BridgeOperations

/-!
# Complete stable-pair coherent-algebra bridge

This file closes the stable-pair algebra bridge in Appendix A.1. For two
finite graphs, equality of the literal exact pair-refinement histograms at
every round is equivalent to the
existence of the canonical stable-relation basis map preserving the named
matrices, transpose, ordinary and Hadamard multiplication, and trace.

The stable partitions on both sides are taken at one common proved fixed
round.  This avoids comparing implementation-dependent color names: their
colors are the realized literal exact signatures at that same round.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y]

/-- The realized stable colors of `G` at the common fixed round chosen for
`G` and `H`. -/
abbrev CommonGraphStableColorLeft (G : SimpleGraph X) (H : SimpleGraph Y) :=
  RealizedPairColor
    (iteratedExactRefinement (graphInitialColor G)
      (commonStabilizationRound (graphInitialColor G)
        (graphInitialColor H)))

/-- The realized stable colors of `H` at the same common fixed round. -/
abbrev CommonGraphStableColorRight (G : SimpleGraph X) (H : SimpleGraph Y) :=
  RealizedPairColor
    (iteratedExactRefinement (graphInitialColor H)
      (commonStabilizationRound (graphInitialColor G)
        (graphInitialColor H)))

/-- The complete stable-pair algebra bridge from Appendix A.1.

The forward implication starts only from equality of every literal exact
pair-refinement histogram.  The reverse implication reconstructs all finite
round histograms from the operation-preserving stable basis map; in
particular, it does not define refinement equivalence to mean that such a map
exists. -/
theorem exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge
    (G : SimpleGraph X) (H : SimpleGraph Y) :
    ExactGraphPairRefinementEquivalent G H ↔
      ∃ e : CommonGraphStableColorLeft G H ≃
          CommonGraphStableColorRight G H,
        StablePairPartition.BasisAlgebraBridge
          (commonStablePartitionLeft (graphInitialColor G)
            (graphInitialColor H))
          (commonStablePartitionRight (graphInitialColor G)
            (graphInitialColor H))
          G.Adj H.Adj e := by
  constructor
  · intro hWL
    let T := fullGraphStableTransport G H hWL
    refine ⟨T.algebraic.colorEquiv, ?_⟩
    exact
      StablePairPartition.BasisAlgebraBridge.ofAlgebraicColorEquiv
        T.algebraic rfl T.equality T.adjacency T.swap T.relationSizes
  · rintro ⟨e, B⟩
    let P := commonStablePartitionLeft (graphInitialColor G)
      (graphInitialColor H)
    let Q := commonStablePartitionRight (graphInitialColor G)
      (graphInitialColor H)
    have hRefinesP : P.RefinesExactRounds (graphInitialColor G) := by
      simpa [P, commonStablePartitionLeft] using
        StablePairPartition.realizedStablePairPartitionOfStabilizedRound_refinesExactRounds
          (graphInitialColor G)
          (commonStabilizationRound (graphInitialColor G)
            (graphInitialColor H))
          (commonStabilizationRound_left (graphInitialColor G)
            (graphInitialColor H))
    have hRefinesQ : Q.RefinesExactRounds (graphInitialColor H) := by
      simpa [Q, commonStablePartitionRight] using
        StablePairPartition.realizedStablePairPartitionOfStabilizedRound_refinesExactRounds
          (graphInitialColor H)
          (commonStabilizationRound (graphInitialColor G)
            (graphInitialColor H))
          (commonStabilizationRound_right (graphInitialColor G)
            (graphInitialColor H))
    exact
      B.toAlgebraicColorEquiv.exactGraphPairRefinementEquivalent_of_refines
        P Q G H hRefinesP hRefinesQ B.toEqualityTransport
          B.toAdjacencyTransport B.toRelationSizeTransport

end ILGProof.PairRefinement
