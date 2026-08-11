import ILGProof.BackwardTransfer.StableRootAlgebraBridge
import ILGProof.PairRefinement.AlgebraTransportRecovery

/-!
# From the transported root algebra to exact root pair refinement

The restricted root equivalence preserves Hadamard multiplication and `J`,
so it permutes the stable relation bases.  Ordinary multiplication then
recovers the intersection numbers, `I` and root adjacency recover the initial
three graph classes, and the `J * R * J` identity recovers relation sizes.
The existing non-circular stable-pair converse therefore reconstructs every
finite exact pair-refinement round on the two roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Stable pair colors of the root graph `G`. -/
abbrev RootStableColorG :=
  RealizedPairColor
    (iteratedExactRefinement (graphInitialColor G)
      (exactStabilizationRound (graphInitialColor G)))

/-- Stable pair colors of the root graph `H`. -/
abbrev RootStableColorH :=
  RealizedPairColor
    (iteratedExactRefinement (graphInitialColor H)
      (exactStabilizationRound (graphInitialColor H)))

/-- The two Hadamard hypotheses that force the restricted root equivalence
to permute the stable relation matrices. -/
theorem stableRootHadamardAndAllOnes
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    PreservesHadamardAndAllOnes
      (graphStablePairPartition G) (graphStablePairPartition H)
      (stableRootLinearEquiv G H Ctxt hAll) where
  map_hadamard := stableRootLinearEquiv_map_hadamard G H Ctxt hAll
  map_allOnes := stableRootLinearEquiv_map_allOnes G H Ctxt hAll

/-- The stable relation-basis permutation recovered from the transported
root algebra. -/
noncomputable def stableRootRelationBasisPermutation
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    RelationBasisPermutation
      (graphStablePairPartition G) (graphStablePairPartition H)
      (stableRootLinearEquiv G H Ctxt hAll) :=
  (stableRootHadamardAndAllOnes G H Ctxt hAll).relationBasisPermutation

/-- The induced equivalence between stable root pair colors. -/
noncomputable def stableRootColorEquiv
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :=
  (stableRootRelationBasisPermutation G H Ctxt hAll).colorEquiv

theorem stableRootLinearEquiv_map_relationMatrixBasis
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda)
    (rho : RootStableColorG G) :
    stableRootLinearEquiv G H Ctxt hAll
        ((graphStablePairPartition G).relationMatrixBasis rho) =
      (graphStablePairPartition H).relationMatrixBasis
        (stableRootColorEquiv G H Ctxt hAll rho) :=
  (stableRootRelationBasisPermutation G H Ctxt hAll).map_relationMatrixBasis rho

theorem stableRootLinearEquiv_eq_basisLinearEquiv
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    stableRootLinearEquiv G H Ctxt hAll =
      basisLinearEquiv (graphStablePairPartition G)
        (graphStablePairPartition H)
        (stableRootColorEquiv G H Ctxt hAll) :=
  (stableRootRelationBasisPermutation G H Ctxt hAll).linearEquiv_eq_basisLinearEquiv

/-- Ordinary multiplication of the restricted map recovers all stable
intersection numbers. -/
noncomputable def stableRootAlgebraicColorEquiv
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    AlgebraicColorEquiv
      (graphStablePairPartition G) (graphStablePairPartition H) where
  colorEquiv := stableRootColorEquiv G H Ctxt hAll
  intersectionNumber_eq := by
    apply (preservesBasisMultiplication_iff_intersectionNumbers
      (graphStablePairPartition G) (graphStablePairPartition H)
      (stableRootColorEquiv G H Ctxt hAll)).mp
    intro rho sigma
    have hmul := stableRootLinearEquiv_map_mul G H Ctxt hAll
      ((graphStablePairPartition G).relationMatrixBasis rho)
      ((graphStablePairPartition G).relationMatrixBasis sigma)
    rw [stableRootLinearEquiv_eq_basisLinearEquiv G H Ctxt hAll] at hmul
    simpa using hmul

/-- Preservation of `I` identifies the equality stable classes. -/
theorem stableRootEqualityTransport
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    EqualityTransport (stableRootAlgebraicColorEquiv G H Ctxt hAll) where
  left_compatible := graphStablePairPartition_equalityCompatible G
  right_compatible := graphStablePairPartition_equalityCompatible H
  representative_iff := by
    intro rho
    apply predicateRepresentative_iff_of_basisLinearEquiv_map
      (graphStablePairPartition G) (graphStablePairPartition H)
      (stableRootColorEquiv G H Ctxt hAll)
      (fun x y => x = y) (fun x y => x = y)
    rw [← stableRootLinearEquiv_eq_basisLinearEquiv G H Ctxt hAll]
    exact stableRootLinearEquiv_map_identity G H Ctxt hAll

/-- Preservation of root adjacency identifies the two adjacent stable
classes. -/
theorem stableRootAdjacencyTransport
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    AdjacencyTransport (stableRootAlgebraicColorEquiv G H Ctxt hAll)
      G.Adj H.Adj where
  left_compatible := graphStablePairPartition_adjacencyCompatible G
  right_compatible := graphStablePairPartition_adjacencyCompatible H
  representative_iff := by
    intro rho
    apply predicateRepresentative_iff_of_basisLinearEquiv_map
      (graphStablePairPartition G) (graphStablePairPartition H)
      (stableRootColorEquiv G H Ctxt hAll) G.Adj H.Adj
    rw [← stableRootLinearEquiv_eq_basisLinearEquiv G H Ctxt hAll]
    exact stableRootLinearEquiv_map_adjacency G H Ctxt hAll

/-- Preservation of transpose identifies the coordinate-reversal
permutations on stable root colors. -/
theorem stableRootSwapTransport
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    SwapTransport (stableRootAlgebraicColorEquiv G H Ctxt hAll) where
  left_compatible := graphStablePairPartition_swapCompatible G
  right_compatible := graphStablePairPartition_swapCompatible H
  swappedColor_eq := by
    intro rho
    have htranspose := stableRootLinearEquiv_map_transpose G H Ctxt hAll
      ((graphStablePairPartition G).relationMatrixBasis rho)
    rw [stableRootLinearEquiv_eq_basisLinearEquiv G H Ctxt hAll] at htranspose
    simp only [coherentTranspose_relationMatrixBasis,
      basisLinearEquiv_relationMatrixBasis] at htranspose
    exact (graphStablePairPartition H).relationMatrixBasis.injective htranspose

/-- The stable relation-size histogram is recovered algebraically from
`J * R_rho * J = |R_rho| * J`; no trace-preservation assumption is used. -/
theorem stableRootRelationSizeTransport
    (hAll : ∀ d lambda, RootProfileCellTransported G H Ctxt d lambda) :
    RelationSizeTransport (stableRootAlgebraicColorEquiv G H Ctxt hAll) := by
  intro rho
  exact relationSize_eq_of_map_mul_allOnes
    (graphStablePairPartition G) (graphStablePairPartition H)
    (stableRootLinearEquiv G H Ctxt hAll)
    (stableRootColorEquiv G H Ctxt hAll)
    (stableRootLinearEquiv_map_relationMatrixBasis G H Ctxt hAll)
    (stableRootLinearEquiv_map_mul G H Ctxt hAll)
    (stableRootLinearEquiv_map_allOnes G H Ctxt hAll) rho

/-- **Residual backward transfer.** Exact pair-refinement equivalence of the
line graphs implies exact pair-refinement equivalence of the roots outside
the directly resolved cases. -/
theorem residualExactGraphPairRefinementEquivalent
    (Ctxt : ResidualContext G H) :
    ExactGraphPairRefinementEquivalent G H := by
  let hAll := rootProfileCellTransported_all_distances G H Ctxt
  exact (stableRootAlgebraicColorEquiv G H Ctxt hAll).exactGraphPairRefinementEquivalent
    G H (stableRootEqualityTransport G H Ctxt hAll)
      (stableRootAdjacencyTransport G H Ctxt hAll)
        (stableRootRelationSizeTransport G H Ctxt hAll)

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
