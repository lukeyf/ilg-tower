import ILGProof.BackwardTransfer.RootProfileDistanceInduction
import ILGTower.Algebra.DistanceTerm
import ILGTower.Algebra.RecoveredForwardIncidenceTerm

/-!
# Recovered coherent terms for exact root distance

In a residual backward-transfer context, every exact root-distance matrix is
an element of the recovered root algebra and is transported literally by
`Omega`.  Applying the recovered forward-incidence realization theorem gives
one square coherent term whose two line-graph evaluations are the unsigned
incidence lifts of the corresponding exact-distance matrices.

For connected graphs, the natural-valued root-distance matrix is also the
predicate matrix of `DistanceTerm.Exact`.  Since residual contexts supply
connectedness on both roots, the same recovered term therefore has exactly
the pair of base equations required by the odd shortest-path selector at
distance `2m+1`.

No vertex or edge relabelling is asserted.  The shared object is the finite
coherent syntax term, evaluated separately on the two line graphs.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.RecoveredExactDistanceTerm

open ILGProof.BackwardTransfer
open ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.DistanceTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.RecoveredForwardIncidenceTerm

universe u v w

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-! ## Exact-distance forward-incidence terms -/

/-- **Shared exact-distance forward-incidence term.**  At every natural
distance, one coherent syntax term evaluates on the two line graphs to the
unsigned incidence lifts of the corresponding exact root-distance matrices.
-/
theorem exists_exactDistanceForwardIncidenceTerm
    (Ctxt : ResidualContext G H) (d : Nat) :
    ∃ q : CoherentTerm,
      CoherentTerm.matrixEval G.lineGraph.Adj q =
          forwardIncidenceLift G (rootDistanceMatrix G d) ∧
        CoherentTerm.matrixEval H.lineGraph.Adj q =
          forwardIncidenceLift H (rootDistanceMatrix H d) := by
  let hcells :
      ∀ lambda : ConcreteRootProfile G H Ctxt,
        RootProfileCellTransported G H Ctxt d lambda :=
    rootProfileCellTransported_all_distances G H Ctxt d
  obtain ⟨q, hqG, hqH⟩ :=
    exists_recoveredForwardIncidenceTerm G H Ctxt
      (transportedExactDistanceElement G H Ctxt d hcells)
  refine ⟨q, ?_, ?_⟩
  · exact hqG.trans <| congrArg (forwardIncidenceLift G)
      (transportedExactDistanceElement_coe G H Ctxt d hcells)
  · exact hqH.trans <| congrArg (forwardIncidenceLift H)
      (Omega_transportedExactDistanceElement_coe G H Ctxt d hcells)

/-! ## Connected natural distance versus reachable exact distance -/

variable {Z : Type w} [Fintype Z] [DecidableEq Z]

/-- On a connected finite graph, the natural-valued exact-distance matrix is
the predicate matrix of the reachability-aware relation `DistanceTerm.Exact`.
The proof factors through the already verified semantics of `exactTerm`.
-/
theorem rootDistanceMatrix_eq_predicateMatrix_exact
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (hConnected : K.Connected) (d : Nat) :
    rootDistanceMatrix K d =
      predicateMatrix (DistanceTerm.Exact K d) := by
  calc
    rootDistanceMatrix K d =
        CoherentTerm.matrixEval K.Adj (DistanceTerm.exactTerm d) :=
      (DistanceTerm.exactTerm_matrix_eq_rootDistanceMatrix
        K hConnected d).symm
    _ = predicateMatrix (DistanceTerm.Exact K d) :=
      DistanceTerm.exactTerm_matrix K d

/-! ## Odd selector base equations -/

/-- **Shared odd exact-distance base term.**  The recovered term has, on both
roots, exactly the supplied-base equation expected by
`OddShortestPathSelector` at odd depth `2m+1`.
-/
theorem exists_oddExactDistanceForwardIncidenceTerm
    (Ctxt : ResidualContext G H) (m : Nat) :
    ∃ q : CoherentTerm,
      CoherentTerm.matrixEval G.lineGraph.Adj q =
          forwardIncidenceLift G
            (predicateMatrix (DistanceTerm.Exact G (2 * m + 1))) ∧
        CoherentTerm.matrixEval H.lineGraph.Adj q =
          forwardIncidenceLift H
            (predicateMatrix (DistanceTerm.Exact H (2 * m + 1))) := by
  obtain ⟨q, hqG, hqH⟩ :=
    exists_exactDistanceForwardIncidenceTerm G H Ctxt (2 * m + 1)
  refine ⟨q, ?_, ?_⟩
  · exact hqG.trans <| congrArg (forwardIncidenceLift G)
      (rootDistanceMatrix_eq_predicateMatrix_exact
        G Ctxt.connectedG (2 * m + 1))
  · exact hqH.trans <| congrArg (forwardIncidenceLift H)
      (rootDistanceMatrix_eq_predicateMatrix_exact
        H Ctxt.connectedH (2 * m + 1))

end ILGTower.Algebra.RecoveredExactDistanceTerm
