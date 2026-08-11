import ILGProof.PairRefinement.GraphCoherentClosure
import ILGTower.Algebra.CoherentTerm

/-!
# Realizing graph-generated coherent matrices by coherent terms

The semantic values of `CoherentTerm` form a coherent matrix submodule
containing the adjacency matrix.  Therefore the exact generation theorem for
stable graph refinement implies that every matrix in the resulting stable
coherent algebra is the value of one coherent term.

This is an existential, noncomputable realization theorem.  In particular,
the `entrywise` constructor of `CoherentTerm` may carry an arbitrary real
function; no effective extraction or finite encoding of that function is
claimed here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.CoherentTermRealization

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm

universe u v

variable {X : Type u} {C : Type v}
variable [Fintype X] [DecidableEq X]

/-! ## The submodule of term values -/

/-- Matrices represented by some coherent term over the adjacency predicate
`adj`. -/
def matrixEvalRange (adj : X → X → Prop) :
    Submodule ℝ (Matrix X X ℝ) where
  carrier := {M | ∃ t : CoherentTerm, matrixEval adj t = M}
  zero_mem' := by
    refine ⟨.scalar 0 .identity, ?_⟩
    simp [matrixEval]
  add_mem' := by
    rintro M N ⟨s, rfl⟩ ⟨t, rfl⟩
    exact ⟨.add s t, rfl⟩
  smul_mem' := by
    rintro a M ⟨t, rfl⟩
    exact ⟨.scalar a t, rfl⟩

omit [DecidableEq X] in
@[simp]
theorem mem_matrixEvalRange_iff
    (adj : X → X → Prop) (M : Matrix X X ℝ) :
    M ∈ matrixEvalRange adj ↔
      ∃ t : CoherentTerm, matrixEval adj t = M :=
  Iff.rfl

/-- Term values contain the identity and all-ones matrices and are closed
under ordinary multiplication, Hadamard multiplication, and transpose. -/
theorem matrixEvalRange_isCoherentSubmodule
    (adj : X → X → Prop) :
    IsCoherentSubmodule (matrixEvalRange adj) where
  one_mem := by
    refine ⟨.identity, ?_⟩
    exact matrixEval_identity_eq_one
  allOnes_mem := ⟨.allOnes, rfl⟩
  mul_mem := by
    rintro M N ⟨s, rfl⟩ ⟨t, rfl⟩
    exact ⟨.mul s t, rfl⟩
  hadamard_mem := by
    rintro M N ⟨s, rfl⟩ ⟨t, rfl⟩
    exact ⟨.hadamard s t, rfl⟩
  transpose_mem := by
    rintro M ⟨t, rfl⟩
    exact ⟨.transpose t, rfl⟩

omit [DecidableEq X] in
/-- The adjacency matrix is represented by the adjacency base term. -/
theorem adjacencyMatrix_mem_matrixEvalRange
    (adj : X → X → Prop) :
    predicateMatrix adj ∈ matrixEvalRange adj :=
  ⟨.adjacency, rfl⟩

/-! ## Abstract generated stable algebras -/

/-- Exact relation-matrix generation places the entire stable coherent
algebra inside the coherent-term value submodule. -/
theorem coherentAlgebra_le_matrixEvalRange_of_relationMatricesGeneratedBy
    [DecidableEq C]
    (P : StablePairPartition X C) (adj : X → X → Prop)
    (hGenerated :
      P.RelationMatricesGeneratedBy (predicateMatrix adj)) :
    P.coherentAlgebra ≤ matrixEvalRange adj := by
  exact P.coherentAlgebra_le_of_relationMatricesGeneratedBy
    (predicateMatrix adj) hGenerated
    (matrixEvalRange_isCoherentSubmodule adj)
    (adjacencyMatrix_mem_matrixEvalRange adj)

/-- Every raw matrix in a graph-generated stable coherent algebra has an
honest coherent-term representative. -/
theorem exists_matrixEval_eq_of_mem_coherentAlgebra
    [DecidableEq C]
    (P : StablePairPartition X C) (adj : X → X → Prop)
    (hGenerated :
      P.RelationMatricesGeneratedBy (predicateMatrix adj))
    {M : Matrix X X ℝ} (hM : M ∈ P.coherentAlgebra) :
    ∃ t : CoherentTerm, matrixEval adj t = M := by
  exact coherentAlgebra_le_matrixEvalRange_of_relationMatricesGeneratedBy
    P adj hGenerated hM

/-- Bundled form of term realization for an element of a graph-generated
stable coherent algebra. -/
theorem exists_matrixEval_eq_of_coherentAlgebraElement
    [DecidableEq C]
    (P : StablePairPartition X C) (adj : X → X → Prop)
    (hGenerated :
      P.RelationMatricesGeneratedBy (predicateMatrix adj))
    (M : P.coherentAlgebra) :
    ∃ t : CoherentTerm, matrixEval adj t = (M : Matrix X X ℝ) :=
  exists_matrixEval_eq_of_mem_coherentAlgebra P adj hGenerated M.property

/-! ## Exact graph-refinement instances -/

/-- Every matrix in the canonical exact stable graph coherent algebra is the
value of a coherent term over graph adjacency. -/
theorem exists_matrixEval_eq_of_mem_graphStableCoherentAlgebra
    (G : SimpleGraph X) {M : Matrix X X ℝ}
    (hM : M ∈ (graphStablePairPartition G).coherentAlgebra) :
    ∃ t : CoherentTerm, matrixEval G.Adj t = M :=
  exists_matrixEval_eq_of_mem_coherentAlgebra
    (graphStablePairPartition G) G.Adj
    (graphStablePairPartition_relationMatricesGeneratedBy G) hM

omit [DecidableEq X] in
/-- The relation matrix of a realized stable partition at an arbitrary
proved fixed round is the corresponding raw round-color indicator. -/
theorem realizedStableRound_relationMatrixReal_eq_colorRelationMatrix
    [DecidableEq C]
    (initial : X → X → C) (round : ℕ)
    (hstable : ExactRefinementStabilizesAt initial round)
    (rho : RealizedPairColor (iteratedExactRefinement initial round)) :
    (realizedStablePairPartitionOfStabilizedRound
        initial round hstable).relationMatrixReal rho =
      colorRelationMatrix (iteratedExactRefinement initial round) rho.1 := by
  classical
  ext x y
  simp only [StablePairPartition.relationMatrixReal_apply,
    colorRelationMatrix_apply]
  change (if realizedPairColoring
      (iteratedExactRefinement initial round) x y = rho
      then 1 else 0) =
    if iteratedExactRefinement initial round x y = rho.1
      then 1 else 0
  congr 1
  apply propext
  exact Subtype.ext_iff

/-- Exact refinement from the graph initial coloring generates the stable
relation matrices at every explicitly proved stabilization round.  This is
the round-general form needed by common-stabilization bridges. -/
theorem realizedGraphStableRound_relationMatricesGeneratedBy
    (G : SimpleGraph X) (round : ℕ)
    (hstable : ExactRefinementStabilizesAt
      (graphInitialColor G) round) :
    StablePairPartition.RelationMatricesGeneratedBy
      (realizedStablePairPartitionOfStabilizedRound
        (graphInitialColor G) round hstable)
      (predicateMatrix G.Adj) := by
  refine ⟨?_⟩
  intro W hW hAdj rho
  have hround := iteratedExactRefinement_relationMatrix_mem
    (graphInitialColor G) W
    (by
      change (fun _ _ : X ↦ (1 : ℝ)) ∈ W
      exact hW.allOnes_mem)
    (fun _ hA _ hB ↦ hW.mul_mem hA hB)
    (fun _ hA _ hB ↦ hW.hadamard_mem hA hB)
    (graphInitial_relationMatrix_mem G W hW hAdj)
    round rho
  rw [realizedStableRound_relationMatrixReal_eq_colorRelationMatrix]
  exact hround

/-- Every matrix in the stable coherent algebra at an arbitrary proved graph
stabilization round is represented by one coherent term. -/
theorem exists_matrixEval_eq_of_mem_realizedGraphStableRoundCoherentAlgebra
    (G : SimpleGraph X) (round : ℕ)
    (hstable : ExactRefinementStabilizesAt
      (graphInitialColor G) round)
    {M : Matrix X X ℝ}
    (hM : M ∈
      (realizedStablePairPartitionOfStabilizedRound
        (graphInitialColor G) round hstable).coherentAlgebra) :
    ∃ t : CoherentTerm, matrixEval G.Adj t = M :=
  exists_matrixEval_eq_of_mem_coherentAlgebra
    (realizedStablePairPartitionOfStabilizedRound
      (graphInitialColor G) round hstable)
    G.Adj
    (realizedGraphStableRound_relationMatricesGeneratedBy G round hstable)
    hM

end ILGTower.Algebra.CoherentTermRealization
