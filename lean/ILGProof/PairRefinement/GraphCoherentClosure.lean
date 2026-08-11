import ILGProof.PairRefinement.GraphInitial
import ILGProof.PairRefinement.RefinementClosure

/-!
# Stable graph refinement is the coherent closure of adjacency

This file discharges the generation hypothesis left explicit in
`CoherentAlgebra.lean`.  Starting from the three graph-initial relations,
every exact-refinement relation is obtained as a finite joint level set of
current relation matrices and their ordinary products.  Consequently, the
automatically stabilized graph pair algebra is the least coherent matrix
submodule containing the adjacency matrix.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

variable {X : Type*} [Fintype X] [DecidableEq X]

omit [Fintype X] in
/-- The diagonal initial relation matrix is the identity matrix. -/
theorem graphInitial_diagonal_relationMatrix
    (G : SimpleGraph X) :
    colorRelationMatrix (graphInitialColor G) .diagonal =
      (1 : Matrix X X Real) := by
  ext x y
  simp [colorRelationMatrix, Matrix.one_apply]

omit [Fintype X] [DecidableEq X] in
/-- The adjacent initial relation matrix is the graph adjacency matrix used
by the coherent-algebra development. -/
theorem graphInitial_adjacent_relationMatrix
    (G : SimpleGraph X) :
    colorRelationMatrix (graphInitialColor G) .adjacent =
      StablePairPartition.predicateMatrix G.Adj := by
  classical
  ext x y
  simp [colorRelationMatrix, StablePairPartition.predicateMatrix]

omit [Fintype X] in
/-- The third graph-initial relation is `J - I - A`. -/
theorem graphInitial_distinctNonadjacent_relationMatrix
    (G : SimpleGraph X) :
    colorRelationMatrix (graphInitialColor G) .distinctNonadjacent =
      (StablePairPartition.allOnesMatrix : Matrix X X Real) -
        (1 : Matrix X X Real) -
        StablePairPartition.predicateMatrix G.Adj := by
  classical
  ext x y
  by_cases hxy : x = y <;> by_cases hadj : G.Adj x y <;>
    simp [colorRelationMatrix, StablePairPartition.predicateMatrix,
      StablePairPartition.allOnesMatrix, graphInitialColor, hxy, hadj]

/-- Every graph-initial relation lies in any coherent submodule containing
the adjacency matrix. -/
theorem graphInitial_relationMatrix_mem
    (G : SimpleGraph X) (W : Submodule Real (Matrix X X Real))
    (hW : IsCoherentSubmodule W)
    (hAdj : StablePairPartition.predicateMatrix G.Adj ∈ W)
    (rho : RealizedPairColor (graphInitialColor G)) :
    colorRelationMatrix (graphInitialColor G) rho.1 ∈ W := by
  rcases rho with ⟨rho, _⟩
  cases rho with
  | diagonal =>
      rw [graphInitial_diagonal_relationMatrix]
      exact hW.one_mem
  | adjacent =>
      rw [graphInitial_adjacent_relationMatrix]
      exact hAdj
  | distinctNonadjacent =>
      rw [graphInitial_distinctNonadjacent_relationMatrix (X := X) G]
      exact W.sub_mem (W.sub_mem hW.allOnes_mem hW.one_mem) hAdj

omit [DecidableEq X] in
/-- A stable graph relation matrix is the arbitrary-color relation matrix at
the chosen exact stabilization round. -/
theorem graphStable_relationMatrix_eq_roundRelationMatrix
    (G : SimpleGraph X)
    (rho : RealizedPairColor
      (iteratedExactRefinement (graphInitialColor G)
        (exactStabilizationRound (graphInitialColor G)))) :
    (graphStablePairPartition G).relationMatrixReal rho =
      colorRelationMatrix
        (iteratedExactRefinement (graphInitialColor G)
          (exactStabilizationRound (graphInitialColor G))) rho.1 := by
  classical
  ext x y
  simp only [StablePairPartition.relationMatrixReal_apply,
    colorRelationMatrix_apply]
  change (if realizedPairColoring
      (iteratedExactRefinement (graphInitialColor G)
        (exactStabilizationRound (graphInitialColor G))) x y = rho
      then 1 else 0) =
    if iteratedExactRefinement (graphInitialColor G)
        (exactStabilizationRound (graphInitialColor G)) x y = rho.1
      then 1 else 0
  congr 1
  apply propext
  exact Subtype.ext_iff

/-- Exact graph refinement proves the generation property required by the
abstract coherent-algebra minimality theorem. -/
theorem graphStablePairPartition_relationMatricesGeneratedBy
    (G : SimpleGraph X) :
    StablePairPartition.RelationMatricesGeneratedBy
      (graphStablePairPartition G)
      (StablePairPartition.predicateMatrix G.Adj) := by
  refine ⟨?_⟩
  intro W hW hAdj rho
  have hround := iteratedExactRefinement_relationMatrix_mem
    (graphInitialColor G) W
    (by
      change (fun _ _ : X => (1 : Real)) ∈ W
      exact hW.allOnes_mem)
    (fun _ hA _ hB => hW.mul_mem hA hB)
    (fun _ hA _ hB => hW.hadamard_mem hA hB)
    (graphInitial_relationMatrix_mem G W hW hAdj)
    (exactStabilizationRound (graphInitialColor G)) rho
  rw [graphStable_relationMatrix_eq_roundRelationMatrix]
  exact hround

/-- The stable graph pair algebra has all coherent-matrix closure
properties, with no unproved compatibility assumptions remaining. -/
theorem graphStablePairPartition_isCoherentSubmodule
    (G : SimpleGraph X) :
    IsCoherentSubmodule
      (graphStablePairPartition G).coherentAlgebra :=
  (graphStablePairPartition G).coherentAlgebra_isCoherentSubmodule
    (graphStablePairPartition_equalityCompatible G)
    (graphStablePairPartition_swapCompatible G)

/-- The stable pair coherent algebra of `G` is exactly the least coherent
matrix submodule containing the adjacency matrix of `G`. -/
theorem graphStablePairPartition_coherentAlgebra_isLeast
    (G : SimpleGraph X) :
    IsLeast
      (coherentSubmodulesContaining
        (StablePairPartition.predicateMatrix G.Adj))
      (graphStablePairPartition G).coherentAlgebra :=
  (graphStablePairPartition G).coherentAlgebra_isLeast_containing_adjacency
    G.Adj
    (graphStablePairPartition_equalityCompatible G)
    (graphStablePairPartition_adjacencyCompatible G)
    (graphStablePairPartition_swapCompatible G)
    (graphStablePairPartition_relationMatricesGeneratedBy G)

end ILGProof.PairRefinement
