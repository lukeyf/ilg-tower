import ILGProof.BackwardTransfer.StarProfileRecovery
import ILGProof.PairRefinement.LevelSetTransport

/-!
# The diagonal-fiber matching-witness pipeline

This file isolates the coherent-matrix construction used by the mixed
closed-wedge contradiction.  For an
arbitrary diagonal edge fiber `xi`, let

`M_xi = A D_xi A`, `W_xi = A ∘ M_xi`, and `S_xi = W_xi²`,

where `A` is line-graph adjacency and `D_xi` is the diagonal projector onto
`xi`.  The element `M_xi` is `fiberCommonNeighborElement`, already used for
the vector `hStar`.  Here we add the Hadamard and square stages, identify every
entry with an exact natural-number witness count, and transport the complete
pipeline through an arbitrary `BasisAlgebraBridge`.

No matching, clique, or exceptional-root geometry is assumed here.  Those
facts belong to the later application of this generic pipeline.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable (P : StablePairPartition G.edgeSet C)
variable (Q : StablePairPartition H.edgeSet D)

/-! ## Natural witness counts -/

/-- The weight of an ordered edge pair in `W_xi`: it is its number of common
line neighbors in fiber `xi` when the two edges are adjacent, and zero
otherwise. -/
def pairFiberWitnessWeight
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    (edge other : G.edgeSet) : Nat :=
  if G.lineGraph.Adj edge other then
    pairFiberCommonNeighborCount G P hEq xi edge other
  else 0

@[simp]
theorem pairFiberWitnessWeight_of_adj
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {edge other : G.edgeSet} (hadj : G.lineGraph.Adj edge other) :
    pairFiberWitnessWeight G P hEq xi edge other =
      pairFiberCommonNeighborCount G P hEq xi edge other := by
  simp [pairFiberWitnessWeight, hadj]

@[simp]
theorem pairFiberWitnessWeight_of_not_adj
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    {edge other : G.edgeSet} (hadj : ¬G.lineGraph.Adj edge other) :
    pairFiberWitnessWeight G P hEq xi edge other = 0 := by
  simp [pairFiberWitnessWeight, hadj]

/-- The natural-number weighted two-step count represented by `W_xi²`.
The product records the multiplicity of choosing one `xi`-witness for each
of the two adjacent pairs through the intermediate line vertex. -/
def pairFiberWitnessTwoStepWeight
    (hEq : EqualityCompatible P) (xi : FiberColor P)
    (edge other : G.edgeSet) : Nat :=
  ∑ middle : G.edgeSet,
    pairFiberWitnessWeight G P hEq xi edge middle *
      pairFiberWitnessWeight G P hEq xi middle other

/-! ## Coherent elements -/

/-- `W_xi = A ∘ (A D_xi A)`, the adjacency-restricted fiber-witness
element used by the matching-witness construction. -/
def fiberWitnessElement (xi : FiberColor P) : P.coherentAlgebra :=
  P.coherentHadamard
    (P.coherentPredicate G.lineGraph.Adj)
    (fiberCommonNeighborElement G P xi)

/-- `W_xi²`, the square of the adjacency-restricted fiber-witness element. -/
def fiberWitnessSquare (xi : FiberColor P) : P.coherentAlgebra :=
  P.coherentMultiplication
    (fiberWitnessElement G P xi)
    (fiberWitnessElement G P xi)

/-! ## Exact entry formulas -/

variable {G P}

/-- Every entry of `W_xi` is exactly its natural witness weight. -/
theorem fiberWitnessElement_apply
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (xi : FiberColor P) (edge other : G.edgeSet) :
    ((fiberWitnessElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (pairFiberWitnessWeight G P hEq xi edge other : Real) := by
  change
    Matrix.hadamard
      ((P.coherentPredicate G.lineGraph.Adj : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)
      ((fiberCommonNeighborElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other = _
  rw [Matrix.hadamard_apply,
    P.coherentPredicate_coe G.lineGraph.Adj hAdj,
    fiberCommonNeighborElement_apply G P hEq hAdj]
  by_cases hadj : G.lineGraph.Adj edge other <;>
    simp [predicateMatrix, pairFiberWitnessWeight, hadj]

/-- Every entry of `W_xi²` is exactly the corresponding weighted two-step
witness count. -/
theorem fiberWitnessSquare_apply
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (xi : FiberColor P) (edge other : G.edgeSet) :
    ((fiberWitnessSquare G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      (pairFiberWitnessTwoStepWeight G P hEq xi edge other : Real) := by
  classical
  change
    (((fiberWitnessElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) *
      ((fiberWitnessElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real)) edge other = _
  rw [Matrix.mul_apply]
  simp only [fiberWitnessElement_apply hEq hAdj]
  unfold pairFiberWitnessTwoStepWeight
  norm_cast

/-! ## Constancy on stable relations -/

/-- The unrestricted fiber-common-neighbor count represented by `M_xi` is
constant on every stable relation. -/
theorem pairFiberCommonNeighborCount_eq_of_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (xi : FiberColor P) {edge other edge' other' : G.edgeSet}
    (hcolor : P.color edge other = P.color edge' other') :
    pairFiberCommonNeighborCount G P hEq xi edge other =
      pairFiberCommonNeighborCount G P hEq xi edge' other' := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (fiberCommonNeighborElement G P xi).property hcolor
  rw [fiberCommonNeighborElement_apply G P hEq hAdj,
    fiberCommonNeighborElement_apply G P hEq hAdj] at hentry
  exact_mod_cast hentry

/-- The `W_xi` witness weight is constant on every stable relation. -/
theorem pairFiberWitnessWeight_eq_of_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (xi : FiberColor P) {edge other edge' other' : G.edgeSet}
    (hcolor : P.color edge other = P.color edge' other') :
    pairFiberWitnessWeight G P hEq xi edge other =
      pairFiberWitnessWeight G P hEq xi edge' other' := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (fiberWitnessElement G P xi).property hcolor
  rw [fiberWitnessElement_apply hEq hAdj,
    fiberWitnessElement_apply hEq hAdj] at hentry
  exact_mod_cast hentry

/-- The weighted two-step count represented by `W_xi²` is constant on every
stable relation. -/
theorem pairFiberWitnessTwoStepWeight_eq_of_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (xi : FiberColor P) {edge other edge' other' : G.edgeSet}
    (hcolor : P.color edge other = P.color edge' other') :
    pairFiberWitnessTwoStepWeight G P hEq xi edge other =
      pairFiberWitnessTwoStepWeight G P hEq xi edge' other' := by
  have hentry := P.coherentAlgebra_entry_eq_of_color_eq
    (fiberWitnessSquare G P xi).property hcolor
  rw [fiberWitnessSquare_apply hEq hAdj,
    fiberWitnessSquare_apply hEq hAdj] at hentry
  exact_mod_cast hentry

/-! ## Transport of the complete pipeline -/

end ILGProof.BackwardTransfer

namespace ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable {G : SimpleGraph X} {H : SimpleGraph Y}
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable {P : StablePairPartition G.edgeSet C}
variable {Q : StablePairPartition H.edgeSet D}
variable {e : C ≃ D}

/-- A basis-algebra bridge transports `M_xi = A D_xi A`. -/
theorem map_fiberCommonNeighborElement
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P) :
    basisLinearEquiv P Q e (fiberCommonNeighborElement G P xi) =
      fiberCommonNeighborElement H Q (B.fiberColorEquiv xi) := by
  unfold fiberCommonNeighborElement
  rw [B.map_mul, B.map_mul, B.map_adjacency]
  simp [B.fiberColorEquiv_val]

/-- A basis-algebra bridge transports `W_xi = A ∘ M_xi`. -/
theorem map_fiberWitnessElement
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P) :
    basisLinearEquiv P Q e (fiberWitnessElement G P xi) =
      fiberWitnessElement H Q (B.fiberColorEquiv xi) := by
  unfold fiberWitnessElement
  rw [B.map_hadamard, B.map_adjacency,
    B.map_fiberCommonNeighborElement xi]

/-- A basis-algebra bridge transports `W_xi²`. -/
theorem map_fiberWitnessSquare
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P) :
    basisLinearEquiv P Q e (fiberWitnessSquare G P xi) =
      fiberWitnessSquare H Q (B.fiberColorEquiv xi) := by
  unfold fiberWitnessSquare
  rw [B.map_mul, B.map_fiberWitnessElement xi]

/-! Corresponding stable colors have equal entries at every stage. -/

theorem fiberCommonNeighborElement_entry_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    ((fiberCommonNeighborElement H Q (B.fiberColorEquiv xi) :
        Q.coherentAlgebra) : Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((fiberCommonNeighborElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q e
    (fiberCommonNeighborElement G P xi) hcolor
  rw [B.map_fiberCommonNeighborElement xi] at hentry
  exact hentry

theorem fiberWitnessElement_entry_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    ((fiberWitnessElement H Q (B.fiberColorEquiv xi) :
        Q.coherentAlgebra) : Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((fiberWitnessElement G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q e
    (fiberWitnessElement G P xi) hcolor
  rw [B.map_fiberWitnessElement xi] at hentry
  exact hentry

theorem fiberWitnessSquare_entry_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    ((fiberWitnessSquare H Q (B.fiberColorEquiv xi) :
        Q.coherentAlgebra) : Matrix H.edgeSet H.edgeSet Real) edge' other' =
      ((fiberWitnessSquare G P xi : P.coherentAlgebra) :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  have hentry := P.basisLinearEquiv_entry_eq_of_color_eq Q e
    (fiberWitnessSquare G P xi) hcolor
  rw [B.map_fiberWitnessSquare xi] at hentry
  exact hentry

/-! The entry transports expressed directly as natural-number equalities. -/

theorem pairFiberCommonNeighborCount_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    pairFiberCommonNeighborCount H Q B.equalityCompatibleQ
        (B.fiberColorEquiv xi) edge' other' =
      pairFiberCommonNeighborCount G P B.equalityCompatibleP xi edge other := by
  have hentry := B.fiberCommonNeighborElement_entry_transport xi hcolor
  rw [fiberCommonNeighborElement_apply H Q B.equalityCompatibleQ
      B.adjacencyCompatibleQ,
    fiberCommonNeighborElement_apply G P B.equalityCompatibleP
      B.adjacencyCompatibleP] at hentry
  exact_mod_cast hentry

theorem pairFiberWitnessWeight_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    pairFiberWitnessWeight H Q B.equalityCompatibleQ
        (B.fiberColorEquiv xi) edge' other' =
      pairFiberWitnessWeight G P B.equalityCompatibleP xi edge other := by
  have hentry := B.fiberWitnessElement_entry_transport xi hcolor
  rw [fiberWitnessElement_apply B.equalityCompatibleQ
      B.adjacencyCompatibleQ,
    fiberWitnessElement_apply B.equalityCompatibleP
      B.adjacencyCompatibleP] at hentry
  exact_mod_cast hentry

theorem pairFiberWitnessTwoStepWeight_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (xi : FiberColor P)
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : Q.color edge' other' = e (P.color edge other)) :
    pairFiberWitnessTwoStepWeight H Q B.equalityCompatibleQ
        (B.fiberColorEquiv xi) edge' other' =
      pairFiberWitnessTwoStepWeight G P B.equalityCompatibleP xi edge other := by
  have hentry := B.fiberWitnessSquare_entry_transport xi hcolor
  rw [fiberWitnessSquare_apply B.equalityCompatibleQ
      B.adjacencyCompatibleQ,
    fiberWitnessSquare_apply B.equalityCompatibleP
      B.adjacencyCompatibleP] at hentry
  exact_mod_cast hentry

end ILGProof.PairRefinement.StablePairPartition.BasisAlgebraBridge
