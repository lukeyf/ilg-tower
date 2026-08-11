import ILGProof.BackwardTransfer.RecoveredFiberImbalance
import ILGProof.BackwardTransfer.RootCompressionTransport
import ILGProof.BackwardTransfer.RootProfileCellDefinitions
import ILGProof.BackwardTransfer.StableLineSelectors

/-!
# Unequal-fiber distance-one profile cells

Formalization of the unequal-fiber branch of the distance-one cell lemma,
including exact fiberwise ordered-cell
formulas and their transport between the two recovered root algebras.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Matrix
open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGProof.Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

include Ctxt

/-- The `+` endpoint-selector incidence. -/
def leftPositiveEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    Matrix X G.edgeSet Real :=
  (2 : Real)⁻¹ •
    ((leftFrame G H Ctxt).incidence none *
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) +
      (leftFrame G H Ctxt).incidence (some index))

/-- The `-` endpoint-selector incidence. -/
def leftNegativeEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    Matrix X G.edgeSet Real :=
  (2 : Real)⁻¹ •
    ((leftFrame G H Ctxt).incidence none *
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) -
      (leftFrame G H Ctxt).incidence (some index))

/-- The transported `+` endpoint-selector incidence. -/
def rightPositiveEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    Matrix Y H.edgeSet Real :=
  (2 : Real)⁻¹ •
    ((rightFrame G H Ctxt).incidence none *
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) +
      (rightFrame G H Ctxt).incidence (some index))

/-- The transported `-` endpoint-selector incidence. -/
def rightNegativeEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    Matrix Y H.edgeSet Real :=
  (2 : Real)⁻¹ •
    ((rightFrame G H Ctxt).incidence none *
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) -
      (rightFrame G H Ctxt).incidence (some index))

@[simp]
theorem leftPositiveEndpointIncidence_apply
    (index : (incidenceSystem G H Ctxt).Index)
    (x : X) (edge : G.edgeSet) :
    leftPositiveEndpointIncidence G H Ctxt index x edge =
      if edge ∈ edgeFiber G (LinePartitionG G H) index.1 ∧
          (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).leftOrientedEdgeFiber.IsPositiveEndpoint x edge
      then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).leftOrientedEdgeFiber
  unfold leftPositiveEndpointIncidence
  rw [leftFiberProjector_coe G H Ctxt index.1]
  change (2 : Real)⁻¹ *
      (((unsignedIncidenceMatrix G *
          vertexClassProjector F.edges)
            x edge) + F.signedIncidenceMatrix x edge) =
        if edge ∈ F.edges ∧ F.IsPositiveEndpoint x edge then 1 else 0
  unfold vertexClassProjector
  rw [Matrix.mul_diagonal]
  by_cases hedge : edge ∈ F.edges
  · by_cases hpos : F.IsPositiveEndpoint x edge
    · rw [F.signedIncidenceMatrix_apply_of_positive hedge hpos]
      simp [hedge, hpos, unsignedIncidenceMatrix_apply, hpos.1]
      norm_num
    · by_cases hx : x ∈ edge.1
      · rw [F.signedIncidenceMatrix_apply_of_negative hedge hx hpos]
        simp [hedge, hpos, unsignedIncidenceMatrix_apply, hx]
      · rw [F.signedIncidenceMatrix_apply_of_not_incident hx]
        simp [hedge, hpos, unsignedIncidenceMatrix_apply, hx]
  · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge]
    simp [hedge]

@[simp]
theorem leftNegativeEndpointIncidence_apply
    (index : (incidenceSystem G H Ctxt).Index)
    (x : X) (edge : G.edgeSet) :
    leftNegativeEndpointIncidence G H Ctxt index x edge =
      if edge ∈ edgeFiber G (LinePartitionG G H) index.1 ∧
          x ∈ edge.1 ∧
          ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).leftOrientedEdgeFiber.IsPositiveEndpoint x edge
      then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).leftOrientedEdgeFiber
  unfold leftNegativeEndpointIncidence
  rw [leftFiberProjector_coe G H Ctxt index.1]
  change (2 : Real)⁻¹ *
      (((unsignedIncidenceMatrix G *
          vertexClassProjector F.edges)
            x edge) - F.signedIncidenceMatrix x edge) =
        if edge ∈ F.edges ∧ x ∈ edge.1 ∧
          ¬F.IsPositiveEndpoint x edge then 1 else 0
  unfold vertexClassProjector
  rw [Matrix.mul_diagonal]
  by_cases hedge : edge ∈ F.edges
  · by_cases hx : x ∈ edge.1
    · by_cases hpos : F.IsPositiveEndpoint x edge
      · rw [F.signedIncidenceMatrix_apply_of_positive hedge hpos]
        simp [hedge, hx, hpos, unsignedIncidenceMatrix_apply]
      · rw [F.signedIncidenceMatrix_apply_of_negative hedge hx hpos]
        simp [hedge, hx, hpos, unsignedIncidenceMatrix_apply]
        norm_num
    · rw [F.signedIncidenceMatrix_apply_of_not_incident hx]
      simp [hedge, hx, unsignedIncidenceMatrix_apply]
  · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge]
    simp [hedge]

@[simp]
theorem rightPositiveEndpointIncidence_apply
    (index : (incidenceSystem G H Ctxt).Index)
    (y : Y) (edge : H.edgeSet) :
    rightPositiveEndpointIncidence G H Ctxt index y edge =
      if edge ∈ edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1) ∧
          (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).rightOrientedEdgeFiber.IsPositiveEndpoint y edge
      then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).rightOrientedEdgeFiber
  unfold rightPositiveEndpointIncidence
  rw [rightFiberProjector_coe G H Ctxt index.1]
  change (2 : Real)⁻¹ *
      (((unsignedIncidenceMatrix H *
          vertexClassProjector F.edges) y edge) +
        F.signedIncidenceMatrix y edge) =
      if edge ∈ F.edges ∧ F.IsPositiveEndpoint y edge then 1 else 0
  unfold vertexClassProjector
  rw [Matrix.mul_diagonal]
  by_cases hedge : edge ∈ F.edges
  · by_cases hpos : F.IsPositiveEndpoint y edge
    · rw [F.signedIncidenceMatrix_apply_of_positive hedge hpos]
      simp [hedge, hpos, unsignedIncidenceMatrix_apply, hpos.1]
      norm_num
    · by_cases hy : y ∈ edge.1
      · rw [F.signedIncidenceMatrix_apply_of_negative hedge hy hpos]
        simp [hedge, hpos, unsignedIncidenceMatrix_apply, hy]
      · rw [F.signedIncidenceMatrix_apply_of_not_incident hy]
        simp [hedge, hpos, unsignedIncidenceMatrix_apply, hy]
  · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge]
    simp [hedge]

@[simp]
theorem rightNegativeEndpointIncidence_apply
    (index : (incidenceSystem G H Ctxt).Index)
    (y : Y) (edge : H.edgeSet) :
    rightNegativeEndpointIncidence G H Ctxt index y edge =
      if edge ∈ edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1) ∧
          y ∈ edge.1 ∧
          ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).rightOrientedEdgeFiber.IsPositiveEndpoint y edge
      then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).rightOrientedEdgeFiber
  unfold rightNegativeEndpointIncidence
  rw [rightFiberProjector_coe G H Ctxt index.1]
  change (2 : Real)⁻¹ *
      (((unsignedIncidenceMatrix H *
          vertexClassProjector F.edges) y edge) -
        F.signedIncidenceMatrix y edge) =
      if edge ∈ F.edges ∧ y ∈ edge.1 ∧
        ¬F.IsPositiveEndpoint y edge then 1 else 0
  unfold vertexClassProjector
  rw [Matrix.mul_diagonal]
  by_cases hedge : edge ∈ F.edges
  · by_cases hy : y ∈ edge.1
    · by_cases hpos : F.IsPositiveEndpoint y edge
      · rw [F.signedIncidenceMatrix_apply_of_positive hedge hpos]
        simp [hedge, hy, hpos, unsignedIncidenceMatrix_apply]
      · rw [F.signedIncidenceMatrix_apply_of_negative hedge hy hpos]
        simp [hedge, hy, hpos, unsignedIncidenceMatrix_apply]
        norm_num
    · rw [F.signedIncidenceMatrix_apply_of_not_incident hy]
      simp [hedge, hy, unsignedIncidenceMatrix_apply]
  · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge]
    simp [hedge]

/-! ## Transported oriented compressions -/

private theorem lineEquiv_leftFiniteRootAtomCompression
    (U V : (incidenceSystem G H Ctxt).Choice)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    lineEquiv G H Ctxt
        (leftCompression G H Ctxt U V
          (leftFiniteRootAtomElement G H Ctxt i)) =
      rightCompression G H Ctxt U V
        (rightFiniteRootAtomElement G H Ctxt i) := by
  rw [lineEquiv_leftCompression G H Ctxt U V,
    Omega_leftFiniteRootAtomElement G H Ctxt i]

/-- The line-algebra compression whose fiber diagonal records the canonical
root-atom entry from the positive endpoint to the negative endpoint. -/
def leftPositiveNegativeCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  (4 : Real)⁻¹ •
    (leftFiberProjector G H Ctxt index.1 *
          leftCompression G H Ctxt none none
            (leftFiniteRootAtomElement G H Ctxt i) *
          leftFiberProjector G H Ctxt index.1 -
      leftFiberProjector G H Ctxt index.1 *
          leftCompression G H Ctxt none (some index)
            (leftFiniteRootAtomElement G H Ctxt i) +
      leftCompression G H Ctxt (some index) none
          (leftFiniteRootAtomElement G H Ctxt i) *
        leftFiberProjector G H Ctxt index.1 -
      leftCompression G H Ctxt (some index) (some index)
        (leftFiniteRootAtomElement G H Ctxt i))

/-- The synchronized positive-to-negative compression on the right root. -/
def rightPositiveNegativeCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  (4 : Real)⁻¹ •
    (rightFiberProjector G H Ctxt index.1 *
          rightCompression G H Ctxt none none
            (rightFiniteRootAtomElement G H Ctxt i) *
          rightFiberProjector G H Ctxt index.1 -
      rightFiberProjector G H Ctxt index.1 *
          rightCompression G H Ctxt none (some index)
            (rightFiniteRootAtomElement G H Ctxt i) +
      rightCompression G H Ctxt (some index) none
          (rightFiniteRootAtomElement G H Ctxt i) *
        rightFiberProjector G H Ctxt index.1 -
      rightCompression G H Ctxt (some index) (some index)
        (rightFiniteRootAtomElement G H Ctxt i))

/-- The reverse line-algebra compression, from the negative endpoint to the
positive endpoint. -/
def leftNegativePositiveCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  (4 : Real)⁻¹ •
    (leftFiberProjector G H Ctxt index.1 *
          leftCompression G H Ctxt none none
            (leftFiniteRootAtomElement G H Ctxt i) *
          leftFiberProjector G H Ctxt index.1 +
      leftFiberProjector G H Ctxt index.1 *
          leftCompression G H Ctxt none (some index)
            (leftFiniteRootAtomElement G H Ctxt i) -
      leftCompression G H Ctxt (some index) none
          (leftFiniteRootAtomElement G H Ctxt i) *
        leftFiberProjector G H Ctxt index.1 -
      leftCompression G H Ctxt (some index) (some index)
        (leftFiniteRootAtomElement G H Ctxt i))

/-- The synchronized negative-to-positive compression on the right root. -/
def rightNegativePositiveCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  (4 : Real)⁻¹ •
    (rightFiberProjector G H Ctxt index.1 *
          rightCompression G H Ctxt none none
            (rightFiniteRootAtomElement G H Ctxt i) *
          rightFiberProjector G H Ctxt index.1 +
      rightFiberProjector G H Ctxt index.1 *
          rightCompression G H Ctxt none (some index)
            (rightFiniteRootAtomElement G H Ctxt i) -
      rightCompression G H Ctxt (some index) none
          (rightFiniteRootAtomElement G H Ctxt i) *
        rightFiberProjector G H Ctxt index.1 -
      rightCompression G H Ctxt (some index) (some index)
        (rightFiniteRootAtomElement G H Ctxt i))

theorem lineEquiv_leftPositiveNegativeCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    lineEquiv G H Ctxt
        (leftPositiveNegativeCompression G H Ctxt index i) =
      rightPositiveNegativeCompression G H Ctxt index i := by
  unfold leftPositiveNegativeCompression rightPositiveNegativeCompression
  simp only [map_smul, map_sub, map_add, map_mul]
  rw [lineEquiv_leftFiberProjector G H Ctxt index.1]
  simp only [lineEquiv_leftFiniteRootAtomCompression G H Ctxt]

theorem lineEquiv_leftNegativePositiveCompression
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    lineEquiv G H Ctxt
        (leftNegativePositiveCompression G H Ctxt index i) =
      rightNegativePositiveCompression G H Ctxt index i := by
  unfold leftNegativePositiveCompression rightNegativePositiveCompression
  simp only [map_smul, map_sub, map_add, map_mul]
  rw [lineEquiv_leftFiberProjector G H Ctxt index.1]
  simp only [lineEquiv_leftFiniteRootAtomCompression G H Ctxt]

/-! ## Exact diagonal readouts -/

omit Ctxt in
/-- If two vertex--edge matrices select single vertices in one fixed edge
column, then the corresponding compression diagonal reads exactly the
ordered entry between those vertices.  This deliberately expands only the
one matrix entry needed below. -/
theorem singletonColumn_compression_apply_same
    {E : Type*} [Fintype E]
    (S T : Matrix X E Real) (Z : Matrix X X Real)
    (edge : E) (u w : X)
    (hS : ∀ x, S x edge = if x = u then 1 else 0)
    (hT : ∀ x, T x edge = if x = w then 1 else 0) :
    (Matrix.transpose S * Z * T) edge edge = Z u w := by
  classical
  simp only [Matrix.mul_apply, Matrix.transpose_apply, hS, hT]
  rw [Finset.sum_eq_single w]
  · rw [Finset.sum_eq_single u]
    · simp
    · intro x _ hxu
      simp [hxu]
    · simp
  · intro x _ hxw
    simp [hxw]
  · simp

omit Ctxt in
/-- The elementary plus/minus compression expansion used for endpoint selectors.  The
proof exposes distributivity explicitly; it does not ask a noncommutative
normalizer to search through the surrounding developed algebra. -/
theorem plusMinus_compression_identity
    {E : Type*} [Fintype E]
    (U S : Matrix X E Real) (D : Matrix E E Real)
    (Z : Matrix X X Real) (hD : Matrix.transpose D = D) :
    Matrix.transpose ((2 : Real)⁻¹ • (U * D + S)) * Z *
        ((2 : Real)⁻¹ • (U * D - S)) =
      (4 : Real)⁻¹ •
        (D * (Matrix.transpose U * Z * U) * D -
          D * (Matrix.transpose U * Z * S) +
          (Matrix.transpose S * Z * U) * D -
          Matrix.transpose S * Z * S) := by
  simp only [Matrix.transpose_smul, Matrix.transpose_add,
    Matrix.transpose_mul, hD, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.add_mul, Matrix.mul_sub, Matrix.mul_assoc]
  norm_num
  module

omit Ctxt in
/-- Reverse ordered companion of `plusMinus_compression_identity`. -/
theorem minusPlus_compression_identity
    {E : Type*} [Fintype E]
    (U S : Matrix X E Real) (D : Matrix E E Real)
    (Z : Matrix X X Real) (hD : Matrix.transpose D = D) :
    Matrix.transpose ((2 : Real)⁻¹ • (U * D - S)) * Z *
        ((2 : Real)⁻¹ • (U * D + S)) =
      (4 : Real)⁻¹ •
        (D * (Matrix.transpose U * Z * U) * D +
          D * (Matrix.transpose U * Z * S) -
          (Matrix.transpose S * Z * U) * D -
          Matrix.transpose S * Z * S) := by
  simp only [Matrix.transpose_smul, Matrix.transpose_sub,
    Matrix.transpose_mul, hD, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.sub_mul, Matrix.mul_add, Matrix.mul_assoc]
  norm_num
  module

/-- Raw matrix form of the positive-to-negative compression. -/
theorem leftPositiveNegativeCompression_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftPositiveNegativeCompression G H Ctxt index i :
        Matrix G.edgeSet G.edgeSet Real) =
      Matrix.transpose (leftPositiveEndpointIncidence G H Ctxt index) *
        leftFiniteRootAtom G H Ctxt i *
        leftNegativeEndpointIncidence G H Ctxt index := by
  have hD :
      Matrix.transpose
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) =
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) := by
    rw [leftFiberProjector_coe, vertexClassProjector_transpose]
  rw [leftPositiveEndpointIncidence, leftNegativeEndpointIncidence,
    plusMinus_compression_identity _ _ _ _ hD]
  unfold leftPositiveNegativeCompression
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, leftCompression_coe]
  rfl

/-- Raw matrix form of the negative-to-positive compression. -/
theorem leftNegativePositiveCompression_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftNegativePositiveCompression G H Ctxt index i :
        Matrix G.edgeSet G.edgeSet Real) =
      Matrix.transpose (leftNegativeEndpointIncidence G H Ctxt index) *
        leftFiniteRootAtom G H Ctxt i *
        leftPositiveEndpointIncidence G H Ctxt index := by
  have hD :
      Matrix.transpose
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) =
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) := by
    rw [leftFiberProjector_coe, vertexClassProjector_transpose]
  rw [leftNegativeEndpointIncidence, leftPositiveEndpointIncidence]
  rw [minusPlus_compression_identity _ _ _ _ hD]
  unfold leftNegativePositiveCompression
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, leftCompression_coe]
  rfl

/-- On a selected left fiber edge, the positive selector column is the
Kronecker column at its positive root endpoint. -/
theorem leftPositiveEndpointIncidence_column
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    ∀ x, leftPositiveEndpointIncidence G H Ctxt index x edge =
      if x = u then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).leftOrientedEdgeFiber
  have hedgeEq : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  have hnegw : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).leftOrientedEdgeFiber.IsPositiveEndpoint w edge := by
    intro hwpos
    exact F.not_both_positive_of_endpoints huw hu hw ⟨hpos, hwpos⟩
  intro x
  rw [leftPositiveEndpointIncidence_apply G H Ctxt index x edge]
  by_cases hxu : x = u
  · subst x
    simp [hedge, hpos]
  · by_cases hx : x ∈ edge.1
    · have hxw : x = w := by
        rw [hedgeEq] at hx
        rcases Sym2.mem_iff.mp hx with h | h
        · exact (hxu h).elim
        · exact h
      subst x
      simp [hedge, hnegw, huw.symm]
    · have hnpos : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
          ).leftOrientedEdgeFiber.IsPositiveEndpoint x edge :=
        fun h => hx h.1
      simp [hedge, hxu, hnpos]

/-- The negative selector column is the Kronecker column at the other left
root endpoint. -/
theorem leftNegativeEndpointIncidence_column
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    ∀ x, leftNegativeEndpointIncidence G H Ctxt index x edge =
      if x = w then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).leftOrientedEdgeFiber
  have hedgeEq : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  have hnegw : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).leftOrientedEdgeFiber.IsPositiveEndpoint w edge := by
    intro hwpos
    exact F.not_both_positive_of_endpoints huw hu hw ⟨hpos, hwpos⟩
  intro x
  rw [leftNegativeEndpointIncidence_apply G H Ctxt index x edge]
  by_cases hxw : x = w
  · subst x
    simp [hedge, hw, hnegw]
  · by_cases hx : x ∈ edge.1
    · have hxu : x = u := by
        rw [hedgeEq] at hx
        rcases Sym2.mem_iff.mp hx with h | h
        · exact h
        · exact (hxw h).elim
      subst x
      simp [hedge, hu, hpos, huw]
    · simp [hedge, hx, hxw]

/-- Right-root analogue of the positive singleton-column formula. -/
theorem rightPositiveEndpointIncidence_column
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    ∀ x, rightPositiveEndpointIncidence G H Ctxt index x edge =
      if x = u then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).rightOrientedEdgeFiber
  have hedgeEq : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  have hnegw : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).rightOrientedEdgeFiber.IsPositiveEndpoint w edge := by
    intro hwpos
    exact F.not_both_positive_of_endpoints huw hu hw ⟨hpos, hwpos⟩
  intro x
  rw [rightPositiveEndpointIncidence_apply G H Ctxt index x edge]
  by_cases hxu : x = u
  · subst x
    simp [hedge, hpos]
  · by_cases hx : x ∈ edge.1
    · have hxw : x = w := by
        rw [hedgeEq] at hx
        rcases Sym2.mem_iff.mp hx with h | h
        · exact (hxu h).elim
        · exact h
      subst x
      simp [hedge, hnegw, huw.symm]
    · have hnpos : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
          ).rightOrientedEdgeFiber.IsPositiveEndpoint x edge :=
        fun h => hx h.1
      simp [hedge, hxu, hnpos]

/-- Right-root analogue of the negative singleton-column formula. -/
theorem rightNegativeEndpointIncidence_column
    (index : (incidenceSystem G H Ctxt).Index)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    ∀ x, rightNegativeEndpointIncidence G H Ctxt index x edge =
      if x = w then 1 else 0 := by
  classical
  let F := (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).rightOrientedEdgeFiber
  have hedgeEq : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  have hnegw : ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).rightOrientedEdgeFiber.IsPositiveEndpoint w edge := by
    intro hwpos
    exact F.not_both_positive_of_endpoints huw hu hw ⟨hpos, hwpos⟩
  intro x
  rw [rightNegativeEndpointIncidence_apply G H Ctxt index x edge]
  by_cases hxw : x = w
  · subst x
    simp [hedge, hw, hnegw]
  · by_cases hx : x ∈ edge.1
    · have hxu : x = u := by
        rw [hedgeEq] at hx
        rcases Sym2.mem_iff.mp hx with h | h
        · exact h
        · exact (hxw h).elim
      subst x
      simp [hedge, hu, hpos, huw]
    · simp [hedge, hx, hxw]

/-- Raw matrix form of the transported positive-to-negative compression. -/
theorem rightPositiveNegativeCompression_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightPositiveNegativeCompression G H Ctxt index i :
        Matrix H.edgeSet H.edgeSet Real) =
      Matrix.transpose (rightPositiveEndpointIncidence G H Ctxt index) *
        rightFiniteRootAtom G H Ctxt i *
        rightNegativeEndpointIncidence G H Ctxt index := by
  have hD :
      Matrix.transpose
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) =
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) := by
    rw [rightFiberProjector_coe, vertexClassProjector_transpose]
  rw [rightPositiveEndpointIncidence, rightNegativeEndpointIncidence,
    plusMinus_compression_identity _ _ _ _ hD]
  unfold rightPositiveNegativeCompression
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, rightCompression_coe]
  rfl

/-- Raw matrix form of the transported negative-to-positive compression. -/
theorem rightNegativePositiveCompression_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightNegativePositiveCompression G H Ctxt index i :
        Matrix H.edgeSet H.edgeSet Real) =
      Matrix.transpose (rightNegativeEndpointIncidence G H Ctxt index) *
        rightFiniteRootAtom G H Ctxt i *
        rightPositiveEndpointIncidence G H Ctxt index := by
  have hD :
      Matrix.transpose
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) =
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) := by
    rw [rightFiberProjector_coe, vertexClassProjector_transpose]
  rw [rightNegativeEndpointIncidence, rightPositiveEndpointIncidence]
  rw [minusPlus_compression_identity _ _ _ _ hD]
  unfold rightNegativePositiveCompression
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, rightCompression_coe]
  rfl

/-- The positive-to-negative compression diagonal reads the ordered root
atom entry from the positive endpoint to the negative endpoint. -/
theorem leftPositiveNegativeCompression_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (leftPositiveNegativeCompression G H Ctxt index i :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
        leftFiniteRootAtom G H Ctxt i u w := by
  rw [leftPositiveNegativeCompression_coe]
  exact singletonColumn_compression_apply_same
    (leftPositiveEndpointIncidence G H Ctxt index)
    (leftNegativeEndpointIncidence G H Ctxt index)
    (leftFiniteRootAtom G H Ctxt i) edge u w
    (leftPositiveEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)
    (leftNegativeEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)

/-- The reverse compression reads the reverse ordered atom entry. -/
theorem leftNegativePositiveCompression_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (leftNegativePositiveCompression G H Ctxt index i :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
        leftFiniteRootAtom G H Ctxt i w u := by
  rw [leftNegativePositiveCompression_coe]
  exact singletonColumn_compression_apply_same
    (leftNegativeEndpointIncidence G H Ctxt index)
    (leftPositiveEndpointIncidence G H Ctxt index)
    (leftFiniteRootAtom G H Ctxt i) edge w u
    (leftNegativeEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)
    (leftPositiveEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)

/-- Transported positive-to-negative diagonal readout. -/
theorem rightPositiveNegativeCompression_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (rightPositiveNegativeCompression G H Ctxt index i :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
        rightFiniteRootAtom G H Ctxt i u w := by
  rw [rightPositiveNegativeCompression_coe]
  exact singletonColumn_compression_apply_same
    (rightPositiveEndpointIncidence G H Ctxt index)
    (rightNegativeEndpointIncidence G H Ctxt index)
    (rightFiniteRootAtom G H Ctxt i) edge u w
    (rightPositiveEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)
    (rightNegativeEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)

/-- Transported negative-to-positive diagonal readout. -/
theorem rightNegativePositiveCompression_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (rightNegativePositiveCompression G H Ctxt index i :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
        rightFiniteRootAtom G H Ctxt i w u := by
  rw [rightNegativePositiveCompression_coe]
  exact singletonColumn_compression_apply_same
    (rightNegativeEndpointIncidence G H Ctxt index)
    (rightPositiveEndpointIncidence G H Ctxt index)
    (rightFiniteRootAtom G H Ctxt i) edge w u
    (rightNegativeEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)
    (rightPositiveEndpointIncidence_column G H Ctxt index hedge
      huw hu hw hpos)

/-! ## Option-indexed joint line selectors -/

/-- The extra `none` coordinate is the selected diagonal fiber; each
`some i` coordinate is the positive-to-negative atom readout. -/
def leftPositiveNegativeReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (leftFrame G H Ctxt).lineAlgebra
  | none => leftFiberProjector G H Ctxt index.1
  | some i => leftPositiveNegativeCompression G H Ctxt index i

/-- Transported positive-to-negative readout family. -/
def rightPositiveNegativeReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (rightFrame G H Ctxt).lineAlgebra
  | none => rightFiberProjector G H Ctxt index.1
  | some i => rightPositiveNegativeCompression G H Ctxt index i

/-- Reverse ordered readout family. -/
def leftNegativePositiveReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (leftFrame G H Ctxt).lineAlgebra
  | none => leftFiberProjector G H Ctxt index.1
  | some i => leftNegativePositiveCompression G H Ctxt index i

/-- Transported reverse ordered readout family. -/
def rightNegativePositiveReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) :
    Option (ConcreteRootAtomIndex G H Ctxt) →
      (rightFrame G H Ctxt).lineAlgebra
  | none => rightFiberProjector G H Ctxt index.1
  | some i => rightNegativePositiveCompression G H Ctxt index i

/-- The common joint target: fiber coordinate `1`, followed by the complete
ordered root profile. -/
def unequalReadoutTarget
    (lambda : ConcreteRootProfile G H Ctxt) :
    Option (ConcreteRootAtomIndex G H Ctxt) → Real
  | none => 1
  | some i => lambda i

/-- Positive-to-negative diagonal line projector for the unequal fiber. -/
def leftPositiveNegativeLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (leftPositiveNegativeReadoutFamily G H Ctxt index)
    (unequalReadoutTarget G H Ctxt lambda)

/-- Transported positive-to-negative diagonal projector. -/
def rightPositiveNegativeLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
    (rightPositiveNegativeReadoutFamily G H Ctxt index)
    (unequalReadoutTarget G H Ctxt lambda)

/-- Negative-to-positive diagonal line projector for the unequal fiber. -/
def leftNegativePositiveLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (leftNegativePositiveReadoutFamily G H Ctxt index)
    (unequalReadoutTarget G H Ctxt lambda)

/-- Transported negative-to-positive diagonal projector. -/
def rightNegativePositiveLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
    (rightNegativePositiveReadoutFamily G H Ctxt index)
    (unequalReadoutTarget G H Ctxt lambda)

theorem lineEquiv_leftPositiveNegativeReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) (j) :
    lineEquiv G H Ctxt
        (leftPositiveNegativeReadoutFamily G H Ctxt index j) =
      rightPositiveNegativeReadoutFamily G H Ctxt index j := by
  cases j with
  | none => exact lineEquiv_leftFiberProjector G H Ctxt index.1
  | some i =>
      exact lineEquiv_leftPositiveNegativeCompression G H Ctxt index i

theorem lineEquiv_leftNegativePositiveReadoutFamily
    (index : (incidenceSystem G H Ctxt).Index) (j) :
    lineEquiv G H Ctxt
        (leftNegativePositiveReadoutFamily G H Ctxt index j) =
      rightNegativePositiveReadoutFamily G H Ctxt index j := by
  cases j with
  | none => exact lineEquiv_leftFiberProjector G H Ctxt index.1
  | some i =>
      exact lineEquiv_leftNegativePositiveCompression G H Ctxt index i

/-- Exact transport of the positive-to-negative joint selector. -/
theorem lineEquiv_leftPositiveNegativeLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    lineEquiv G H Ctxt
        (leftPositiveNegativeLineSelector G H Ctxt index lambda) =
      rightPositiveNegativeLineSelector G H Ctxt index lambda := by
  unfold leftPositiveNegativeLineSelector
    rightPositiveNegativeLineSelector
  rw [lineEquiv_joint]
  congr 1
  funext j
  exact lineEquiv_leftPositiveNegativeReadoutFamily G H Ctxt index j

/-- Exact transport of the reverse joint selector. -/
theorem lineEquiv_leftNegativePositiveLineSelector
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    lineEquiv G H Ctxt
        (leftNegativePositiveLineSelector G H Ctxt index lambda) =
      rightNegativePositiveLineSelector G H Ctxt index lambda := by
  unfold leftNegativePositiveLineSelector
    rightNegativePositiveLineSelector
  rw [lineEquiv_joint]
  congr 1
  funext j
  exact lineEquiv_leftNegativePositiveReadoutFamily G H Ctxt index j

/-- Exact diagonal test performed by the left positive-to-negative
selector, before substituting its endpoint readout formula. -/
theorem leftPositiveNegativeLineSelector_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (edge : G.edgeSet) :
    (leftPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if edge ∈ edgeFiber G (LinePartitionG G H) index.1 ∧
          ∀ i, (leftPositiveNegativeCompression G H Ctxt index i :
            Matrix G.edgeSet G.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  rw [leftPositiveNegativeLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  congr 1
  apply propext
  constructor
  · intro h
    have hnone := h none
    simp only [leftPositiveNegativeReadoutFamily,
      unequalReadoutTarget] at hnone
    rw [leftFiberProjector_coe,
      vertexClassProjector_apply_same] at hnone
    have hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1 := by
      by_contra hedge
      simp [hedge] at hnone
    exact ⟨hedge, fun i => h (some i)⟩
  · rintro ⟨hedge, hvalues⟩ j
    cases j with
    | none =>
        simp only [leftPositiveNegativeReadoutFamily,
          unequalReadoutTarget]
        rw [leftFiberProjector_coe,
          vertexClassProjector_apply_same]
        simp [hedge]
    | some i => exact hvalues i

/-- Reverse diagonal test on the left. -/
theorem leftNegativePositiveLineSelector_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (edge : G.edgeSet) :
    (leftNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if edge ∈ edgeFiber G (LinePartitionG G H) index.1 ∧
          ∀ i, (leftNegativePositiveCompression G H Ctxt index i :
            Matrix G.edgeSet G.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  rw [leftNegativePositiveLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  congr 1
  apply propext
  constructor
  · intro h
    have hnone := h none
    simp only [leftNegativePositiveReadoutFamily,
      unequalReadoutTarget] at hnone
    rw [leftFiberProjector_coe,
      vertexClassProjector_apply_same] at hnone
    have hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1 := by
      by_contra hedge
      simp [hedge] at hnone
    exact ⟨hedge, fun i => h (some i)⟩
  · rintro ⟨hedge, hvalues⟩ j
    cases j with
    | none =>
        simp only [leftNegativePositiveReadoutFamily,
          unequalReadoutTarget]
        rw [leftFiberProjector_coe,
          vertexClassProjector_apply_same]
        simp [hedge]
    | some i => exact hvalues i

/-- Exact transported diagonal test. -/
theorem rightPositiveNegativeLineSelector_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (edge : H.edgeSet) :
    (rightPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if edge ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
              index.1) ∧
          ∀ i, (rightPositiveNegativeCompression G H Ctxt index i :
            Matrix H.edgeSet H.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  rw [rightPositiveNegativeLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  congr 1
  apply propext
  constructor
  · intro h
    have hnone := h none
    simp only [rightPositiveNegativeReadoutFamily,
      unequalReadoutTarget] at hnone
    rw [rightFiberProjector_coe,
      vertexClassProjector_apply_same] at hnone
    have hedge : edge ∈ edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
          index.1) := by
      by_contra hedge
      simp [hedge] at hnone
    exact ⟨hedge, fun i => h (some i)⟩
  · rintro ⟨hedge, hvalues⟩ j
    cases j with
    | none =>
        simp only [rightPositiveNegativeReadoutFamily,
          unequalReadoutTarget]
        rw [rightFiberProjector_coe,
          vertexClassProjector_apply_same]
        simp [hedge]
    | some i => exact hvalues i

/-- Reverse transported diagonal test. -/
theorem rightNegativePositiveLineSelector_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (edge : H.edgeSet) :
    (rightNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if edge ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
              index.1) ∧
          ∀ i, (rightNegativePositiveCompression G H Ctxt index i :
            Matrix H.edgeSet H.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  rw [rightNegativePositiveLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  congr 1
  apply propext
  constructor
  · intro h
    have hnone := h none
    simp only [rightNegativePositiveReadoutFamily,
      unequalReadoutTarget] at hnone
    rw [rightFiberProjector_coe,
      vertexClassProjector_apply_same] at hnone
    have hedge : edge ∈ edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
          index.1) := by
      by_contra hedge
      simp [hedge] at hnone
    exact ⟨hedge, fun i => h (some i)⟩
  · rintro ⟨hedge, hvalues⟩ j
    cases j with
    | none =>
        simp only [rightNegativePositiveReadoutFamily,
          unequalReadoutTarget]
        rw [rightFiberProjector_coe,
          vertexClassProjector_apply_same]
        simp [hedge]
    | some i => exact hvalues i

/-- Every unequal-fiber line selector is diagonal because its `none`
coordinate is a diagonal fiber projector. -/
theorem leftPositiveNegativeLineSelector_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge other : G.edgeSet} (hne : edge ≠ other) :
    (leftPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge other = 0 := by
  rw [leftPositiveNegativeLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  rw [if_neg]
  intro h
  have hnone := h none
  simp only [leftPositiveNegativeReadoutFamily,
    unequalReadoutTarget] at hnone
  rw [leftFiberProjector_coe,
    vertexClassProjector_apply_of_ne _ hne] at hnone
  norm_num at hnone

theorem leftNegativePositiveLineSelector_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge other : G.edgeSet} (hne : edge ≠ other) :
    (leftNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge other = 0 := by
  rw [leftNegativePositiveLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  rw [if_neg]
  intro h
  have hnone := h none
  simp only [leftNegativePositiveReadoutFamily,
    unequalReadoutTarget] at hnone
  rw [leftFiberProjector_coe,
    vertexClassProjector_apply_of_ne _ hne] at hnone
  norm_num at hnone

theorem rightPositiveNegativeLineSelector_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge other : H.edgeSet} (hne : edge ≠ other) :
    (rightPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge other = 0 := by
  rw [rightPositiveNegativeLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  rw [if_neg]
  intro h
  have hnone := h none
  simp only [rightPositiveNegativeReadoutFamily,
    unequalReadoutTarget] at hnone
  rw [rightFiberProjector_coe,
    vertexClassProjector_apply_of_ne _ hne] at hnone
  norm_num at hnone

theorem rightNegativePositiveLineSelector_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge other : H.edgeSet} (hne : edge ≠ other) :
    (rightNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge other = 0 := by
  rw [rightNegativePositiveLineSelector, StableLineSelector.joint_coe,
    ILGProof.Matrix.jointLevelIndicator_univ_apply]
  rw [if_neg]
  intro h
  have hnone := h none
  simp only [rightNegativePositiveReadoutFamily,
    unequalReadoutTarget] at hnone
  rw [rightFiberProjector_coe,
    vertexClassProjector_apply_of_ne _ hne] at hnone
  norm_num at hnone

theorem leftPositiveNegativeLineSelector_isDiag
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real).IsDiag := by
  intro edge other hne
  exact leftPositiveNegativeLineSelector_apply_of_ne
    G H Ctxt index lambda hne

theorem leftNegativePositiveLineSelector_isDiag
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real).IsDiag := by
  intro edge other hne
  exact leftNegativePositiveLineSelector_apply_of_ne
    G H Ctxt index lambda hne

theorem rightPositiveNegativeLineSelector_isDiag
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real).IsDiag := by
  intro edge other hne
  exact rightPositiveNegativeLineSelector_apply_of_ne
    G H Ctxt index lambda hne

theorem rightNegativePositiveLineSelector_isDiag
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real).IsDiag := by
  intro edge other hne
  exact rightNegativePositiveLineSelector_apply_of_ne
    G H Ctxt index lambda hne

/-- On a positively oriented left fiber edge, the first line selector is
exactly the complete ordered profile test from positive to negative. -/
theorem leftPositiveNegativeLineSelector_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (leftPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if leftRootPairProfile G H Ctxt u w = lambda then 1 else 0 := by
  rw [leftPositiveNegativeLineSelector_apply_same]
  simp only [hedge, true_and]
  congr 1
  apply propext
  constructor
  · intro h
    funext i
    rw [← h i]
    exact (leftPositiveNegativeCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos).symm
  · intro h i
    rw [leftPositiveNegativeCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos]
    exact congrFun h i

/-- The reverse selector tests the reverse complete profile. -/
theorem leftNegativePositiveLineSelector_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) index.1)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).leftOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (leftNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if leftRootPairProfile G H Ctxt w u = lambda then 1 else 0 := by
  rw [leftNegativePositiveLineSelector_apply_same]
  simp only [hedge, true_and]
  congr 1
  apply propext
  constructor
  · intro h
    funext i
    rw [← h i]
    exact (leftNegativePositiveCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos).symm
  · intro h i
    rw [leftNegativePositiveCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos]
    exact congrFun h i

/-- Transported positive-to-negative complete-profile test. -/
theorem rightPositiveNegativeLineSelector_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (rightPositiveNegativeLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if rightRootPairProfile G H Ctxt u w = lambda then 1 else 0 := by
  rw [rightPositiveNegativeLineSelector_apply_same]
  simp only [hedge, true_and]
  congr 1
  apply propext
  constructor
  · intro h
    funext i
    rw [← h i]
    exact (rightPositiveNegativeCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos).symm
  · intro h i
    rw [rightPositiveNegativeCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos]
    exact congrFun h i

/-- Transported reverse complete-profile test. -/
theorem rightNegativePositiveLineSelector_apply_same_of_endpoints
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1))
    {u w : Y} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index).rightOrientedEdgeFiber
        |>.IsPositiveEndpoint u edge) :
    (rightNegativePositiveLineSelector G H Ctxt index lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if rightRootPairProfile G H Ctxt w u = lambda then 1 else 0 := by
  rw [rightNegativePositiveLineSelector_apply_same]
  simp only [hedge, true_and]
  congr 1
  apply propext
  constructor
  · intro h
    funext i
    rw [← h i]
    exact (rightNegativePositiveCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos).symm
  · intro h i
    rw [rightNegativePositiveCompression_apply_same_of_endpoints
      G H Ctxt index i hedge huw hu hw hpos]
    exact congrFun h i

/-! ## The unequal-fiber recovered-root sandwich -/

omit Ctxt in
/-- Plus/minus expansion for the root-side sandwich.  Keeping every fiber
projector beside the middle line matrix makes each term directly available
as an unblocked normal-atom sum. -/
theorem plusMinus_sandwich_identity
    {E : Type*} [Fintype E]
    (U S : Matrix X E Real) (D P : Matrix E E Real)
    (hD : Matrix.transpose D = D) :
    ((2 : Real)⁻¹ • (U * D + S)) * P *
        Matrix.transpose ((2 : Real)⁻¹ • (U * D - S)) =
      (4 : Real)⁻¹ •
        (U * (D * P * D) * Matrix.transpose U -
          U * (D * P) * Matrix.transpose S +
          S * (P * D) * Matrix.transpose U -
          S * P * Matrix.transpose S) := by
  simp only [Matrix.transpose_smul, Matrix.transpose_sub,
    Matrix.transpose_mul, hD, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.add_mul, Matrix.mul_sub, Matrix.mul_assoc]
  norm_num
  module

omit Ctxt in
/-- Reverse ordered companion of `plusMinus_sandwich_identity`. -/
theorem minusPlus_sandwich_identity
    {E : Type*} [Fintype E]
    (U S : Matrix X E Real) (D P : Matrix E E Real)
    (hD : Matrix.transpose D = D) :
    ((2 : Real)⁻¹ • (U * D - S)) * P *
        Matrix.transpose ((2 : Real)⁻¹ • (U * D + S)) =
      (4 : Real)⁻¹ •
        (U * (D * P * D) * Matrix.transpose U +
          U * (D * P) * Matrix.transpose S -
          S * (P * D) * Matrix.transpose U -
          S * P * Matrix.transpose S) := by
  simp only [Matrix.transpose_smul, Matrix.transpose_add,
    Matrix.transpose_mul, hD, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.sub_mul, Matrix.mul_add, Matrix.mul_assoc]
  norm_num
  module

/-- Positive-to-negative expanded sandwich, bundled in the recovered left
root algebra. -/
def leftPositiveNegativeRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    LeftRootAlgebra G H Ctxt :=
  let D := leftFiberProjector G H Ctxt index.1
  (4 : Real)⁻¹ •
    (leftUnblockedSandwich G H Ctxt none none (D * P * D) -
      leftUnblockedSandwich G H Ctxt none (some index) (D * P) +
      leftUnblockedSandwich G H Ctxt (some index) none (P * D) -
      leftUnblockedSandwich G H Ctxt (some index) (some index) P)

/-- Transported positive-to-negative expanded sandwich. -/
def rightPositiveNegativeRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (rightFrame G H Ctxt).lineAlgebra) :
    RightRootAlgebra G H Ctxt :=
  let D := rightFiberProjector G H Ctxt index.1
  (4 : Real)⁻¹ •
    (rightUnblockedSandwich G H Ctxt none none (D * P * D) -
      rightUnblockedSandwich G H Ctxt none (some index) (D * P) +
      rightUnblockedSandwich G H Ctxt (some index) none (P * D) -
      rightUnblockedSandwich G H Ctxt (some index) (some index) P)

/-- Negative-to-positive expanded sandwich. -/
def leftNegativePositiveRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    LeftRootAlgebra G H Ctxt :=
  let D := leftFiberProjector G H Ctxt index.1
  (4 : Real)⁻¹ •
    (leftUnblockedSandwich G H Ctxt none none (D * P * D) +
      leftUnblockedSandwich G H Ctxt none (some index) (D * P) -
      leftUnblockedSandwich G H Ctxt (some index) none (P * D) -
      leftUnblockedSandwich G H Ctxt (some index) (some index) P)

/-- Transported negative-to-positive expanded sandwich. -/
def rightNegativePositiveRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (rightFrame G H Ctxt).lineAlgebra) :
    RightRootAlgebra G H Ctxt :=
  let D := rightFiberProjector G H Ctxt index.1
  (4 : Real)⁻¹ •
    (rightUnblockedSandwich G H Ctxt none none (D * P * D) +
      rightUnblockedSandwich G H Ctxt none (some index) (D * P) -
      rightUnblockedSandwich G H Ctxt (some index) none (P * D) -
      rightUnblockedSandwich G H Ctxt (some index) (some index) P)

theorem Omega_leftPositiveNegativeRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    Omega G H Ctxt (leftPositiveNegativeRootSandwich G H Ctxt index P) =
      rightPositiveNegativeRootSandwich G H Ctxt index
        (lineEquiv G H Ctxt P) := by
  unfold leftPositiveNegativeRootSandwich
    rightPositiveNegativeRootSandwich
  simp only [map_smul, map_sub, map_add,
    Omega_leftUnblockedSandwich, map_mul,
    lineEquiv_leftFiberProjector G H Ctxt index.1]

theorem Omega_leftNegativePositiveRootSandwich
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    Omega G H Ctxt (leftNegativePositiveRootSandwich G H Ctxt index P) =
      rightNegativePositiveRootSandwich G H Ctxt index
        (lineEquiv G H Ctxt P) := by
  unfold leftNegativePositiveRootSandwich
    rightNegativePositiveRootSandwich
  simp only [map_smul, map_sub, map_add,
    Omega_leftUnblockedSandwich, map_mul,
    lineEquiv_leftFiberProjector G H Ctxt index.1]

/-- Literal plus/minus sandwich form of the bundled left construction. -/
theorem leftPositiveNegativeRootSandwich_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    (leftPositiveNegativeRootSandwich G H Ctxt index P :
        Matrix X X Real) =
      leftPositiveEndpointIncidence G H Ctxt index *
        (P : Matrix G.edgeSet G.edgeSet Real) *
        Matrix.transpose
          (leftNegativeEndpointIncidence G H Ctxt index) := by
  have hD :
      Matrix.transpose
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) =
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) := by
    rw [leftFiberProjector_coe, vertexClassProjector_transpose]
  rw [leftPositiveEndpointIncidence, leftNegativeEndpointIncidence,
    plusMinus_sandwich_identity _ _ _ _ hD]
  unfold leftPositiveNegativeRootSandwich
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, leftUnblockedSandwich_coe]

/-- Literal reverse sandwich form. -/
theorem leftNegativePositiveRootSandwich_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (leftFrame G H Ctxt).lineAlgebra) :
    (leftNegativePositiveRootSandwich G H Ctxt index P :
        Matrix X X Real) =
      leftNegativeEndpointIncidence G H Ctxt index *
        (P : Matrix G.edgeSet G.edgeSet Real) *
        Matrix.transpose
          (leftPositiveEndpointIncidence G H Ctxt index) := by
  have hD :
      Matrix.transpose
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) =
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) := by
    rw [leftFiberProjector_coe, vertexClassProjector_transpose]
  rw [leftNegativeEndpointIncidence, leftPositiveEndpointIncidence]
  rw [minusPlus_sandwich_identity _ _ _ _ hD]
  unfold leftNegativePositiveRootSandwich
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, leftUnblockedSandwich_coe]

/-- Transported literal positive-to-negative sandwich. -/
theorem rightPositiveNegativeRootSandwich_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (rightFrame G H Ctxt).lineAlgebra) :
    (rightPositiveNegativeRootSandwich G H Ctxt index P :
        Matrix Y Y Real) =
      rightPositiveEndpointIncidence G H Ctxt index *
        (P : Matrix H.edgeSet H.edgeSet Real) *
        Matrix.transpose
          (rightNegativeEndpointIncidence G H Ctxt index) := by
  have hD :
      Matrix.transpose
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) =
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) := by
    rw [rightFiberProjector_coe, vertexClassProjector_transpose]
  rw [rightPositiveEndpointIncidence, rightNegativeEndpointIncidence,
    plusMinus_sandwich_identity _ _ _ _ hD]
  unfold rightPositiveNegativeRootSandwich
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, rightUnblockedSandwich_coe]

/-- Transported literal reverse sandwich. -/
theorem rightNegativePositiveRootSandwich_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (P : (rightFrame G H Ctxt).lineAlgebra) :
    (rightNegativePositiveRootSandwich G H Ctxt index P :
        Matrix Y Y Real) =
      rightNegativeEndpointIncidence G H Ctxt index *
        (P : Matrix H.edgeSet H.edgeSet Real) *
        Matrix.transpose
          (rightPositiveEndpointIncidence G H Ctxt index) := by
  have hD :
      Matrix.transpose
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) =
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) := by
    rw [rightFiberProjector_coe, vertexClassProjector_transpose]
  rw [rightNegativeEndpointIncidence, rightPositiveEndpointIncidence]
  rw [minusPlus_sandwich_identity _ _ _ _ hD]
  unfold rightNegativePositiveRootSandwich
  simp only [SetLike.val_smul, Subalgebra.coe_sub, Subalgebra.coe_add,
    Subalgebra.coe_mul, rightUnblockedSandwich_coe]

/-- The complete unequal-fiber ordered root-edge cell. -/
def leftUnequalFiberOrderedEdgeCell
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    LeftRootAlgebra G H Ctxt :=
  leftPositiveNegativeRootSandwich G H Ctxt index
      (leftPositiveNegativeLineSelector G H Ctxt index lambda) +
    leftNegativePositiveRootSandwich G H Ctxt index
      (leftNegativePositiveLineSelector G H Ctxt index lambda)

/-- Transported complete unequal-fiber ordered root-edge cell. -/
def rightUnequalFiberOrderedEdgeCell
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    RightRootAlgebra G H Ctxt :=
  rightPositiveNegativeRootSandwich G H Ctxt index
      (rightPositiveNegativeLineSelector G H Ctxt index lambda) +
    rightNegativePositiveRootSandwich G H Ctxt index
      (rightNegativePositiveLineSelector G H Ctxt index lambda)

/-- Exact `Omega` transport of the unequal-fiber cell. -/
theorem Omega_leftUnequalFiberOrderedEdgeCell
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    Omega G H Ctxt
        (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda) =
      rightUnequalFiberOrderedEdgeCell G H Ctxt index lambda := by
  unfold leftUnequalFiberOrderedEdgeCell
    rightUnequalFiberOrderedEdgeCell
  rw [map_add, Omega_leftPositiveNegativeRootSandwich,
    Omega_leftNegativePositiveRootSandwich,
    lineEquiv_leftPositiveNegativeLineSelector,
    lineEquiv_leftNegativePositiveLineSelector]

/-! ## Exact ordered-edge entry formulas -/

theorem incidenceSupported_leftPositiveEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    IncidenceSupported G
      (leftPositiveEndpointIncidence G H Ctxt index) := by
  intro x edge hx
  rw [leftPositiveEndpointIncidence_apply]
  simp [OrientedEdgeFiber.IsPositiveEndpoint, hx]

theorem incidenceSupported_leftNegativeEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    IncidenceSupported G
      (leftNegativeEndpointIncidence G H Ctxt index) := by
  intro x edge hx
  rw [leftNegativeEndpointIncidence_apply]
  simp [hx]

theorem incidenceSupported_rightPositiveEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    IncidenceSupported H
      (rightPositiveEndpointIncidence G H Ctxt index) := by
  intro x edge hx
  rw [rightPositiveEndpointIncidence_apply]
  simp [OrientedEdgeFiber.IsPositiveEndpoint, hx]

theorem incidenceSupported_rightNegativeEndpointIncidence
    (index : (incidenceSystem G H Ctxt).Index) :
    IncidenceSupported H
      (rightNegativeEndpointIncidence G H Ctxt index) := by
  intro x edge hx
  rw [rightNegativeEndpointIncidence_apply]
  simp [hx]

omit Ctxt in
/-- A diagonal line matrix sandwiched between arbitrary incidence-supported
matrices reads the unique common root edge at an adjacent ordered pair. -/
theorem incidenceSupported_diagonalSandwich_apply_of_adj
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (S T : Matrix Z K.edgeSet Real)
    (hS : IncidenceSupported K S) (hT : IncidenceSupported K T)
    (P : Matrix K.edgeSet K.edgeSet Real) (hP : P.IsDiag)
    {u w : Z} (huw : K.Adj u w) :
    (S * P * Matrix.transpose T) u w =
      S u (⟨s(u, w), huw⟩ : K.edgeSet) *
        P (⟨s(u, w), huw⟩ : K.edgeSet)
          (⟨s(u, w), huw⟩ : K.edgeSet) *
        T w (⟨s(u, w), huw⟩ : K.edgeSet) := by
  classical
  let edgeUW : K.edgeSet := ⟨s(u, w), huw⟩
  have hformula :
      (S * P * Matrix.transpose T) u w =
        ∑ edge : K.edgeSet,
          S u edge * P edge edge * T w edge := by
    rw [Matrix.mul_apply]
    apply Finset.sum_congr rfl
    intro edge _
    rw [Matrix.transpose_apply, ← hP.diagonal_diag,
      Matrix.mul_diagonal]
    simp only [Matrix.diag, Matrix.diagonal_apply_eq]
  rw [hformula]
  apply Finset.sum_eq_single edgeUW
  · intro edge _ hedgeNe
    by_cases hu : u ∈ edge.1
    · by_cases hw : w ∈ edge.1
      · exfalso
        apply hedgeNe
        apply Subtype.ext
        exact (Sym2.mem_and_mem_iff huw.ne).mp ⟨hu, hw⟩
      · rw [hT w edge hw]
        ring
    · rw [hS u edge hu]
      ring
  · simp

omit Ctxt in
/-- Without a common edge, an incidence-supported diagonal sandwich
vanishes. -/
theorem incidenceSupported_diagonalSandwich_apply_of_not_adj
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (S T : Matrix Z K.edgeSet Real)
    (hS : IncidenceSupported K S) (hT : IncidenceSupported K T)
    (P : Matrix K.edgeSet K.edgeSet Real) (hP : P.IsDiag)
    {u w : Z} (huw : u ≠ w) (hadj : ¬K.Adj u w) :
    (S * P * Matrix.transpose T) u w = 0 := by
  classical
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro edge _
  rw [Matrix.transpose_apply, ← hP.diagonal_diag,
    Matrix.mul_diagonal]
  simp only [Matrix.diag]
  by_cases hu : u ∈ edge.1
  · by_cases hw : w ∈ edge.1
    · exact (hadj (K.adj_of_mem_incidenceSet huw
        ⟨edge.2, hu⟩ ⟨edge.2, hw⟩)).elim
    · rw [hT w edge hw]
      ring
  · rw [hS u edge hu]
    ring

/-- Exact off-diagonal formula for the left unequal-fiber cell. -/
theorem leftUnequalFiberOrderedEdgeCell_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {u w : X} (huw : u ≠ w) :
    (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
      Matrix X X Real) u w =
      if hadj : G.Adj u w then
        if (⟨s(u, w), hadj⟩ : G.edgeSet) ∈
              edgeFiber G (LinePartitionG G H) index.1 ∧
            leftRootPairProfile G H Ctxt u w = lambda
          then 1 else 0
      else 0 := by
  unfold leftUnequalFiberOrderedEdgeCell
  simp only [Subalgebra.coe_add, Matrix.add_apply]
  rw [leftPositiveNegativeRootSandwich_coe,
    leftNegativePositiveRootSandwich_coe]
  by_cases hadj : G.Adj u w
  · rw [incidenceSupported_diagonalSandwich_apply_of_adj G
      (leftPositiveEndpointIncidence G H Ctxt index)
      (leftNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftNegativeEndpointIncidence G H Ctxt index)
      (leftPositiveNegativeLineSelector G H Ctxt index lambda)
      (leftPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
      hadj]
    rw [incidenceSupported_diagonalSandwich_apply_of_adj G
      (leftNegativeEndpointIncidence G H Ctxt index)
      (leftPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftPositiveEndpointIncidence G H Ctxt index)
      (leftNegativePositiveLineSelector G H Ctxt index lambda)
      (leftNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
      hadj]
    simp only [dif_pos hadj]
    let edgeUW : G.edgeSet := ⟨s(u, w), hadj⟩
    have hu : u ∈ edgeUW.1 := by simp [edgeUW]
    have hw : w ∈ edgeUW.1 := by simp [edgeUW]
    by_cases hedge : edgeUW ∈
        edgeFiber G (LinePartitionG G H) index.1
    · let F := (RecoveredProfileIncidenceSystem.orientation
          G H Ctxt index).leftOrientedEdgeFiber
      rcases F.exactly_one_positive_of_mem hedge huw hu hw with
        hpos | hpos
      · have hposu :
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).leftOrientedEdgeFiber.IsPositiveEndpoint u edgeUW := by
          simpa [F] using hpos.1
        have hnegw :
            ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).leftOrientedEdgeFiber.IsPositiveEndpoint w edgeUW := by
          simpa [F] using hpos.2
        rw [leftPositiveNegativeLineSelector_apply_same_of_endpoints
          G H Ctxt index lambda hedge huw hu hw hposu]
        rw [leftPositiveEndpointIncidence_apply,
          leftNegativeEndpointIncidence_apply,
          leftNegativeEndpointIncidence_apply,
          leftPositiveEndpointIncidence_apply]
        simp [edgeUW, hedge, hu, hw, hposu, hnegw]
      · have hposw :
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).leftOrientedEdgeFiber.IsPositiveEndpoint w edgeUW := by
          simpa [F] using hpos.1
        have hnegu :
            ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).leftOrientedEdgeFiber.IsPositiveEndpoint u edgeUW := by
          simpa [F] using hpos.2
        rw [leftNegativePositiveLineSelector_apply_same_of_endpoints
          G H Ctxt index lambda hedge huw.symm hw hu hposw]
        rw [leftPositiveEndpointIncidence_apply,
          leftNegativeEndpointIncidence_apply,
          leftNegativeEndpointIncidence_apply,
          leftPositiveEndpointIncidence_apply]
        simp [edgeUW, hedge, hu, hw, hposw, hnegu]
    · rw [leftPositiveEndpointIncidence_apply,
        leftNegativeEndpointIncidence_apply,
        leftNegativeEndpointIncidence_apply,
        leftPositiveEndpointIncidence_apply]
      simp [edgeUW, hedge]
  · rw [incidenceSupported_diagonalSandwich_apply_of_not_adj G
      (leftPositiveEndpointIncidence G H Ctxt index)
      (leftNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftNegativeEndpointIncidence G H Ctxt index)
      (leftPositiveNegativeLineSelector G H Ctxt index lambda)
      (leftPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
      huw hadj]
    rw [incidenceSupported_diagonalSandwich_apply_of_not_adj G
      (leftNegativeEndpointIncidence G H Ctxt index)
      (leftPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_leftPositiveEndpointIncidence G H Ctxt index)
      (leftNegativePositiveLineSelector G H Ctxt index lambda)
      (leftNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
      huw hadj]
    simp [hadj]

/-- Exact off-diagonal formula for the transported unequal-fiber cell. -/
theorem rightUnequalFiberOrderedEdgeCell_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt)
    {u w : Y} (huw : u ≠ w) :
    (rightUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
      Matrix Y Y Real) u w =
      if hadj : H.Adj u w then
        if (⟨s(u, w), hadj⟩ : H.edgeSet) ∈
              edgeFiber H (LinePartitionH G H)
                ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
                  index.1) ∧
            rightRootPairProfile G H Ctxt u w = lambda
          then 1 else 0
      else 0 := by
  unfold rightUnequalFiberOrderedEdgeCell
  simp only [Subalgebra.coe_add, Matrix.add_apply]
  rw [rightPositiveNegativeRootSandwich_coe,
    rightNegativePositiveRootSandwich_coe]
  by_cases hadj : H.Adj u w
  · rw [incidenceSupported_diagonalSandwich_apply_of_adj H
      (rightPositiveEndpointIncidence G H Ctxt index)
      (rightNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightNegativeEndpointIncidence G H Ctxt index)
      (rightPositiveNegativeLineSelector G H Ctxt index lambda)
      (rightPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
      hadj]
    rw [incidenceSupported_diagonalSandwich_apply_of_adj H
      (rightNegativeEndpointIncidence G H Ctxt index)
      (rightPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightPositiveEndpointIncidence G H Ctxt index)
      (rightNegativePositiveLineSelector G H Ctxt index lambda)
      (rightNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
      hadj]
    simp only [dif_pos hadj]
    let edgeUW : H.edgeSet := ⟨s(u, w), hadj⟩
    have hu : u ∈ edgeUW.1 := by simp [edgeUW]
    have hw : w ∈ edgeUW.1 := by simp [edgeUW]
    by_cases hedge : edgeUW ∈
        edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1)
    · let F := (RecoveredProfileIncidenceSystem.orientation
          G H Ctxt index).rightOrientedEdgeFiber
      rcases F.exactly_one_positive_of_mem hedge huw hu hw with
        hpos | hpos
      · have hposu :
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).rightOrientedEdgeFiber.IsPositiveEndpoint u edgeUW := by
          simpa [F] using hpos.1
        have hnegw :
            ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).rightOrientedEdgeFiber.IsPositiveEndpoint w edgeUW := by
          simpa [F] using hpos.2
        rw [rightPositiveNegativeLineSelector_apply_same_of_endpoints
          G H Ctxt index lambda hedge huw hu hw hposu]
        rw [rightPositiveEndpointIncidence_apply,
          rightNegativeEndpointIncidence_apply,
          rightNegativeEndpointIncidence_apply,
          rightPositiveEndpointIncidence_apply]
        simp [edgeUW, hedge, hu, hw, hposu, hnegw]
      · have hposw :
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).rightOrientedEdgeFiber.IsPositiveEndpoint w edgeUW := by
          simpa [F] using hpos.1
        have hnegu :
            ¬(RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).rightOrientedEdgeFiber.IsPositiveEndpoint u edgeUW := by
          simpa [F] using hpos.2
        rw [rightNegativePositiveLineSelector_apply_same_of_endpoints
          G H Ctxt index lambda hedge huw.symm hw hu hposw]
        rw [rightPositiveEndpointIncidence_apply,
          rightNegativeEndpointIncidence_apply,
          rightNegativeEndpointIncidence_apply,
          rightPositiveEndpointIncidence_apply]
        simp [edgeUW, hedge, hu, hw, hposw, hnegu]
    · rw [rightPositiveEndpointIncidence_apply,
        rightNegativeEndpointIncidence_apply,
        rightNegativeEndpointIncidence_apply,
        rightPositiveEndpointIncidence_apply]
      simp [edgeUW, hedge]
  · rw [incidenceSupported_diagonalSandwich_apply_of_not_adj H
      (rightPositiveEndpointIncidence G H Ctxt index)
      (rightNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightNegativeEndpointIncidence G H Ctxt index)
      (rightPositiveNegativeLineSelector G H Ctxt index lambda)
      (rightPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
      huw hadj]
    rw [incidenceSupported_diagonalSandwich_apply_of_not_adj H
      (rightNegativeEndpointIncidence G H Ctxt index)
      (rightPositiveEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightNegativeEndpointIncidence G H Ctxt index)
      (incidenceSupported_rightPositiveEndpointIncidence G H Ctxt index)
      (rightNegativePositiveLineSelector G H Ctxt index lambda)
      (rightNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
      huw hadj]
    simp [hadj]

omit Ctxt in
/-- Disjoint incidence columns make every diagonal entry of a diagonal-line
sandwich vanish. -/
theorem disjointColumns_diagonalSandwich_apply_same
    {Z E : Type*} [Fintype E]
    (S T : Matrix Z E Real) (P : Matrix E E Real) (hP : P.IsDiag)
    (u : Z) (hdisjoint : ∀ edge, S u edge * T u edge = 0) :
    (S * P * Matrix.transpose T) u u = 0 := by
  classical
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro edge _
  rw [Matrix.transpose_apply, ← hP.diagonal_diag,
    Matrix.mul_diagonal]
  simp only [Matrix.diag]
  calc
    S u edge * P edge edge * T u edge =
        P edge edge * (S u edge * T u edge) := by ring
    _ = 0 := by rw [hdisjoint edge]; ring

theorem leftEndpointIncidences_disjoint
    (index : (incidenceSystem G H Ctxt).Index)
    (u : X) (edge : G.edgeSet) :
    leftPositiveEndpointIncidence G H Ctxt index u edge *
      leftNegativeEndpointIncidence G H Ctxt index u edge = 0 := by
  rw [leftPositiveEndpointIncidence_apply,
    leftNegativeEndpointIncidence_apply]
  by_cases hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
        ).leftOrientedEdgeFiber.IsPositiveEndpoint u edge <;>
    simp [hpos]

theorem rightEndpointIncidences_disjoint
    (index : (incidenceSystem G H Ctxt).Index)
    (u : Y) (edge : H.edgeSet) :
    rightPositiveEndpointIncidence G H Ctxt index u edge *
      rightNegativeEndpointIncidence G H Ctxt index u edge = 0 := by
  rw [rightPositiveEndpointIncidence_apply,
    rightNegativeEndpointIncidence_apply]
  by_cases hpos :
      (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
        ).rightOrientedEdgeFiber.IsPositiveEndpoint u edge <;>
    simp [hpos]

/-- The unequal-fiber cell has no root-diagonal entries on the left. -/
@[simp]
theorem leftUnequalFiberOrderedEdgeCell_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (u : X) :
    (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
      Matrix X X Real) u u = 0 := by
  unfold leftUnequalFiberOrderedEdgeCell
  simp only [Subalgebra.coe_add, Matrix.add_apply]
  rw [leftPositiveNegativeRootSandwich_coe,
    leftNegativePositiveRootSandwich_coe]
  rw [disjointColumns_diagonalSandwich_apply_same
    (leftPositiveEndpointIncidence G H Ctxt index)
    (leftNegativeEndpointIncidence G H Ctxt index)
    (leftPositiveNegativeLineSelector G H Ctxt index lambda)
    (leftPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
    u (leftEndpointIncidences_disjoint G H Ctxt index u)]
  rw [disjointColumns_diagonalSandwich_apply_same
    (leftNegativeEndpointIncidence G H Ctxt index)
    (leftPositiveEndpointIncidence G H Ctxt index)
    (leftNegativePositiveLineSelector G H Ctxt index lambda)
    (leftNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
    u]
  · ring
  · intro edge
    have h := leftEndpointIncidences_disjoint G H Ctxt index u edge
    nlinarith

/-- The transported unequal-fiber cell has no root-diagonal entries. -/
@[simp]
theorem rightUnequalFiberOrderedEdgeCell_apply_same
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) (u : Y) :
    (rightUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
      Matrix Y Y Real) u u = 0 := by
  unfold rightUnequalFiberOrderedEdgeCell
  simp only [Subalgebra.coe_add, Matrix.add_apply]
  rw [rightPositiveNegativeRootSandwich_coe,
    rightNegativePositiveRootSandwich_coe]
  rw [disjointColumns_diagonalSandwich_apply_same
    (rightPositiveEndpointIncidence G H Ctxt index)
    (rightNegativeEndpointIncidence G H Ctxt index)
    (rightPositiveNegativeLineSelector G H Ctxt index lambda)
    (rightPositiveNegativeLineSelector_isDiag G H Ctxt index lambda)
    u (rightEndpointIncidences_disjoint G H Ctxt index u)]
  rw [disjointColumns_diagonalSandwich_apply_same
    (rightNegativeEndpointIncidence G H Ctxt index)
    (rightPositiveEndpointIncidence G H Ctxt index)
    (rightNegativePositiveLineSelector G H Ctxt index lambda)
    (rightNegativePositiveLineSelector_isDiag G H Ctxt index lambda)
    u]
  · ring
  · intro edge
    have h := rightEndpointIncidences_disjoint G H Ctxt index u edge
    nlinarith

/-- Literal fiberwise ordered distance-one profile cell on the left root. -/
def leftUnequalFiberProfileCellMatrix
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix X X Real :=
  fun u w =>
    if hadj : G.Adj u w then
      if (⟨s(u, w), hadj⟩ : G.edgeSet) ∈
            edgeFiber G (LinePartitionG G H) index.1 ∧
          leftRootPairProfile G H Ctxt u w = lambda
        then 1 else 0
    else 0

/-- Literal transported fiberwise ordered distance-one profile cell. -/
def rightUnequalFiberProfileCellMatrix
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix Y Y Real :=
  fun u w =>
    if hadj : H.Adj u w then
      if (⟨s(u, w), hadj⟩ : H.edgeSet) ∈
            edgeFiber H (LinePartitionH G H)
              ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
                index.1) ∧
          rightRootPairProfile G H Ctxt u w = lambda
        then 1 else 0
    else 0

/-- The bundled unequal-fiber construction is exactly the requested left fiberwise
ordered distance-one profile cell. -/
theorem leftUnequalFiberOrderedEdgeCell_coe_eq_profileCell
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
        Matrix X X Real) =
      leftUnequalFiberProfileCellMatrix G H Ctxt index lambda := by
  classical
  ext u w
  by_cases huw : u = w
  · subst w
    rw [leftUnequalFiberOrderedEdgeCell_apply_same]
    simp [leftUnequalFiberProfileCellMatrix]
  · rw [leftUnequalFiberOrderedEdgeCell_apply_of_ne
      G H Ctxt index lambda huw]
    rfl

/-- Exact transported fiberwise formula. -/
theorem rightUnequalFiberOrderedEdgeCell_coe_eq_profileCell
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightUnequalFiberOrderedEdgeCell G H Ctxt index lambda :
        Matrix Y Y Real) =
      rightUnequalFiberProfileCellMatrix G H Ctxt index lambda := by
  classical
  ext u w
  by_cases huw : u = w
  · subst w
    rw [rightUnequalFiberOrderedEdgeCell_apply_same]
    simp [rightUnequalFiberProfileCellMatrix]
  · rw [rightUnequalFiberOrderedEdgeCell_apply_of_ne
      G H Ctxt index lambda huw]
    rfl

theorem leftUnequalFiberProfileCell_mem_rootSpace
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    leftUnequalFiberProfileCellMatrix G H Ctxt index lambda ∈
      (leftFrame G H Ctxt).rootSpace := by
  rw [← leftUnequalFiberOrderedEdgeCell_coe_eq_profileCell]
  exact (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda).property

theorem rightUnequalFiberProfileCell_mem_rootSpace
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    rightUnequalFiberProfileCellMatrix G H Ctxt index lambda ∈
      (rightFrame G H Ctxt).rootSpace := by
  rw [← rightUnequalFiberOrderedEdgeCell_coe_eq_profileCell]
  exact (rightUnequalFiberOrderedEdgeCell G H Ctxt index lambda).property

/-- Raw matrix statement of exact unequal-fiber cell transport. -/
theorem Omega_leftUnequalFiberOrderedEdgeCell_coe
    (index : (incidenceSystem G H Ctxt).Index)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (Omega G H Ctxt
        (leftUnequalFiberOrderedEdgeCell G H Ctxt index lambda) :
          Matrix Y Y Real) =
      rightUnequalFiberProfileCellMatrix G H Ctxt index lambda := by
  rw [Omega_leftUnequalFiberOrderedEdgeCell,
    rightUnequalFiberOrderedEdgeCell_coe_eq_profileCell]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
