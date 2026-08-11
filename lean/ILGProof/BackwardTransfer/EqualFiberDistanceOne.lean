import ILGProof.BackwardTransfer.EqualFiberCancellation
import ILGProof.BackwardTransfer.RightEqualFiberCancellation
import ILGProof.BackwardTransfer.RootDiagonalProfileCells
import ILGProof.BackwardTransfer.RootCompressionTransport
import ILGProof.BackwardTransfer.RootProfileCellDefinitions
import ILGProof.BackwardTransfer.StableLineSelectors

/-!
# Equal-fiber distance-one profile cells

This module formalizes the equal-fiber branch of the distance-one cell lemma.
On every line-graph vertex fiber
whose two root endpoint profiles agree, compressed canonical root atoms give
transported diagonal line readouts.  Joint interpolation of those readouts,
followed by unsigned-incidence sandwiching and coordinate-diagonal removal,
constructs the exact symmetric ordered root-edge profile cell on both roots.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix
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

/-- Hadamard multiplication internal to the concrete left stable line
algebra. -/
def leftLineHadamard
    (A B : (leftFrame G H Ctxt).lineAlgebra) :
    (leftFrame G H Ctxt).lineAlgebra :=
  ⟨Matrix.hadamard (A : Matrix G.edgeSet G.edgeSet Real) B,
    (LinePartitionG G H).coherentAlgebra_hadamard_mem A.property B.property⟩

/-- Hadamard multiplication internal to the concrete right stable line
algebra. -/
def rightLineHadamard
    (A B : (rightFrame G H Ctxt).lineAlgebra) :
    (rightFrame G H Ctxt).lineAlgebra :=
  ⟨Matrix.hadamard (A : Matrix H.edgeSet H.edgeSet Real) B,
    (LinePartitionH G H).coherentAlgebra_hadamard_mem A.property B.property⟩

@[simp]
theorem leftLineHadamard_coe
    (A B : (leftFrame G H Ctxt).lineAlgebra) :
    (leftLineHadamard G H Ctxt A B : Matrix G.edgeSet G.edgeSet Real) =
      Matrix.hadamard (A : Matrix G.edgeSet G.edgeSet Real) B :=
  rfl

@[simp]
theorem rightLineHadamard_coe
    (A B : (rightFrame G H Ctxt).lineAlgebra) :
    (rightLineHadamard G H Ctxt A B : Matrix H.edgeSet H.edgeSet Real) =
      Matrix.hadamard (A : Matrix H.edgeSet H.edgeSet Real) B :=
  rfl

/-- The stable line bridge preserves Hadamard multiplication, although the
line algebras are bundled only as ordinary subalgebras. -/
theorem lineEquiv_leftLineHadamard
    (A B : (leftFrame G H Ctxt).lineAlgebra) :
    lineEquiv G H Ctxt (leftLineHadamard G H Ctxt A B) =
      rightLineHadamard G H Ctxt (lineEquiv G H Ctxt A)
        (lineEquiv G H Ctxt B) := by
  let Bridge := lineBasisBridge G H Ctxt.lineEquivalent
  apply Subtype.ext
  exact congrArg Subtype.val
    (Bridge.map_hadamard
      (⟨A, A.property⟩ : (LinePartitionG G H).coherentAlgebra)
      (⟨B, B.property⟩ : (LinePartitionG G H).coherentAlgebra))

/-- First compressed-diagonal cancellation, extended from the atom cases to the
entire recovered root space by span induction. -/
theorem equalFiber_leftCompressedDiagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix X X Real}
    (hZ : Z ∈ (leftFrame G H Ctxt).rootSpace)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber) :
    (Matrix.transpose
          (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix *
        Z * unsignedIncidenceMatrix G) edge edge = 0 := by
  induction hZ using Submodule.span_induction with
  | mem Z hAtom =>
      rcases hAtom with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
      · exact equalFiber_signed_projected_incidence_diagonal_eq_zero
          G H Ctxt fiber hdiag C none edge
      · exact equalFiber_compress_normalAtom_diagonal_eq_zero
          G H Ctxt fiber hdiag C D S T M hedge
  | zero => simp
  | add A B hA hB ihA ihB =>
      simp only [Matrix.mul_add, Matrix.add_mul, Matrix.add_apply, ihA, ihB,
        add_zero]
  | smul r A hA ihA =>
      simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_apply,
        smul_eq_mul, ihA, mul_zero]

/-- Second compressed-diagonal cancellation, obtained from the first for `Zᵀ` and the
transpose closure of the recovered root space. -/
theorem equalFiber_rightCompressedDiagonal_eq_zero
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix X X Real}
    (hZ : Z ∈ (leftFrame G H Ctxt).rootSpace)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber) :
    (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
      (arbitraryOrientedEdgeFiber G H Ctxt fiber).signedIncidenceMatrix)
        edge edge = 0 := by
  have htranspose := equalFiber_leftCompressedDiagonal_eq_zero G H Ctxt
    fiber hdiag ((leftFrame G H Ctxt).transpose_mem_rootSpace hZ) hedge
  have hmatrix :
      Matrix.transpose
          (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
            (arbitraryOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix) =
        Matrix.transpose
            (arbitraryOrientedEdgeFiber G H Ctxt fiber
              ).signedIncidenceMatrix *
          Matrix.transpose Z * unsignedIncidenceMatrix G := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.mul_assoc]
  change
    (Matrix.transpose
      (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
        (arbitraryOrientedEdgeFiber G H Ctxt fiber
          ).signedIncidenceMatrix)) edge edge = 0
  rw [hmatrix]
  exact htranspose

/-- Endpoint symmetry for every recovered root-space matrix on an equal
endpoint-profile edge fiber. -/
theorem equalFiber_rootSpace_endpoint_equalities
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    {Z : Matrix X X Real}
    (hZ : Z ∈ (leftFrame G H Ctxt).rootSpace)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    Z u u = Z w w ∧ Z u w = Z w u := by
  apply endpoint_equalities_of_compressedDiagonals G H Ctxt
    (arbitraryOrientedEdgeFiber G H Ctxt fiber) Z hedge huw hu hw
  · exact equalFiber_leftCompressedDiagonal_eq_zero G H Ctxt fiber hdiag
      hZ hedge
  · exact equalFiber_rightCompressedDiagonal_eq_zero G H Ctxt fiber hdiag
      hZ hedge

/-- The left equal-fiber diagonal line readout, specialized to one canonical
finite root atom. -/
def leftEqualFiberEdgeReadout
    (fiber : FiberColor (LinePartitionG G H))
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  (2 : Real)⁻¹ • leftLineHadamard G H Ctxt
    (leftFiberProjector G H Ctxt fiber)
    (leftCompression G H Ctxt none none
        (leftFiniteRootAtomElement G H Ctxt i) -
      leftCompression G H Ctxt none none
        (leftDiagonalRootAtomElement G H Ctxt i))

/-- The transported right diagonal line readout using the same atom index and
fiber label. -/
def rightEqualFiberEdgeReadout
    (fiber : FiberColor (LinePartitionG G H))
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  (2 : Real)⁻¹ • rightLineHadamard G H Ctxt
    (rightFiberProjector G H Ctxt fiber)
    (rightCompression G H Ctxt none none
        (rightFiniteRootAtomElement G H Ctxt i) -
      rightCompression G H Ctxt none none
        (rightDiagonalRootAtomElement G H Ctxt i))

/-- Exact transport of the equal-fiber readout for each member of the canonical finite atom
family. -/
theorem lineEquiv_leftEqualFiberEdgeReadout
    (fiber : FiberColor (LinePartitionG G H))
    (i : ConcreteRootAtomIndex G H Ctxt) :
    lineEquiv G H Ctxt (leftEqualFiberEdgeReadout G H Ctxt fiber i) =
      rightEqualFiberEdgeReadout G H Ctxt fiber i := by
  unfold leftEqualFiberEdgeReadout rightEqualFiberEdgeReadout
  rw [map_smul, lineEquiv_leftLineHadamard,
    lineEquiv_leftFiberProjector G H Ctxt fiber, map_sub,
    lineEquiv_leftCompression, lineEquiv_leftCompression,
    Omega_leftFiniteRootAtomElement G H Ctxt i,
    Omega_leftDiagonalRootAtomElement G H Ctxt i]

omit Ctxt

/-- An unsigned-incidence column is supported exactly on the two endpoints
of its root edge. -/
theorem unsignedIncidence_column_weighted_sum_of_endpoints
    {edge : G.edgeSet} {u w : X}
    (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1)
    (weight : X → Real) :
    (∑ x : X, unsignedIncidenceMatrix G x edge * weight x) =
      weight u + weight w := by
  classical
  have hedgeValue : edge.1 = s(u, w) :=
    (Sym2.mem_and_mem_iff huw).mp ⟨hu, hw⟩
  calc
    (∑ x : X, unsignedIncidenceMatrix G x edge * weight x) =
        ∑ x ∈ edge.1.toFinset,
          unsignedIncidenceMatrix G x edge * weight x := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro x _ hx
      have hxEdge : x ∉ edge.1 := by
        simpa only [Sym2.mem_toFinset] using hx
      rw [unsignedIncidenceMatrix_apply]
      simp [hxEdge]
    _ = weight u + weight w := by
      have hfinset : edge.1.toFinset = {u, w} := by
        rw [hedgeValue]
        ext x
        simp
      rw [hfinset]
      simp only [Finset.sum_insert, Finset.mem_singleton, huw,
        not_false_eq_true, Finset.sum_singleton]
      rw [unsignedIncidenceMatrix_apply, unsignedIncidenceMatrix_apply,
        if_pos hu, if_pos hw]
      ring

/-- Expanding an unsigned incidence compression at an edge diagonal gives
the four entries on its ordered endpoint square. -/
theorem unsignedIncidence_compression_diagonal_of_endpoints
    (Z : Matrix X X Real) {edge : G.edgeSet}
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
      unsignedIncidenceMatrix G) edge edge =
        Z u u + Z u w + Z w u + Z w w := by
  have hsandwich := incidenceSandwich_apply_same
    (Matrix.transpose (unsignedIncidenceMatrix G))
    (Matrix.transpose (unsignedIncidenceMatrix G)) Z edge
  simp only [Matrix.transpose_transpose, Matrix.transpose_apply] at hsandwich
  rw [hsandwich]
  rw [unsignedIncidence_column_weighted_sum_of_endpoints G huw hu hw
    (fun x => ∑ y : X, Z x y * unsignedIncidenceMatrix G y edge)]
  have huSum :
      (∑ y : X, Z u y * unsignedIncidenceMatrix G y edge) =
        Z u u + Z u w := by
    calc
      (∑ y : X, Z u y * unsignedIncidenceMatrix G y edge) =
          ∑ y : X, unsignedIncidenceMatrix G y edge * Z u y := by
        apply Finset.sum_congr rfl
        intro y _
        ring
      _ = Z u u + Z u w :=
        unsignedIncidence_column_weighted_sum_of_endpoints G huw hu hw
          (fun y => Z u y)
  have hwSum :
      (∑ y : X, Z w y * unsignedIncidenceMatrix G y edge) =
        Z w u + Z w w := by
    calc
      (∑ y : X, Z w y * unsignedIncidenceMatrix G y edge) =
          ∑ y : X, unsignedIncidenceMatrix G y edge * Z w y := by
        apply Finset.sum_congr rfl
        intro y _
        ring
      _ = Z w u + Z w w :=
        unsignedIncidence_column_weighted_sum_of_endpoints G huw hu hw
          (fun y => Z w y)
  rw [huSum, hwSum]
  ring

include Ctxt

/-- On an equal endpoint-profile fiber, the diagonal readout recovers the common
ordered off-diagonal atom value at the two orientations of the root edge. -/
theorem leftEqualFiberEdgeReadout_apply_same_of_endpoints
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    (leftEqualFiberEdgeReadout G H Ctxt fiber i :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
        leftFiniteRootAtom G H Ctxt i u w := by
  let Z := leftFiniteRootAtom G H Ctxt i
  have hendpoint := equalFiber_rootSpace_endpoint_equalities G H Ctxt fiber
    hdiag (leftFiniteRootAtom_mem_rootSpace G H Ctxt i) hedge huw hu hw
  have hfull := unsignedIncidence_compression_diagonal_of_endpoints
    G Z huw hu hw
  have hdiagFull := unsignedIncidence_compression_diagonal_of_endpoints
    G (coordinateDiagonal Z) huw hu hw
  have hfullElement :
      (leftCompression G H Ctxt none none
        (leftFiniteRootAtomElement G H Ctxt i) :
          Matrix G.edgeSet G.edgeSet Real) edge edge =
        Z u u + Z u w + Z w u + Z w w := by
    change (Matrix.transpose (unsignedIncidenceMatrix G) * Z *
      unsignedIncidenceMatrix G) edge edge = _
    exact hfull
  have hdiagElement :
      (leftCompression G H Ctxt none none
        (leftDiagonalRootAtomElement G H Ctxt i) :
          Matrix G.edgeSet G.edgeSet Real) edge edge = Z u u + Z w w := by
    change (Matrix.transpose (unsignedIncidenceMatrix G) *
      coordinateDiagonal Z * unsignedIncidenceMatrix G) edge edge = _
    rw [hdiagFull, coordinateDiagonal_apply_same,
      coordinateDiagonal_apply_same,
      coordinateDiagonal_apply_of_ne _ huw,
      coordinateDiagonal_apply_of_ne _ huw.symm]
    ring
  change (2 : Real)⁻¹ *
    ((leftFiberProjector G H Ctxt fiber :
        Matrix G.edgeSet G.edgeSet Real) edge edge *
      ((leftCompression G H Ctxt none none
          (leftFiniteRootAtomElement G H Ctxt i) :
            Matrix G.edgeSet G.edgeSet Real) edge edge -
        (leftCompression G H Ctxt none none
          (leftDiagonalRootAtomElement G H Ctxt i) :
            Matrix G.edgeSet G.edgeSet Real) edge edge)) = Z u w
  rw [leftFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_same, if_pos hedge,
    hfullElement, hdiagElement]
  have hsym : Z u w = Z w u := hendpoint.2
  rw [← hsym]
  ring

/-- The right readout calculation, isolated from the right equal-fiber
cancellation theorem: once the two endpoint equalities are known, the
transported readout recovers the common off-diagonal atom value. -/
theorem rightEqualFiberEdgeReadout_apply_same_of_endpoints_of_equalities
    (fiber : FiberColor (LinePartitionG G H))
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1)
    (hendpoint :
      rightFiniteRootAtom G H Ctxt i y y =
          rightFiniteRootAtom G H Ctxt i z z ∧
        rightFiniteRootAtom G H Ctxt i y z =
          rightFiniteRootAtom G H Ctxt i z y) :
    (rightEqualFiberEdgeReadout G H Ctxt fiber i :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
        rightFiniteRootAtom G H Ctxt i y z := by
  let Z := rightFiniteRootAtom G H Ctxt i
  have hfull := unsignedIncidence_compression_diagonal_of_endpoints
    H Z hyz hy hz
  have hdiagFull := unsignedIncidence_compression_diagonal_of_endpoints
    H (coordinateDiagonal Z) hyz hy hz
  have hfullElement :
      (rightCompression G H Ctxt none none
        (rightFiniteRootAtomElement G H Ctxt i) :
          Matrix H.edgeSet H.edgeSet Real) edge edge =
        Z y y + Z y z + Z z y + Z z z := by
    change (Matrix.transpose (unsignedIncidenceMatrix H) * Z *
      unsignedIncidenceMatrix H) edge edge = _
    exact hfull
  have hdiagElement :
      (rightCompression G H Ctxt none none
        (rightDiagonalRootAtomElement G H Ctxt i) :
          Matrix H.edgeSet H.edgeSet Real) edge edge = Z y y + Z z z := by
    change (Matrix.transpose (unsignedIncidenceMatrix H) *
      coordinateDiagonal Z * unsignedIncidenceMatrix H) edge edge = _
    rw [hdiagFull, coordinateDiagonal_apply_same,
      coordinateDiagonal_apply_same,
      coordinateDiagonal_apply_of_ne _ hyz,
      coordinateDiagonal_apply_of_ne _ (Ne.symm hyz)]
    ring
  change (2 : Real)⁻¹ *
    ((rightFiberProjector G H Ctxt fiber :
        Matrix H.edgeSet H.edgeSet Real) edge edge *
      ((rightCompression G H Ctxt none none
          (rightFiniteRootAtomElement G H Ctxt i) :
            Matrix H.edgeSet H.edgeSet Real) edge edge -
        (rightCompression G H Ctxt none none
          (rightDiagonalRootAtomElement G H Ctxt i) :
            Matrix H.edgeSet H.edgeSet Real) edge edge)) = Z y z
  rw [rightFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_same, if_pos hedge,
    hfullElement, hdiagElement]
  have hsym : Z y z = Z z y := hendpoint.2
  rw [← hsym]
  ring

/-- Right readout formula supplied by the transported equal-fiber
cancellation theorem. -/
theorem rightEqualFiberEdgeReadout_apply_same_of_endpoints
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (i : ConcreteRootAtomIndex G H Ctxt)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1) :
    (rightEqualFiberEdgeReadout G H Ctxt fiber i :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
        rightFiniteRootAtom G H Ctxt i y z := by
  apply rightEqualFiberEdgeReadout_apply_same_of_endpoints_of_equalities
    G H Ctxt fiber i hedge hyz hy hz
  exact equalFiber_rightRootSpace_endpoint_equalities G H Ctxt fiber hdiag
    (rightFiniteRootAtom_mem_rootSpace G H Ctxt i) hedge hyz hy hz

/-- Joint interpolation of all equal-fiber readouts on the left line algebra. -/
def leftEqualFiberReadoutJoint
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
    (fun i => leftEqualFiberEdgeReadout G H Ctxt fiber i) lambda

/-- The matching transported joint interpolation. -/
def rightEqualFiberReadoutJoint
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightFrame G H Ctxt).lineAlgebra :=
  StableLineSelector.joint (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
    (fun i => rightEqualFiberEdgeReadout G H Ctxt fiber i) lambda

/-- The actual equal-fiber line selector. The extra intersection with `D_alpha` is
essential when every requested readout value is zero: it rules out all
ordered line pairs outside the selected diagonal fiber. -/
def leftEqualFiberLineSelector
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftFrame G H Ctxt).lineAlgebra :=
  leftLineHadamard G H Ctxt (leftFiberProjector G H Ctxt fiber)
    (leftEqualFiberReadoutJoint G H Ctxt fiber lambda)

/-- The transported right equal-fiber line selector. -/
def rightEqualFiberLineSelector
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightFrame G H Ctxt).lineAlgebra :=
  rightLineHadamard G H Ctxt (rightFiberProjector G H Ctxt fiber)
    (rightEqualFiberReadoutJoint G H Ctxt fiber lambda)

theorem lineEquiv_leftEqualFiberReadoutJoint
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    lineEquiv G H Ctxt
        (leftEqualFiberReadoutJoint G H Ctxt fiber lambda) =
      rightEqualFiberReadoutJoint G H Ctxt fiber lambda := by
  unfold leftEqualFiberReadoutJoint rightEqualFiberReadoutJoint
  rw [lineEquiv_joint]
  congr 1
  funext i
  exact lineEquiv_leftEqualFiberEdgeReadout G H Ctxt fiber i

/-- Exact transport of the fiberwise diagonal line selector. -/
theorem lineEquiv_leftEqualFiberLineSelector
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    lineEquiv G H Ctxt
        (leftEqualFiberLineSelector G H Ctxt fiber lambda) =
      rightEqualFiberLineSelector G H Ctxt fiber lambda := by
  unfold leftEqualFiberLineSelector rightEqualFiberLineSelector
  rw [lineEquiv_leftLineHadamard,
    lineEquiv_leftFiberProjector G H Ctxt fiber,
    lineEquiv_leftEqualFiberReadoutJoint G H Ctxt fiber lambda]

/-- Diagonal entry formula for the left line selector before specializing
the equal-fiber readouts to endpoint values. -/
theorem leftEqualFiberLineSelector_apply_same
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    (edge : G.edgeSet) :
    (leftEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if edge ∈ edgeFiber G (LinePartitionG G H) fiber ∧
          ∀ i, (leftEqualFiberEdgeReadout G H Ctxt fiber i :
            Matrix G.edgeSet G.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  change
    (leftFiberProjector G H Ctxt fiber :
        Matrix G.edgeSet G.edgeSet Real) edge edge *
      (leftEqualFiberReadoutJoint G H Ctxt fiber lambda :
        Matrix G.edgeSet G.edgeSet Real) edge edge = _
  rw [leftFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_same]
  unfold leftEqualFiberReadoutJoint
  rw [StableLineSelector.joint_coe]
  rw [ILGProof.Matrix.jointLevelIndicator_univ_apply]
  by_cases hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber
  · simp [hedge]
  · simp [hedge]

/-- Diagonal entry formula for the transported right line selector. -/
theorem rightEqualFiberLineSelector_apply_same
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    (edge : H.edgeSet) :
    (rightEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if edge ∈ edgeFiber H (LinePartitionH G H)
            ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber) ∧
          ∀ i, (rightEqualFiberEdgeReadout G H Ctxt fiber i :
            Matrix H.edgeSet H.edgeSet Real) edge edge = lambda i
        then 1 else 0 := by
  change
    (rightFiberProjector G H Ctxt fiber :
        Matrix H.edgeSet H.edgeSet Real) edge edge *
      (rightEqualFiberReadoutJoint G H Ctxt fiber lambda :
        Matrix H.edgeSet H.edgeSet Real) edge edge = _
  rw [rightFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_same]
  unfold rightEqualFiberReadoutJoint
  rw [StableLineSelector.joint_coe]
  rw [ILGProof.Matrix.jointLevelIndicator_univ_apply]
  by_cases hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
  · simp [hedge]
  · simp [hedge]

/-- The line selector is diagonal. -/
theorem leftEqualFiberLineSelector_apply_of_ne
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {edge other : G.edgeSet} (hne : edge ≠ other) :
    (leftEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix G.edgeSet G.edgeSet Real) edge other = 0 := by
  rw [leftEqualFiberLineSelector, leftLineHadamard_coe,
    Matrix.hadamard_apply, leftFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_of_ne _ hne]
  ring

/-- The transported right line selector is diagonal. -/
theorem rightEqualFiberLineSelector_apply_of_ne
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {edge other : H.edgeSet} (hne : edge ≠ other) :
    (rightEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix H.edgeSet H.edgeSet Real) edge other = 0 := by
  rw [rightEqualFiberLineSelector, rightLineHadamard_coe,
    Matrix.hadamard_apply, rightFiberProjector_coe G H Ctxt fiber,
    vertexClassProjector_apply_of_ne _ hne]
  ring

/-- On an equal fiber, the selector is exactly the complete canonical
ordered-pair profile test at either orientation of each selected root edge. -/
theorem leftEqualFiberLineSelector_apply_same_of_endpoints
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) fiber)
    {u w : X} (huw : u ≠ w) (hu : u ∈ edge.1) (hw : w ∈ edge.1) :
    (leftEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix G.edgeSet G.edgeSet Real) edge edge =
      if ∀ i, leftFiniteRootAtom G H Ctxt i u w = lambda i
        then 1 else 0 := by
  rw [leftEqualFiberLineSelector_apply_same G H Ctxt fiber lambda edge]
  simp only [hedge, true_and]
  congr 1
  apply propext
  apply forall_congr'
  intro i
  rw [leftEqualFiberEdgeReadout_apply_same_of_endpoints G H Ctxt fiber
    hdiag i hedge huw hu hw]

/-- Right selector specialization assuming the endpoint equalities for
the canonical atom family. -/
theorem rightEqualFiberLineSelector_apply_same_of_endpoints_of_equalities
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1)
    (hendpoint : ∀ i,
      rightFiniteRootAtom G H Ctxt i y y =
          rightFiniteRootAtom G H Ctxt i z z ∧
        rightFiniteRootAtom G H Ctxt i y z =
          rightFiniteRootAtom G H Ctxt i z y) :
    (rightEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if ∀ i, rightFiniteRootAtom G H Ctxt i y z = lambda i
        then 1 else 0 := by
  rw [rightEqualFiberLineSelector_apply_same G H Ctxt fiber lambda edge]
  simp only [hedge, true_and]
  congr 1
  apply propext
  apply forall_congr'
  intro i
  rw [rightEqualFiberEdgeReadout_apply_same_of_endpoints_of_equalities
    G H Ctxt fiber i hedge hyz hy hz (hendpoint i)]

/-- Exact right selector specialization obtained from transported endpoint symmetry. -/
theorem rightEqualFiberLineSelector_apply_same_of_endpoints
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber))
    {y z : Y} (hyz : y ≠ z) (hy : y ∈ edge.1) (hz : z ∈ edge.1) :
    (rightEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix H.edgeSet H.edgeSet Real) edge edge =
      if ∀ i, rightFiniteRootAtom G H Ctxt i y z = lambda i
        then 1 else 0 := by
  apply rightEqualFiberLineSelector_apply_same_of_endpoints_of_equalities
    G H Ctxt fiber lambda hedge hyz hy hz
  intro i
  exact equalFiber_rightRootSpace_endpoint_equalities G H Ctxt fiber hdiag
    (rightFiniteRootAtom_mem_rootSpace G H Ctxt i) hedge hyz hy hz

/-- The left symmetric equal-fiber ordered root-edge cell, bundled in the recovered
root algebra. -/
def leftEqualFiberOrderedEdgeCell
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    LeftRootAlgebra G H Ctxt :=
  let carrier := leftSandwich G H Ctxt
    (leftEqualFiberLineSelector G H Ctxt fiber lambda)
  carrier - leftCoordinateDiagonalLinearMap G H Ctxt carrier

/-- The transported right equal-fiber cell. -/
def rightEqualFiberOrderedEdgeCell
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    RightRootAlgebra G H Ctxt :=
  let carrier := rightSandwich G H Ctxt
    (rightEqualFiberLineSelector G H Ctxt fiber lambda)
  carrier - rightCoordinateDiagonalLinearMap G H Ctxt carrier

/-- Exact `Omega` transport of the equal-fiber cell. -/
theorem Omega_leftEqualFiberOrderedEdgeCell
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    Omega G H Ctxt (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda) =
      rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda := by
  unfold leftEqualFiberOrderedEdgeCell rightEqualFiberOrderedEdgeCell
  rw [map_sub, Omega_leftSandwich,
    lineEquiv_leftEqualFiberLineSelector G H Ctxt fiber lambda,
    Omega_coordinateDiagonal, Omega_leftSandwich,
    lineEquiv_leftEqualFiberLineSelector G H Ctxt fiber lambda]

/-- Literal raw-matrix form of the equal-fiber cell on the left. -/
theorem leftEqualFiberOrderedEdgeCell_coe
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real) =
      unsignedIncidenceMatrix G *
          (leftEqualFiberLineSelector G H Ctxt fiber lambda :
            Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix G) -
        coordinateDiagonal
          (unsignedIncidenceMatrix G *
            (leftEqualFiberLineSelector G H Ctxt fiber lambda :
              Matrix G.edgeSet G.edgeSet Real) *
            Matrix.transpose (unsignedIncidenceMatrix G)) := by
  unfold leftEqualFiberOrderedEdgeCell
  rw [Subalgebra.coe_sub]
  change
    (leftSandwich G H Ctxt
        (leftEqualFiberLineSelector G H Ctxt fiber lambda) :
      Matrix X X Real) -
      coordinateDiagonal
        (leftSandwich G H Ctxt
          (leftEqualFiberLineSelector G H Ctxt fiber lambda) :
            Matrix X X Real) = _
  rw [leftSandwich_coe]

/-- The analogous literal raw-matrix form on the right. -/
theorem rightEqualFiberOrderedEdgeCell_coe
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix Y Y Real) =
      unsignedIncidenceMatrix H *
          (rightEqualFiberLineSelector G H Ctxt fiber lambda :
            Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose (unsignedIncidenceMatrix H) -
        coordinateDiagonal
          (unsignedIncidenceMatrix H *
            (rightEqualFiberLineSelector G H Ctxt fiber lambda :
              Matrix H.edgeSet H.edgeSet Real) *
            Matrix.transpose (unsignedIncidenceMatrix H)) := by
  unfold rightEqualFiberOrderedEdgeCell
  rw [Subalgebra.coe_sub]
  change
    (rightSandwich G H Ctxt
        (rightEqualFiberLineSelector G H Ctxt fiber lambda) :
      Matrix Y Y Real) -
      coordinateDiagonal
        (rightSandwich G H Ctxt
          (rightEqualFiberLineSelector G H Ctxt fiber lambda) :
            Matrix Y Y Real) = _
  rw [rightSandwich_coe]

/-- Membership of the exact raw equal-fiber matrix is immediate from its bundled
construction. -/
theorem leftEqualFiberOrderedEdgeCell_mem_rootSpace
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real) ∈
      (leftFrame G H Ctxt).rootSpace :=
  (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda).property

theorem rightEqualFiberOrderedEdgeCell_mem_rootSpace
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix Y Y Real) ∈
      (rightFrame G H Ctxt).rootSpace :=
  (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda).property

omit Ctxt

/-- A diagonal line weight sandwiched by unsigned incidence is the weighted
sum over root edges incident to both vertices. -/
theorem unsignedIncidence_diagonalSandwich_apply
    (P : Matrix G.edgeSet G.edgeSet Real) (hP : P.IsDiag)
    (u w : X) :
    (unsignedIncidenceMatrix G * P *
      Matrix.transpose (unsignedIncidenceMatrix G)) u w =
      ∑ edge : G.edgeSet,
        unsignedIncidenceMatrix G u edge * P edge edge *
          unsignedIncidenceMatrix G w edge := by
  classical
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  apply Finset.sum_congr rfl
  intro edge _
  have hinner :
      (∑ other : G.edgeSet,
          unsignedIncidenceMatrix G u other * P other edge) =
        unsignedIncidenceMatrix G u edge * P edge edge := by
    apply Finset.sum_eq_single edge
    · intro other _ hne
      rw [hP hne]
      ring
    · simp
  rw [hinner]

/-- A diagonal line weight sandwiched by unsigned incidence reads the unique
root edge between two adjacent distinct vertices. -/
theorem unsignedIncidence_diagonalSandwich_apply_of_adj
    (P : Matrix G.edgeSet G.edgeSet Real) (hP : P.IsDiag)
    {u w : X} (huw : G.Adj u w) :
    (unsignedIncidenceMatrix G * P *
      Matrix.transpose (unsignedIncidenceMatrix G)) u w =
        P (⟨s(u, w), huw⟩ : G.edgeSet) (⟨s(u, w), huw⟩ : G.edgeSet) := by
  classical
  let edgeUW : G.edgeSet := ⟨s(u, w), huw⟩
  rw [unsignedIncidence_diagonalSandwich_apply G P hP]
  calc
    (∑ edge : G.edgeSet,
        unsignedIncidenceMatrix G u edge * P edge edge *
          unsignedIncidenceMatrix G w edge) =
        unsignedIncidenceMatrix G u edgeUW * P edgeUW edgeUW *
          unsignedIncidenceMatrix G w edgeUW := by
      apply Finset.sum_eq_single edgeUW
      · intro edge _ hedgeNe
        by_cases hu : u ∈ edge.1
        · by_cases hw : w ∈ edge.1
          · exfalso
            apply hedgeNe
            apply Subtype.ext
            exact (Sym2.mem_and_mem_iff huw.ne).mp ⟨hu, hw⟩
          · rw [unsignedIncidenceMatrix_apply]
            simp [hw]
        · rw [unsignedIncidenceMatrix_apply]
          simp [hu]
      · simp
    _ = P edgeUW edgeUW := by
      simp [edgeUW, unsignedIncidenceMatrix_apply]

/-- With distinct nonadjacent endpoints there is no common root edge, so a
diagonal line sandwich vanishes. -/
theorem unsignedIncidence_diagonalSandwich_apply_of_not_adj
    (P : Matrix G.edgeSet G.edgeSet Real) (hP : P.IsDiag)
    {u w : X} (huw : u ≠ w) (hadj : ¬G.Adj u w) :
    (unsignedIncidenceMatrix G * P *
      Matrix.transpose (unsignedIncidenceMatrix G)) u w = 0 := by
  classical
  rw [unsignedIncidence_diagonalSandwich_apply G P hP]
  apply Finset.sum_eq_zero
  intro edge _
  by_cases hu : u ∈ edge.1
  · by_cases hw : w ∈ edge.1
    · exact (hadj (G.adj_of_mem_incidenceSet huw
        ⟨edge.2, hu⟩ ⟨edge.2, hw⟩)).elim
    · rw [unsignedIncidenceMatrix_apply]
      simp [hw]
  · rw [unsignedIncidenceMatrix_apply]
    simp [hu]

include Ctxt

theorem leftEqualFiberLineSelector_isDiag
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix G.edgeSet G.edgeSet Real).IsDiag := by
  intro edge other hne
  exact leftEqualFiberLineSelector_apply_of_ne G H Ctxt fiber lambda hne

/-- Exact canonical-pair-profile formula for the left equal-fiber cell. It selects
both orientations of precisely those root edges in the equal fiber whose
complete finite-atom profile is `lambda`. -/
theorem leftEqualFiberOrderedEdgeCell_apply_of_ne
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {u w : X} (huw : u ≠ w) :
    (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real)
        u w =
      if hadj : G.Adj u w then
        if (⟨s(u, w), hadj⟩ : G.edgeSet) ∈
              edgeFiber G (LinePartitionG G H) fiber ∧
            ∀ i, leftFiniteRootAtom G H Ctxt i u w = lambda i
          then 1 else 0
      else 0 := by
  rw [leftEqualFiberOrderedEdgeCell_coe G H Ctxt fiber lambda]
  simp only [Matrix.sub_apply]
  rw [coordinateDiagonal_apply_of_ne _ huw, sub_zero]
  by_cases hadj : G.Adj u w
  · rw [unsignedIncidence_diagonalSandwich_apply_of_adj G
      (leftEqualFiberLineSelector G H Ctxt fiber lambda)
      (leftEqualFiberLineSelector_isDiag G H Ctxt fiber lambda) hadj]
    simp only [dif_pos hadj]
    let edgeUW : G.edgeSet := ⟨s(u, w), hadj⟩
    have hu : u ∈ edgeUW.1 := by simp [edgeUW]
    have hw : w ∈ edgeUW.1 := by simp [edgeUW]
    by_cases hedge : edgeUW ∈ edgeFiber G (LinePartitionG G H) fiber
    · rw [leftEqualFiberLineSelector_apply_same_of_endpoints G H Ctxt
        fiber hdiag lambda hedge hadj.ne hu hw]
      simp [edgeUW, hedge]
    · rw [leftEqualFiberLineSelector_apply_same G H Ctxt fiber lambda
        edgeUW]
      simp [edgeUW, hedge]
  · rw [unsignedIncidence_diagonalSandwich_apply_of_not_adj G
      (leftEqualFiberLineSelector G H Ctxt fiber lambda)
      (leftEqualFiberLineSelector_isDiag G H Ctxt fiber lambda) huw hadj]
    simp [hadj]

/-- The equal-fiber cell removes every diagonal entry. -/
@[simp]
theorem leftEqualFiberOrderedEdgeCell_apply_same
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) (u : X) :
    (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real)
      u u = 0 := by
  rw [leftEqualFiberOrderedEdgeCell_coe G H Ctxt fiber lambda]
  simp only [Matrix.sub_apply, coordinateDiagonal_apply_same, sub_self]

/-- Exact fiberwise portion of the common distance-one profile-cell
definition. -/
def leftEqualFiberProfileCellMatrix
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix X X Real :=
  fun u w =>
    if hadj : G.Adj u w then
      if (⟨s(u, w), hadj⟩ : G.edgeSet) ∈
            edgeFiber G (LinePartitionG G H) fiber ∧
          leftRootPairProfile G H Ctxt u w = lambda
        then 1 else 0
    else 0

/-- The bundled equal-fiber construction is literally the canonical fiberwise
distance-one profile cell. -/
theorem leftEqualFiberOrderedEdgeCell_coe_eq_profileCell
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real) =
      leftEqualFiberProfileCellMatrix G H Ctxt fiber lambda := by
  classical
  ext u w
  by_cases huw : u = w
  · subst w
    rw [leftEqualFiberOrderedEdgeCell_apply_same]
    simp [leftEqualFiberProfileCellMatrix]
  · rw [leftEqualFiberOrderedEdgeCell_apply_of_ne G H Ctxt fiber hdiag
      lambda huw]
    unfold leftEqualFiberProfileCellMatrix
    by_cases hadj : G.Adj u w
    · simp only [dif_pos hadj]
      congr 1
      apply propext
      constructor
      · rintro ⟨hedge, hprofile⟩
        refine ⟨hedge, ?_⟩
        funext i
        exact hprofile i
      · rintro ⟨hedge, hprofile⟩
        refine ⟨hedge, ?_⟩
        intro i
        exact congrFun hprofile i
    · simp [hadj]

/-- The equal-fiber cell is symmetric as a matrix, hence represents both
orientations of every selected root edge. -/
theorem leftEqualFiberOrderedEdgeCell_symmetric
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) :
    Matrix.transpose
        (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real) =
      (leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix X X Real) := by
  let P : Matrix G.edgeSet G.edgeSet Real :=
    leftEqualFiberLineSelector G H Ctxt fiber lambda
  have hP : P.IsDiag := leftEqualFiberLineSelector_isDiag G H Ctxt fiber lambda
  have hPtranspose : Matrix.transpose P = P := by
    rw [← hP.diagonal_diag]
    simp
  let carrier : Matrix X X Real :=
    unsignedIncidenceMatrix G * P *
      Matrix.transpose (unsignedIncidenceMatrix G)
  have hcarrier : Matrix.transpose carrier = carrier := by
    simp only [carrier, Matrix.transpose_mul, Matrix.transpose_transpose,
      hPtranspose, Matrix.mul_assoc]
  rw [leftEqualFiberOrderedEdgeCell_coe]
  change Matrix.transpose (carrier - coordinateDiagonal carrier) =
    carrier - coordinateDiagonal carrier
  rw [Matrix.transpose_sub, hcarrier]
  congr 1
  ext u w
  by_cases huw : u = w
  · subst w
    simp only [Matrix.transpose_apply, coordinateDiagonal_apply_same]
  · rw [Matrix.transpose_apply, coordinateDiagonal_apply_of_ne _ (Ne.symm huw),
      coordinateDiagonal_apply_of_ne _ huw]

/-- The transported right selector is diagonal. -/
theorem rightEqualFiberLineSelector_isDiag
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightEqualFiberLineSelector G H Ctxt fiber lambda :
      Matrix H.edgeSet H.edgeSet Real).IsDiag := by
  intro edge other hne
  exact rightEqualFiberLineSelector_apply_of_ne G H Ctxt fiber lambda hne

/-- Exact right-root off-diagonal formula for the transported equal-fiber cell. -/
theorem rightEqualFiberOrderedEdgeCell_apply_of_ne
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {y z : Y} (hyz : y ≠ z) :
    (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix Y Y Real)
        y z =
      if hadj : H.Adj y z then
        if (⟨s(y, z), hadj⟩ : H.edgeSet) ∈
              edgeFiber H (LinePartitionH G H)
                ((lineBasisBridge G H Ctxt.lineEquivalent
                  ).fiberColorEquiv fiber) ∧
            ∀ i, rightFiniteRootAtom G H Ctxt i y z = lambda i
          then 1 else 0
      else 0 := by
  rw [rightEqualFiberOrderedEdgeCell_coe G H Ctxt fiber lambda]
  simp only [Matrix.sub_apply]
  rw [coordinateDiagonal_apply_of_ne _ hyz, sub_zero]
  by_cases hadj : H.Adj y z
  · rw [unsignedIncidence_diagonalSandwich_apply_of_adj H
      (rightEqualFiberLineSelector G H Ctxt fiber lambda)
      (rightEqualFiberLineSelector_isDiag G H Ctxt fiber lambda) hadj]
    simp only [dif_pos hadj]
    let edgeYZ : H.edgeSet := ⟨s(y, z), hadj⟩
    have hy : y ∈ edgeYZ.1 := by simp [edgeYZ]
    have hz : z ∈ edgeYZ.1 := by simp [edgeYZ]
    by_cases hedge : edgeYZ ∈ edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber)
    · rw [rightEqualFiberLineSelector_apply_same_of_endpoints G H Ctxt
        fiber hdiag lambda hedge hadj.ne hy hz]
      simp [edgeYZ, hedge]
    · rw [rightEqualFiberLineSelector_apply_same G H Ctxt fiber lambda
        edgeYZ]
      simp [edgeYZ, hedge]
  · rw [unsignedIncidence_diagonalSandwich_apply_of_not_adj H
      (rightEqualFiberLineSelector G H Ctxt fiber lambda)
      (rightEqualFiberLineSelector_isDiag G H Ctxt fiber lambda) hyz hadj]
    simp [hadj]

/-- The equal-fiber cell removes every right-root diagonal entry. -/
@[simp]
theorem rightEqualFiberOrderedEdgeCell_apply_same
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) (y : Y) :
    (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix Y Y Real)
      y y = 0 := by
  rw [rightEqualFiberOrderedEdgeCell_coe G H Ctxt fiber lambda]
  simp only [Matrix.sub_apply, coordinateDiagonal_apply_same, sub_self]

/-- Exact fiberwise portion of the common right distance-one profile cell. -/
def rightEqualFiberProfileCellMatrix
    (fiber : FiberColor (LinePartitionG G H))
    (lambda : ConcreteRootProfile G H Ctxt) : Matrix Y Y Real :=
  fun y z =>
    if hadj : H.Adj y z then
      if (⟨s(y, z), hadj⟩ : H.edgeSet) ∈
            edgeFiber H (LinePartitionH G H)
              ((lineBasisBridge G H Ctxt.lineEquivalent
                ).fiberColorEquiv fiber) ∧
          rightRootPairProfile G H Ctxt y z = lambda
        then 1 else 0
    else 0

/-- The transported equal-fiber construction is literally the right canonical
fiberwise distance-one profile cell. -/
theorem rightEqualFiberOrderedEdgeCell_coe_eq_profileCell
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) :
    (rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda : Matrix Y Y Real) =
      rightEqualFiberProfileCellMatrix G H Ctxt fiber lambda := by
  classical
  ext y z
  by_cases hyz : y = z
  · subst z
    rw [rightEqualFiberOrderedEdgeCell_apply_same]
    simp [rightEqualFiberProfileCellMatrix]
  · rw [rightEqualFiberOrderedEdgeCell_apply_of_ne G H Ctxt fiber hdiag
      lambda hyz]
    unfold rightEqualFiberProfileCellMatrix
    by_cases hadj : H.Adj y z
    · simp only [dif_pos hadj]
      congr 1
      apply propext
      constructor
      · rintro ⟨hedge, hprofile⟩
        refine ⟨hedge, ?_⟩
        funext i
        exact hprofile i
      · rintro ⟨hedge, hprofile⟩
        refine ⟨hedge, ?_⟩
        intro i
        exact congrFun hprofile i
    · simp [hadj]

/-- Exact left fiberwise profile cells lie in the recovered root space. -/
theorem leftEqualFiberProfileCellMatrix_mem_rootSpace
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) :
    leftEqualFiberProfileCellMatrix G H Ctxt fiber lambda ∈
      (leftFrame G H Ctxt).rootSpace := by
  rw [← leftEqualFiberOrderedEdgeCell_coe_eq_profileCell G H Ctxt fiber
    hdiag lambda]
  exact leftEqualFiberOrderedEdgeCell_mem_rootSpace G H Ctxt fiber lambda

/-- Exact right fiberwise profile cells lie in the transported root space. -/
theorem rightEqualFiberProfileCellMatrix_mem_rootSpace
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) :
    rightEqualFiberProfileCellMatrix G H Ctxt fiber lambda ∈
      (rightFrame G H Ctxt).rootSpace := by
  rw [← rightEqualFiberOrderedEdgeCell_coe_eq_profileCell G H Ctxt fiber
    hdiag lambda]
  exact rightEqualFiberOrderedEdgeCell_mem_rootSpace G H Ctxt fiber lambda

/-- Bundled exact left equal-fiber profile cell. -/
def leftEqualFiberProfileCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ⟨leftEqualFiberProfileCellMatrix G H Ctxt fiber lambda,
    leftEqualFiberProfileCellMatrix_mem_rootSpace G H Ctxt fiber hdiag lambda⟩

/-- Bundled exact right equal-fiber profile cell. -/
def rightEqualFiberProfileCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) : RightRootAlgebra G H Ctxt :=
  ⟨rightEqualFiberProfileCellMatrix G H Ctxt fiber lambda,
    rightEqualFiberProfileCellMatrix_mem_rootSpace G H Ctxt fiber hdiag lambda⟩

/-- Exact `Omega` transport of the common fiberwise pair-profile cell. -/
theorem Omega_leftEqualFiberProfileCellElement
    (fiber : FiberColor (LinePartitionG G H))
    (hdiag : (RecoveredProfileIncidenceSystem.endpointPair G H fiber).IsDiag)
    (lambda : ConcreteRootProfile G H Ctxt) :
    Omega G H Ctxt
        (leftEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda) =
      rightEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda := by
  have hleft :
      leftEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda =
        leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda := by
    apply Subtype.ext
    exact (leftEqualFiberOrderedEdgeCell_coe_eq_profileCell G H Ctxt fiber
      hdiag lambda).symm
  have hright :
      rightEqualFiberProfileCellElement G H Ctxt fiber hdiag lambda =
        rightEqualFiberOrderedEdgeCell G H Ctxt fiber lambda := by
    apply Subtype.ext
    exact (rightEqualFiberOrderedEdgeCell_coe_eq_profileCell G H Ctxt fiber
      hdiag lambda).symm
  rw [hleft, hright]
  exact Omega_leftEqualFiberOrderedEdgeCell G H Ctxt fiber lambda

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
