import ILGProof.BackwardTransfer.RecoveredRootBasicMatrices

/-!
# Recovered fiber degree and imbalance diagonals

This file constructs the fiber-count and signed fiber-imbalance matrices used
in Appendix A.4.  For every diagonal line fiber it constructs
the root diagonal of incident-edge counts.  For every unequal endpoint-dart
fiber it also constructs the signed endpoint-imbalance diagonal from the
synchronized signed incidence matrices.  All constructions are bundled in
the concrete root algebras and transported by `Omega`.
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

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- A stable diagonal relation matrix is exactly the coordinate projector
onto its diagonal fiber. -/
theorem diagonalRelationMatrix_eq_vertexClassProjector
    {Z C : Type*} [Fintype Z] [Fintype C]
    [DecidableEq Z] [DecidableEq C]
    (P : StablePairPartition Z C) (hEq : EqualityCompatible P)
    (fiber : FiberColor P) :
    P.relationMatrixReal fiber.1 =
      vertexClassProjector (P.diagonalFiberFinset fiber) := by
  classical
  ext x y
  by_cases hxy : x = y
  · subst y
    simp only [P.relationMatrixReal_apply,
      vertexClassProjector_apply_same,
      P.mem_diagonalFiberFinset_iff]
    rfl
  · rw [P.relationMatrixReal_apply,
      vertexClassProjector_apply_of_ne _ hxy]
    have hcolor : P.color x y ≠ fiber.1 := by
      intro h
      apply hxy
      apply (hEq.iff_of_color_eq
        (h.trans (P.color_representative fiber.1).symm)).mpr
      exact fiber.2
    rw [if_neg hcolor]

/-- Right multiplication by a diagonal class projector is the identity on
a matrix whose unsupported columns vanish. -/
theorem mul_vertexClassProjector_eq_self_of_columnSupport
    {A B : Type*} [Fintype B] [DecidableEq B]
    (M : Matrix A B Real) (E : Finset B)
    (hsupport : ∀ a b, b ∉ E → M a b = 0) :
    M * vertexClassProjector E = M := by
  ext a b
  unfold vertexClassProjector
  rw [Matrix.mul_diagonal]
  by_cases hb : b ∈ E
  · simp [hb]
  · simp [hb, hsupport a b hb]

/-- The transposed companion of column-support absorption. -/
theorem vertexClassProjector_mul_transpose_eq_transpose_of_columnSupport
    {A B : Type*} [Fintype B] [DecidableEq B]
    (M : Matrix A B Real) (E : Finset B)
    (hsupport : ∀ a b, b ∉ E → M a b = 0) :
    vertexClassProjector E * Matrix.transpose M = Matrix.transpose M := by
  ext b a
  unfold vertexClassProjector
  rw [Matrix.diagonal_mul]
  by_cases hb : b ∈ E
  · simp [hb]
  · simp [hb, hsupport a b hb]

/-- Symmetrizing unsigned incidence with a signed oriented-fiber incidence
produces the diagonal of signed row sums. -/
theorem unsigned_signed_symmetrization_eq_diagonal
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    (F : OrientedEdgeFiber K (Label := Bool)) :
    (2 : Real)⁻¹ •
        (unsignedIncidenceMatrix K *
            Matrix.transpose F.signedIncidenceMatrix +
          F.signedIncidenceMatrix *
            Matrix.transpose (unsignedIncidenceMatrix K)) =
      Matrix.diagonal fun u =>
        ∑ edge : K.edgeSet, F.signedIncidenceMatrix u edge := by
  classical
  ext u v
  by_cases huv : u = v
  · subst v
    simp only [Matrix.smul_apply, Matrix.add_apply, Matrix.mul_apply,
      Matrix.transpose_apply, Matrix.diagonal_apply_eq]
    have hleft :
        ∑ edge : K.edgeSet,
            unsignedIncidenceMatrix K u edge *
              F.signedIncidenceMatrix u edge =
          ∑ edge : K.edgeSet, F.signedIncidenceMatrix u edge := by
      apply Finset.sum_congr rfl
      intro edge _
      by_cases hu : u ∈ edge.1
      · simp [unsignedIncidenceMatrix_apply, hu]
      · rw [F.signedIncidenceMatrix_apply_of_not_incident hu]
        simp [unsignedIncidenceMatrix_apply, hu]
    have hright :
        ∑ edge : K.edgeSet,
            F.signedIncidenceMatrix u edge *
              unsignedIncidenceMatrix K u edge =
          ∑ edge : K.edgeSet, F.signedIncidenceMatrix u edge := by
      apply Finset.sum_congr rfl
      intro edge _
      by_cases hu : u ∈ edge.1
      · simp [unsignedIncidenceMatrix_apply, hu]
      · rw [F.signedIncidenceMatrix_apply_of_not_incident hu]
        simp [unsignedIncidenceMatrix_apply, hu]
    rw [hleft, hright]
    ring
  · simp only [Matrix.smul_apply, Matrix.add_apply, Matrix.mul_apply,
      Matrix.transpose_apply, Matrix.diagonal_apply_ne _ huv]
    rw [← Finset.sum_add_distrib]
    have hzero : ∀ edge : K.edgeSet,
        unsignedIncidenceMatrix K u edge *
              F.signedIncidenceMatrix v edge +
            F.signedIncidenceMatrix u edge *
              unsignedIncidenceMatrix K v edge = 0 := by
      intro edge
      by_cases hu : u ∈ edge.1
      · by_cases hv : v ∈ edge.1
        · rw [unsignedIncidenceMatrix_apply, if_pos hu,
            unsignedIncidenceMatrix_apply, if_pos hv]
          simp only [one_mul, mul_one]
          by_cases hedge : edge ∈ F.edges
          · have hopposite :=
              F.signedIncidenceMatrix_opposite_of_endpoints
                hedge huv hu hv
            rw [hopposite]
            ring
          · rw [F.signedIncidenceMatrix_apply_of_not_mem hedge,
              F.signedIncidenceMatrix_apply_of_not_mem hedge]
            ring
        · rw [F.signedIncidenceMatrix_apply_of_not_incident hv]
          simp [unsignedIncidenceMatrix_apply, hu, hv]
      · rw [F.signedIncidenceMatrix_apply_of_not_incident hu]
        simp [unsignedIncidenceMatrix_apply, hu]
    rw [Finset.sum_eq_zero fun edge _ => hzero edge]
    ring

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The diagonal stable relation selecting one `G`-side edge fiber. -/
def leftFiberProjector
    (fiber : FiberColor (LinePartitionG G H)) :
    (leftFrame G H Ctxt).lineAlgebra :=
  ⟨((LinePartitionG G H).relationMatrixBasis fiber.1 :
      Matrix G.edgeSet G.edgeSet Real),
    (LinePartitionG G H).relationMatrixBasis fiber.1 |>.property⟩

/-- The corresponding diagonal stable relation on `L(H)`. -/
def rightFiberProjector
    (fiber : FiberColor (LinePartitionG G H)) :
    (rightFrame G H Ctxt).lineAlgebra :=
  ⟨((LinePartitionH G H).relationMatrixBasis
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber).1 :
        Matrix H.edgeSet H.edgeSet Real),
    (LinePartitionH G H).relationMatrixBasis
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber).1
        |>.property⟩

theorem leftFiberProjector_coe
    (fiber : FiberColor (LinePartitionG G H)) :
    (leftFiberProjector G H Ctxt fiber :
        Matrix G.edgeSet G.edgeSet Real) =
      vertexClassProjector (edgeFiber G (LinePartitionG G H) fiber) := by
  rw [show (leftFiberProjector G H Ctxt fiber :
      Matrix G.edgeSet G.edgeSet Real) =
        (LinePartitionG G H).relationMatrixReal fiber.1 by
    exact (LinePartitionG G H).relationMatrixBasis_apply_coe fiber.1]
  rw [diagonalRelationMatrix_eq_vertexClassProjector
    (LinePartitionG G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP fiber]
  rfl

theorem rightFiberProjector_coe
    (fiber : FiberColor (LinePartitionG G H)) :
    (rightFiberProjector G H Ctxt fiber :
        Matrix H.edgeSet H.edgeSet Real) =
      vertexClassProjector
        (edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv
            fiber)) := by
  let transported :=
    (lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv fiber
  rw [show (rightFiberProjector G H Ctxt fiber :
      Matrix H.edgeSet H.edgeSet Real) =
        (LinePartitionH G H).relationMatrixReal transported.1 by
    exact (LinePartitionH G H).relationMatrixBasis_apply_coe transported.1]
  rw [diagonalRelationMatrix_eq_vertexClassProjector
    (LinePartitionH G H)
    (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ transported]
  rfl

theorem lineEquiv_leftFiberProjector
    (fiber : FiberColor (LinePartitionG G H)) :
    lineEquiv G H Ctxt (leftFiberProjector G H Ctxt fiber) =
      rightFiberProjector G H Ctxt fiber := by
  apply Subtype.ext
  change
    ((basisLinearEquiv (LinePartitionG G H) (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent)
        ((LinePartitionG G H).relationMatrixBasis fiber.1) :
      (LinePartitionH G H).coherentAlgebra) :
        Matrix H.edgeSet H.edgeSet Real) = _
  rw [basisLinearEquiv_relationMatrixBasis]
  congr 2

/-- The fiber-count diagonal `Delta_alpha` on the left root. -/
def leftFiberDegree
    (fiber : FiberColor (LinePartitionG G H)) :
    LeftRootAlgebra G H Ctxt :=
  ∑ profile, (profile.1 fiber : Real) •
    leftProjectorElement G H Ctxt profile

/-- The transported fiber-count diagonal on the right root. -/
def rightFiberDegree
    (fiber : FiberColor (LinePartitionG G H)) :
    RightRootAlgebra G H Ctxt :=
  ∑ profile, (profile.1 fiber : Real) •
    rightProjectorElement G H Ctxt profile

theorem leftFiberDegree_coe
    (fiber : FiberColor (LinePartitionG G H)) :
    (leftFiberDegree G H Ctxt fiber : Matrix X X Real) =
      Matrix.diagonal fun u =>
        (starProfile G (LinePartitionG G H) u fiber : Real) := by
  ext u w
  rw [show (leftFiberDegree G H Ctxt fiber : Matrix X X Real) u w =
      (∑ profile, (profile.1 fiber : Real) •
        (leftFrame G H Ctxt).projector profile) u w by
          simp [leftFiberDegree, leftProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_leftProjector_sum_apply G H Ctxt]
  by_cases huw : u = w
  · subst w
    rw [if_pos rfl]
    simp [RealizedStarProfileLabel.ofVertex, Matrix.diagonal]
  · rw [if_neg huw]
    simp [Matrix.diagonal_apply_ne _ huw]

theorem rightFiberDegree_coe
    (fiber : FiberColor (LinePartitionG G H)) :
    (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real) =
      Matrix.diagonal fun y =>
        (normalizedStarProfileH G H Ctxt.lineEquivalent y fiber : Real) := by
  ext y z
  rw [show (rightFiberDegree G H Ctxt fiber : Matrix Y Y Real) y z =
      (∑ profile, (profile.1 fiber : Real) •
        (rightFrame G H Ctxt).projector profile) y z by
          simp [rightFiberDegree, rightProjectorElement,
            ProfileOrientedRootFrame.projectorAtom],
    weighted_rightProjector_sum_apply G H Ctxt]
  by_cases hyz : y = z
  · subst z
    rw [if_pos rfl]
    simp [Matrix.diagonal]
  · rw [if_neg hyz]
    simp [Matrix.diagonal_apply_ne _ hyz]

theorem Omega_leftFiberDegree
    (fiber : FiberColor (LinePartitionG G H)) :
    Omega G H Ctxt (leftFiberDegree G H Ctxt fiber) =
      rightFiberDegree G H Ctxt fiber := by
  unfold leftFiberDegree rightFiberDegree
  simp only [map_sum, map_smul]
  apply Finset.sum_congr rfl
  intro profile _
  exact congrArg ((profile.1 fiber : Real) • ·)
    (ProfileRootAtomIndex.rootAlgebraEquiv_projectorAtom
      (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) profile)

/-! ## Unequal-fiber imbalance -/

/-- The signed fiber-imbalance element `Sigma_alpha`. -/
def leftFiberImbalance
    (index : (incidenceSystem G H Ctxt).Index) :
    LeftRootAlgebra G H Ctxt :=
  (2 : Real)⁻¹ •
    (leftUnblockedSandwich G H Ctxt none (some index)
        (leftFiberProjector G H Ctxt index.1) +
      leftUnblockedSandwich G H Ctxt (some index) none
        (leftFiberProjector G H Ctxt index.1))

/-- The synchronized right fiber-imbalance element. -/
def rightFiberImbalance
    (index : (incidenceSystem G H Ctxt).Index) :
    RightRootAlgebra G H Ctxt :=
  (2 : Real)⁻¹ •
    (rightUnblockedSandwich G H Ctxt none (some index)
        (rightFiberProjector G H Ctxt index.1) +
      rightUnblockedSandwich G H Ctxt (some index) none
        (rightFiberProjector G H Ctxt index.1))

/-- Literal left matrix formula for the fiber imbalance. -/
theorem leftFiberImbalance_coe
    (index : (incidenceSystem G H Ctxt).Index) :
    (leftFiberImbalance G H Ctxt index : Matrix X X Real) =
      (2 : Real)⁻¹ •
        ((leftFrame G H Ctxt).incidence none *
            (leftFiberProjector G H Ctxt index.1 :
              Matrix G.edgeSet G.edgeSet Real) *
            Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) +
          (leftFrame G H Ctxt).incidence (some index) *
            (leftFiberProjector G H Ctxt index.1 :
              Matrix G.edgeSet G.edgeSet Real) *
            Matrix.transpose ((leftFrame G H Ctxt).incidence none)) := by
  change (2 : Real)⁻¹ •
      ((leftUnblockedSandwich G H Ctxt none (some index)
          (leftFiberProjector G H Ctxt index.1) : Matrix X X Real) +
        (leftUnblockedSandwich G H Ctxt (some index) none
          (leftFiberProjector G H Ctxt index.1) : Matrix X X Real)) = _
  rw [leftUnblockedSandwich_coe, leftUnblockedSandwich_coe]

/-- Literal transported right matrix formula for the fiber imbalance. -/
theorem rightFiberImbalance_coe
    (index : (incidenceSystem G H Ctxt).Index) :
    (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) =
      (2 : Real)⁻¹ •
        ((rightFrame G H Ctxt).incidence none *
            (rightFiberProjector G H Ctxt index.1 :
              Matrix H.edgeSet H.edgeSet Real) *
            Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) +
          (rightFrame G H Ctxt).incidence (some index) *
            (rightFiberProjector G H Ctxt index.1 :
              Matrix H.edgeSet H.edgeSet Real) *
            Matrix.transpose ((rightFrame G H Ctxt).incidence none)) := by
  change (2 : Real)⁻¹ •
      ((rightUnblockedSandwich G H Ctxt none (some index)
          (rightFiberProjector G H Ctxt index.1) : Matrix Y Y Real) +
        (rightUnblockedSandwich G H Ctxt (some index) none
          (rightFiberProjector G H Ctxt index.1) : Matrix Y Y Real)) = _
  rw [rightUnblockedSandwich_coe, rightUnblockedSandwich_coe]

theorem Omega_leftFiberImbalance
    (index : (incidenceSystem G H Ctxt).Index) :
    Omega G H Ctxt (leftFiberImbalance G H Ctxt index) =
      rightFiberImbalance G H Ctxt index := by
  unfold leftFiberImbalance rightFiberImbalance
  rw [map_smul, map_add,
    Omega_leftUnblockedSandwich, Omega_leftUnblockedSandwich,
    lineEquiv_leftFiberProjector G H Ctxt index.1]

/-- A selected left signed-incidence column vanishes outside its fiber. -/
theorem leftSignedChoice_apply_of_not_mem
    (index : (incidenceSystem G H Ctxt).Index)
    {u : X} {edge : G.edgeSet}
    (hedge : edge ∉ edgeFiber G (LinePartitionG G H) index.1) :
    (leftFrame G H Ctxt).incidence (some index) u edge = 0 := by
  change (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).leftSignedIncidence u edge = 0
  unfold TransportedDartFiberOrientation.leftSignedIncidence
  exact (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).leftOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem hedge

/-- The synchronized right signed-incidence column has the corresponding
fiber support. -/
theorem rightSignedChoice_apply_of_not_mem
    (index : (incidenceSystem G H Ctxt).Index)
    {y : Y} {edge : H.edgeSet}
    (hedge : edge ∉ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv index.1)) :
    (rightFrame G H Ctxt).incidence (some index) y edge = 0 := by
  change (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).rightSignedIncidence y edge = 0
  unfold TransportedDartFiberOrientation.rightSignedIncidence
  exact (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
    ).rightOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem hedge

theorem leftSigned_mul_fiberProjector
    (index : (incidenceSystem G H Ctxt).Index) :
    (leftFrame G H Ctxt).incidence (some index) *
        (leftFiberProjector G H Ctxt index.1 :
          Matrix G.edgeSet G.edgeSet Real) =
      (leftFrame G H Ctxt).incidence (some index) := by
  rw [leftFiberProjector_coe G H Ctxt index.1]
  exact mul_vertexClassProjector_eq_self_of_columnSupport _ _
    (fun u edge hedge =>
      leftSignedChoice_apply_of_not_mem G H Ctxt index hedge)

theorem leftFiberProjector_mul_signedTranspose
    (index : (incidenceSystem G H Ctxt).Index) :
    (leftFiberProjector G H Ctxt index.1 :
        Matrix G.edgeSet G.edgeSet Real) *
        Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) =
      Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) := by
  rw [leftFiberProjector_coe G H Ctxt index.1]
  exact vertexClassProjector_mul_transpose_eq_transpose_of_columnSupport _ _
    (fun u edge hedge =>
      leftSignedChoice_apply_of_not_mem G H Ctxt index hedge)

theorem rightSigned_mul_fiberProjector
    (index : (incidenceSystem G H Ctxt).Index) :
    (rightFrame G H Ctxt).incidence (some index) *
        (rightFiberProjector G H Ctxt index.1 :
          Matrix H.edgeSet H.edgeSet Real) =
      (rightFrame G H Ctxt).incidence (some index) := by
  rw [rightFiberProjector_coe G H Ctxt index.1]
  exact mul_vertexClassProjector_eq_self_of_columnSupport _ _
    (fun y edge hedge =>
      rightSignedChoice_apply_of_not_mem G H Ctxt index hedge)

theorem rightFiberProjector_mul_signedTranspose
    (index : (incidenceSystem G H Ctxt).Index) :
    (rightFiberProjector G H Ctxt index.1 :
        Matrix H.edgeSet H.edgeSet Real) *
        Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) =
      Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) := by
  rw [rightFiberProjector_coe G H Ctxt index.1]
  exact vertexClassProjector_mul_transpose_eq_transpose_of_columnSupport _ _
    (fun y edge hedge =>
      rightSignedChoice_apply_of_not_mem G H Ctxt index hedge)

/-- The fiber projector in the imbalance construction can be absorbed into the supported signed
incidence matrix. -/
theorem leftFiberImbalance_coe_simplified
    (index : (incidenceSystem G H Ctxt).Index) :
    (leftFiberImbalance G H Ctxt index : Matrix X X Real) =
      (2 : Real)⁻¹ •
        ((leftFrame G H Ctxt).incidence none *
            Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) +
          (leftFrame G H Ctxt).incidence (some index) *
            Matrix.transpose ((leftFrame G H Ctxt).incidence none)) := by
  rw [leftFiberImbalance_coe G H Ctxt index]
  have hfirst :
      (leftFrame G H Ctxt).incidence none *
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) =
        (leftFrame G H Ctxt).incidence none *
          Matrix.transpose ((leftFrame G H Ctxt).incidence (some index)) := by
    rw [Matrix.mul_assoc,
      leftFiberProjector_mul_signedTranspose G H Ctxt index]
  have hsecond :
      (leftFrame G H Ctxt).incidence (some index) *
          (leftFiberProjector G H Ctxt index.1 :
            Matrix G.edgeSet G.edgeSet Real) *
          Matrix.transpose ((leftFrame G H Ctxt).incidence none) =
        (leftFrame G H Ctxt).incidence (some index) *
          Matrix.transpose ((leftFrame G H Ctxt).incidence none) := by
    rw [leftSigned_mul_fiberProjector G H Ctxt index]
  rw [hfirst, hsecond]

theorem rightFiberImbalance_coe_simplified
    (index : (incidenceSystem G H Ctxt).Index) :
    (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) =
      (2 : Real)⁻¹ •
        ((rightFrame G H Ctxt).incidence none *
            Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) +
          (rightFrame G H Ctxt).incidence (some index) *
            Matrix.transpose ((rightFrame G H Ctxt).incidence none)) := by
  rw [rightFiberImbalance_coe G H Ctxt index]
  have hfirst :
      (rightFrame G H Ctxt).incidence none *
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) =
        (rightFrame G H Ctxt).incidence none *
          Matrix.transpose ((rightFrame G H Ctxt).incidence (some index)) := by
    rw [Matrix.mul_assoc,
      rightFiberProjector_mul_signedTranspose G H Ctxt index]
  have hsecond :
      (rightFrame G H Ctxt).incidence (some index) *
          (rightFiberProjector G H Ctxt index.1 :
            Matrix H.edgeSet H.edgeSet Real) *
          Matrix.transpose ((rightFrame G H Ctxt).incidence none) =
        (rightFrame G H Ctxt).incidence (some index) *
          Matrix.transpose ((rightFrame G H Ctxt).incidence none) := by
    rw [rightSigned_mul_fiberProjector G H Ctxt index]
  rw [hfirst, hsecond]

/-- `Sigma_alpha` is diagonal, with diagonal equal to the signed dart count
at each root vertex. -/
theorem leftFiberImbalance_eq_diagonal
    (index : (incidenceSystem G H Ctxt).Index) :
    (leftFiberImbalance G H Ctxt index : Matrix X X Real) =
      Matrix.diagonal fun u =>
        ∑ edge : G.edgeSet,
          (leftFrame G H Ctxt).incidence (some index) u edge := by
  rw [leftFiberImbalance_coe_simplified G H Ctxt index]
  change (2 : Real)⁻¹ •
      (unsignedIncidenceMatrix G *
          Matrix.transpose
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).leftOrientedEdgeFiber.signedIncidenceMatrix +
        (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).leftOrientedEdgeFiber.signedIncidenceMatrix *
          Matrix.transpose (unsignedIncidenceMatrix G)) = _
  exact unsigned_signed_symmetrization_eq_diagonal G
    (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).leftOrientedEdgeFiber

theorem rightFiberImbalance_eq_diagonal
    (index : (incidenceSystem G H Ctxt).Index) :
    (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) =
      Matrix.diagonal fun y =>
        ∑ edge : H.edgeSet,
          (rightFrame G H Ctxt).incidence (some index) y edge := by
  rw [rightFiberImbalance_coe_simplified G H Ctxt index]
  change (2 : Real)⁻¹ •
      (unsignedIncidenceMatrix H *
          Matrix.transpose
            (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
              ).rightOrientedEdgeFiber.signedIncidenceMatrix +
        (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
            ).rightOrientedEdgeFiber.signedIncidenceMatrix *
          Matrix.transpose (unsignedIncidenceMatrix H)) = _
  exact unsigned_signed_symmetrization_eq_diagonal H
    (RecoveredProfileIncidenceSystem.orientation G H Ctxt index
      ).rightOrientedEdgeFiber

@[simp]
theorem leftFiberImbalance_apply_same
    (index : (incidenceSystem G H Ctxt).Index) (u : X) :
    (leftFiberImbalance G H Ctxt index : Matrix X X Real) u u =
      ∑ edge : G.edgeSet,
        (leftFrame G H Ctxt).incidence (some index) u edge := by
  rw [leftFiberImbalance_eq_diagonal]
  simp

theorem leftFiberImbalance_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    {u w : X} (huw : u ≠ w) :
    (leftFiberImbalance G H Ctxt index : Matrix X X Real) u w = 0 := by
  rw [leftFiberImbalance_eq_diagonal,
    Matrix.diagonal_apply_ne _ huw]

@[simp]
theorem rightFiberImbalance_apply_same
    (index : (incidenceSystem G H Ctxt).Index) (y : Y) :
    (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) y y =
      ∑ edge : H.edgeSet,
        (rightFrame G H Ctxt).incidence (some index) y edge := by
  rw [rightFiberImbalance_eq_diagonal]
  simp

theorem rightFiberImbalance_apply_of_ne
    (index : (incidenceSystem G H Ctxt).Index)
    {y z : Y} (hyz : y ≠ z) :
    (rightFiberImbalance G H Ctxt index : Matrix Y Y Real) y z = 0 := by
  rw [rightFiberImbalance_eq_diagonal,
    Matrix.diagonal_apply_ne _ hyz]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
