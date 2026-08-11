import ILGProof.BackwardTransfer.RecoveredRootDiagonalClosure
import ILGProof.Matrix.CommonDiagonalInterpolation

/-!
# Distance-zero complete root-profile cells

This file implements the distance-zero part of the profile-cell construction
following the diagonal-extraction lemma. Instead of choosing an arbitrary
basis of the recovered root space, it uses the canonical finite family
consisting of profile projectors
and normal atoms whose middle matrix is a stable line-relation basis element.
That family spans the full root space, so its joint level sets are exactly the
complete root-space profile cells.

For each atom, coordinate-diagonal extraction gives synchronized diagonal
elements. A common Lagrange node set contains the diagonal spectra on both
roots. Products of the resulting level selectors then construct the exact
joint cells using only ordinary matrix multiplication; no Hadamard closure is
assumed. The same polynomial expressions prove termwise transport by `Omega`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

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

/-- The canonical finite family of root atoms: projectors and normal atoms
whose middle line element is one stable-relation basis element. -/
abbrev ConcreteRootAtomIndex :=
  ProfileRootAtomIndex (RealizedStarProfileLabelG G H)
    (incidenceSystem G H Ctxt).Choice (LineColorG G H)

/-- Matrix realization of one canonical finite atom in the left root. -/
def leftFiniteRootAtom
    (i : ConcreteRootAtomIndex G H Ctxt) : Matrix X X Real :=
  ProfileRootAtomIndex.evalRootAtom (leftFrame G H Ctxt)
    (lineBasis G H Ctxt) i

/-- Matrix realization of the matching transported atom in the right root. -/
def rightFiniteRootAtom
    (i : ConcreteRootAtomIndex G H Ctxt) : Matrix Y Y Real :=
  ProfileRootAtomIndex.evalRootAtom (rightFrame G H Ctxt)
    (ProfileRootAtomIndex.transportedLineBasis
      (lineEquiv G H Ctxt) (lineBasis G H Ctxt)) i

theorem leftFiniteRootAtom_mem_rootSpace
    (i : ConcreteRootAtomIndex G H Ctxt) :
    leftFiniteRootAtom G H Ctxt i ∈ (leftFrame G H Ctxt).rootSpace := by
  cases i with
  | projector C =>
      exact (leftFrame G H Ctxt).projectorAtom_mem_rootSpace C
  | normal C D S T k =>
      exact (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D S T
        (lineBasis G H Ctxt k)

theorem rightFiniteRootAtom_mem_rootSpace
    (i : ConcreteRootAtomIndex G H Ctxt) :
    rightFiniteRootAtom G H Ctxt i ∈ (rightFrame G H Ctxt).rootSpace := by
  cases i with
  | projector C =>
      exact (rightFrame G H Ctxt).projectorAtom_mem_rootSpace C
  | normal C D S T k =>
      exact (rightFrame G H Ctxt).normalAtom_mem_rootSpace C D S T
        (ProfileRootAtomIndex.transportedLineBasis
          (lineEquiv G H Ctxt) (lineBasis G H Ctxt) k)

/-- A canonical finite left atom bundled in the recovered root algebra. -/
def leftFiniteRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ⟨leftFiniteRootAtom G H Ctxt i,
    leftFiniteRootAtom_mem_rootSpace G H Ctxt i⟩

/-- The matching canonical finite right atom bundled in its root algebra. -/
def rightFiniteRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) : RightRootAlgebra G H Ctxt :=
  ⟨rightFiniteRootAtom G H Ctxt i,
    rightFiniteRootAtom_mem_rootSpace G H Ctxt i⟩

theorem Omega_leftFiniteRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) :
    Omega G H Ctxt (leftFiniteRootAtomElement G H Ctxt i) =
      rightFiniteRootAtomElement G H Ctxt i := by
  exact ProfileRootAtomIndex.rootAlgebraEquiv_atom
    (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
    (lineBasis G H Ctxt) i
    (leftFiniteRootAtom_mem_rootSpace G H Ctxt i)
    (rightFiniteRootAtom_mem_rootSpace G H Ctxt i)

/-- The coordinate diagonal of one canonical left root atom, bundled in the
root algebra by diagonal extraction. -/
def leftDiagonalRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  leftCoordinateDiagonalLinearMap G H Ctxt
    (leftFiniteRootAtomElement G H Ctxt i)

/-- The matching transported coordinate diagonal. -/
def rightDiagonalRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) : RightRootAlgebra G H Ctxt :=
  rightCoordinateDiagonalLinearMap G H Ctxt
    (rightFiniteRootAtomElement G H Ctxt i)

theorem Omega_leftDiagonalRootAtomElement
    (i : ConcreteRootAtomIndex G H Ctxt) :
    Omega G H Ctxt (leftDiagonalRootAtomElement G H Ctxt i) =
      rightDiagonalRootAtomElement G H Ctxt i := by
  unfold leftDiagonalRootAtomElement rightDiagonalRootAtomElement
  rw [Omega_coordinateDiagonal G H Ctxt,
    Omega_leftFiniteRootAtomElement G H Ctxt i]

theorem leftDiagonalRootAtomElement_isDiag
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real).IsDiag := by
  change (coordinateDiagonal (leftFiniteRootAtom G H Ctxt i)).IsDiag
  unfold coordinateDiagonal
  exact Matrix.isDiag_diagonal _

theorem rightDiagonalRootAtomElement_isDiag
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real).IsDiag := by
  change (coordinateDiagonal (rightFiniteRootAtom G H Ctxt i)).IsDiag
  unfold coordinateDiagonal
  exact Matrix.isDiag_diagonal _

@[simp]
theorem leftDiagonalRootAtomElement_apply_same
    (i : ConcreteRootAtomIndex G H Ctxt) (x : X) :
    (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) x x =
      leftFiniteRootAtom G H Ctxt i x x := by
  exact coordinateDiagonal_apply_same _ _

@[simp]
theorem rightDiagonalRootAtomElement_apply_same
    (i : ConcreteRootAtomIndex G H Ctxt) (y : Y) :
    (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) y y =
      rightFiniteRootAtom G H Ctxt i y y := by
  exact coordinateDiagonal_apply_same _ _

/-- The union of the left and right diagonal value sets makes the Lagrange
coefficient list literally common on the two roots. -/
def rootAtomCommonDiagonalSpectrum
    (i : ConcreteRootAtomIndex G H Ctxt) : Finset Real :=
  diagonalValueSet
      (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) ∪
    diagonalValueSet
      (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real)

theorem leftDiagonalRootAtom_value_mem_commonSpectrum
    (i : ConcreteRootAtomIndex G H Ctxt) (x : X) :
    (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) x x ∈
      rootAtomCommonDiagonalSpectrum G H Ctxt i := by
  apply Finset.mem_union_left
  exact diagonal_value_mem_diagonalValueSet _ x

theorem rightDiagonalRootAtom_value_mem_commonSpectrum
    (i : ConcreteRootAtomIndex G H Ctxt) (y : Y) :
    (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) y y ∈
      rootAtomCommonDiagonalSpectrum G H Ctxt i := by
  apply Finset.mem_union_right
  exact diagonal_value_mem_diagonalValueSet _ y

/-- The common ordinary polynomial selecting one diagonal value of one left
root atom. -/
def leftDiagonalRootAtomLevelElement
    (i : ConcreteRootAtomIndex G H Ctxt) (a : Real) :
    LeftRootAlgebra G H Ctxt :=
  commonLagrangeLevelPolynomial
    (rootAtomCommonDiagonalSpectrum G H Ctxt i)
    (leftDiagonalRootAtomElement G H Ctxt i) a

/-- The synchronized level selector on the right. -/
def rightDiagonalRootAtomLevelElement
    (i : ConcreteRootAtomIndex G H Ctxt) (a : Real) :
    RightRootAlgebra G H Ctxt :=
  commonLagrangeLevelPolynomial
    (rootAtomCommonDiagonalSpectrum G H Ctxt i)
    (rightDiagonalRootAtomElement G H Ctxt i) a

theorem Omega_leftDiagonalRootAtomLevelElement
    (i : ConcreteRootAtomIndex G H Ctxt) (a : Real) :
    Omega G H Ctxt (leftDiagonalRootAtomLevelElement G H Ctxt i a) =
      rightDiagonalRootAtomLevelElement G H Ctxt i a := by
  unfold leftDiagonalRootAtomLevelElement rightDiagonalRootAtomLevelElement
  calc
    Omega G H Ctxt
        (commonLagrangeLevelPolynomial
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          (leftDiagonalRootAtomElement G H Ctxt i) a) =
      commonLagrangeLevelPolynomial
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          (Omega G H Ctxt (leftDiagonalRootAtomElement G H Ctxt i)) a := by
        exact ILGProof.Matrix.AlgHom.map_commonLagrangeLevelPolynomial
          (Omega G H Ctxt).toAlgHom _ _ _
    _ = commonLagrangeLevelPolynomial
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          (rightDiagonalRootAtomElement G H Ctxt i) a := by
      rw [Omega_leftDiagonalRootAtomElement G H Ctxt i]

theorem leftDiagonalRootAtomLevelElement_coe
    (i : ConcreteRootAtomIndex G H Ctxt) (a : Real) :
    (leftDiagonalRootAtomLevelElement G H Ctxt i a : Matrix X X Real) =
      diagonalLevelIndicator
        (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) a := by
  let A := LeftRootAlgebra G H Ctxt
  have hmap := ILGProof.Matrix.AlgHom.map_commonLagrangeLevelPolynomial
    (Subalgebra.val A)
    (rootAtomCommonDiagonalSpectrum G H Ctxt i)
    (leftDiagonalRootAtomElement G H Ctxt i) a
  calc
    (leftDiagonalRootAtomLevelElement G H Ctxt i a : Matrix X X Real) =
        commonDiagonalLagrangeLevelMatrix
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) a := by
      change (Subalgebra.val A)
          (commonLagrangeLevelPolynomial
            (rootAtomCommonDiagonalSpectrum G H Ctxt i)
            (leftDiagonalRootAtomElement G H Ctxt i) a) =
        commonLagrangeLevelPolynomial
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          ((Subalgebra.val A) (leftDiagonalRootAtomElement G H Ctxt i)) a
      exact hmap
    _ = diagonalLevelIndicator
          (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) a :=
      commonDiagonalLagrangeLevelMatrix_eq_indicator
        (rootAtomCommonDiagonalSpectrum G H Ctxt i)
        (leftDiagonalRootAtomElement_isDiag G H Ctxt i)
        (leftDiagonalRootAtom_value_mem_commonSpectrum G H Ctxt i) a

theorem rightDiagonalRootAtomLevelElement_coe
    (i : ConcreteRootAtomIndex G H Ctxt) (a : Real) :
    (rightDiagonalRootAtomLevelElement G H Ctxt i a : Matrix Y Y Real) =
      diagonalLevelIndicator
        (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) a := by
  let A := RightRootAlgebra G H Ctxt
  have hmap := ILGProof.Matrix.AlgHom.map_commonLagrangeLevelPolynomial
    (Subalgebra.val A)
    (rootAtomCommonDiagonalSpectrum G H Ctxt i)
    (rightDiagonalRootAtomElement G H Ctxt i) a
  calc
    (rightDiagonalRootAtomLevelElement G H Ctxt i a : Matrix Y Y Real) =
        commonDiagonalLagrangeLevelMatrix
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) a := by
      change (Subalgebra.val A)
          (commonLagrangeLevelPolynomial
            (rootAtomCommonDiagonalSpectrum G H Ctxt i)
            (rightDiagonalRootAtomElement G H Ctxt i) a) =
        commonLagrangeLevelPolynomial
          (rootAtomCommonDiagonalSpectrum G H Ctxt i)
          ((Subalgebra.val A) (rightDiagonalRootAtomElement G H Ctxt i)) a
      exact hmap
    _ = diagonalLevelIndicator
          (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) a :=
      commonDiagonalLagrangeLevelMatrix_eq_indicator
        (rootAtomCommonDiagonalSpectrum G H Ctxt i)
        (rightDiagonalRootAtomElement_isDiag G H Ctxt i)
        (rightDiagonalRootAtom_value_mem_commonSpectrum G H Ctxt i) a

/-- Deterministic order for the noncommutative-algebra product. Every factor
is diagonal, so the resulting matrix is order-independent. -/
def concreteRootAtomList : List (ConcreteRootAtomIndex G H Ctxt) :=
  Finset.univ.toList

/-- The exact left distance-zero joint cell for canonical atom-profile value
`lambda`. It is constructed solely with ordinary multiplication. -/
def leftDiagonalJointCell
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    LeftRootAlgebra G H Ctxt :=
  ((concreteRootAtomList G H Ctxt).map fun i =>
    leftDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).prod

/-- The matching right joint cell, using the same common polynomials and
profile vector. -/
def rightDiagonalJointCell
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    RightRootAlgebra G H Ctxt :=
  ((concreteRootAtomList G H Ctxt).map fun i =>
    rightDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).prod

theorem Omega_leftDiagonalJointCell
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    Omega G H Ctxt (leftDiagonalJointCell G H Ctxt lambda) =
      rightDiagonalJointCell G H Ctxt lambda := by
  unfold leftDiagonalJointCell rightDiagonalJointCell
  rw [map_list_prod]
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  exact Omega_leftDiagonalRootAtomLevelElement G H Ctxt i (lambda i)

/-- Coordinate-diagonal indicator of a complete finite matrix signature. -/
noncomputable def diagonalJointIndicator
    {I Z : Type*} [Fintype I] [DecidableEq Z]
    (F : I → Matrix Z Z Real) (a : I → Real) : Matrix Z Z Real := by
  classical
  exact Matrix.diagonal fun z => if ∀ i, F i z z = a i then 1 else 0

omit Ctxt in
private theorem rootCell_list_prod_diagonal
    {I Z : Type*} [Fintype Z] [DecidableEq Z]
    (l : List I) (g : I → Z → Real) :
    (l.map fun i => Matrix.diagonal (g i)).prod =
      Matrix.diagonal fun z => (l.map fun i => g i z).prod := by
  induction l with
  | nil => simp
  | cons i l ih =>
      simp [ih, Matrix.diagonal_mul_diagonal]

omit Ctxt in
private theorem full_indicator_scalar_product
    {I Z : Type*} [Fintype I]
    (F : I → Matrix Z Z Real) (a : I → Real) (z : Z) :
    (Finset.univ.toList.map fun i =>
      if F i z z = a i then (1 : Real) else 0).prod =
      if ∀ i, F i z z = a i then (1 : Real) else 0 := by
  classical
  rw [Finset.prod_map_toList]
  by_cases h : ∀ i, F i z z = a i
  · rw [if_pos h]
    exact Finset.prod_eq_one fun i _ => if_pos (h i)
  · rw [if_neg h]
    push Not at h
    obtain ⟨i, hi⟩ := h
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    exact if_neg hi

omit Ctxt in
/-- The deterministic ordinary product of all one-coordinate diagonal level
indicators is exactly their joint diagonal indicator. -/
theorem listProduct_diagonalLevelIndicator_eq_joint
    {I Z : Type*} [Fintype I] [Fintype Z] [DecidableEq Z]
    (F : I → Matrix Z Z Real) (a : I → Real) :
    (Finset.univ.toList.map fun i =>
        diagonalLevelIndicator (F i) (a i)).prod =
      diagonalJointIndicator F a := by
  classical
  unfold diagonalLevelIndicator diagonalJointIndicator
  rw [rootCell_list_prod_diagonal]
  congr 1
  funext z
  exact full_indicator_scalar_product F a z

include Ctxt

/-- Raw matrix form of the left distance-zero cell. -/
def leftDiagonalJointCellMatrix
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    Matrix X X Real :=
  diagonalJointIndicator (leftFiniteRootAtom G H Ctxt) lambda

/-- Raw matrix form of the transported right distance-zero cell. -/
def rightDiagonalJointCellMatrix
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    Matrix Y Y Real :=
  diagonalJointIndicator (rightFiniteRootAtom G H Ctxt) lambda

theorem leftDiagonalJointCell_coe
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (leftDiagonalJointCell G H Ctxt lambda : Matrix X X Real) =
      leftDiagonalJointCellMatrix G H Ctxt lambda := by
  let A := LeftRootAlgebra G H Ctxt
  calc
    (leftDiagonalJointCell G H Ctxt lambda : Matrix X X Real) =
        (((concreteRootAtomList G H Ctxt).map fun i =>
          leftDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).map
            (Subalgebra.val A)).prod := by
      unfold leftDiagonalJointCell
      change (Subalgebra.val A)
          (((concreteRootAtomList G H Ctxt).map fun i =>
            leftDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).prod) = _
      exact map_list_prod (Subalgebra.val A) _
    _ = ((concreteRootAtomList G H Ctxt).map fun i =>
          (leftDiagonalRootAtomLevelElement G H Ctxt i (lambda i) :
            Matrix X X Real)).prod := by
      apply congrArg List.prod
      rw [List.map_map]
      apply List.map_congr_left
      intro i _
      rfl
    _ = ((concreteRootAtomList G H Ctxt).map fun i =>
          diagonalLevelIndicator
            (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real)
            (lambda i)).prod := by
      congr 1
      apply List.map_congr_left
      intro i _
      exact leftDiagonalRootAtomLevelElement_coe G H Ctxt i (lambda i)
    _ = diagonalJointIndicator
          (fun i =>
            (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real))
          lambda := by
      exact listProduct_diagonalLevelIndicator_eq_joint _ _
    _ = leftDiagonalJointCellMatrix G H Ctxt lambda := by
      unfold leftDiagonalJointCellMatrix diagonalJointIndicator
      congr 1
      funext x
      congr 1
      apply propext
      apply forall_congr'
      intro i
      change
        (leftDiagonalRootAtomElement G H Ctxt i : Matrix X X Real) x x =
            lambda i ↔
          leftFiniteRootAtom G H Ctxt i x x = lambda i
      rw [leftDiagonalRootAtomElement_apply_same G H Ctxt i x]

theorem rightDiagonalJointCell_coe
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    (rightDiagonalJointCell G H Ctxt lambda : Matrix Y Y Real) =
      rightDiagonalJointCellMatrix G H Ctxt lambda := by
  let A := RightRootAlgebra G H Ctxt
  calc
    (rightDiagonalJointCell G H Ctxt lambda : Matrix Y Y Real) =
        (((concreteRootAtomList G H Ctxt).map fun i =>
          rightDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).map
            (Subalgebra.val A)).prod := by
      unfold rightDiagonalJointCell
      change (Subalgebra.val A)
          (((concreteRootAtomList G H Ctxt).map fun i =>
            rightDiagonalRootAtomLevelElement G H Ctxt i (lambda i)).prod) = _
      exact map_list_prod (Subalgebra.val A) _
    _ = ((concreteRootAtomList G H Ctxt).map fun i =>
          (rightDiagonalRootAtomLevelElement G H Ctxt i (lambda i) :
            Matrix Y Y Real)).prod := by
      apply congrArg List.prod
      rw [List.map_map]
      apply List.map_congr_left
      intro i _
      rfl
    _ = ((concreteRootAtomList G H Ctxt).map fun i =>
          diagonalLevelIndicator
            (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real)
            (lambda i)).prod := by
      congr 1
      apply List.map_congr_left
      intro i _
      exact rightDiagonalRootAtomLevelElement_coe G H Ctxt i (lambda i)
    _ = diagonalJointIndicator
          (fun i =>
            (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real))
          lambda := by
      exact listProduct_diagonalLevelIndicator_eq_joint _ _
    _ = rightDiagonalJointCellMatrix G H Ctxt lambda := by
      unfold rightDiagonalJointCellMatrix diagonalJointIndicator
      congr 1
      funext y
      congr 1
      apply propext
      apply forall_congr'
      intro i
      change
        (rightDiagonalRootAtomElement G H Ctxt i : Matrix Y Y Real) y y =
            lambda i ↔
          rightFiniteRootAtom G H Ctxt i y y = lambda i
      rw [rightDiagonalRootAtomElement_apply_same G H Ctxt i y]

@[simp]
theorem leftDiagonalJointCellMatrix_apply_same
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) (x : X) :
    leftDiagonalJointCellMatrix G H Ctxt lambda x x =
      if ∀ i, leftFiniteRootAtom G H Ctxt i x x = lambda i then 1 else 0 := by
  simp [leftDiagonalJointCellMatrix, diagonalJointIndicator]

theorem leftDiagonalJointCellMatrix_apply_of_ne
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {x x' : X} (hxx' : x ≠ x') :
    leftDiagonalJointCellMatrix G H Ctxt lambda x x' = 0 := by
  simp [leftDiagonalJointCellMatrix, diagonalJointIndicator,
    Matrix.diagonal_apply_ne _ hxx']

@[simp]
theorem rightDiagonalJointCellMatrix_apply_same
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) (y : Y) :
    rightDiagonalJointCellMatrix G H Ctxt lambda y y =
      if ∀ i, rightFiniteRootAtom G H Ctxt i y y = lambda i then 1 else 0 := by
  simp [rightDiagonalJointCellMatrix, diagonalJointIndicator]

theorem rightDiagonalJointCellMatrix_apply_of_ne
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real)
    {y y' : Y} (hyy' : y ≠ y') :
    rightDiagonalJointCellMatrix G H Ctxt lambda y y' = 0 := by
  simp [rightDiagonalJointCellMatrix, diagonalJointIndicator,
    Matrix.diagonal_apply_ne _ hyy']

/-- The canonical finite atom family has exactly the same joint level sets
as the full left root space. This is the basis-independence/completeness
bridge needed to identify the constructed cells with complete
`W`-profile cells. -/
theorem leftFiniteRootAtoms_complete
    (x₁ x₂ x₁' x₂' : X) :
    (∀ i : ConcreteRootAtomIndex G H Ctxt,
        leftFiniteRootAtom G H Ctxt i x₁ x₂ =
          leftFiniteRootAtom G H Ctxt i x₁' x₂') ↔
      ∀ (Z : Matrix X X Real), Z ∈ (leftFrame G H Ctxt).rootSpace →
        Z x₁ x₂ = Z x₁' x₂' := by
  constructor
  · intro hAtoms Z hZ
    have hSpaceEq : Submodule.span Real
          (Set.range (leftFiniteRootAtom G H Ctxt)) =
        (leftFrame G H Ctxt).rootSpace := by
      exact ProfileRootAtomIndex.span_evalRootAtom_eq_rootSpace
        (leftFrame G H Ctxt) (lineBasis G H Ctxt)
    rw [← hSpaceEq] at hZ
    induction hZ using Submodule.span_induction with
    | mem A hA =>
        rcases hA with ⟨i, rfl⟩
        exact hAtoms i
    | zero => simp
    | add A B _ _ hA hB =>
        simp only [Matrix.add_apply]
        rw [hA, hB]
    | smul r A _ hA =>
        simp only [Matrix.smul_apply, smul_eq_mul]
        rw [hA]
  · intro hSpace i
    exact hSpace (leftFiniteRootAtom G H Ctxt i)
      (leftFiniteRootAtom_mem_rootSpace G H Ctxt i)

/-- The transported finite atom family likewise defines the complete right
root-space profile cells. -/
theorem rightFiniteRootAtoms_complete
    (y₁ y₂ y₁' y₂' : Y) :
    (∀ i : ConcreteRootAtomIndex G H Ctxt,
        rightFiniteRootAtom G H Ctxt i y₁ y₂ =
          rightFiniteRootAtom G H Ctxt i y₁' y₂') ↔
      ∀ (Z : Matrix Y Y Real), Z ∈ (rightFrame G H Ctxt).rootSpace →
        Z y₁ y₂ = Z y₁' y₂' := by
  constructor
  · intro hAtoms Z hZ
    have hSpaceEq : Submodule.span Real
          (Set.range (rightFiniteRootAtom G H Ctxt)) =
        (rightFrame G H Ctxt).rootSpace := by
      exact ProfileRootAtomIndex.span_evalRootAtom_eq_rootSpace
        (rightFrame G H Ctxt)
        (ProfileRootAtomIndex.transportedLineBasis
          (lineEquiv G H Ctxt) (lineBasis G H Ctxt))
    rw [← hSpaceEq] at hZ
    induction hZ using Submodule.span_induction with
    | mem A hA =>
        rcases hA with ⟨i, rfl⟩
        exact hAtoms i
    | zero => simp
    | add A B _ _ hA hB =>
        simp only [Matrix.add_apply]
        rw [hA, hB]
    | smul r A _ hA =>
        simp only [Matrix.smul_apply, smul_eq_mul]
        rw [hA]
  · intro hSpace i
    exact hSpace (rightFiniteRootAtom G H Ctxt i)
      (rightFiniteRootAtom_mem_rootSpace G H Ctxt i)

/-- The exact raw left joint indicator belongs to the left root space. -/
theorem leftDiagonalJointCellMatrix_mem_rootSpace
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    leftDiagonalJointCellMatrix G H Ctxt lambda ∈
      (leftFrame G H Ctxt).rootSpace := by
  rw [← leftDiagonalJointCell_coe G H Ctxt lambda]
  exact (leftDiagonalJointCell G H Ctxt lambda).property

/-- The exact raw transported joint indicator belongs to the right root
space. -/
theorem rightDiagonalJointCellMatrix_mem_rootSpace
    (lambda : ConcreteRootAtomIndex G H Ctxt → Real) :
    rightDiagonalJointCellMatrix G H Ctxt lambda ∈
      (rightFrame G H Ctxt).rootSpace := by
  rw [← rightDiagonalJointCell_coe G H Ctxt lambda]
  exact (rightDiagonalJointCell G H Ctxt lambda).property

/-- When the selected signature is attained at `x`, the left joint cell is
exactly the complete-root-space diagonal profile class of `x`. -/
noncomputable def leftCompleteDiagonalProfileIndicatorValue
    (x z : X) : Real := by
  classical
  exact if ∀ (Z : Matrix X X Real),
      Z ∈ (leftFrame G H Ctxt).rootSpace → Z z z = Z x x then 1 else 0

theorem leftAttainedDiagonalJointCell_apply_same
    (x z : X) :
    leftDiagonalJointCellMatrix G H Ctxt
        (fun i => leftFiniteRootAtom G H Ctxt i x x) z z =
      leftCompleteDiagonalProfileIndicatorValue G H Ctxt x z := by
  classical
  unfold leftCompleteDiagonalProfileIndicatorValue
  rw [leftDiagonalJointCellMatrix_apply_same]
  have hiff := leftFiniteRootAtoms_complete G H Ctxt z z x x
  by_cases hp : ∀ i : ConcreteRootAtomIndex G H Ctxt,
      leftFiniteRootAtom G H Ctxt i z z =
        leftFiniteRootAtom G H Ctxt i x x
  · have hq := hiff.mp hp
    rw [if_pos hp, if_pos hq]
  · have hq : ¬∀ (Z : Matrix X X Real),
        Z ∈ (leftFrame G H Ctxt).rootSpace → Z z z = Z x x :=
      fun h => hp (hiff.mpr h)
    rw [if_neg hp, if_neg hq]

/-- The corresponding attained right joint cell is its complete-root-space
diagonal profile class. -/
noncomputable def rightCompleteDiagonalProfileIndicatorValue
    (y z : Y) : Real := by
  classical
  exact if ∀ (Z : Matrix Y Y Real),
      Z ∈ (rightFrame G H Ctxt).rootSpace → Z z z = Z y y then 1 else 0

theorem rightAttainedDiagonalJointCell_apply_same
    (y z : Y) :
    rightDiagonalJointCellMatrix G H Ctxt
        (fun i => rightFiniteRootAtom G H Ctxt i y y) z z =
      rightCompleteDiagonalProfileIndicatorValue G H Ctxt y z := by
  classical
  unfold rightCompleteDiagonalProfileIndicatorValue
  rw [rightDiagonalJointCellMatrix_apply_same]
  have hiff := rightFiniteRootAtoms_complete G H Ctxt z z y y
  by_cases hp : ∀ i : ConcreteRootAtomIndex G H Ctxt,
      rightFiniteRootAtom G H Ctxt i z z =
        rightFiniteRootAtom G H Ctxt i y y
  · have hq := hiff.mp hp
    rw [if_pos hp, if_pos hq]
  · have hq : ¬∀ (Z : Matrix Y Y Real),
        Z ∈ (rightFrame G H Ctxt).rootSpace → Z z z = Z y y :=
      fun h => hp (hiff.mpr h)
    rw [if_neg hp, if_neg hq]

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
