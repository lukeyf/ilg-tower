import ILGProof.BackwardTransfer.RecoveredRootDiagonalTransport

/-!
# Coordinate-diagonal closure of the recovered root algebras

The explicit equal-normal formula completes the three atom cases. Linear
span induction then proves that coordinate-diagonal extraction preserves both
root algebras and that `Omega` commutes with it on every root-algebra element.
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

include Ctxt

/-- Coordinate-diagonal extraction preserves the full left root space. -/
theorem coordinateDiagonal_mem_leftRootSpace
    {Z : Matrix X X Real}
    (hZ : Z ∈ (leftFrame G H Ctxt).rootSpace) :
    coordinateDiagonal Z ∈ (leftFrame G H Ctxt).rootSpace := by
  apply (leftFrame G H Ctxt).coordinateDiagonal_mem_rootSpace_of_atoms
  · intro C
    rw [coordinateDiagonal_leftProjectorAtom G H Ctxt C]
    exact (leftFrame G H Ctxt).projectorAtom_mem_rootSpace C
  · intro C D S T M
    by_cases hCD : C = D
    · subst D
      rw [← leftNormalDiagonalElement_eq_coordinateDiagonal G H Ctxt]
      exact (leftNormalDiagonalElement G H Ctxt C S T M).property
    · rw [coordinateDiagonal_leftNormalAtom_eq_zero_of_ne
          G H Ctxt C D S T M hCD]
      exact (leftFrame G H Ctxt).rootSpace.zero_mem
  · exact hZ

/-- Coordinate-diagonal extraction preserves the full right root space. -/
theorem coordinateDiagonal_mem_rightRootSpace
    {Z : Matrix Y Y Real}
    (hZ : Z ∈ (rightFrame G H Ctxt).rootSpace) :
    coordinateDiagonal Z ∈ (rightFrame G H Ctxt).rootSpace := by
  apply (rightFrame G H Ctxt).coordinateDiagonal_mem_rootSpace_of_atoms
  · intro C
    rw [coordinateDiagonal_rightProjectorAtom G H Ctxt C]
    exact (rightFrame G H Ctxt).projectorAtom_mem_rootSpace C
  · intro C D S T N
    by_cases hCD : C = D
    · subst D
      let M := (lineEquiv G H Ctxt).symm N
      rw [show N = lineEquiv G H Ctxt M by simp [M]]
      rw [← rightNormalDiagonalElement_eq_coordinateDiagonal G H Ctxt]
      exact (rightNormalDiagonalElement G H Ctxt C S T M).property
    · rw [coordinateDiagonal_rightNormalAtom_eq_zero_of_ne
          G H Ctxt C D S T N hCD]
      exact (rightFrame G H Ctxt).rootSpace.zero_mem
  · exact hZ

/-- Coordinate-diagonal extraction as a linear endomorphism of the left
root algebra. -/
def leftCoordinateDiagonalLinearMap :
    LeftRootAlgebra G H Ctxt →ₗ[Real] LeftRootAlgebra G H Ctxt where
  toFun Z := ⟨coordinateDiagonal (Z : Matrix X X Real),
    coordinateDiagonal_mem_leftRootSpace G H Ctxt Z.property⟩
  map_add' A B := by
    apply Subtype.ext
    exact coordinateDiagonal_add (A : Matrix X X Real) B
  map_smul' r A := by
    apply Subtype.ext
    exact coordinateDiagonal_smul r (A : Matrix X X Real)

/-- Coordinate-diagonal extraction as a linear endomorphism of the right
root algebra. -/
def rightCoordinateDiagonalLinearMap :
    RightRootAlgebra G H Ctxt →ₗ[Real] RightRootAlgebra G H Ctxt where
  toFun Z := ⟨coordinateDiagonal (Z : Matrix Y Y Real),
    coordinateDiagonal_mem_rightRootSpace G H Ctxt Z.property⟩
  map_add' A B := by
    apply Subtype.ext
    exact coordinateDiagonal_add (A : Matrix Y Y Real) B
  map_smul' r A := by
    apply Subtype.ext
    exact coordinateDiagonal_smul r (A : Matrix Y Y Real)

/-- `Omega` commutes with coordinate-diagonal extraction on the entire
recovered root algebra. -/
theorem Omega_coordinateDiagonal (A : LeftRootAlgebra G H Ctxt) :
    Omega G H Ctxt (leftCoordinateDiagonalLinearMap G H Ctxt A) =
      rightCoordinateDiagonalLinearMap G H Ctxt (Omega G H Ctxt A) := by
  let L : LeftRootAlgebra G H Ctxt →ₗ[Real] RightRootAlgebra G H Ctxt :=
    (Omega G H Ctxt).toLinearMap.comp
      (leftCoordinateDiagonalLinearMap G H Ctxt)
  let R : LeftRootAlgebra G H Ctxt →ₗ[Real] RightRootAlgebra G H Ctxt :=
    (rightCoordinateDiagonalLinearMap G H Ctxt).comp
      (Omega G H Ctxt).toLinearMap
  change L A = R A
  have hProjector : ∀ C : RealizedStarProfileLabelG G H,
      L (leftProjectorElement G H Ctxt C) =
        R (leftProjectorElement G H Ctxt C) := by
    intro C
    let pL := leftProjectorElement G H Ctxt C
    let pR := rightProjectorElement G H Ctxt C
    have hmap : Omega G H Ctxt pL = pR :=
      Omega_leftProjectorElement G H Ctxt C
    have hleft : leftCoordinateDiagonalLinearMap G H Ctxt pL = pL := by
      apply Subtype.ext
      exact coordinateDiagonal_leftProjectorAtom G H Ctxt C
    have hright : rightCoordinateDiagonalLinearMap G H Ctxt pR = pR := by
      apply Subtype.ext
      exact coordinateDiagonal_rightProjectorAtom G H Ctxt C
    change Omega G H Ctxt
        (leftCoordinateDiagonalLinearMap G H Ctxt pL) =
      rightCoordinateDiagonalLinearMap G H Ctxt (Omega G H Ctxt pL)
    calc
      Omega G H Ctxt (leftCoordinateDiagonalLinearMap G H Ctxt pL) =
          Omega G H Ctxt pL := congrArg (Omega G H Ctxt) hleft
      _ = pR := hmap
      _ = rightCoordinateDiagonalLinearMap G H Ctxt pR := hright.symm
      _ = rightCoordinateDiagonalLinearMap G H Ctxt
          (Omega G H Ctxt pL) :=
        congrArg (rightCoordinateDiagonalLinearMap G H Ctxt) hmap.symm
  have hNormal : ∀ (C D : RealizedStarProfileLabelG G H)
      (S T : (incidenceSystem G H Ctxt).Choice)
      (M : (leftFrame G H Ctxt).lineAlgebra),
      L ⟨(leftFrame G H Ctxt).normalAtom C D S T M,
          (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D S T M⟩ =
        R ⟨(leftFrame G H Ctxt).normalAtom C D S T M,
          (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D S T M⟩ := by
    intro C D S T M
    let aL : LeftRootAlgebra G H Ctxt :=
      ⟨(leftFrame G H Ctxt).normalAtom C D S T M,
        (leftFrame G H Ctxt).normalAtom_mem_rootSpace C D S T M⟩
    let aR : RightRootAlgebra G H Ctxt :=
      ⟨(rightFrame G H Ctxt).normalAtom C D S T
          (lineEquiv G H Ctxt M),
        (rightFrame G H Ctxt).normalAtom_mem_rootSpace C D S T
          (lineEquiv G H Ctxt M)⟩
    have hmap : Omega G H Ctxt aL = aR := by
      exact ProfileRootAtomIndex.rootAlgebraEquiv_normalAtom
        (lineEquiv G H Ctxt) (transportHypothesis G H Ctxt)
        (lineBasis G H Ctxt) C D S T M
    change Omega G H Ctxt
        (leftCoordinateDiagonalLinearMap G H Ctxt aL) =
      rightCoordinateDiagonalLinearMap G H Ctxt (Omega G H Ctxt aL)
    by_cases hCD : C = D
    · subst D
      let dL := leftNormalDiagonalElement G H Ctxt C S T M
      let dR := rightNormalDiagonalElement G H Ctxt C S T M
      have hleft : leftCoordinateDiagonalLinearMap G H Ctxt aL = dL := by
        apply Subtype.ext
        exact (leftNormalDiagonalElement_eq_coordinateDiagonal
          G H Ctxt C S T M).symm
      have hright : rightCoordinateDiagonalLinearMap G H Ctxt aR = dR := by
        apply Subtype.ext
        exact (rightNormalDiagonalElement_eq_coordinateDiagonal
          G H Ctxt C S T M).symm
      calc
        Omega G H Ctxt (leftCoordinateDiagonalLinearMap G H Ctxt aL) =
            Omega G H Ctxt dL := congrArg (Omega G H Ctxt) hleft
        _ = dR := Omega_leftNormalDiagonalElement G H Ctxt C S T M
        _ = rightCoordinateDiagonalLinearMap G H Ctxt aR := hright.symm
        _ = rightCoordinateDiagonalLinearMap G H Ctxt
            (Omega G H Ctxt aL) :=
          congrArg (rightCoordinateDiagonalLinearMap G H Ctxt) hmap.symm
    · have hleft : leftCoordinateDiagonalLinearMap G H Ctxt aL = 0 := by
        apply Subtype.ext
        exact coordinateDiagonal_leftNormalAtom_eq_zero_of_ne
          G H Ctxt C D S T M hCD
      have hright : rightCoordinateDiagonalLinearMap G H Ctxt aR = 0 := by
        apply Subtype.ext
        exact coordinateDiagonal_rightNormalAtom_eq_zero_of_ne
          G H Ctxt C D S T (lineEquiv G H Ctxt M) hCD
      calc
        Omega G H Ctxt (leftCoordinateDiagonalLinearMap G H Ctxt aL) =
            Omega G H Ctxt 0 := congrArg (Omega G H Ctxt) hleft
        _ = 0 := map_zero (Omega G H Ctxt)
        _ = rightCoordinateDiagonalLinearMap G H Ctxt aR := hright.symm
        _ = rightCoordinateDiagonalLinearMap G H Ctxt
            (Omega G H Ctxt aL) :=
          congrArg (rightCoordinateDiagonalLinearMap G H Ctxt) hmap.symm
  have hspan : ∀ (Z : Matrix X X Real)
      (hZ : Z ∈ (leftFrame G H Ctxt).rootSpace),
      L ⟨Z, hZ⟩ = R ⟨Z, hZ⟩ := by
    intro Z hZ
    induction hZ using Submodule.span_induction with
    | mem Z hAtom =>
        rcases hAtom with ⟨C, rfl⟩ | ⟨C, D, S, T, M, rfl⟩
        · exact hProjector C
        · exact hNormal C D S T M
    | zero =>
        change L 0 = R 0
        rw [map_zero, map_zero]
    | add A B hA hB ihA ihB =>
        change L (⟨A, hA⟩ + ⟨B, hB⟩) =
          R (⟨A, hA⟩ + ⟨B, hB⟩)
        rw [map_add, map_add, ihA, ihB]
    | smul r A hA ihA =>
        change L (r • ⟨A, hA⟩) = R (r • ⟨A, hA⟩)
        rw [map_smul, map_smul, ihA]
  exact hspan A A.property

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
