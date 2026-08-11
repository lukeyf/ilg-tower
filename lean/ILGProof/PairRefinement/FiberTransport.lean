import ILGProof.PairRefinement.FiberStructure

/-!
# Transport of diagonal fibers

This file upgrades transport of the underlying diagonal color labels to an
equivalence of the diagonal-fiber index types and proves transport of fiber
cardinalities.  These are the edge fibers and their sizes used in Appendix
A.2 when the stable partition is applied to a line graph.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

namespace ILGProof.PairRefinement
namespace StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [DecidableEq X] [DecidableEq Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {adjX : X → X → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- The finite coordinate set belonging to one diagonal stable color. -/
def diagonalFiberFinset
    (P : StablePairPartition X C) (alpha : FiberColor P) : Finset X :=
  Finset.univ.filter fun x => P.vertexColor x = alpha.1

@[simp]
theorem mem_diagonalFiberFinset_iff
    (P : StablePairPartition X C) (alpha : FiberColor P) (x : X) :
    x ∈ P.diagonalFiberFinset alpha ↔ P.vertexColor x = alpha.1 := by
  simp [diagonalFiberFinset]

/-- A diagonal relation has one supported ordered pair `(x,x)` for each
coordinate in its diagonal fiber, and no other supported pairs. -/
theorem relationSize_eq_diagonalFiberFinset_card
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (alpha : FiberColor P) :
    P.relationSize alpha.1 = (P.diagonalFiberFinset alpha).card := by
  classical
  have htrace := P.trace_relationMatrixReal hEq alpha.1
  have hdiag :
      (P.representative alpha.1).1 = (P.representative alpha.1).2 :=
    alpha.2
  rw [if_pos hdiag] at htrace
  have htraceFiber :
      Matrix.trace (P.relationMatrixReal alpha.1) =
        ((P.diagonalFiberFinset alpha).card : Real) := by
    simp only [Matrix.trace, Matrix.diag, relationMatrixReal_apply]
    calc
      (∑ x : X, if P.color x x = alpha.1 then (1 : Real) else 0) =
          (((Finset.univ : Finset X).filter fun x =>
            P.color x x = alpha.1).card : Real) := by
        exact Finset.sum_boole (R := Real)
          (fun x : X => P.color x x = alpha.1) Finset.univ
      _ = ((P.diagonalFiberFinset alpha).card : Real) := by
        rfl
  have hcast : (P.relationSize alpha.1 : Real) =
      ((P.diagonalFiberFinset alpha).card : Real) :=
    htrace.symm.trans htraceFiber
  exact_mod_cast hcast

namespace BasisAlgebraBridge

/-- The stable-color equivalence restricts to an equivalence of diagonal
fiber labels. -/
noncomputable def fiberColorEquiv
    (B : BasisAlgebraBridge P Q adjX adjY e) : FiberColor P ≃ FiberColor Q where
  toFun alpha :=
    ⟨e alpha.1, (B.equalityRepresentative_iff alpha.1).mp alpha.2⟩
  invFun beta := by
    refine ⟨e.symm beta.1, ?_⟩
    have h := B.equalityRepresentative_iff (e.symm beta.1)
    rw [e.apply_symm_apply] at h
    exact h.mpr beta.2
  left_inv alpha := by
    apply Subtype.ext
    simp
  right_inv beta := by
    apply Subtype.ext
    simp

@[simp]
theorem fiberColorEquiv_val
    (B : BasisAlgebraBridge P Q adjX adjY e) (alpha : FiberColor P) :
    (B.fiberColorEquiv alpha).1 = e alpha.1 := rfl

/-- Source fiber labels commute with the transported color bijection. -/
theorem fiberColorEquiv_source
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    B.fiberColorEquiv (P.sourceFiberColor B.equalityCompatibleP rho) =
      Q.sourceFiberColor B.equalityCompatibleQ (e rho) := by
  apply Subtype.ext
  exact B.map_sourceColor rho

/-- Target fiber labels commute with the transported color bijection. -/
theorem fiberColorEquiv_target
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    B.fiberColorEquiv (P.targetFiberColor B.equalityCompatibleP rho) =
      Q.targetFiberColor B.equalityCompatibleQ (e rho) := by
  apply Subtype.ext
  exact B.map_targetColor rho

/-- Corresponding diagonal fibers have the same cardinality. -/
theorem diagonalFiberFinset_card_eq
    (B : BasisAlgebraBridge P Q adjX adjY e) (alpha : FiberColor P) :
    (Q.diagonalFiberFinset (B.fiberColorEquiv alpha)).card =
      (P.diagonalFiberFinset alpha).card := by
  rw [← Q.relationSize_eq_diagonalFiberFinset_card
      B.equalityCompatibleQ (B.fiberColorEquiv alpha),
    ← P.relationSize_eq_diagonalFiberFinset_card
      B.equalityCompatibleP alpha]
  exact B.relationSize_eq alpha.1

end BasisAlgebraBridge
end StablePairPartition
end ILGProof.PairRefinement
