import ILGProof.BackwardTransfer.LineBridge
import Mathlib.Algebra.Algebra.Subalgebra.Basic

/-!
# Stable line coherent spans as subalgebras

The stable pair coherent algebra was originally packaged as a `Submodule`
because Appendix A.1 studies its individual closure operations.  The
profile-oriented root-space construction needs the same carrier as an
ordinary unital `Subalgebra`.  This file supplies that packaging and lifts
the canonical basis bridge to an algebra equivalence without changing any
matrices or adding assumptions.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v c d

variable {X : Type u} {Y : Type v} {C : Type c} {D : Type d}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}

/-- The stable relation span, regarded as an ordinary unital matrix
subalgebra. -/
def stableCoherentSubalgebra
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) :
    Subalgebra Real (Matrix X X Real) :=
  P.coherentAlgebra.toSubalgebra
    (P.identityMatrix_mem_coherentAlgebra hEq)
    (fun _ _ => P.coherentAlgebra_mul_mem)

@[simp]
theorem stableCoherentSubalgebra_toSubmodule
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) :
    (stableCoherentSubalgebra P hEq).toSubmodule = P.coherentAlgebra :=
  rfl

@[simp]
theorem mem_stableCoherentSubalgebra_iff
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : Matrix X X Real) :
    M ∈ stableCoherentSubalgebra P hEq ↔ M ∈ P.coherentAlgebra :=
  Iff.rfl

/-- The stable relation matrices, reinterpreted in the identical subalgebra
carrier, form a canonical finite basis. -/
noncomputable def stableCoherentSubalgebraBasis
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) :
    Module.Basis C Real (stableCoherentSubalgebra P hEq) :=
  P.relationMatrixBasis.map
    ((LinearEquiv.ofEq P.coherentAlgebra
        (stableCoherentSubalgebra P hEq).toSubmodule
        (stableCoherentSubalgebra_toSubmodule P hEq).symm).trans
      (stableCoherentSubalgebra P hEq).toSubmoduleEquiv)

/-- The canonical relation-basis linear equivalence, restricted to the
identical subalgebra carriers. -/
noncomputable def stableCoherentSubalgebraLinearEquiv
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    stableCoherentSubalgebra P B.equalityCompatibleP ≃ₗ[Real]
      stableCoherentSubalgebra Q B.equalityCompatibleQ :=
  (stableCoherentSubalgebra P B.equalityCompatibleP).toSubmoduleEquiv.symm
    |>.trans
      (LinearEquiv.ofEq _ _
        (stableCoherentSubalgebra_toSubmodule
          P B.equalityCompatibleP))
    |>.trans (basisLinearEquiv P Q e)
    |>.trans
      (LinearEquiv.ofEq _ _
        (stableCoherentSubalgebra_toSubmodule
          Q B.equalityCompatibleQ).symm)
    |>.trans
      (stableCoherentSubalgebra Q B.equalityCompatibleQ).toSubmoduleEquiv

theorem stableCoherentSubalgebraLinearEquiv_map_one
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    stableCoherentSubalgebraLinearEquiv B 1 = 1 := by
  apply Subtype.ext
  unfold stableCoherentSubalgebraLinearEquiv
  let oneP : P.coherentAlgebra :=
    ⟨(1 : Matrix X X Real),
      P.identityMatrix_mem_coherentAlgebra B.equalityCompatibleP⟩
  have honeP : oneP = P.coherentPredicate (fun x y => x = y) := by
    apply Subtype.ext
    change (1 : Matrix X X Real) =
      (P.coherentPredicate (fun x y => x = y) : Matrix X X Real)
    rw [P.coherentPredicate_coe _ B.equalityCompatibleP]
    ext x y
    by_cases hxy : x = y <;>
      simp [predicateMatrix, Matrix.one_apply, hxy]
  change
    ((basisLinearEquiv P Q e oneP : Q.coherentAlgebra) :
      Matrix Y Y Real) = 1
  rw [honeP, B.map_identity,
    Q.coherentPredicate_coe _ B.equalityCompatibleQ]
  ext x y
  by_cases hxy : x = y <;>
    simp [predicateMatrix, Matrix.one_apply, hxy]

theorem stableCoherentSubalgebraLinearEquiv_map_mul
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M N : stableCoherentSubalgebra P B.equalityCompatibleP) :
    stableCoherentSubalgebraLinearEquiv B (M * N) =
      stableCoherentSubalgebraLinearEquiv B M *
        stableCoherentSubalgebraLinearEquiv B N := by
  apply Subtype.ext
  let M' : P.coherentAlgebra := ⟨M, M.property⟩
  let N' : P.coherentAlgebra := ⟨N, N.property⟩
  have hmap := B.map_mul M' N'
  exact congrArg Subtype.val hmap

/-- The stable line bridge as an ordinary algebra equivalence. -/
noncomputable def stableCoherentSubalgebraEquiv
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    stableCoherentSubalgebra P B.equalityCompatibleP ≃ₐ[Real]
      stableCoherentSubalgebra Q B.equalityCompatibleQ :=
  AlgEquiv.ofLinearEquiv
    (stableCoherentSubalgebraLinearEquiv B)
    (stableCoherentSubalgebraLinearEquiv_map_one B)
    (stableCoherentSubalgebraLinearEquiv_map_mul B)

/-- The lifted algebra equivalence is the original relation-basis map on
the underlying coherent-submodule element. -/
theorem stableCoherentSubalgebraEquiv_apply
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) :
    ((stableCoherentSubalgebraEquiv B M :
        stableCoherentSubalgebra Q B.equalityCompatibleQ) :
      Matrix Y Y Real) =
      (basisLinearEquiv P Q e (⟨M, M.property⟩ : P.coherentAlgebra) :
        Matrix Y Y Real) :=
  rfl

/-- The lifted line-algebra equivalence preserves matrix transpose. -/
theorem stableCoherentSubalgebraEquiv_map_transpose
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) :
    stableCoherentSubalgebraEquiv B
        ⟨Matrix.transpose (M : Matrix X X Real),
          P.coherentAlgebra_transpose_mem B.swapCompatibleP M.property⟩ =
      ⟨Matrix.transpose
          (stableCoherentSubalgebraEquiv B M : Matrix Y Y Real),
        Q.coherentAlgebra_transpose_mem B.swapCompatibleQ
          (stableCoherentSubalgebraEquiv B M).property⟩ := by
  apply Subtype.ext
  exact congrArg Subtype.val
    (B.map_transpose (⟨M, M.property⟩ : P.coherentAlgebra))

/-- The lifted line-algebra equivalence preserves ordinary matrix trace. -/
theorem stableCoherentSubalgebraEquiv_map_trace
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) :
    Matrix.trace (stableCoherentSubalgebraEquiv B M : Matrix Y Y Real) =
      Matrix.trace (M : Matrix X X Real) :=
  B.map_trace (⟨M, M.property⟩ : P.coherentAlgebra)

end ILGProof.BackwardTransfer
