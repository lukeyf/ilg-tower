import ILGProof.BackwardTransfer.RecoveredConcreteRootTransport
import ILGProof.PairRefinement.LevelSetTransport

/-!
# Transported selectors in stable line coherent algebras

This file packages the stable-relation level-set API for the ordinary
subalgebras used by the backward-transfer proof.  It provides:

* the `0`--`1` selector of one scalar level of a coherent matrix;
* the `0`--`1` selector of its nonzero support;
* finite joint level selectors;
* equality of the finite entry spectra of corresponding matrices.

All selectors are sums of stable relation matrices, so their membership and
transport follow from the relation-basis bridge and do not require Hadamard
closure of the recovered root algebra.  The final theorems specialize the
generic construction to the concrete line-algebra equivalence `lineEquiv`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v c d i

variable {X : Type u} {Y : Type v} {C : Type c} {D : Type d}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C] [DecidableEq D]
variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}

namespace StableLineSelector

private theorem mem_valueSet_iff_levelIndicator_ne_zero
    {Z : Type*} [Fintype Z]
    (M : Matrix Z Z Real) (a : Real) :
    a ∈ ILGProof.Matrix.valueSet M ↔
      ILGProof.Matrix.levelIndicator M a ≠ 0 := by
  classical
  constructor
  · intro ha hzero
    rw [ILGProof.Matrix.valueSet] at ha
    obtain ⟨p, _, hp⟩ := Finset.mem_image.mp ha
    have happly := congrArg (fun N : Matrix Z Z Real => N p.1 p.2) hzero
    simp [ILGProof.Matrix.levelIndicator, hp] at happly
  · intro hne
    by_contra ha
    apply hne
    ext x y
    have hxy : M x y ≠ a := by
      intro hvalue
      apply ha
      exact Finset.mem_image.mpr
        ⟨(x, y), Finset.mem_univ _, hvalue⟩
    simp [ILGProof.Matrix.levelIndicator, hxy]

/-- The stable-relation union on which a coherent matrix has value `a`,
bundled in the ordinary stable coherent subalgebra. -/
def level
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : stableCoherentSubalgebra P hEq) (a : Real) :
    stableCoherentSubalgebra P hEq :=
  ⟨P.levelRelationSum (⟨M, M.property⟩ : P.coherentAlgebra) a,
    (P.levelRelationSum
      (⟨M, M.property⟩ : P.coherentAlgebra) a).property⟩

/-- A stable level selector is exactly the entrywise `0`--`1` indicator. -/
theorem level_coe
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : stableCoherentSubalgebra P hEq) (a : Real) :
    (level P hEq M a : Matrix X X Real) =
      ILGProof.Matrix.levelIndicator (M : Matrix X X Real) a := by
  exact P.levelRelationSum_coe
    (⟨M, M.property⟩ : P.coherentAlgebra) a

/-- A scalar lies in the finite entry spectrum exactly when its selector is
nonzero. -/
theorem mem_valueSet_iff_level_ne_zero
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : stableCoherentSubalgebra P hEq) (a : Real) :
    a ∈ ILGProof.Matrix.valueSet (M : Matrix X X Real) ↔
      level P hEq M a ≠ 0 := by
  rw [mem_valueSet_iff_levelIndicator_ne_zero]
  constructor
  · intro hne hzero
    apply hne
    have hcoe := congrArg
      (fun Z : stableCoherentSubalgebra P hEq => (Z : Matrix X X Real))
      hzero
    simpa [level_coe] using hcoe
  · intro hne hzero
    apply hne
    apply Subtype.ext
    simpa [level_coe] using hzero

/-- A relation-basis algebra equivalence transports every stable level
selector at the same scalar. -/
theorem map_level
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) (a : Real) :
    stableCoherentSubalgebraEquiv B
        (level P B.equalityCompatibleP M a) =
      level Q B.equalityCompatibleQ
        (stableCoherentSubalgebraEquiv B M) a := by
  let MP : P.coherentAlgebra := ⟨M, M.property⟩
  let NQ : Q.coherentAlgebra :=
    ⟨stableCoherentSubalgebraEquiv B M,
      (stableCoherentSubalgebraEquiv B M).property⟩
  have hMN : basisLinearEquiv P Q e MP = NQ := by
    apply Subtype.ext
    exact stableCoherentSubalgebraEquiv_apply B M
  have hlevel := P.basisLinearEquiv_levelRelationSum Q e MP NQ hMN a
  apply Subtype.ext
  exact congrArg Subtype.val hlevel

/-- Corresponding coherent matrices have exactly the same finite entry
spectrum. -/
theorem valueSet_map
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) :
    ILGProof.Matrix.valueSet
        (stableCoherentSubalgebraEquiv B M : Matrix Y Y Real) =
      ILGProof.Matrix.valueSet (M : Matrix X X Real) := by
  classical
  apply Finset.ext
  intro a
  rw [mem_valueSet_iff_level_ne_zero,
    mem_valueSet_iff_level_ne_zero]
  have hmap := map_level B M a
  constructor
  · intro hright hleftZero
    apply hright
    rw [← hmap, hleftZero, map_zero]
  · intro hleft hrightZero
    apply hleft
    apply (stableCoherentSubalgebraEquiv B).injective
    rw [hmap, hrightZero, map_zero]

/-- The union of stable relations on which `M` is nonzero. -/
def nonzero
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : stableCoherentSubalgebra P hEq) :
    stableCoherentSubalgebra P hEq :=
  ⟨P.coherentAllOnes -
      P.levelRelationSum (⟨M, M.property⟩ : P.coherentAlgebra) 0,
    (P.coherentAllOnes -
      P.levelRelationSum
        (⟨M, M.property⟩ : P.coherentAlgebra) 0).property⟩

/-- The nonzero selector is exactly the `0`--`1` support matrix. -/
theorem nonzero_coe
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : stableCoherentSubalgebra P hEq) :
    (nonzero P hEq M : Matrix X X Real) =
      predicateMatrix
        (fun x y => (M : Matrix X X Real) x y ≠ 0) := by
  let MP : P.coherentAlgebra := ⟨M, M.property⟩
  change ((P.coherentAllOnes - P.levelRelationSum MP 0 :
      P.coherentAlgebra) : Matrix X X Real) = _
  rw [Submodule.coe_sub, P.coherentAllOnes_coe,
    P.levelRelationSum_coe]
  ext x y
  by_cases h : (M : Matrix X X Real) x y = 0 <;>
    simp [allOnesMatrix, ILGProof.Matrix.levelIndicator,
      predicateMatrix, MP, h]

/-- Exact transport of the nonzero support selector. -/
theorem map_nonzero
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : stableCoherentSubalgebra P B.equalityCompatibleP) :
    stableCoherentSubalgebraEquiv B
        (nonzero P B.equalityCompatibleP M) =
      nonzero Q B.equalityCompatibleQ
        (stableCoherentSubalgebraEquiv B M) := by
  let MP : P.coherentAlgebra := ⟨M, M.property⟩
  let NQ : Q.coherentAlgebra :=
    ⟨stableCoherentSubalgebraEquiv B M,
      (stableCoherentSubalgebraEquiv B M).property⟩
  have hMN : basisLinearEquiv P Q e MP = NQ := by
    apply Subtype.ext
    exact stableCoherentSubalgebraEquiv_apply B M
  have hzero :=
    P.basisLinearEquiv_levelRelationSum Q e MP NQ hMN 0
  apply Subtype.ext
  change (((basisLinearEquiv P Q e)
      (P.coherentAllOnes - P.levelRelationSum MP 0) :
        Q.coherentAlgebra) : Matrix Y Y Real) = _
  rw [map_sub, B.map_allOnes, hzero]
  rfl

variable {I : Type i} [Fintype I]

/-- The stable joint cell on which every matrix `M i` has value `a i`. -/
def joint
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : I → stableCoherentSubalgebra P hEq) (a : I → Real) :
    stableCoherentSubalgebra P hEq :=
  ⟨P.jointLevelRelationSum
      (fun i => (⟨M i, (M i).property⟩ : P.coherentAlgebra)) a,
    (P.jointLevelRelationSum
      (fun i => (⟨M i, (M i).property⟩ : P.coherentAlgebra)) a).property⟩

/-- A stable joint selector is exactly the finite joint `0`--`1` indicator. -/
theorem joint_coe
    (P : StablePairPartition X C) (hEq : EqualityCompatible P)
    (M : I → stableCoherentSubalgebra P hEq) (a : I → Real) :
    (joint P hEq M a : Matrix X X Real) =
      ILGProof.Matrix.jointLevelIndicator Finset.univ
        (fun i => (M i : Matrix X X Real)) a := by
  exact P.jointLevelRelationSum_coe
    (fun i => (⟨M i, (M i).property⟩ : P.coherentAlgebra)) a

/-- Exact transport of every finite joint level selector. -/
theorem map_joint
    {adjX : X → X → Prop} {adjY : Y → Y → Prop} {e : C ≃ D}
    (B : BasisAlgebraBridge P Q adjX adjY e)
    (M : I → stableCoherentSubalgebra P B.equalityCompatibleP)
    (a : I → Real) :
    stableCoherentSubalgebraEquiv B
        (joint P B.equalityCompatibleP M a) =
      joint Q B.equalityCompatibleQ
        (fun i => stableCoherentSubalgebraEquiv B (M i)) a := by
  let MP : I → P.coherentAlgebra :=
    fun i => ⟨M i, (M i).property⟩
  let NQ : I → Q.coherentAlgebra :=
    fun i =>
      ⟨stableCoherentSubalgebraEquiv B (M i),
        (stableCoherentSubalgebraEquiv B (M i)).property⟩
  have hMN : ∀ i, basisLinearEquiv P Q e (MP i) = NQ i := by
    intro i
    apply Subtype.ext
    exact stableCoherentSubalgebraEquiv_apply B (M i)
  have hjoint :=
    P.basisLinearEquiv_jointLevelRelationSum Q e MP NQ hMN a
  apply Subtype.ext
  exact congrArg Subtype.val hjoint

end StableLineSelector

variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Concrete specialization of `StableLineSelector.map_level`. -/
theorem lineEquiv_level
    (M : (leftFrame G H Ctxt).lineAlgebra) (a : Real) :
    lineEquiv G H Ctxt
        (StableLineSelector.level (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP M a) =
      StableLineSelector.level (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        (lineEquiv G H Ctxt M) a := by
  exact StableLineSelector.map_level
    (lineBasisBridge G H Ctxt.lineEquivalent) M a

/-- Concrete specialization of `StableLineSelector.map_nonzero`. -/
theorem lineEquiv_nonzero
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    lineEquiv G H Ctxt
        (StableLineSelector.nonzero (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP M) =
      StableLineSelector.nonzero (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        (lineEquiv G H Ctxt M) := by
  exact StableLineSelector.map_nonzero
    (lineBasisBridge G H Ctxt.lineEquivalent) M

/-- Concrete corresponding line matrices have a common finite spectrum. -/
theorem lineEquiv_valueSet
    (M : (leftFrame G H Ctxt).lineAlgebra) :
    ILGProof.Matrix.valueSet
        (lineEquiv G H Ctxt M : Matrix H.edgeSet H.edgeSet Real) =
      ILGProof.Matrix.valueSet
        (M : Matrix G.edgeSet G.edgeSet Real) := by
  exact StableLineSelector.valueSet_map
    (lineBasisBridge G H Ctxt.lineEquivalent) M

variable {J : Type i} [Fintype J]

/-- Concrete specialization of finite joint-selector transport. -/
theorem lineEquiv_joint
    (M : J → (leftFrame G H Ctxt).lineAlgebra) (a : J → Real) :
    lineEquiv G H Ctxt
        (StableLineSelector.joint (LinePartitionG G H)
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP M a) =
      StableLineSelector.joint (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
        (fun j => lineEquiv G H Ctxt (M j)) a := by
  exact StableLineSelector.map_joint
    (lineBasisBridge G H Ctxt.lineEquivalent) M a

end RecoveredConcreteRootTransport

end ILGProof.BackwardTransfer
