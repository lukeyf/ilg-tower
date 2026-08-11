import ILGProof.Matrix.FiniteLevelSet
import ILGProof.PairRefinement.Bridge

/-!
# Stable-relation level sets and their transport

This file supplies the last finite-level-set statements used in Appendix A.1.
Every matrix in a stable relation span is constant on each stable relation.
Consequently, a single or joint level-set indicator is exactly a sum of stable
relation basis matrices.  A basis-preserving reindexing transports these sums
whenever it transports the matrices that define their levels.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

variable {X Y C D I : Type*}
variable [Fintype X] [DecidableEq C]

/-- A matrix in the stable relation span has the same entry at any two ordered
pairs of the same stable color. -/
theorem coherentAlgebra_entry_eq_of_color_eq
    (P : StablePairPartition X C) {M : Matrix X X Real}
    (hM : M ∈ P.coherentAlgebra) {x y x' y' : X}
    (hcolor : P.color x y = P.color x' y') :
    M x y = M x' y' := by
  induction hM using Submodule.span_induction with
  | mem A hA =>
      obtain ⟨rho, rfl⟩ := hA
      simp only [relationMatrixReal_apply]
      rw [hcolor]
  | zero => rfl
  | add A B _ _ hA hB =>
      simp only [Matrix.add_apply]
      rw [hA, hB]
  | smul r A _ hA =>
      simp only [Matrix.smul_apply, smul_eq_mul]
      rw [hA]

/-- Equality to a fixed scalar is constant on every stable relation for a
matrix in the coherent span. -/
theorem coherentAlgebra_levelCompatible
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (a : Real) :
    PairPredicateCompatible P
      (fun x y => (M : Matrix X X Real) x y = a) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  rw [P.coherentAlgebra_entry_eq_of_color_eq M.property hcolor]

variable [Fintype C]

/-- The sum of precisely those stable relation basis matrices on which `M`
has value `a`. -/
noncomputable def levelRelationSum
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (a : Real) :
    P.coherentAlgebra :=
  P.coherentPredicate
    (fun x y => (M : Matrix X X Real) x y = a)

/-- The preceding definition is the advertised union/sum of stable relation
basis matrices. -/
theorem levelRelationSum_eq_sum
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (a : Real) :
    P.levelRelationSum M a =
      ∑ rho : C,
        if (M : Matrix X X Real)
              (P.representative rho).1 (P.representative rho).2 = a then
          P.relationMatrixBasis rho
        else 0 := by
  classical
  rw [levelRelationSum, coherentPredicate]
  apply Finset.sum_congr rfl
  intro rho _
  by_cases h : (M : Matrix X X Real)
      (P.representative rho).1 (P.representative rho).2 = a <;>
    simp [h]

/-- The stable-relation sum is exactly the entrywise level-set indicator. -/
theorem levelRelationSum_coe
    (P : StablePairPartition X C) (M : P.coherentAlgebra) (a : Real) :
    (P.levelRelationSum M a : Matrix X X Real) =
      ILGProof.Matrix.levelIndicator (M : Matrix X X Real) a := by
  classical
  rw [levelRelationSum, P.coherentPredicate_coe]
  · ext x y
    simp [predicateMatrix, ILGProof.Matrix.levelIndicator]
  · exact P.coherentAlgebra_levelCompatible M a

omit [Fintype C] in
/-- Simultaneous equality to finitely many prescribed scalar levels is
constant on every stable relation. -/
theorem coherentAlgebra_jointLevelCompatible
    (P : StablePairPartition X C) (M : I → P.coherentAlgebra)
    (a : I → Real) :
    PairPredicateCompatible P
      (fun x y => ∀ i, (M i : Matrix X X Real) x y = a i) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  constructor
  · intro h i
    calc
      (M i : Matrix X X Real) x' y' =
          (M i : Matrix X X Real) x y :=
        (P.coherentAlgebra_entry_eq_of_color_eq
          (M i).property hcolor).symm
      _ = a i := h i
  · intro h i
    calc
      (M i : Matrix X X Real) x y =
          (M i : Matrix X X Real) x' y' :=
        P.coherentAlgebra_entry_eq_of_color_eq (M i).property hcolor
      _ = a i := h i

/-- The sum of the stable relation basis matrices lying in a prescribed joint
level set. -/
noncomputable def jointLevelRelationSum
    [Fintype I]
    (P : StablePairPartition X C) (M : I → P.coherentAlgebra)
    (a : I → Real) : P.coherentAlgebra :=
  P.coherentPredicate
    (fun x y => ∀ i, (M i : Matrix X X Real) x y = a i)

/-- The joint cell is explicitly a union/sum of stable relation basis
matrices. -/
theorem jointLevelRelationSum_eq_sum
    [Fintype I]
    (P : StablePairPartition X C) (M : I → P.coherentAlgebra)
    (a : I → Real) :
    P.jointLevelRelationSum M a =
      ∑ rho : C,
        if (∀ i, (M i : Matrix X X Real)
              (P.representative rho).1 (P.representative rho).2 = a i) then
          P.relationMatrixBasis rho
        else 0 := by
  classical
  rw [jointLevelRelationSum, coherentPredicate]
  apply Finset.sum_congr rfl
  intro rho _
  by_cases h : ∀ i, (M i : Matrix X X Real)
      (P.representative rho).1 (P.representative rho).2 = a i <;>
    simp [h]

/-- The stable-relation sum is exactly the joint level-set indicator from
finite Hadamard interpolation. -/
theorem jointLevelRelationSum_coe
    [Fintype I]
    (P : StablePairPartition X C) (M : I → P.coherentAlgebra)
    (a : I → Real) :
    (P.jointLevelRelationSum M a : Matrix X X Real) =
      ILGProof.Matrix.jointLevelIndicator Finset.univ
        (fun i => (M i : Matrix X X Real)) a := by
  classical
  rw [jointLevelRelationSum, P.coherentPredicate_coe]
  · ext x y
    rw [ILGProof.Matrix.jointLevelIndicator_univ_apply]
    by_cases h : ∀ i, (M i : Matrix X X Real) x y = a i <;>
      simp [predicateMatrix, h]
  · exact P.coherentAlgebra_jointLevelCompatible M a

omit [Fintype C] in
/-- Evaluation at a chosen representative is a linear functional on the
stable relation span. -/
noncomputable def representativeEvaluation
    (P : StablePairPartition X C) (rho : C) :
    P.coherentAlgebra →ₗ[Real] Real where
  toFun M := (M : Matrix X X Real)
    (P.representative rho).1 (P.representative rho).2
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

variable [Fintype Y] [Fintype D] [DecidableEq D]

set_option linter.unusedFintypeInType false in
/-- A basis-preserving reindexing preserves the value attached to each
corresponding stable relation. -/
theorem basisLinearEquiv_representative_value
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : P.coherentAlgebra) (rho : C) :
    ((basisLinearEquiv P Q e M : Q.coherentAlgebra) : Matrix Y Y Real)
        (Q.representative (e rho)).1 (Q.representative (e rho)).2 =
      (M : Matrix X X Real)
        (P.representative rho).1 (P.representative rho).2 := by
  let lhs : P.coherentAlgebra →ₗ[Real] Real :=
    (Q.representativeEvaluation (e rho)).comp
      (basisLinearEquiv P Q e).toLinearMap
  let rhs : P.coherentAlgebra →ₗ[Real] Real :=
    P.representativeEvaluation rho
  have hmaps : lhs = rhs := by
    apply P.relationMatrixBasis.ext
    intro sigma
    change Q.representativeEvaluation (e rho)
          (basisLinearEquiv P Q e (P.relationMatrixBasis sigma)) =
        P.representativeEvaluation rho (P.relationMatrixBasis sigma)
    rw [basisLinearEquiv_relationMatrixBasis]
    change (Q.relationMatrixBasis (e sigma) : Matrix Y Y Real)
          (Q.representative (e rho)).1 (Q.representative (e rho)).2 =
        (P.relationMatrixBasis sigma : Matrix X X Real)
          (P.representative rho).1 (P.representative rho).2
    rw [Q.relationMatrixBasis_apply_coe, P.relationMatrixBasis_apply_coe]
    classical
    by_cases h : rho = sigma
    · subst sigma
      simp [relationMatrixReal, P.color_representative,
        Q.color_representative]
    · have he : e rho ≠ e sigma := e.injective.ne h
      simp [relationMatrixReal, P.color_representative,
        Q.color_representative, h, he]
  exact LinearMap.congr_fun hmaps M

set_option linter.unusedFintypeInType false in
/-- A basis-preserving reindexing preserves the entry attached to any pair
whose stable color corresponds to the stable color of the source pair.  This
is the pairwise form of `basisLinearEquiv_representative_value`: constancy on
stable relations reduces both entries to their chosen representatives. -/
theorem basisLinearEquiv_entry_eq_of_color_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : P.coherentAlgebra) {x y : X} {x' y' : Y}
    (hcolor : Q.color x' y' = e (P.color x y)) :
    ((basisLinearEquiv P Q e M : Q.coherentAlgebra) : Matrix Y Y Real)
        x' y' =
      (M : Matrix X X Real) x y := by
  calc
    ((basisLinearEquiv P Q e M : Q.coherentAlgebra) : Matrix Y Y Real)
          x' y' =
        ((basisLinearEquiv P Q e M : Q.coherentAlgebra) : Matrix Y Y Real)
          (Q.representative (e (P.color x y))).1
          (Q.representative (e (P.color x y))).2 :=
      Q.coherentAlgebra_entry_eq_of_color_eq
        (basisLinearEquiv P Q e M).property
        (hcolor.trans (Q.color_representative (e (P.color x y))).symm)
    _ = (M : Matrix X X Real)
          (P.representative (P.color x y)).1
          (P.representative (P.color x y)).2 :=
      P.basisLinearEquiv_representative_value Q e M (P.color x y)
    _ = (M : Matrix X X Real) x y :=
      P.coherentAlgebra_entry_eq_of_color_eq M.property
        (P.color_representative (P.color x y))

/-- A basis reindexing transports any two representative-selected unions of
stable relations whose selection predicates agree on corresponding colors. -/
theorem basisLinearEquiv_coherentPredicate
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (q : X → X → Prop) (r : Y → Y → Prop)
    (hrep : ∀ rho : C,
      q (P.representative rho).1 (P.representative rho).2 ↔
        r (Q.representative (e rho)).1 (Q.representative (e rho)).2) :
    basisLinearEquiv P Q e (P.coherentPredicate q) =
      Q.coherentPredicate r := by
  classical
  rw [coherentPredicate, coherentPredicate, map_sum]
  apply Fintype.sum_equiv e
  intro rho
  by_cases hq : q (P.representative rho).1 (P.representative rho).2
  · have hr := (hrep rho).mp hq
    simp [hq, hr, basisLinearEquiv_relationMatrixBasis]
  · have hr : ¬r (Q.representative (e rho)).1
        (Q.representative (e rho)).2 :=
      fun hr => hq ((hrep rho).mpr hr)
    simp [hq, hr]

/-- If a basis reindexing transports `M` to `N`, it transports every scalar
level cell of `M` to the corresponding scalar level cell of `N`. -/
theorem basisLinearEquiv_levelRelationSum
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : P.coherentAlgebra) (N : Q.coherentAlgebra)
    (hMN : basisLinearEquiv P Q e M = N) (a : Real) :
    basisLinearEquiv P Q e (P.levelRelationSum M a) =
      Q.levelRelationSum N a := by
  rw [levelRelationSum, levelRelationSum]
  apply P.basisLinearEquiv_coherentPredicate Q e
  intro rho
  have hvalue := P.basisLinearEquiv_representative_value Q e M rho
  rw [hMN] at hvalue
  rw [hvalue]

/-- Basis-preserving transport commutes with taking a finite joint level set. -/
theorem basisLinearEquiv_jointLevelRelationSum
    [Fintype I]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (M : I → P.coherentAlgebra)
    (N : I → Q.coherentAlgebra)
    (hMN : ∀ i, basisLinearEquiv P Q e (M i) = N i)
    (a : I → Real) :
    basisLinearEquiv P Q e (P.jointLevelRelationSum M a) =
      Q.jointLevelRelationSum N a := by
  rw [jointLevelRelationSum, jointLevelRelationSum]
  apply P.basisLinearEquiv_coherentPredicate Q e
  intro rho
  constructor
  · intro h i
    have hvalue := P.basisLinearEquiv_representative_value Q e (M i) rho
    rw [hMN i] at hvalue
    calc
      (N i : Matrix Y Y Real)
          (Q.representative (e rho)).1 (Q.representative (e rho)).2 =
          (M i : Matrix X X Real)
            (P.representative rho).1 (P.representative rho).2 := hvalue
      _ = a i := h i
  · intro h i
    have hvalue := P.basisLinearEquiv_representative_value Q e (M i) rho
    rw [hMN i] at hvalue
    calc
      (M i : Matrix X X Real)
          (P.representative rho).1 (P.representative rho).2 =
          (N i : Matrix Y Y Real)
            (Q.representative (e rho)).1 (Q.representative (e rho)).2 :=
        hvalue.symm
      _ = a i := h i

end StablePairPartition
end ILGProof.PairRefinement
