import ILGProof.PairRefinement.RelationMatrix
import Mathlib.LinearAlgebra.Basis.Submodule
import Mathlib.LinearAlgebra.Finsupp.LinearCombination

/-!
# The coherent algebra of a stable pair partition

This file packages the real span of the stable relation matrices and proves
the algebraic closure statements used in Appendix A.1.  Ordinary and
Hadamard multiplication need only token stability.  The identity, an
adjacency matrix, and transpose require the corresponding information to be
constant on stable color classes; those hypotheses are stated separately.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

variable {X C : Type*} [Fintype X] [DecidableEq C]

/-- The real span of the stable relation matrices. -/
def coherentAlgebra (P : StablePairPartition X C) :
    Submodule Real (Matrix X X Real) :=
  Submodule.span Real (Set.range P.relationMatrixReal)

/-- The realized stable color type is finite because it is a surjective
image of the finite set of ordered pairs. -/
theorem finiteColors (P : StablePairPartition X C) : Finite C :=
  Finite.of_surjective (fun p : X × X => P.color p.1 p.2)
    P.color_surjective

theorem relationMatrixReal_mem_coherentAlgebra
    (P : StablePairPartition X C) (rho : C) :
    P.relationMatrixReal rho ∈ P.coherentAlgebra :=
  Submodule.subset_span (Set.mem_range_self rho)

/-- The stable relation matrices are linearly independent because every
realized color has a pair on which its matrix is one and all other relation
matrices are zero. -/
theorem relationMatrixReal_linearIndependent
    (P : StablePairPartition X C) :
    LinearIndependent Real P.relationMatrixReal := by
  classical
  letI : Finite C := P.finiteColors
  letI := Fintype.ofFinite C
  refine Fintype.linearIndependent_iff.mpr ?_
  intro a ha rho
  have hentry := P.weightedRelationMatricesReal_sum_apply a
    (P.representative rho).1 (P.representative rho).2
  rw [ha] at hentry
  simpa [P.color_representative rho] using hentry.symm

/-- The relation matrices, regarded as elements of their span, form its
canonical basis. -/
noncomputable def relationMatrixBasis (P : StablePairPartition X C) :
    Module.Basis C Real P.coherentAlgebra :=
  Module.Basis.span P.relationMatrixReal_linearIndependent

@[simp]
theorem relationMatrixBasis_apply_coe
    (P : StablePairPartition X C) (rho : C) :
    (P.relationMatrixBasis rho : Matrix X X Real) =
      P.relationMatrixReal rho := by
  exact Module.Basis.coe_span_apply
    P.relationMatrixReal_linearIndependent rho

/-- Membership in the coherent algebra is exactly representability by a
real weighted sum of the relation matrices. -/
theorem mem_coherentAlgebra_iff_exists_coefficients
    [Fintype C]
    (P : StablePairPartition X C) (M : Matrix X X Real) :
    M ∈ P.coherentAlgebra ↔
      ∃ a : C -> Real, ∑ rho : C, a rho • P.relationMatrixReal rho = M := by
  simpa [coherentAlgebra] using
    (Submodule.mem_span_range_iff_exists_fun
      (R := Real) (v := P.relationMatrixReal) (x := M))

/-- Coefficients in the relation-matrix expansion are unique. -/
theorem coefficient_expansion_unique
    [Fintype C]
    (P : StablePairPartition X C) {a b : C -> Real}
    (h : (∑ rho : C, a rho • P.relationMatrixReal rho) =
      ∑ rho : C, b rho • P.relationMatrixReal rho) :
    a = b := by
  apply funext
  have hzero : (∑ rho : C,
      (a rho - b rho) • P.relationMatrixReal rho) = 0 := by
    simp_rw [sub_smul]
    rw [Finset.sum_sub_distrib, h, sub_self]
  intro rho
  exact sub_eq_zero.mp
    (Fintype.linearIndependent_iff.mp
      P.relationMatrixReal_linearIndependent _ hzero rho)

/-- The coherent algebra is closed under ordinary matrix multiplication. -/
theorem coherentAlgebra_mul_mem
    (P : StablePairPartition X C) {M N : Matrix X X Real}
    (hM : M ∈ P.coherentAlgebra) (hN : N ∈ P.coherentAlgebra) :
    M * N ∈ P.coherentAlgebra := by
  classical
  letI : Finite C := P.finiteColors
  letI := Fintype.ofFinite C
  refine Submodule.span_induction₂ (p := fun A B _ _ => A * B ∈ P.coherentAlgebra)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ hM hN
  · rintro _ _ ⟨rho, rfl⟩ ⟨sigma, rfl⟩
    rw [P.relationMatrixReal_mul rho sigma]
    exact Submodule.sum_mem _ fun tau _ =>
      Submodule.smul_mem _ _ (P.relationMatrixReal_mem_coherentAlgebra tau)
  · intro A _
    simpa only [Matrix.zero_mul] using
      (P.coherentAlgebra.zero_mem : (0 : Matrix X X Real) ∈ P.coherentAlgebra)
  · intro A _
    simpa only [Matrix.mul_zero] using
      (P.coherentAlgebra.zero_mem : (0 : Matrix X X Real) ∈ P.coherentAlgebra)
  · intro A B D _ _ _ hAD hBD
    simpa [add_mul] using P.coherentAlgebra.add_mem hAD hBD
  · intro A B D _ _ _ hAB hAD
    simpa [mul_add] using P.coherentAlgebra.add_mem hAB hAD
  · intro r A B _ _ hAB
    simpa [Matrix.smul_mul] using P.coherentAlgebra.smul_mem r hAB
  · intro r A B _ _ hAB
    simpa [Matrix.mul_smul] using P.coherentAlgebra.smul_mem r hAB

/-- The all-ones matrix `J`. -/
def allOnesMatrix : Matrix X X Real := fun _ _ => 1

/-- The all-ones matrix is the sum of all stable relation matrices. -/
theorem relationMatricesReal_sum_eq_allOnesMatrix
    [Fintype C]
    (P : StablePairPartition X C) :
    (∑ rho : C, P.relationMatrixReal rho) =
      (allOnesMatrix : Matrix X X Real) :=
  P.relationMatricesReal_sum

theorem allOnesMatrix_mem_coherentAlgebra
    (P : StablePairPartition X C) :
    (allOnesMatrix : Matrix X X Real) ∈ P.coherentAlgebra := by
  classical
  letI : Finite C := P.finiteColors
  letI := Fintype.ofFinite C
  rw [← P.relationMatricesReal_sum_eq_allOnesMatrix]
  exact Submodule.sum_mem _ fun rho _ =>
    P.relationMatrixReal_mem_coherentAlgebra rho

/-- The coherent algebra is closed under entrywise (Hadamard)
multiplication. -/
theorem coherentAlgebra_hadamard_mem
    (P : StablePairPartition X C) {M N : Matrix X X Real}
    (hM : M ∈ P.coherentAlgebra) (hN : N ∈ P.coherentAlgebra) :
    M.hadamard N ∈ P.coherentAlgebra := by
  classical
  refine Submodule.span_induction₂
    (p := fun A B _ _ => A.hadamard B ∈ P.coherentAlgebra)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ hM hN
  · rintro _ _ ⟨rho, rfl⟩ ⟨sigma, rfl⟩
    rw [P.relationMatrixReal_hadamard rho sigma]
    split_ifs
    · exact P.relationMatrixReal_mem_coherentAlgebra rho
    · exact P.coherentAlgebra.zero_mem
  · intro A _
    simpa only [Matrix.zero_hadamard] using
      (P.coherentAlgebra.zero_mem : (0 : Matrix X X Real) ∈ P.coherentAlgebra)
  · intro A _
    simpa only [Matrix.hadamard_zero] using
      (P.coherentAlgebra.zero_mem : (0 : Matrix X X Real) ∈ P.coherentAlgebra)
  · intro A B D _ _ _ hAD hBD
    simpa [Matrix.add_hadamard] using P.coherentAlgebra.add_mem hAD hBD
  · intro A B D _ _ _ hAB hAD
    simpa [Matrix.hadamard_add] using P.coherentAlgebra.add_mem hAB hAD
  · intro r A B _ _ hAB
    simpa [Matrix.smul_hadamard] using P.coherentAlgebra.smul_mem r hAB
  · intro r A B _ _ hAB
    simpa [Matrix.hadamard_smul] using P.coherentAlgebra.smul_mem r hAB

/-- A pair predicate is compatible with a stable coloring when its truth
value is constant on every stable color class. -/
structure PairPredicateCompatible
    (P : StablePairPartition X C) (q : X -> X -> Prop) : Prop where
  iff_of_color_eq : forall {x y x' y' : X},
    P.color x y = P.color x' y' -> (q x y ↔ q x' y')

/-- The `0`--`1` matrix of a pair predicate. -/
noncomputable def predicateMatrix (q : X -> X -> Prop) : Matrix X X Real :=
  fun x y => @ite Real (q x y) (Classical.propDecidable _) 1 0

/-- Every color-invariant pair predicate has its `0`--`1` matrix in the
coherent algebra. -/
theorem predicateMatrix_mem_coherentAlgebra
    (P : StablePairPartition X C) (q : X -> X -> Prop)
    (hq : PairPredicateCompatible P q) :
    predicateMatrix q ∈ P.coherentAlgebra := by
  classical
  letI : Finite C := P.finiteColors
  letI := Fintype.ofFinite C
  apply (P.mem_coherentAlgebra_iff_exists_coefficients
    (predicateMatrix q)).mpr
  let a : C -> Real := fun rho =>
    if q (P.representative rho).1 (P.representative rho).2 then 1 else 0
  refine ⟨a, ?_⟩
  ext x y
  rw [P.weightedRelationMatricesReal_sum_apply]
  have hqxy : q x y ↔
      q (P.representative (P.color x y)).1
        (P.representative (P.color x y)).2 :=
    hq.iff_of_color_eq (P.color_representative (P.color x y)).symm
  simp only [a]
  unfold predicateMatrix
  rw [hqxy]

/-- Equality information has not been merged by the stable coloring. -/
abbrev EqualityCompatible (P : StablePairPartition X C) : Prop :=
  PairPredicateCompatible P (fun x y => x = y)

/-- The identity matrix lies in the coherent algebra whenever equality is
constant on stable color classes. -/
theorem identityMatrix_mem_coherentAlgebra
    [DecidableEq X]
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) :
    (1 : Matrix X X Real) ∈ P.coherentAlgebra := by
  classical
  have hmem :=
    P.predicateMatrix_mem_coherentAlgebra (fun x y => x = y) hEq
  rw [show predicateMatrix (fun x y : X => x = y) =
      (1 : Matrix X X Real) by
    ext x y
    by_cases h : x = y <;> simp [predicateMatrix, Matrix.one_apply, h]] at hmem
  exact hmem

/-- Adjacency information has not been merged by the stable coloring.  The
definition is deliberately graph-library independent: `adj` may be the
adjacency predicate of any graph representation. -/
abbrev AdjacencyCompatible
    (P : StablePairPartition X C) (adj : X -> X -> Prop) : Prop :=
  PairPredicateCompatible P adj

/-- The adjacency matrix of any color-invariant adjacency predicate belongs
to the coherent algebra. -/
theorem adjacencyMatrix_mem_coherentAlgebra
    (P : StablePairPartition X C) (adj : X -> X -> Prop)
    (hAdj : AdjacencyCompatible P adj) :
    predicateMatrix adj ∈ P.coherentAlgebra :=
  P.predicateMatrix_mem_coherentAlgebra adj hAdj

/-- Reversing coordinates sends equal stable colors to equal stable colors.
This is precisely the additional property needed for transpose closure. -/
structure SwapCompatible (P : StablePairPartition X C) : Prop where
  color_swap_eq_of_color_eq : forall {x y x' y' : X},
    P.color x y = P.color x' y' -> P.color y x = P.color y' x'

/-- The stable color obtained by reversing a representative pair. -/
noncomputable def swappedColor (P : StablePairPartition X C) (rho : C) : C :=
  P.color (P.representative rho).2 (P.representative rho).1

theorem swappedColor_color
    (P : StablePairPartition X C) (hSwap : SwapCompatible P) (x y : X) :
    P.swappedColor (P.color x y) = P.color y x := by
  unfold swappedColor
  symm
  exact hSwap.color_swap_eq_of_color_eq
    (P.color_representative (P.color x y)).symm

theorem swappedColor_involutive
    (P : StablePairPartition X C) (hSwap : SwapCompatible P) :
    Function.Involutive P.swappedColor := by
  intro rho
  let x := (P.representative rho).1
  let y := (P.representative rho).2
  calc
    P.swappedColor (P.swappedColor rho) =
        P.swappedColor (P.color y x) := by
      rw [show P.swappedColor rho = P.color y x by rfl]
    _ = P.color x y := P.swappedColor_color hSwap y x
    _ = rho := P.color_representative rho

theorem color_swap_eq_iff
    (P : StablePairPartition X C) (hSwap : SwapCompatible P)
    (x y : X) (rho : C) :
    P.color y x = rho ↔ P.color x y = P.swappedColor rho := by
  constructor
  · intro h
    calc
      P.color x y = P.swappedColor (P.swappedColor (P.color x y)) :=
        (P.swappedColor_involutive hSwap (P.color x y)).symm
      _ = P.swappedColor (P.color y x) :=
        congrArg P.swappedColor (P.swappedColor_color hSwap x y)
      _ = P.swappedColor rho := congrArg P.swappedColor h
  · intro h
    calc
      P.color y x = P.swappedColor (P.color x y) :=
        (P.swappedColor_color hSwap x y).symm
      _ = P.swappedColor (P.swappedColor rho) := congrArg P.swappedColor h
      _ = rho := P.swappedColor_involutive hSwap rho

theorem relationMatrixReal_transpose
    (P : StablePairPartition X C) (hSwap : SwapCompatible P) (rho : C) :
    Matrix.transpose (P.relationMatrixReal rho) =
      P.relationMatrixReal (P.swappedColor rho) := by
  classical
  ext x y
  simp only [Matrix.transpose_apply, relationMatrixReal_apply]
  simp only [P.color_swap_eq_iff hSwap x y rho]

/-- Under coordinate-swap compatibility, the whole coherent algebra is
closed under transpose. -/
theorem coherentAlgebra_transpose_mem
    (P : StablePairPartition X C) (hSwap : SwapCompatible P)
    {M : Matrix X X Real} (hM : M ∈ P.coherentAlgebra) :
    Matrix.transpose M ∈ P.coherentAlgebra := by
  classical
  induction hM using Submodule.span_induction with
  | mem M hM =>
      obtain ⟨rho, rfl⟩ := hM
      rw [P.relationMatrixReal_transpose hSwap rho]
      exact P.relationMatrixReal_mem_coherentAlgebra _
  | zero => exact P.coherentAlgebra.zero_mem
  | add A B _ _ hA hB =>
      simpa [Matrix.transpose_add] using P.coherentAlgebra.add_mem hA hB
  | smul r A _ hA =>
      simpa [Matrix.transpose_smul] using P.coherentAlgebra.smul_mem r hA

end StablePairPartition

/-- A real matrix submodule with the closure properties of a coherent
algebra.  Keeping this as a property of a `Submodule` makes it directly
usable when taking the smallest such submodule containing prescribed
generators such as an adjacency matrix. -/
structure IsCoherentSubmodule
    {X : Type*} [Fintype X] [DecidableEq X]
    (S : Submodule Real (Matrix X X Real)) : Prop where
  one_mem : (1 : Matrix X X Real) ∈ S
  allOnes_mem : (fun _ _ => (1 : Real)) ∈ S
  mul_mem : forall {M N : Matrix X X Real}, M ∈ S -> N ∈ S -> M * N ∈ S
  hadamard_mem : forall {M N : Matrix X X Real},
    M ∈ S -> N ∈ S -> M.hadamard N ∈ S
  transpose_mem : forall {M : Matrix X X Real}, M ∈ S -> Matrix.transpose M ∈ S

/-- The coherent submodules that contain a prescribed matrix. -/
def coherentSubmodulesContaining
    {X : Type*} [Fintype X] [DecidableEq X]
    (A : Matrix X X Real) : Set (Submodule Real (Matrix X X Real)) :=
  {S | IsCoherentSubmodule S ∧ A ∈ S}

namespace StablePairPartition

variable {X C : Type*} [Fintype X]
  [DecidableEq X] [DecidableEq C]

/-- Exact stable-closure hypothesis for a proposed generator `A`: every
coherent submodule containing `A` contains each stable relation matrix.

This property is deliberately separate from token stability.  Token
stability proves closure of the resulting span, but by itself does not rule
out an arbitrarily finer coherent partition.  A formal construction of the
stable refinement must establish this property to identify the stable span
with the *smallest* coherent algebra generated by the initial matrices. -/
structure RelationMatricesGeneratedBy
    (P : StablePairPartition X C) (A : Matrix X X Real) : Prop where
  relation_mem : forall (S : Submodule Real (Matrix X X Real)),
    IsCoherentSubmodule S -> A ∈ S ->
      forall rho : C, P.relationMatrixReal rho ∈ S

/-- The exact stable-closure hypothesis extends from relation matrices to
their entire real span. -/
theorem coherentAlgebra_le_of_relationMatricesGeneratedBy
    (P : StablePairPartition X C) (A : Matrix X X Real)
    (hGenerated : RelationMatricesGeneratedBy P A)
    {S : Submodule Real (Matrix X X Real)}
    (hS : IsCoherentSubmodule S) (hA : A ∈ S) :
    P.coherentAlgebra ≤ S := by
  rw [coherentAlgebra, Submodule.span_le]
  rintro M ⟨rho, rfl⟩
  exact hGenerated.relation_mem S hS hA rho

/-- With explicit equality and coordinate-swap compatibility, the stable
relation-matrix span is a coherent submodule. -/
theorem coherentAlgebra_isCoherentSubmodule
    (P : StablePairPartition X C)
    (hEq : EqualityCompatible P) (hSwap : SwapCompatible P) :
    IsCoherentSubmodule P.coherentAlgebra where
  one_mem := P.identityMatrix_mem_coherentAlgebra hEq
  allOnes_mem := by
    rw [show (fun _ _ : X => (1 : Real)) =
      (allOnesMatrix : Matrix X X Real) by rfl]
    exact P.allOnesMatrix_mem_coherentAlgebra
  mul_mem := fun hM hN => P.coherentAlgebra_mul_mem hM hN
  hadamard_mem := fun hM hN => P.coherentAlgebra_hadamard_mem hM hN
  transpose_mem := fun hM => P.coherentAlgebra_transpose_mem hSwap hM

/-- Under the graph-initial compatibility properties and the explicit
stable-closure hypothesis, the stable relation-matrix span is the smallest
coherent submodule containing the adjacency matrix. -/
theorem coherentAlgebra_isLeast_containing_adjacency
    (P : StablePairPartition X C) (adj : X -> X -> Prop)
    (hEq : EqualityCompatible P) (hAdj : AdjacencyCompatible P adj)
    (hSwap : SwapCompatible P)
    (hGenerated : RelationMatricesGeneratedBy P (predicateMatrix adj)) :
    IsLeast (coherentSubmodulesContaining (predicateMatrix adj))
      P.coherentAlgebra := by
  refine ⟨⟨P.coherentAlgebra_isCoherentSubmodule hEq hSwap,
    P.adjacencyMatrix_mem_coherentAlgebra adj hAdj⟩, ?_⟩
  intro S hS
  exact P.coherentAlgebra_le_of_relationMatricesGeneratedBy
    (predicateMatrix adj) hGenerated hS.1 hS.2

end StablePairPartition
end ILGProof.PairRefinement
