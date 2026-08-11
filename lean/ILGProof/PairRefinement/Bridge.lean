import ILGProof.PairRefinement.CoherentAlgebra
import ILGProof.PairRefinement.Trace
import Mathlib.Algebra.Module.Submodule.Equiv
import Mathlib.LinearAlgebra.StdBasis

/-!
# The two-graph stable-pair bridge

This file isolates the exact numerical data carried by an algebraic
isomorphism of stable pair configurations.  A bijection of stable colors is
not, by itself, enough: ordinary multiplication is transported precisely
when the intersection numbers are transported.  Initial colors and coordinate
reversal are kept as separate, explicit compatibility hypotheses.
-/

set_option autoImplicit false

-- The bridge is presented uniformly over finite color sets.  Some basis-only
-- lemmas do not consume every ambient finiteness/decidability instance, but
-- retaining the uniform section signature keeps the transport API usable in
-- both directions without repeated local instance plumbing.
set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Synthesis of a matrix that is constant on every stable pair-color class.
The coefficient of `rho` is the value on the relation `R_rho`. -/
def coefficientSynthesis (P : StablePairPartition X C) :
    (C -> Real) →ₗ[Real] Matrix X X Real where
  toFun a := fun x y => a (P.color x y)
  map_add' a b := by
    ext x y
    rfl
  map_smul' r a := by
    ext x y
    rfl

@[simp]
theorem coefficientSynthesis_apply
    (P : StablePairPartition X C) (a : C -> Real) (x y : X) :
    P.coefficientSynthesis a x y = a (P.color x y) := rfl

/-- Stable-color coefficients are unique because every declared color is
realized by an ordered pair. -/
theorem coefficientSynthesis_injective (P : StablePairPartition X C) :
    Function.Injective P.coefficientSynthesis := by
  intro a b hab
  funext rho
  let xy := P.representative rho
  have hxy := congrArg (fun M : Matrix X X Real => M xy.1 xy.2) hab
  simpa [xy, P.color_representative rho] using hxy

/-- Coefficient synthesis is exactly the linear combination of the stable
relation matrices with those coefficients. -/
theorem coefficientSynthesis_eq_sum
    (P : StablePairPartition X C) (a : C -> Real) :
    P.coefficientSynthesis a =
      ∑ rho : C, a rho • P.relationMatrixReal rho := by
  ext x y
  exact (P.weightedRelationMatricesReal_sum_apply a x y).symm

/-- A stable relation matrix is the synthesis of the corresponding coordinate
unit vector. -/
theorem coefficientSynthesis_single
    (P : StablePairPartition X C) (rho : C) :
    P.coefficientSynthesis (Pi.single rho 1) = P.relationMatrixReal rho := by
  classical
  ext x y
  by_cases h : P.color x y = rho
  · subst rho
    simp [coefficientSynthesis, relationMatrixReal]
  · simp [coefficientSynthesis, relationMatrixReal, Pi.single, h]

/-- Convolution of stable-color coefficients using the intersection numbers. -/
noncomputable def multiplyCoefficients
    (P : StablePairPartition X C) (a b : C -> Real) (tau : C) : Real :=
  ∑ rho : C, ∑ sigma : C,
    a rho * b sigma * (P.intersectionNumber rho sigma tau : Real)

/-- Intersection-number convolution synthesizes ordinary matrix
multiplication. -/
theorem coefficientSynthesis_multiplyCoefficients
    (P : StablePairPartition X C) (a b : C -> Real) :
    P.coefficientSynthesis (P.multiplyCoefficients a b) =
      P.coefficientSynthesis a * P.coefficientSynthesis b := by
  classical
  rw [P.coefficientSynthesis_eq_sum, P.coefficientSynthesis_eq_sum,
    P.coefficientSynthesis_eq_sum]
  simp_rw [Matrix.sum_mul, Matrix.mul_sum, Matrix.smul_mul, Matrix.mul_smul,
    P.relationMatrixReal_mul]
  simp only [multiplyCoefficients, Finset.smul_sum, Finset.sum_smul, smul_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro rho _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro sigma _
  apply Finset.sum_congr rfl
  intro tau _
  congr 1
  ring

/-- The real vector space spanned by the stable relation matrices, presented
as the range of its unique coefficient synthesis map. -/
def coefficientSpace (P : StablePairPartition X C) :
    Submodule Real (Matrix X X Real) :=
  LinearMap.range P.coefficientSynthesis

/-- The coefficient presentation and the span presentation define the same
subspace of real matrices. -/
theorem coefficientSpace_eq_coherentAlgebra (P : StablePairPartition X C) :
    P.coefficientSpace = P.coherentAlgebra := by
  apply le_antisymm
  · rintro M ⟨a, rfl⟩
    rw [P.coefficientSynthesis_eq_sum]
    exact Submodule.sum_mem _ fun rho _ =>
      Submodule.smul_mem _ _ (P.relationMatrixReal_mem_coherentAlgebra rho)
  · apply Submodule.span_le.mpr
    rintro M ⟨rho, rfl⟩
    refine ⟨Pi.single rho 1, ?_⟩
    exact P.coefficientSynthesis_single rho

/-- Coefficients give canonical coordinates on the stable pair space. -/
noncomputable def coefficientSpaceEquiv (P : StablePairPartition X C) :
    (C -> Real) ≃ₗ[Real] P.coefficientSpace :=
  LinearEquiv.ofInjective P.coefficientSynthesis P.coefficientSynthesis_injective

/-- Ordinary multiplication internal to the stable pair space, written in
its canonical intersection-number coordinates. -/
noncomputable def coefficientProduct
    (P : StablePairPartition X C) (M N : P.coefficientSpace) :
    P.coefficientSpace :=
  P.coefficientSpaceEquiv
    (P.multiplyCoefficients
      (P.coefficientSpaceEquiv.symm M)
      (P.coefficientSpaceEquiv.symm N))

theorem coefficientProduct_coe
    (P : StablePairPartition X C) (M N : P.coefficientSpace) :
    (P.coefficientProduct M N : Matrix X X Real) =
      (M : Matrix X X Real) * (N : Matrix X X Real) := by
  change P.coefficientSynthesis
      (P.multiplyCoefficients
        (P.coefficientSpaceEquiv.symm M)
        (P.coefficientSpaceEquiv.symm N)) = _
  rw [P.coefficientSynthesis_multiplyCoefficients]
  congr 1
  · exact congrArg Subtype.val
      (P.coefficientSpaceEquiv.apply_symm_apply M)
  · exact congrArg Subtype.val
      (P.coefficientSpaceEquiv.apply_symm_apply N)

/-- Entrywise multiplication internal to the stable pair space is pointwise
multiplication of its stable-color coefficients. -/
noncomputable def coefficientHadamard
    (P : StablePairPartition X C) (M N : P.coefficientSpace) :
    P.coefficientSpace :=
  P.coefficientSpaceEquiv
    (fun rho => P.coefficientSpaceEquiv.symm M rho *
      P.coefficientSpaceEquiv.symm N rho)

theorem coefficientHadamard_coe
    (P : StablePairPartition X C) (M N : P.coefficientSpace) :
    (P.coefficientHadamard M N : Matrix X X Real) =
      Matrix.hadamard (M : Matrix X X Real) (N : Matrix X X Real) := by
  ext x y
  change P.coefficientSpaceEquiv.symm M (P.color x y) *
      P.coefficientSpaceEquiv.symm N (P.color x y) = _
  rw [Matrix.hadamard_apply]
  congr 1
  · exact congrArg (fun A : Matrix X X Real => A x y)
      (congrArg Subtype.val (P.coefficientSpaceEquiv.apply_symm_apply M))
  · exact congrArg (fun A : Matrix X X Real => A x y)
      (congrArg Subtype.val (P.coefficientSpaceEquiv.apply_symm_apply N))

/-- The all-ones element in stable-color coordinates. -/
noncomputable def coefficientAllOnes
    (P : StablePairPartition X C) : P.coefficientSpace :=
  P.coefficientSpaceEquiv (fun _ => 1)

theorem coefficientAllOnes_coe (P : StablePairPartition X C) :
    (P.coefficientAllOnes : Matrix X X Real) = allOnesMatrix := by
  rfl

/-- Ordinary multiplication as a bilinear map on the coherent matrix span. -/
noncomputable def coherentMultiplication (P : StablePairPartition X C) :
    P.coherentAlgebra →ₗ[Real] P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra where
  toFun M :=
    { toFun := fun N =>
        ⟨(M : Matrix X X Real) * (N : Matrix X X Real),
          P.coherentAlgebra_mul_mem M.property N.property⟩
      map_add' := by
        intro N₁ N₂
        apply Subtype.ext
        simp [Matrix.mul_add]
      map_smul' := by
        intro r N
        apply Subtype.ext
        simp [Matrix.mul_smul] }
  map_add' := by
    intro M₁ M₂
    apply LinearMap.ext
    intro N
    apply Subtype.ext
    simp [Matrix.add_mul]
  map_smul' := by
    intro r M
    apply LinearMap.ext
    intro N
    apply Subtype.ext
    simp [Matrix.smul_mul]

/-- Hadamard multiplication as a bilinear map on the coherent matrix span. -/
noncomputable def coherentHadamard (P : StablePairPartition X C) :
    P.coherentAlgebra →ₗ[Real] P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra where
  toFun M :=
    { toFun := fun N =>
        ⟨Matrix.hadamard (M : Matrix X X Real) (N : Matrix X X Real),
          P.coherentAlgebra_hadamard_mem M.property N.property⟩
      map_add' := by
        intro N₁ N₂
        apply Subtype.ext
        simp [Matrix.hadamard_add]
      map_smul' := by
        intro r N
        apply Subtype.ext
        simp [Matrix.hadamard_smul] }
  map_add' := by
    intro M₁ M₂
    apply LinearMap.ext
    intro N
    apply Subtype.ext
    simp [Matrix.add_hadamard]
  map_smul' := by
    intro r M
    apply LinearMap.ext
    intro N
    apply Subtype.ext
    simp [Matrix.smul_hadamard]

/-- The intersection-number formula internalized in the coherent span. -/
theorem coherentMultiplication_relationMatrixBasis
    (P : StablePairPartition X C) (rho sigma : C) :
    P.coherentMultiplication (P.relationMatrixBasis rho)
        (P.relationMatrixBasis sigma) =
      ∑ tau : C, (P.intersectionNumber rho sigma tau : Real) •
        P.relationMatrixBasis tau := by
  apply Subtype.ext
  change (P.relationMatrixBasis rho : Matrix X X Real) *
      (P.relationMatrixBasis sigma : Matrix X X Real) = _
  simp only [relationMatrixBasis_apply_coe, Submodule.coe_sum,
    Submodule.coe_smul_of_tower]
  exact P.relationMatrixReal_mul rho sigma

/-- The stable relation basis diagonalizes Hadamard multiplication. -/
theorem coherentHadamard_relationMatrixBasis
    (P : StablePairPartition X C) (rho sigma : C) :
    P.coherentHadamard (P.relationMatrixBasis rho)
        (P.relationMatrixBasis sigma) =
      if rho = sigma then P.relationMatrixBasis rho else 0 := by
  apply Subtype.ext
  change Matrix.hadamard
      (P.relationMatrixBasis rho : Matrix X X Real)
      (P.relationMatrixBasis sigma : Matrix X X Real) = _
  simp only [relationMatrixBasis_apply_coe]
  rw [P.relationMatrixReal_hadamard]
  split_ifs
  · exact (P.relationMatrixBasis_apply_coe rho).symm
  · rfl

/-- Transpose as a linear endomorphism of a swap-compatible coherent span. -/
noncomputable def coherentTranspose
    (P : StablePairPartition X C) (hSwap : SwapCompatible P) :
    P.coherentAlgebra →ₗ[Real] P.coherentAlgebra where
  toFun M :=
    ⟨Matrix.transpose (M : Matrix X X Real),
      P.coherentAlgebra_transpose_mem hSwap M.property⟩
  map_add' M N := by
    apply Subtype.ext
    simp [Matrix.transpose_add]
  map_smul' r M := by
    apply Subtype.ext
    simp [Matrix.transpose_smul]

@[simp]
theorem coherentTranspose_relationMatrixBasis
    (P : StablePairPartition X C) (hSwap : SwapCompatible P) (rho : C) :
    P.coherentTranspose hSwap (P.relationMatrixBasis rho) =
      P.relationMatrixBasis (P.swappedColor rho) := by
  apply Subtype.ext
  change Matrix.transpose
      (P.relationMatrixBasis rho : Matrix X X Real) = _
  rw [P.relationMatrixBasis_apply_coe,
    P.relationMatrixReal_transpose hSwap,
    P.relationMatrixBasis_apply_coe]

/-- The coherent-space element obtained by selecting exactly those stable
colors whose representatives satisfy `q`. -/
noncomputable def coherentPredicate
    (P : StablePairPartition X C) (q : X -> X -> Prop) :
    P.coherentAlgebra :=
  ∑ rho : C,
    (@ite Real
      (q (P.representative rho).1 (P.representative rho).2)
      (Classical.propDecidable _)
      1 0) • P.relationMatrixBasis rho

/-- If `q` is constant on stable color classes, the selected basis sum is
exactly its `0`--`1` predicate matrix. -/
theorem coherentPredicate_coe
    (P : StablePairPartition X C) (q : X -> X -> Prop)
    (hq : PairPredicateCompatible P q) :
    (P.coherentPredicate q : Matrix X X Real) = predicateMatrix q := by
  classical
  ext x y
  simp only [coherentPredicate, Submodule.coe_sum,
    Submodule.coe_smul_of_tower, relationMatrixBasis_apply_coe]
  rw [P.weightedRelationMatricesReal_sum_apply]
  have hiff : q (P.representative (P.color x y)).1
      (P.representative (P.color x y)).2 ↔ q x y :=
    hq.iff_of_color_eq (P.color_representative (P.color x y))
  simp [predicateMatrix, hiff]

/-- The canonical all-ones element, expressed as the sum of all relation
basis matrices. -/
noncomputable def coherentAllOnes
    (P : StablePairPartition X C) : P.coherentAlgebra :=
  P.coherentPredicate (fun _ _ => True)

theorem coherentAllOnes_coe (P : StablePairPartition X C) :
    (P.coherentAllOnes : Matrix X X Real) = allOnesMatrix := by
  rw [coherentAllOnes, P.coherentPredicate_coe]
  · ext x y
    simp [predicateMatrix, allOnesMatrix]
  · exact ⟨by simp⟩

/-- A support size written as the real sum of its `0`--`1` entries. -/
theorem relationSize_cast_eq_sum
    (P : StablePairPartition X C) (rho : C) :
    (P.relationSize rho : Real) =
      ∑ x : X, ∑ y : X,
        if P.color x y = rho then (1 : Real) else 0 := by
  classical
  unfold relationSize
  rw [Finset.card_eq_sum_ones, Finset.sum_filter]
  simp_rw [Nat.cast_sum]
  rw [Fintype.sum_prod_type]
  simp

/-- When equality is not merged, the trace of a basis relation is its support
size for a diagonal color and zero for a nondiagonal color. -/
theorem trace_relationMatrixReal
    [DecidableEq X]
    (P : StablePairPartition X C) (hEq : EqualityCompatible P) (rho : C) :
    Matrix.trace (P.relationMatrixReal rho) =
      if (P.representative rho).1 = (P.representative rho).2 then
        (P.relationSize rho : Real) else 0 := by
  classical
  simp only [Matrix.trace, Matrix.diag, relationMatrixReal_apply]
  by_cases hdiag : (P.representative rho).1 = (P.representative rho).2
  · rw [if_pos hdiag, P.relationSize_cast_eq_sum]
    apply Finset.sum_congr rfl
    intro x _
    rw [Finset.sum_eq_single x]
    · intro y _ hyx
      have hcolor : P.color x y ≠ rho := by
        intro hxy
        have heq : x = y ↔
            (P.representative rho).1 = (P.representative rho).2 :=
          hEq.iff_of_color_eq (hxy.trans (P.color_representative rho).symm)
        exact hyx (heq.mpr hdiag).symm
      simp [hcolor]
    · simp
  · rw [if_neg hdiag]
    apply Finset.sum_eq_zero
    intro x _
    have hcolor : P.color x x ≠ rho := by
      intro hxx
      have heq : x = x ↔
          (P.representative rho).1 = (P.representative rho).2 :=
        hEq.iff_of_color_eq (hxx.trans (P.color_representative rho).symm)
      exact hdiag (heq.mp rfl)
    simp [hcolor]

/-- The ordinary matrix trace restricted to the coherent span. -/
def coherentTrace (P : StablePairPartition X C) :
    P.coherentAlgebra →ₗ[Real] Real where
  toFun M := Matrix.trace (M : Matrix X X Real)
  map_add' M N := by simp [Matrix.trace_add]
  map_smul' r M := by simp [Matrix.trace_smul]

/-- Reindex a coefficient function along a bijection of stable colors. -/
def reindexCoefficients (e : C ≃ D) :
    (C -> Real) ≃ₗ[Real] (D -> Real) where
  toFun a := fun delta => a (e.symm delta)
  invFun b := fun rho => b (e rho)
  left_inv a := by
    funext rho
    simp
  right_inv b := by
    funext delta
    simp
  map_add' a b := by
    funext delta
    rfl
  map_smul' r a := by
    funext delta
    rfl

@[simp]
theorem reindexCoefficients_apply (e : C ≃ D) (a : C -> Real) (delta : D) :
    reindexCoefficients e a delta = a (e.symm delta) := rfl

@[simp]
theorem reindexCoefficients_apply_image (e : C ≃ D) (a : C -> Real) (rho : C) :
    reindexCoefficients e a (e rho) = a rho := by
  simp

theorem reindexCoefficients_single (e : C ≃ D) (rho : C) :
    reindexCoefficients e (Pi.single rho (1 : Real)) =
      Pi.single (e rho) 1 := by
  classical
  funext delta
  by_cases h : delta = e rho
  · subst delta
    simp
  · have hs : e.symm delta ≠ rho := by
      intro hs
      apply h
      simpa using congrArg e hs
    simp [reindexCoefficients, Pi.single, h, hs]

/-- The precise stable numerical data needed to transport ordinary matrix
multiplication.  No multiplication-preservation conclusion is included as a
field: it is derived below from preservation of the intersection numbers. -/
structure AlgebraicColorEquiv
    (P : StablePairPartition X C) (Q : StablePairPartition Y D) where
  colorEquiv : C ≃ D
  intersectionNumber_eq : forall rho sigma tau : C,
    Q.intersectionNumber (colorEquiv rho) (colorEquiv sigma) (colorEquiv tau) =
      P.intersectionNumber rho sigma tau

/-- Explicit compatibility of two pair predicates with a color bijection.
For equality and adjacency these are precisely the hypotheses that the
initial three pair classes have been transported. -/
structure PredicateTransport
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    (E : AlgebraicColorEquiv P Q)
    (q : X -> X -> Prop) (r : Y -> Y -> Prop) : Prop where
  left_compatible : PairPredicateCompatible P q
  right_compatible : PairPredicateCompatible Q r
  representative_iff : forall rho : C,
    q (P.representative rho).1 (P.representative rho).2 ↔
      r (Q.representative (E.colorEquiv rho)).1
        (Q.representative (E.colorEquiv rho)).2

/-- Coordinate reversal is transported by the stable-color bijection. -/
structure SwapTransport
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    (E : AlgebraicColorEquiv P Q) : Prop where
  left_compatible : SwapCompatible P
  right_compatible : SwapCompatible Q
  swappedColor_eq : forall rho : C,
    E.colorEquiv (P.swappedColor rho) =
      Q.swappedColor (E.colorEquiv rho)

/-- Stable relation sizes are transported.  This is the histogram information
used in the round-by-round converse and, via `trace (R R^T)`, the trace data
used in the coherent-algebra bridge. -/
def RelationSizeTransport
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    (E : AlgebraicColorEquiv P Q) : Prop :=
  forall rho : C, Q.relationSize (E.colorEquiv rho) = P.relationSize rho

/-- Equality-class transport. -/
abbrev EqualityTransport
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    (E : AlgebraicColorEquiv P Q) : Prop :=
  PredicateTransport E (fun x y => x = y) (fun x y => x = y)

/-- Adjacency-class transport for two graph adjacency predicates. -/
abbrev AdjacencyTransport
    {P : StablePairPartition X C} {Q : StablePairPartition Y D}
    (E : AlgebraicColorEquiv P Q)
    (adjX : X -> X -> Prop) (adjY : Y -> Y -> Prop) : Prop :=
  PredicateTransport E adjX adjY

/-- The linear equivalence determined by a bare bijection of relation-basis
indices.  Multiplicativity is a theorem exactly when the intersection numbers
match; it is not built into this definition. -/
noncomputable def basisLinearEquiv
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) :
    P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra :=
  P.relationMatrixBasis.equiv Q.relationMatrixBasis e

@[simp]
theorem basisLinearEquiv_relationMatrixBasis
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) (rho : C) :
    basisLinearEquiv P Q e (P.relationMatrixBasis rho) =
      Q.relationMatrixBasis (e rho) := by
  simp [basisLinearEquiv]

namespace AlgebraicColorEquiv

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}

/-- The basis-preserving real linear equivalence induced by a stable-color
bijection. -/
noncomputable def linearEquiv (E : AlgebraicColorEquiv P Q) :
    P.coefficientSpace ≃ₗ[Real] Q.coefficientSpace :=
  P.coefficientSpaceEquiv.symm |>.trans
    ((reindexCoefficients E.colorEquiv).trans Q.coefficientSpaceEquiv)

/-- The coefficient range is canonically the relation-matrix span used in
the paper. -/
noncomputable def coefficientToCoherent
    (P : StablePairPartition X C) :
    P.coefficientSpace ≃ₗ[Real] P.coherentAlgebra :=
  LinearEquiv.ofEq P.coefficientSpace P.coherentAlgebra
    P.coefficientSpace_eq_coherentAlgebra

/-- The actual basis-preserving linear equivalence between the two coherent
matrix spans. -/
noncomputable def coherentLinearEquiv (E : AlgebraicColorEquiv P Q) :
    P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra :=
  basisLinearEquiv P Q E.colorEquiv

/-- The bridge has the expected concrete action: it preserves the coefficient
attached to corresponding stable colors. -/
theorem linearEquiv_coe_apply
    (E : AlgebraicColorEquiv P Q) (M : P.coefficientSpace) (u v : Y) :
    (E.linearEquiv M : Matrix Y Y Real) u v =
      (P.coefficientSpaceEquiv.symm M) (E.colorEquiv.symm (Q.color u v)) := by
  rfl

/-- A stable relation matrix regarded as an element of the coefficient space. -/
noncomputable def relationVector
    (P : StablePairPartition X C) (rho : C) : P.coefficientSpace :=
  P.coefficientSpaceEquiv (Pi.single rho 1)

@[simp]
theorem relationVector_coe
    (P : StablePairPartition X C) (rho : C) :
    (relationVector P rho : Matrix X X Real) = P.relationMatrixReal rho := by
  rw [relationVector, coefficientSpaceEquiv]
  exact coefficientSynthesis_single P rho

/-- The induced linear equivalence maps each relation basis vector to the
relation basis vector indexed by the corresponding stable color. -/
@[simp]
theorem linearEquiv_relationVector
    (E : AlgebraicColorEquiv P Q) (rho : C) :
    E.linearEquiv (relationVector P rho) =
      relationVector Q (E.colorEquiv rho) := by
  simp [linearEquiv, relationVector, reindexCoefficients_single]

/-- On the canonical matrix basis, the coherent-span map is exactly the
declared stable-color bijection. -/
@[simp]
theorem coherentLinearEquiv_relationMatrixBasis
    (E : AlgebraicColorEquiv P Q) (rho : C) :
    E.coherentLinearEquiv (P.relationMatrixBasis rho) =
      Q.relationMatrixBasis (E.colorEquiv rho) := by
  simp [coherentLinearEquiv]

/-- The span map is the unique linear equivalence carrying each stable
relation matrix to its named mate. -/
theorem coherentLinearEquiv_eq_basis_equiv
    (E : AlgebraicColorEquiv P Q) :
    E.coherentLinearEquiv =
      P.relationMatrixBasis.equiv Q.relationMatrixBasis E.colorEquiv := by
  rfl

/-- Corresponding unions of stable color classes are transported. -/
theorem coherentLinearEquiv_predicate
    (E : AlgebraicColorEquiv P Q)
    (q : X -> X -> Prop) (r : Y -> Y -> Prop)
    (T : PredicateTransport E q r) :
    E.coherentLinearEquiv (P.coherentPredicate q) =
      Q.coherentPredicate r := by
  classical
  rw [coherentPredicate, coherentPredicate, map_sum]
  apply Fintype.sum_equiv E.colorEquiv
  intro rho
  by_cases hq : q (P.representative rho).1 (P.representative rho).2
  · have hr := (T.representative_iff rho).mp hq
    simp [hq, hr]
  · have hr : ¬r (Q.representative (E.colorEquiv rho)).1
        (Q.representative (E.colorEquiv rho)).2 := by
      intro hr
      exact hq ((T.representative_iff rho).mpr hr)
    simp [hq, hr]

/-- In particular, the all-ones matrix `J` is always preserved. -/
theorem coherentLinearEquiv_allOnes
    (E : AlgebraicColorEquiv P Q) :
    E.coherentLinearEquiv P.coherentAllOnes = Q.coherentAllOnes := by
  apply E.coherentLinearEquiv_predicate
  exact
    { left_compatible := ⟨by simp⟩
      right_compatible := ⟨by simp⟩
      representative_iff := by simp }

/-- Equality-class transport makes the preceding predicate theorem exactly
preservation of the identity matrix `I`. -/
theorem coherentLinearEquiv_identity
    [DecidableEq X] [DecidableEq Y]
    (E : AlgebraicColorEquiv P Q) (T : EqualityTransport E) :
    (E.coherentLinearEquiv
        (P.coherentPredicate (fun x y => x = y)) : Matrix Y Y Real) = 1 := by
  rw [E.coherentLinearEquiv_predicate _ _ T,
    Q.coherentPredicate_coe _ T.right_compatible]
  ext x y
  by_cases h : x = y <;> simp [predicateMatrix, Matrix.one_apply, h]

/-- Adjacency-class transport makes the same theorem preservation of the two
adjacency matrices. -/
theorem coherentLinearEquiv_adjacency
    (E : AlgebraicColorEquiv P Q)
    (adjX : X -> X -> Prop) (adjY : Y -> Y -> Prop)
    (T : AdjacencyTransport E adjX adjY) :
    (E.coherentLinearEquiv (P.coherentPredicate adjX) :
        Matrix Y Y Real) = predicateMatrix adjY := by
  rw [E.coherentLinearEquiv_predicate _ _ T,
    Q.coherentPredicate_coe _ T.right_compatible]

/-- A swap-compatible basis bijection commutes with matrix transpose. -/
theorem coherentLinearEquiv_transpose
    (E : AlgebraicColorEquiv P Q) (T : SwapTransport E)
    (M : P.coherentAlgebra) :
    E.coherentLinearEquiv
        (P.coherentTranspose T.left_compatible M) =
      Q.coherentTranspose T.right_compatible
        (E.coherentLinearEquiv M) := by
  let lhs : P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    E.coherentLinearEquiv.toLinearMap.comp
      (P.coherentTranspose T.left_compatible)
  let rhs : P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    (Q.coherentTranspose T.right_compatible).comp
      E.coherentLinearEquiv.toLinearMap
  have hmaps : lhs = rhs := by
    apply P.relationMatrixBasis.ext
    intro rho
    change E.coherentLinearEquiv
        (P.coherentTranspose T.left_compatible
          (P.relationMatrixBasis rho)) =
      Q.coherentTranspose T.right_compatible
        (E.coherentLinearEquiv (P.relationMatrixBasis rho))
    rw [P.coherentTranspose_relationMatrixBasis,
      E.coherentLinearEquiv_relationMatrixBasis,
      E.coherentLinearEquiv_relationMatrixBasis,
      Q.coherentTranspose_relationMatrixBasis,
      T.swappedColor_eq]
  exact LinearMap.congr_fun hmaps M

/-- Transported stable relation sizes are equivalently transported traces of
the basis Gram matrices `R_rho R_rho^T`. -/
theorem trace_relationMatrixGram_eq
    (E : AlgebraicColorEquiv P Q) (hSize : RelationSizeTransport E)
    (rho : C) :
    Matrix.trace
        (Q.relationMatrixReal (E.colorEquiv rho) *
          Matrix.transpose (Q.relationMatrixReal (E.colorEquiv rho))) =
      Matrix.trace
        (P.relationMatrixReal rho *
          Matrix.transpose (P.relationMatrixReal rho)) := by
  rw [Q.trace_relationMatrixReal_mul_transpose,
    P.trace_relationMatrixReal_mul_transpose, hSize rho]

/-- Equality-class and relation-size transport force preservation of the
ordinary matrix trace on the entire coherent span. -/
theorem coherentLinearEquiv_trace
    [DecidableEq X] [DecidableEq Y]
    (E : AlgebraicColorEquiv P Q) (T : EqualityTransport E)
    (hSize : RelationSizeTransport E) (M : P.coherentAlgebra) :
    Q.coherentTrace (E.coherentLinearEquiv M) = P.coherentTrace M := by
  have hmaps : Q.coherentTrace.comp E.coherentLinearEquiv.toLinearMap =
      P.coherentTrace := by
    apply P.relationMatrixBasis.ext
    intro rho
    change Q.coherentTrace
        (E.coherentLinearEquiv (P.relationMatrixBasis rho)) =
      P.coherentTrace (P.relationMatrixBasis rho)
    rw [E.coherentLinearEquiv_relationMatrixBasis]
    change Matrix.trace
        ((Q.relationMatrixBasis (E.colorEquiv rho) : Q.coherentAlgebra) :
          Matrix Y Y Real) =
      Matrix.trace ((P.relationMatrixBasis rho : P.coherentAlgebra) :
        Matrix X X Real)
    rw [Q.relationMatrixBasis_apply_coe,
      P.relationMatrixBasis_apply_coe]
    rw [Q.trace_relationMatrixReal T.right_compatible,
      P.trace_relationMatrixReal T.left_compatible]
    by_cases hdiag :
        (P.representative rho).1 = (P.representative rho).2
    · have hmate :
          (Q.representative (E.colorEquiv rho)).1 =
            (Q.representative (E.colorEquiv rho)).2 :=
        (T.representative_iff rho).mp hdiag
      rw [if_pos hdiag, if_pos hmate, hSize rho]
    · have hmate :
          (Q.representative (E.colorEquiv rho)).1 ≠
            (Q.representative (E.colorEquiv rho)).2 := by
        intro h
        exact hdiag ((T.representative_iff rho).mpr h)
      rw [if_neg hdiag, if_neg hmate]
  exact LinearMap.congr_fun hmaps M

/-- Preservation of intersection numbers is exactly what makes coefficient
convolution commute with reindexing. -/
theorem reindex_multiplyCoefficients
    (E : AlgebraicColorEquiv P Q) (a b : C -> Real) :
    reindexCoefficients E.colorEquiv (P.multiplyCoefficients a b) =
      Q.multiplyCoefficients
        (reindexCoefficients E.colorEquiv a)
        (reindexCoefficients E.colorEquiv b) := by
  funext delta
  change P.multiplyCoefficients a b (E.colorEquiv.symm delta) = _
  simp only [multiplyCoefficients]
  apply Fintype.sum_equiv E.colorEquiv
  intro rho
  apply Fintype.sum_equiv E.colorEquiv
  intro sigma
  rw [reindexCoefficients_apply_image, reindexCoefficients_apply_image]
  have hdelta : delta = E.colorEquiv (E.colorEquiv.symm delta) := by simp
  rw [hdelta]
  rw [E.intersectionNumber_eq rho sigma (E.colorEquiv.symm delta)]
  simp

/-- The induced basis map preserves ordinary matrix multiplication. -/
theorem linearEquiv_coefficientProduct
    (E : AlgebraicColorEquiv P Q) (M N : P.coefficientSpace) :
    E.linearEquiv (P.coefficientProduct M N) =
      Q.coefficientProduct (E.linearEquiv M) (E.linearEquiv N) := by
  apply Q.coefficientSpaceEquiv.symm.injective
  simp only [linearEquiv, coefficientProduct, LinearEquiv.trans_apply,
    LinearEquiv.symm_apply_apply]
  exact E.reindex_multiplyCoefficients
    (P.coefficientSpaceEquiv.symm M)
    (P.coefficientSpaceEquiv.symm N)

/-- Hence the underlying matrices are carried multiplicatively. -/
theorem linearEquiv_mul_coe
    (E : AlgebraicColorEquiv P Q) (M N : P.coefficientSpace) :
    (E.linearEquiv (P.coefficientProduct M N) : Matrix Y Y Real) =
      (E.linearEquiv M : Matrix Y Y Real) *
        (E.linearEquiv N : Matrix Y Y Real) := by
  rw [E.linearEquiv_coefficientProduct]
  exact Q.coefficientProduct_coe _ _

set_option linter.flexible false in
/-- A stable-color basis map always preserves Hadamard multiplication; no
intersection-number hypothesis is used in this step. -/
theorem linearEquiv_coefficientHadamard
    (E : AlgebraicColorEquiv P Q) (M N : P.coefficientSpace) :
    E.linearEquiv (P.coefficientHadamard M N) =
      Q.coefficientHadamard (E.linearEquiv M) (E.linearEquiv N) := by
  apply Q.coefficientSpaceEquiv.symm.injective
  simp [linearEquiv, coefficientHadamard]
  funext delta
  rfl

set_option linter.flexible false in
/-- The all-ones matrix is the sum of every stable relation and is therefore
preserved by every stable-color bijection. -/
theorem linearEquiv_coefficientAllOnes
    (E : AlgebraicColorEquiv P Q) :
    E.linearEquiv P.coefficientAllOnes = Q.coefficientAllOnes := by
  apply Q.coefficientSpaceEquiv.symm.injective
  simp [linearEquiv, coefficientAllOnes]
  funext delta
  rfl

/-- The basis-preserving map is multiplicative on the actual coherent matrix
spans.  The proof checks the two bilinear maps on both relation bases. -/
theorem coherentLinearEquiv_mul
    (E : AlgebraicColorEquiv P Q) (M N : P.coherentAlgebra) :
    E.coherentLinearEquiv (P.coherentMultiplication M N) =
      Q.coherentMultiplication (E.coherentLinearEquiv M)
        (E.coherentLinearEquiv N) := by
  let lhs : P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    { toFun := fun A =>
        E.coherentLinearEquiv.toLinearMap.comp (P.coherentMultiplication A)
      map_add' := by
        intro A B
        apply LinearMap.ext
        intro Z
        simp
      map_smul' := by
        intro r A
        apply LinearMap.ext
        intro Z
        simp }
  let rhs : P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    { toFun := fun A =>
        (Q.coherentMultiplication (E.coherentLinearEquiv A)).comp
          E.coherentLinearEquiv.toLinearMap
      map_add' := by
        intro A B
        apply LinearMap.ext
        intro Z
        simp
      map_smul' := by
        intro r A
        apply LinearMap.ext
        intro Z
        simp }
  have hmaps : lhs = rhs := by
    apply P.relationMatrixBasis.ext
    intro rho
    apply P.relationMatrixBasis.ext
    intro sigma
    change E.coherentLinearEquiv
        (P.coherentMultiplication (P.relationMatrixBasis rho)
          (P.relationMatrixBasis sigma)) =
      Q.coherentMultiplication
        (E.coherentLinearEquiv (P.relationMatrixBasis rho))
        (E.coherentLinearEquiv (P.relationMatrixBasis sigma))
    rw [P.coherentMultiplication_relationMatrixBasis, map_sum]
    simp_rw [map_smul, E.coherentLinearEquiv_relationMatrixBasis]
    rw [Q.coherentMultiplication_relationMatrixBasis]
    apply Q.relationMatrixBasis.repr.injective
    ext delta
    simp only [map_sum, map_smul, Module.Basis.repr_self,
      Finsupp.coe_finsetSum, Finsupp.coe_smul, Finset.sum_apply,
      Pi.smul_apply, smul_eq_mul, Finsupp.single_apply]
    classical
    simp only [mul_ite, mul_one, mul_zero]
    rw [Finset.sum_eq_single (E.colorEquiv.symm delta)]
    · simpa using
        (E.intersectionNumber_eq rho sigma
          (E.colorEquiv.symm delta)).symm
    · intro gamma _ hgamma
      have hne : E.colorEquiv gamma ≠ delta := by
        intro heq
        apply hgamma
        simpa using congrArg E.colorEquiv.symm heq
      simp [hne]
    · simp
  exact LinearMap.congr_fun (LinearMap.congr_fun hmaps M) N

/-- The basis-preserving map also preserves Hadamard multiplication. -/
theorem coherentLinearEquiv_hadamard
    (E : AlgebraicColorEquiv P Q) (M N : P.coherentAlgebra) :
    E.coherentLinearEquiv (P.coherentHadamard M N) =
      Q.coherentHadamard (E.coherentLinearEquiv M)
        (E.coherentLinearEquiv N) := by
  let lhs : P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    { toFun := fun A =>
        E.coherentLinearEquiv.toLinearMap.comp (P.coherentHadamard A)
      map_add' := by
        intro A B
        apply LinearMap.ext
        intro Z
        simp
      map_smul' := by
        intro r A
        apply LinearMap.ext
        intro Z
        simp }
  let rhs : P.coherentAlgebra →ₗ[Real]
      P.coherentAlgebra →ₗ[Real] Q.coherentAlgebra :=
    { toFun := fun A =>
        (Q.coherentHadamard (E.coherentLinearEquiv A)).comp
          E.coherentLinearEquiv.toLinearMap
      map_add' := by
        intro A B
        apply LinearMap.ext
        intro Z
        simp
      map_smul' := by
        intro r A
        apply LinearMap.ext
        intro Z
        simp }
  have hmaps : lhs = rhs := by
    apply P.relationMatrixBasis.ext
    intro rho
    apply P.relationMatrixBasis.ext
    intro sigma
    change E.coherentLinearEquiv
        (P.coherentHadamard (P.relationMatrixBasis rho)
          (P.relationMatrixBasis sigma)) =
      Q.coherentHadamard
        (E.coherentLinearEquiv (P.relationMatrixBasis rho))
        (E.coherentLinearEquiv (P.relationMatrixBasis sigma))
    by_cases h : rho = sigma
    · subst sigma
      simp [P.coherentHadamard_relationMatrixBasis,
        Q.coherentHadamard_relationMatrixBasis]
    · have he : E.colorEquiv rho ≠ E.colorEquiv sigma :=
        E.colorEquiv.injective.ne h
      simp [P.coherentHadamard_relationMatrixBasis,
        Q.coherentHadamard_relationMatrixBasis, h, he]
  exact LinearMap.congr_fun (LinearMap.congr_fun hmaps M) N

end AlgebraicColorEquiv

/-- A bare basis bijection preserves the basis multiplication table. -/
def PreservesBasisMultiplication
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) : Prop :=
  forall rho sigma : C,
    basisLinearEquiv P Q e
        (P.coherentMultiplication (P.relationMatrixBasis rho)
          (P.relationMatrixBasis sigma)) =
      Q.coherentMultiplication (Q.relationMatrixBasis (e rho))
        (Q.relationMatrixBasis (e sigma))

/-- This is the converse half of the multiplication bridge: preservation of
the relation-basis multiplication table recovers every intersection number.
The displayed equivalence prevents intersection-number preservation from
being silently assumed under the name "algebra isomorphism." -/
theorem preservesBasisMultiplication_iff_intersectionNumbers
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) :
    PreservesBasisMultiplication P Q e ↔
      forall rho sigma tau : C,
        Q.intersectionNumber (e rho) (e sigma) (e tau) =
          P.intersectionNumber rho sigma tau := by
  constructor
  · intro h rho sigma tau
    have hmul := h rho sigma
    rw [P.coherentMultiplication_relationMatrixBasis, map_sum] at hmul
    simp_rw [map_smul, basisLinearEquiv_relationMatrixBasis] at hmul
    rw [Q.coherentMultiplication_relationMatrixBasis] at hmul
    have hleft :
        (∑ gamma : C,
          (P.intersectionNumber rho sigma gamma : Real) •
            Q.relationMatrixBasis (e gamma)) =
        ∑ delta : D,
          (P.intersectionNumber rho sigma (e.symm delta) : Real) •
            Q.relationMatrixBasis delta := by
      apply Fintype.sum_equiv e
      intro gamma
      simp
    rw [hleft] at hmul
    have hmatrix :
        (∑ delta : D,
          (P.intersectionNumber rho sigma (e.symm delta) : Real) •
            Q.relationMatrixReal delta) =
          ∑ delta : D,
            (Q.intersectionNumber (e rho) (e sigma) delta : Real) •
              Q.relationMatrixReal delta := by
      simpa only [Submodule.coe_sum, Submodule.coe_smul_of_tower,
        relationMatrixBasis_apply_coe] using congrArg Subtype.val hmul
    have hcoeff := Q.coefficient_expansion_unique hmatrix
    have hreal :
        (Q.intersectionNumber (e rho) (e sigma) (e tau) : Real) =
          (P.intersectionNumber rho sigma tau : Real) := by
      simpa using (congrFun hcoeff (e tau)).symm
    exact_mod_cast hreal
  · intro hp rho sigma
    rw [P.coherentMultiplication_relationMatrixBasis, map_sum]
    simp_rw [map_smul, basisLinearEquiv_relationMatrixBasis]
    rw [Q.coherentMultiplication_relationMatrixBasis]
    apply Fintype.sum_equiv e
    intro tau
    rw [hp rho sigma tau]

/-- Equivalently, an algebraic color equivalence with prescribed basis
bijection exists exactly when the induced basis map is multiplicative. -/
theorem exists_algebraicColorEquiv_iff_preservesBasisMultiplication
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (e : C ≃ D) :
    (exists E : AlgebraicColorEquiv P Q, E.colorEquiv = e) ↔
      PreservesBasisMultiplication P Q e := by
  rw [preservesBasisMultiplication_iff_intersectionNumbers]
  constructor
  · rintro ⟨E, rfl⟩
    exact E.intersectionNumber_eq
  · intro hp
    exact ⟨⟨e, hp⟩, rfl⟩

end StablePairPartition
end ILGProof.PairRefinement
