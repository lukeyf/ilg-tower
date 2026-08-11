import ILGProof.PairRefinement.LevelSetTransport
import Mathlib.LinearAlgebra.InvariantBasisNumber

/-!
# Recovering the stable relation basis from Hadamard structure

The stable relation matrices are exactly the primitive nonzero idempotents
of the coordinatewise (Hadamard) algebra which partition the all-ones
element.  Consequently, a real linear equivalence of stable coherent spaces
which preserves Hadamard multiplication and the all-ones element must
permute their relation-matrix bases.

This converse is deliberately independent of ordinary matrix multiplication,
transpose, trace, and graph-specific initial colors.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

open scoped BigOperators

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- The two exact hypotheses needed to recover the stable relation basis from
a linear equivalence of coherent spaces. -/
structure PreservesHadamardAndAllOnes
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (E : P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra) : Prop where
  map_hadamard : ∀ M N : P.coherentAlgebra,
    E (P.coherentHadamard M N) =
      Q.coherentHadamard (E M) (E N)
  map_allOnes : E P.coherentAllOnes = Q.coherentAllOnes

/-- The recovered permutation of relation bases, packaged with the formula
on basis elements and the resulting equality of linear equivalences. -/
structure RelationBasisPermutation
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (E : P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra) where
  colorEquiv : C ≃ D
  map_relationMatrixBasis : ∀ rho : C,
    E (P.relationMatrixBasis rho) =
      Q.relationMatrixBasis (colorEquiv rho)
  linearEquiv_eq_basisLinearEquiv :
    E = basisLinearEquiv P Q colorEquiv

namespace PreservesHadamardAndAllOnes

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {E : P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra}

/-- The value of the image of a source relation at a representative of a
target relation.  These values will be shown to lie in `{0,1}`. -/
noncomputable def imageValue (rho : C) (delta : D) : Real :=
  ((E (P.relationMatrixBasis rho) : Q.coherentAlgebra) : Matrix Y Y Real)
    (Q.representative delta).1 (Q.representative delta).2

private theorem coherentAllOnes_eq_sum_relationMatrixBasis
    (S : StablePairPartition X C) :
    S.coherentAllOnes = ∑ rho : C, S.relationMatrixBasis rho := by
  simp [coherentAllOnes, coherentPredicate]

/-- Every image coordinate of a relation basis vector is an idempotent real,
and hence is zero or one. -/
theorem imageValue_eq_zero_or_one
    (h : PreservesHadamardAndAllOnes P Q E) (rho : C) (delta : D) :
    imageValue (P := P) (Q := Q) (E := E) rho delta = 0 ∨
      imageValue (P := P) (Q := Q) (E := E) rho delta = 1 := by
  let b := P.relationMatrixBasis rho
  have hsource : P.coherentHadamard b b = b := by
    simp [b, P.coherentHadamard_relationMatrixBasis]
  have himage : Q.coherentHadamard (E b) (E b) = E b := by
    rw [← h.map_hadamard b b, hsource]
  have heval := congrArg
    (fun M : Q.coherentAlgebra =>
      (M : Matrix Y Y Real)
        (Q.representative delta).1 (Q.representative delta).2)
    himage
  change imageValue (P := P) (Q := Q) (E := E) rho delta *
      imageValue (P := P) (Q := Q) (E := E) rho delta =
        imageValue (P := P) (Q := Q) (E := E) rho delta at heval
  have hfactor : imageValue (P := P) (Q := Q) (E := E) rho delta *
      (imageValue (P := P) (Q := Q) (E := E) rho delta - 1) = 0 := by
    nlinarith
  rcases mul_eq_zero.mp hfactor with hzero | hone
  · exact Or.inl hzero
  · exact Or.inr (sub_eq_zero.mp hone)

/-- Images of distinct source relations have disjoint target support. -/
theorem imageValues_not_both_one
    (h : PreservesHadamardAndAllOnes P Q E)
    {rho sigma : C} (hne : rho ≠ sigma) (delta : D) :
    ¬ (imageValue (P := P) (Q := Q) (E := E) rho delta = 1 ∧
      imageValue (P := P) (Q := Q) (E := E) sigma delta = 1) := by
  intro hb
  have hsource : P.coherentHadamard
      (P.relationMatrixBasis rho) (P.relationMatrixBasis sigma) = 0 := by
    simp [P.coherentHadamard_relationMatrixBasis, hne]
  have himage : Q.coherentHadamard
      (E (P.relationMatrixBasis rho))
      (E (P.relationMatrixBasis sigma)) = 0 := by
    rw [← h.map_hadamard, hsource, map_zero]
  have heval := congrArg
    (fun M : Q.coherentAlgebra =>
      (M : Matrix Y Y Real)
        (Q.representative delta).1 (Q.representative delta).2)
    himage
  change imageValue (P := P) (Q := Q) (E := E) rho delta *
      imageValue (P := P) (Q := Q) (E := E) sigma delta = 0 at heval
  rw [hb.1, hb.2] at heval
  norm_num at heval

/-- Every target relation lies in exactly one image support. -/
theorem existsUnique_imageValue_eq_one
    (h : PreservesHadamardAndAllOnes P Q E) (delta : D) :
    ∃! rho : C,
      imageValue (P := P) (Q := Q) (E := E) rho delta = 1 := by
  have hsumElements :
      (∑ rho : C, E (P.relationMatrixBasis rho)) = Q.coherentAllOnes := by
    rw [← map_sum, ← coherentAllOnes_eq_sum_relationMatrixBasis P,
      h.map_allOnes]
  have hsumValues :
      (∑ rho : C, imageValue (P := P) (Q := Q) (E := E) rho delta) = 1 := by
    calc
      (∑ rho : C,
          imageValue (P := P) (Q := Q) (E := E) rho delta) =
          Q.representativeEvaluation delta
            (∑ rho : C, E (P.relationMatrixBasis rho)) := by
        rw [map_sum]
        rfl
      _ = Q.representativeEvaluation delta Q.coherentAllOnes :=
        congrArg (Q.representativeEvaluation delta) hsumElements
      _ = 1 := by
        change (Q.coherentAllOnes : Matrix Y Y Real)
          (Q.representative delta).1 (Q.representative delta).2 = 1
        rw [Q.coherentAllOnes_coe]
        rfl
  have hexists : ∃ rho : C,
      imageValue (P := P) (Q := Q) (E := E) rho delta = 1 := by
    by_contra hnone
    push Not at hnone
    have hallzero : ∀ rho : C,
        imageValue (P := P) (Q := Q) (E := E) rho delta = 0 := by
      intro rho
      rcases h.imageValue_eq_zero_or_one rho delta with hz | ho
      · exact hz
      · exact False.elim (hnone rho ho)
    simp_rw [hallzero] at hsumValues
    simp at hsumValues
  obtain ⟨rho, hrho⟩ := hexists
  refine ⟨rho, hrho, ?_⟩
  intro sigma hsigma
  by_contra hne
  have hne' : rho ≠ sigma := fun heq => hne heq.symm
  exact h.imageValues_not_both_one hne' delta ⟨hrho, hsigma⟩

/-- The unique source relation whose image contains a target relation. -/
noncomputable def targetOwner
    (h : PreservesHadamardAndAllOnes P Q E) (delta : D) : C :=
  Classical.choose (h.existsUnique_imageValue_eq_one delta)

theorem imageValue_targetOwner
    (h : PreservesHadamardAndAllOnes P Q E) (delta : D) :
    imageValue (P := P) (Q := Q) (E := E) (h.targetOwner delta) delta = 1 :=
  (Classical.choose_spec (h.existsUnique_imageValue_eq_one delta)).1

theorem imageValue_eq_one_iff_targetOwner_eq
    (h : PreservesHadamardAndAllOnes P Q E) (rho : C) (delta : D) :
    imageValue (P := P) (Q := Q) (E := E) rho delta = 1 ↔
      h.targetOwner delta = rho := by
  constructor
  · intro hrho
    exact ((Classical.choose_spec
      (h.existsUnique_imageValue_eq_one delta)).2 rho hrho).symm
  · intro howner
    rw [← howner]
    exact h.imageValue_targetOwner delta

omit [Fintype C] [Fintype D] in
private theorem image_eq_zero_of_all_imageValues_zero
    (rho : C)
    (hz : ∀ delta : D,
      imageValue (P := P) (Q := Q) (E := E) rho delta = 0) :
    E (P.relationMatrixBasis rho) = 0 := by
  apply Subtype.ext
  ext y₁ y₂
  let delta := Q.color y₁ y₂
  have hconstant := Q.coherentAlgebra_entry_eq_of_color_eq
    (E (P.relationMatrixBasis rho)).property
    (Q.color_representative delta).symm
  change ((E (P.relationMatrixBasis rho) : Q.coherentAlgebra) :
      Matrix Y Y Real) y₁ y₂ = 0
  rw [hconstant]
  exact hz delta

/-- Every source relation owns at least one target relation. -/
theorem targetOwner_surjective
    (h : PreservesHadamardAndAllOnes P Q E) :
    Function.Surjective h.targetOwner := by
  intro rho
  have hexists : ∃ delta : D,
      imageValue (P := P) (Q := Q) (E := E) rho delta = 1 := by
    by_contra hnone
    push Not at hnone
    have hallzero : ∀ delta : D,
        imageValue (P := P) (Q := Q) (E := E) rho delta = 0 := by
      intro delta
      rcases h.imageValue_eq_zero_or_one rho delta with hz | ho
      · exact hz
      · exact False.elim (hnone delta ho)
    have himageZero := image_eq_zero_of_all_imageValues_zero
      (P := P) (Q := Q) (E := E) rho hallzero
    have hbasisZero : P.relationMatrixBasis rho = 0 := by
      apply E.injective
      simpa using himageZero
    exact P.relationMatrixBasis.ne_zero rho hbasisZero
  obtain ⟨delta, hdelta⟩ := hexists
  refine ⟨delta, ?_⟩
  exact (h.imageValue_eq_one_iff_targetOwner_eq rho delta).mp hdelta

private theorem color_card_eq
    (E : P.coherentAlgebra ≃ₗ[Real] Q.coherentAlgebra) :
    Fintype.card C = Fintype.card D := by
  let coordinateEquiv : (C → Real) ≃ₗ[Real] (D → Real) :=
    P.relationMatrixBasis.equivFun.symm |>.trans
      (E.trans Q.relationMatrixBasis.equivFun)
  exact card_eq_of_linearEquiv Real coordinateEquiv

/-- The target-owner map is a bijection; its inverse is the transported color
equivalence from source colors to target colors. -/
noncomputable def targetOwnerEquiv
    (h : PreservesHadamardAndAllOnes P Q E) : D ≃ C :=
  Equiv.ofBijective h.targetOwner
    ((Fintype.bijective_iff_surjective_and_card h.targetOwner).2
      ⟨h.targetOwner_surjective, (color_card_eq E).symm⟩)

/-- The stable-color equivalence recovered from Hadamard structure. -/
noncomputable def colorEquiv
    (h : PreservesHadamardAndAllOnes P Q E) : C ≃ D :=
  h.targetOwnerEquiv.symm

theorem targetOwner_colorEquiv
    (h : PreservesHadamardAndAllOnes P Q E) (rho : C) :
    h.targetOwner (h.colorEquiv rho) = rho := by
  exact h.targetOwnerEquiv.apply_symm_apply rho

/-- The recovered color equivalence gives the exact image of every stable
relation basis matrix. -/
theorem map_relationMatrixBasis
    (h : PreservesHadamardAndAllOnes P Q E) (rho : C) :
    E (P.relationMatrixBasis rho) =
      Q.relationMatrixBasis (h.colorEquiv rho) := by
  apply Subtype.ext
  ext y₁ y₂
  let delta := Q.color y₁ y₂
  have hconstant := Q.coherentAlgebra_entry_eq_of_color_eq
    (E (P.relationMatrixBasis rho)).property
    (Q.color_representative delta).symm
  change ((E (P.relationMatrixBasis rho) : Q.coherentAlgebra) :
      Matrix Y Y Real) y₁ y₂ =
        (Q.relationMatrixBasis (h.colorEquiv rho) : Matrix Y Y Real) y₁ y₂
  rw [hconstant, Q.relationMatrixBasis_apply_coe]
  change imageValue (P := P) (Q := Q) (E := E) rho delta =
    (if Q.color y₁ y₂ = h.colorEquiv rho then 1 else 0)
  by_cases hdelta : delta = h.colorEquiv rho
  · have howner : h.targetOwner delta = rho := by
      rw [hdelta]
      exact h.targetOwner_colorEquiv rho
    rw [(h.imageValue_eq_one_iff_targetOwner_eq rho delta).2 howner]
    simp [delta, hdelta]
  · have hnotOne :
        imageValue (P := P) (Q := Q) (E := E) rho delta ≠ 1 := by
      intro hone
      have howner :=
        (h.imageValue_eq_one_iff_targetOwner_eq rho delta).mp hone
      have hinjective := h.targetOwnerEquiv.injective
      have : delta = h.colorEquiv rho := by
        apply hinjective
        change h.targetOwner delta = h.targetOwner (h.colorEquiv rho)
        rw [howner]
        exact (h.targetOwner_colorEquiv rho).symm
      exact hdelta this
    rcases h.imageValue_eq_zero_or_one rho delta with hzero | hone
    · rw [hzero]
      simp [delta, hdelta]
    · exact False.elim (hnotOne hone)

/-- A linear map is determined by its values on the stable relation basis. -/
theorem linearEquiv_eq_basisLinearEquiv
    (h : PreservesHadamardAndAllOnes P Q E) :
    E = basisLinearEquiv P Q h.colorEquiv := by
  have hmaps : E.toLinearMap =
      (basisLinearEquiv P Q h.colorEquiv).toLinearMap := by
    apply P.relationMatrixBasis.ext
    intro rho
    change E (P.relationMatrixBasis rho) =
      basisLinearEquiv P Q h.colorEquiv (P.relationMatrixBasis rho)
    rw [h.map_relationMatrixBasis,
      basisLinearEquiv_relationMatrixBasis]
  apply LinearEquiv.ext
  exact LinearMap.congr_fun hmaps

/-- Main converse: preserving Hadamard multiplication and `J` forces a
permutation of the stable relation-matrix bases. -/
noncomputable def relationBasisPermutation
    (h : PreservesHadamardAndAllOnes P Q E) :
    RelationBasisPermutation P Q E where
  colorEquiv := h.colorEquiv
  map_relationMatrixBasis := h.map_relationMatrixBasis
  linearEquiv_eq_basisLinearEquiv := h.linearEquiv_eq_basisLinearEquiv

end PreservesHadamardAndAllOnes
end StablePairPartition
end ILGProof.PairRefinement
