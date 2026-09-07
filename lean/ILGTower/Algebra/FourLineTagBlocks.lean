import ILGTower.Algebra.FourLineTagFusion
import ILGTower.Algebra.BlockQuotient

/-!
# The four normalized fourth-line tag blocks

The value-four and value-one diagonal selectors of the fourth-line Gram are
the internal and boundary domains.  Sandwiched around the same Gram, the
normalizations `1/4, 1/2, 1/2, 1` give the exact internal/internal,
internal/boundary, boundary/internal, and boundary/boundary same-root blocks.
Their two diagonal blocks sum to the physical two-tag parabolic.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.FourLineTagBlocks

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.FourStepTagGeometry

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance lineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance lineFourVertexDecidableEq :
    DecidableEq (LineFourVertex G) :=
  Classical.decEq _

/-- Diagonal selector for a numerical value of the fourth-line Gram. -/
def tagValueSelector (a : ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  Matrix.diagonal fun t ↦ if tagGram G t t = a then 1 else 0

/-- Same root label in the internal/internal tag block. -/
def SameInternalTag (t s : LineFourVertex G) : Prop :=
  ∃ u, IsInternalAt G u t ∧ IsInternalAt G u s

/-- Same root label in the internal/boundary tag block. -/
def SameInternalBoundaryTag (t s : LineFourVertex G) : Prop :=
  ∃ u, IsInternalAt G u t ∧ IsBoundaryAt G u s

/-- Same root label in the boundary/internal tag block. -/
def SameBoundaryInternalTag (t s : LineFourVertex G) : Prop :=
  ∃ u, IsBoundaryAt G u t ∧ IsInternalAt G u s

/-- Same root label in the boundary/boundary tag block. -/
def SameBoundaryTag (t s : LineFourVertex G) : Prop :=
  ∃ u, IsBoundaryAt G u t ∧ IsBoundaryAt G u s

/-- The physical two-tag equivalence relation. -/
def SameTaggedClass (t s : LineFourVertex G) : Prop :=
  SameInternalTag G t s ∨ SameBoundaryTag G t s

/-- Normalized internal/internal block. -/
def internalInternalBlock :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  (4 : ℝ)⁻¹ •
    (tagValueSelector G 4 * tagGram G * tagValueSelector G 4)

/-- Normalized internal/boundary block. -/
def internalBoundaryBlock :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  (2 : ℝ)⁻¹ •
    (tagValueSelector G 4 * tagGram G * tagValueSelector G 1)

/-- Normalized boundary/internal block. -/
def boundaryInternalBlock :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  (2 : ℝ)⁻¹ •
    (tagValueSelector G 1 * tagGram G * tagValueSelector G 4)

/-- Normalized boundary/boundary block. -/
def boundaryBoundaryBlock :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  (1 : ℝ) •
    (tagValueSelector G 1 * tagGram G * tagValueSelector G 1)

/-- Sum of the two diagonal tag blocks. -/
def taggedParabolicFormula :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  internalInternalBlock G + boundaryBoundaryBlock G

/-- Literal physical two-tag parabolic. -/
def taggedParabolicMatrix :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  predicateMatrix (SameTaggedClass G)

@[simp]
theorem tagValueSelector_apply (a : ℝ) (t s : LineFourVertex G) :
    tagValueSelector G a t s =
      if t = s then (if tagGram G t t = a then 1 else 0) else 0 := by
  classical
  by_cases h : t = s
  · subst s
    simp [tagValueSelector]
  · simp [tagValueSelector, h]

theorem tagValueSelector_four_diag (t : LineFourVertex G) :
    tagValueSelector G 4 t t =
      @ite ℝ (∃ u, IsInternalAt G u t) (Classical.propDecidable _) 1 0 := by
  classical
  rw [tagValueSelector_apply]
  simp only [ite_true]
  by_cases hFour : tagGram G t t = 4
  · have hInternal := (tagGram_diag_eq_four_iff G t).mp hFour
    simp [hFour, hInternal]
  · have hNotInternal : ¬ ∃ u, IsInternalAt G u t :=
      fun h ↦ hFour ((tagGram_diag_eq_four_iff G t).mpr h)
    simp [hFour, hNotInternal]

theorem tagValueSelector_one_diag (t : LineFourVertex G) :
    tagValueSelector G 1 t t =
      @ite ℝ (∃ u, IsBoundaryAt G u t) (Classical.propDecidable _) 1 0 := by
  classical
  rw [tagValueSelector_apply]
  simp only [ite_true]
  by_cases hOne : tagGram G t t = 1
  · have hBoundary := (tagGram_diag_eq_one_iff G t).mp hOne
    simp [hOne, hBoundary]
  · have hNotBoundary : ¬ ∃ u, IsBoundaryAt G u t :=
      fun h ↦ hOne ((tagGram_diag_eq_one_iff G t).mpr h)
    simp [hOne, hNotBoundary]

private theorem internalLabel_unique
    {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsInternalAt G v t) : u = v := by
  let eta := t.1.out.1
  let y := eta.1.out.1
  exact (hu eta (Sym2.out_fst_mem t.1) y
      (Sym2.out_fst_mem eta.1)).symm.trans
    (hv eta (Sym2.out_fst_mem t.1) y
      (Sym2.out_fst_mem eta.1))

private theorem boundaryLabel_unique
    {u v : X} {t : LineFourVertex G}
    (hu : IsBoundaryAt G u t) (hv : IsBoundaryAt G v t) : u = v := by
  obtain ⟨eta, hEta, hpEta, _hOutside⟩ := hu
  have hvProfile := boundary_hasPaddedProfile G hv
  have hvEta : IsPaddedAt G v eta :=
    (hvProfile.1 eta hEta).mp ⟨u, hpEta⟩
  let y := eta.1.out.1
  exact (hpEta y (Sym2.out_fst_mem eta.1)).symm.trans
    (hvEta y (Sym2.out_fst_mem eta.1))

private theorem sameInternal_iff_of_labels
    {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsInternalAt G v s) :
    SameInternalTag G t s ↔ u = v := by
  constructor
  · rintro ⟨w, hwt, hws⟩
    exact (internalLabel_unique G ht hwt).trans
      (internalLabel_unique G hs hws).symm
  · rintro rfl
    exact ⟨u, ht, hs⟩

private theorem sameInternalBoundary_iff_of_labels
    {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsBoundaryAt G v s) :
    SameInternalBoundaryTag G t s ↔ u = v := by
  constructor
  · rintro ⟨w, hwt, hws⟩
    exact (internalLabel_unique G ht hwt).trans
      (boundaryLabel_unique G hs hws).symm
  · rintro rfl
    exact ⟨u, ht, hs⟩

private theorem sameBoundaryInternal_iff_of_labels
    {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsInternalAt G v s) :
    SameBoundaryInternalTag G t s ↔ u = v := by
  constructor
  · rintro ⟨w, hwt, hws⟩
    exact (boundaryLabel_unique G ht hwt).trans
      (internalLabel_unique G hs hws).symm
  · rintro rfl
    exact ⟨u, ht, hs⟩

private theorem sameBoundary_iff_of_labels
    {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsBoundaryAt G v s) :
    SameBoundaryTag G t s ↔ u = v := by
  constructor
  · rintro ⟨w, hwt, hws⟩
    exact (boundaryLabel_unique G ht hwt).trans
      (boundaryLabel_unique G hs hws).symm
  · rintro rfl
    exact ⟨u, ht, hs⟩

private theorem normalizedBlock_apply
    (c a b : ℝ) (t s : LineFourVertex G) :
    (c • (tagValueSelector G a * tagGram G * tagValueSelector G b)) t s =
      c * tagValueSelector G a t t * tagGram G t s *
        tagValueSelector G b s s := by
  classical
  simp [Matrix.diagonal_mul, Matrix.mul_diagonal, tagValueSelector]

theorem internalInternalBlock_eq :
    internalInternalBlock G = predicateMatrix (SameInternalTag G) := by
  classical
  ext t s
  rw [internalInternalBlock, normalizedBlock_apply]
  by_cases ht : ∃ u, IsInternalAt G u t
  · obtain ⟨u, hu⟩ := ht
    rw [tagValueSelector_four_diag]
    rw [if_pos ⟨u, hu⟩]
    by_cases hs : ∃ v, IsInternalAt G v s
    · obtain ⟨v, hv⟩ := hs
      rw [tagValueSelector_four_diag]
      rw [if_pos ⟨v, hv⟩]
      rw [tagGram_apply_of_internalAt G hu hv]
      unfold predicateMatrix
      rw [sameInternal_iff_of_labels G hu hv]
      by_cases huv : u = v <;> simp [huv]
    · rw [tagValueSelector_four_diag]
      unfold predicateMatrix SameInternalTag
      have hRel : ¬ ∃ w, IsInternalAt G w t ∧ IsInternalAt G w s := by
        rintro ⟨w, _hwt, hws⟩
        exact hs ⟨w, hws⟩
      rw [if_neg hs]
      simp [hRel]
  · rw [tagValueSelector_four_diag]
    unfold predicateMatrix SameInternalTag
    have hRel : ¬ ∃ w, IsInternalAt G w t ∧ IsInternalAt G w s := by
      rintro ⟨w, hwt, _hws⟩
      exact ht ⟨w, hwt⟩
    rw [if_neg ht]
    simp [hRel]

theorem internalBoundaryBlock_eq :
    internalBoundaryBlock G =
      predicateMatrix (SameInternalBoundaryTag G) := by
  classical
  ext t s
  rw [internalBoundaryBlock, normalizedBlock_apply]
  by_cases ht : ∃ u, IsInternalAt G u t
  · obtain ⟨u, hu⟩ := ht
    rw [tagValueSelector_four_diag]
    rw [if_pos ⟨u, hu⟩]
    by_cases hs : ∃ v, IsBoundaryAt G v s
    · obtain ⟨v, hv⟩ := hs
      rw [tagValueSelector_one_diag]
      rw [if_pos ⟨v, hv⟩]
      rw [tagGram_apply_of_internal_boundary G hu hv]
      unfold predicateMatrix
      rw [sameInternalBoundary_iff_of_labels G hu hv]
      by_cases huv : u = v <;> simp [huv]
    · rw [tagValueSelector_one_diag]
      unfold predicateMatrix SameInternalBoundaryTag
      have hRel :
          ¬ ∃ w, IsInternalAt G w t ∧ IsBoundaryAt G w s := by
        rintro ⟨w, _hwt, hws⟩
        exact hs ⟨w, hws⟩
      rw [if_neg hs]
      simp [hRel]
  · rw [tagValueSelector_four_diag]
    unfold predicateMatrix SameInternalBoundaryTag
    have hRel :
        ¬ ∃ w, IsInternalAt G w t ∧ IsBoundaryAt G w s := by
      rintro ⟨w, hwt, _hws⟩
      exact ht ⟨w, hwt⟩
    rw [if_neg ht]
    simp [hRel]

theorem boundaryInternalBlock_eq :
    boundaryInternalBlock G =
      predicateMatrix (SameBoundaryInternalTag G) := by
  classical
  ext t s
  rw [boundaryInternalBlock, normalizedBlock_apply]
  by_cases ht : ∃ u, IsBoundaryAt G u t
  · obtain ⟨u, hu⟩ := ht
    rw [tagValueSelector_one_diag]
    rw [if_pos ⟨u, hu⟩]
    by_cases hs : ∃ v, IsInternalAt G v s
    · obtain ⟨v, hv⟩ := hs
      rw [tagValueSelector_four_diag]
      rw [if_pos ⟨v, hv⟩]
      rw [tagGram_apply_of_boundary_internal G hu hv]
      unfold predicateMatrix
      rw [sameBoundaryInternal_iff_of_labels G hu hv]
      by_cases huv : u = v <;> simp [huv]
    · rw [tagValueSelector_four_diag]
      unfold predicateMatrix SameBoundaryInternalTag
      have hRel :
          ¬ ∃ w, IsBoundaryAt G w t ∧ IsInternalAt G w s := by
        rintro ⟨w, _hwt, hws⟩
        exact hs ⟨w, hws⟩
      rw [if_neg hs]
      simp [hRel]
  · rw [tagValueSelector_one_diag]
    unfold predicateMatrix SameBoundaryInternalTag
    have hRel :
        ¬ ∃ w, IsBoundaryAt G w t ∧ IsInternalAt G w s := by
      rintro ⟨w, hwt, _hws⟩
      exact ht ⟨w, hwt⟩
    rw [if_neg ht]
    simp [hRel]

theorem boundaryBoundaryBlock_eq :
    boundaryBoundaryBlock G = predicateMatrix (SameBoundaryTag G) := by
  classical
  ext t s
  rw [boundaryBoundaryBlock, normalizedBlock_apply]
  by_cases ht : ∃ u, IsBoundaryAt G u t
  · obtain ⟨u, hu⟩ := ht
    rw [tagValueSelector_one_diag, if_pos ⟨u, hu⟩]
    simp only [one_mul]
    by_cases hs : ∃ v, IsBoundaryAt G v s
    · obtain ⟨v, hv⟩ := hs
      rw [tagValueSelector_one_diag]
      rw [if_pos ⟨v, hv⟩]
      simp only [mul_one]
      rw [tagGram_apply_of_boundaryAt G hu hv]
      unfold predicateMatrix
      rw [sameBoundary_iff_of_labels G hu hv]
      by_cases huv : u = v <;> simp [huv]
    · rw [tagValueSelector_one_diag]
      unfold predicateMatrix SameBoundaryTag
      have hRel : ¬ ∃ w, IsBoundaryAt G w t ∧ IsBoundaryAt G w s := by
        rintro ⟨w, _hwt, hws⟩
        exact hs ⟨w, hws⟩
      rw [if_neg hs]
      simp [hRel]
  · rw [tagValueSelector_one_diag]
    unfold predicateMatrix SameBoundaryTag
    have hRel : ¬ ∃ w, IsBoundaryAt G w t ∧ IsBoundaryAt G w s := by
      rintro ⟨w, hwt, _hws⟩
      exact ht ⟨w, hwt⟩
    rw [if_neg ht]
    simp [hRel]

/-- **Exact two-tag parabolic identity.** -/
theorem taggedParabolicFormula_eq_matrix :
    taggedParabolicFormula G = taggedParabolicMatrix G := by
  rw [taggedParabolicFormula, internalInternalBlock_eq,
    boundaryBoundaryBlock_eq]
  ext t s
  unfold taggedParabolicMatrix SameTaggedClass predicateMatrix
  by_cases hI : SameInternalTag G t s
  · have hNotB : ¬ SameBoundaryTag G t s := by
      intro hB
      obtain ⟨u, hut, _hus⟩ := hI
      obtain ⟨v, hvt, _hvs⟩ := hB
      have hFour := (tagGram_diag_eq_four_iff G t).mpr ⟨u, hut⟩
      have hOne := (tagGram_diag_eq_one_iff G t).mpr ⟨v, hvt⟩
      linarith
    simp [hI, hNotB]
  · by_cases hB : SameBoundaryTag G t s <;> simp [hI, hB]

private theorem internal_boundary_disjoint
    {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsBoundaryAt G v t) : False := by
  have hFour := (tagGram_diag_eq_four_iff G t).mpr ⟨u, hu⟩
  have hOne := (tagGram_diag_eq_one_iff G t).mpr ⟨v, hv⟩
  linarith

/-- The physical relation has exactly the advertised `(root, bit)` classes
after restriction along the injective forgetful embedding. -/
theorem sameTaggedClass_forget_iff (a b : TaggedCarrier G) :
    SameTaggedClass G (forget G a) (forget G b) ↔
      tagClass G a = tagClass G b := by
  cases a with
  | inl a =>
      cases b with
      | inl b =>
          change
            (SameInternalTag G a.1.2 b.1.2 ∨
              SameBoundaryTag G a.1.2 b.1.2) ↔
                (a.1.1, false) = (b.1.1, false)
          have hNotBoundary : ¬ SameBoundaryTag G a.1.2 b.1.2 := by
            rintro ⟨w, hwa, _hwb⟩
            exact internal_boundary_disjoint G a.2 hwa
          rw [or_iff_left hNotBoundary,
            sameInternal_iff_of_labels G a.2 b.2]
          simp
      | inr b =>
          change
            (SameInternalTag G a.1.2 b.1.2 ∨
              SameBoundaryTag G a.1.2 b.1.2) ↔
                (a.1.1, false) = (b.1.1, true)
          have hNotInternal : ¬ SameInternalTag G a.1.2 b.1.2 := by
            rintro ⟨w, _hwa, hwb⟩
            exact internal_boundary_disjoint G hwb b.2
          have hNotBoundary : ¬ SameBoundaryTag G a.1.2 b.1.2 := by
            rintro ⟨w, hwa, _hwb⟩
            exact internal_boundary_disjoint G a.2 hwa
          simp [hNotInternal, hNotBoundary]
  | inr a =>
      cases b with
      | inl b =>
          change
            (SameInternalTag G a.1.2 b.1.2 ∨
              SameBoundaryTag G a.1.2 b.1.2) ↔
                (a.1.1, true) = (b.1.1, false)
          have hNotInternal : ¬ SameInternalTag G a.1.2 b.1.2 := by
            rintro ⟨w, hwa, _hwb⟩
            exact internal_boundary_disjoint G hwa a.2
          have hNotBoundary : ¬ SameBoundaryTag G a.1.2 b.1.2 := by
            rintro ⟨w, _hwa, hwb⟩
            exact internal_boundary_disjoint G b.2 hwb
          simp [hNotInternal, hNotBoundary]
      | inr b =>
          change
            (SameInternalTag G a.1.2 b.1.2 ∨
              SameBoundaryTag G a.1.2 b.1.2) ↔
                (a.1.1, true) = (b.1.1, true)
          have hNotInternal : ¬ SameInternalTag G a.1.2 b.1.2 := by
            rintro ⟨w, hwa, _hwb⟩
            exact internal_boundary_disjoint G hwa a.2
          rw [or_iff_right hNotInternal,
            sameBoundary_iff_of_labels G a.2 b.2]
          simp

/-- Entrywise bridge from the ambient coherent term to the surjective
physical `(root, bit)` class map. -/
theorem taggedParabolicMatrix_forget_apply (a b : TaggedCarrier G) :
    taggedParabolicMatrix G (forget G a) (forget G b) =
      if tagClass G a = tagClass G b then 1 else 0 := by
  classical
  unfold taggedParabolicMatrix predicateMatrix
  rw [sameTaggedClass_forget_iff G a b]
  by_cases h : tagClass G a = tagClass G b <;> simp [h]

/-- Equivalently, restriction is the identity block inflation along
`tagClass`. -/
theorem taggedParabolicMatrix_restrict_eq_inflate_one :
    (fun a b : TaggedCarrier G ↦
      taggedParabolicMatrix G (forget G a) (forget G b)) =
      BlockQuotient.inflate (tagClass G)
        (1 : Matrix (X × Bool) (X × Bool) ℝ) := by
  ext a b
  rw [taggedParabolicMatrix_forget_apply]
  exact (BlockQuotient.inflate_one_apply (tagClass G) a b).symm

end ILGTower.Algebra.FourLineTagBlocks
