import ILGTower.Algebra.CenterTermInflation
import ILGTower.Algebra.FourLineTagBlocks

/-!
# Simultaneous four-step transport of an arbitrary root matrix

This is the matrix-semantic half of the functorial tag theorem.  A root
matrix is inflated to the second-line centre quotient, restricted to the
universal padded domain on the third line, forwarded once more, and split by
the common fourth-line tag selectors.  The resulting matrix has exactly the
old root value on every one of the four ordered tag rectangles.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.FourStepTagTransport

open scoped BigOperators Matrix
open ILGProof.BackwardTransfer
open ILGTower.Algebra.CenterBlockInflation
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.FourLineTagBlocks
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.Algebra.ThreeLineTagPadding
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

local instance tagTransportPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The unnormalized forward lift of a root matrix to the third line. -/
def paddedMiddleGram (M : Matrix X X ℝ) :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  forwardIncidenceLift G.lineGraph.lineGraph (centerInflate G M)

/-- Root matrix restricted and normalized on the universal padded domain. -/
def paddedMatrixLift (M : Matrix X X ℝ) :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  let Z := diagonalValueSelector G 4 (paddedGram G)
  (4 : ℝ)⁻¹ • (Z * paddedMiddleGram G M * Z)

/-- Forward Gram of the padded lift on the fourth line. -/
def tagMiddleGram (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  forwardIncidenceLift G.lineGraph.lineGraph.lineGraph
    (paddedMatrixLift G M)

/-- One normalized ordered tag block, using selectors supplied by the common
identity Gram and values supplied by the arbitrary middle Gram. -/
def transportedTagBlock (c a b : ℝ) (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  c • (tagValueSelector G a * tagMiddleGram G M * tagValueSelector G b)

/-- The simultaneous lift across all four ordered tag rectangles. -/
def fourStepTagLift (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  transportedTagBlock G (4 : ℝ)⁻¹ 4 4 M +
    transportedTagBlock G (2 : ℝ)⁻¹ 4 1 M +
    transportedTagBlock G (2 : ℝ)⁻¹ 1 4 M +
    transportedTagBlock G 1 1 1 M

theorem paddedMiddleGram_apply_of_paddedAt
    (M : Matrix X X ℝ) {u v : X}
    {eta zeta : LineThreeVertex G}
    (hEta : IsPaddedAt G u eta) (hZeta : IsPaddedAt G v zeta) :
    paddedMiddleGram G M eta zeta = 4 * M u v := by
  classical
  rw [paddedMiddleGram, forwardIncidenceLift_apply_eq_endpointPairSum]
  calc
    (∑ p ∈ endpointPairs G.lineGraph.lineGraph eta zeta,
        centerInflate G M p.1 p.2) =
        ∑ _p ∈ endpointPairs G.lineGraph.lineGraph eta zeta,
          M u v := by
      apply Finset.sum_congr rfl
      intro p hp
      have hpMem :=
        (mem_endpointPairs_iff G.lineGraph.lineGraph
          eta zeta p.1 p.2).mp hp
      rw [centerInflate_apply, hEta p.1 hpMem.1, hZeta p.2 hpMem.2]
    _ = 4 * M u v := by
      rw [Finset.sum_const, card_endpointPairs]
      norm_num

private theorem paddedMatrixLift_apply_formula
    (M : Matrix X X ℝ) (eta zeta : LineThreeVertex G) :
    paddedMatrixLift G M eta zeta =
      (4 : ℝ)⁻¹ *
        diagonalValueSelector G 4 (paddedGram G) eta eta *
          paddedMiddleGram G M eta zeta *
            diagonalValueSelector G 4 (paddedGram G) zeta zeta := by
  classical
  simp [paddedMatrixLift, diagonalValueSelector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]

/-- On padded fibres the third-line lift has exactly the old root value. -/
theorem paddedMatrixLift_apply_of_paddedAt
    (M : Matrix X X ℝ) {u v : X}
    {eta zeta : LineThreeVertex G}
    (hEta : IsPaddedAt G u eta) (hZeta : IsPaddedAt G v zeta) :
    paddedMatrixLift G M eta zeta = M u v := by
  rw [paddedMatrixLift_apply_formula,
    show diagonalValueSelector G 4 (paddedGram G) eta eta = 1 by
      rw [diagonalValueSelector_four_apply]
      simp [show IsPadded G eta from ⟨u, hEta⟩],
    show diagonalValueSelector G 4 (paddedGram G) zeta zeta = 1 by
      rw [diagonalValueSelector_four_apply]
      simp [show IsPadded G zeta from ⟨v, hZeta⟩],
    paddedMiddleGram_apply_of_paddedAt G M hEta hZeta]
  ring

/-- The padded lift vanishes when either endpoint is outside the padded
domain. -/
theorem paddedMatrixLift_apply_eq_zero_of_not_padded_left
    (M : Matrix X X ℝ) {eta zeta : LineThreeVertex G}
    (hEta : ¬ IsPadded G eta) :
    paddedMatrixLift G M eta zeta = 0 := by
  rw [paddedMatrixLift_apply_formula,
    show diagonalValueSelector G 4 (paddedGram G) eta eta = 0 by
      rw [diagonalValueSelector_four_apply]
      simp [hEta]]
  ring

theorem paddedMatrixLift_apply_eq_zero_of_not_padded_right
    (M : Matrix X X ℝ) {eta zeta : LineThreeVertex G}
    (hZeta : ¬ IsPadded G zeta) :
    paddedMatrixLift G M eta zeta = 0 := by
  rw [paddedMatrixLift_apply_formula,
    show diagonalValueSelector G 4 (paddedGram G) zeta zeta = 0 by
      rw [diagonalValueSelector_four_apply]
      simp [hZeta]]
  ring

private theorem paddedMatrixLift_apply_of_profiles
    (M : Matrix X X ℝ) {u v : X} {m n : ℕ}
    {t s : LineFourVertex G}
    (ht : HasPaddedProfile G u m t)
    (hs : HasPaddedProfile G v n s)
    {eta zeta : LineThreeVertex G}
    (hEta : eta ∈ t.1) (hZeta : zeta ∈ s.1) :
    paddedMatrixLift G M eta zeta =
      if IsPaddedAt G u eta then
        if IsPaddedAt G v zeta then M u v else 0
      else 0 := by
  classical
  by_cases hpEta : IsPaddedAt G u eta
  · rw [if_pos hpEta]
    by_cases hpZeta : IsPaddedAt G v zeta
    · rw [if_pos hpZeta]
      exact paddedMatrixLift_apply_of_paddedAt G M hpEta hpZeta
    · rw [if_neg hpZeta]
      apply paddedMatrixLift_apply_eq_zero_of_not_padded_right
      intro hPadded
      exact hpZeta ((hs.1 zeta hZeta).mp hPadded)
  · rw [if_neg hpEta]
    apply paddedMatrixLift_apply_eq_zero_of_not_padded_left
    intro hPadded
    exact hpEta ((ht.1 eta hEta).mp hPadded)

/-- The arbitrary middle Gram has the multiplicity product `m*n` on two
tag profiles. -/
theorem tagMiddleGram_apply_of_profiles
    (M : Matrix X X ℝ) {u v : X} {m n : ℕ}
    {t s : LineFourVertex G}
    (ht : HasPaddedProfile G u m t)
    (hs : HasPaddedProfile G v n s) :
    tagMiddleGram G M t s = (m * n : ℕ) * M u v := by
  classical
  have sumIndicator {A : Type u} [DecidableEq A]
      (r : Finset A) (P : A → Prop) [DecidablePred P] (c : ℝ) :
      (∑ x ∈ r, if P x then c else 0) =
        ((r.filter P).card : ℝ) * c := by
    rw [← Finset.sum_filter]
    simp
  rw [tagMiddleGram, forwardIncidenceLift_apply_eq_endpointPairSum]
  unfold endpointPairs edgeEndpointPairs
  rw [Finset.sum_product]
  calc
    (∑ eta ∈ t.1.toFinset, ∑ zeta ∈ s.1.toFinset,
        paddedMatrixLift G M eta zeta) =
        ∑ eta ∈ t.1.toFinset,
          if IsPaddedAt G u eta then
            ((paddedEndpointFinset G v s).card : ℝ) * M u v
          else 0 := by
      apply Finset.sum_congr rfl
      intro eta hEtaFin
      have hEta : eta ∈ t.1 := Sym2.mem_toFinset.mp hEtaFin
      by_cases hpEta : IsPaddedAt G u eta
      · rw [if_pos hpEta]
        calc
          (∑ zeta ∈ s.1.toFinset, paddedMatrixLift G M eta zeta) =
              ∑ zeta ∈ s.1.toFinset,
                if IsPaddedAt G v zeta then M u v else 0 := by
            apply Finset.sum_congr rfl
            intro zeta hZetaFin
            rw [paddedMatrixLift_apply_of_profiles G M ht hs hEta
              (Sym2.mem_toFinset.mp hZetaFin), if_pos hpEta]
          _ = ((paddedEndpointFinset G v s).card : ℝ) * M u v := by
            simpa only [paddedEndpointFinset] using
              sumIndicator s.1.toFinset (IsPaddedAt G v) (M u v)
      · rw [if_neg hpEta]
        apply Finset.sum_eq_zero
        intro zeta hZetaFin
        rw [paddedMatrixLift_apply_of_profiles G M ht hs hEta
          (Sym2.mem_toFinset.mp hZetaFin), if_neg hpEta]
    _ = ((paddedEndpointFinset G u t).card : ℝ) *
          (((paddedEndpointFinset G v s).card : ℝ) * M u v) := by
      simpa only [paddedEndpointFinset] using
        sumIndicator t.1.toFinset (IsPaddedAt G u)
          (((paddedEndpointFinset G v s).card : ℝ) * M u v)
    _ = (m * n : ℕ) * M u v := by
      rw [ht.2, hs.2]
      push_cast
      ring

private theorem internal_not_boundary
    {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsBoundaryAt G v t) : False := by
  have hFour := (tagGram_diag_eq_four_iff G t).mpr ⟨u, hu⟩
  have hOne := (tagGram_diag_eq_one_iff G t).mpr ⟨v, hv⟩
  linarith

private theorem transportedTagBlock_apply
    (c a b : ℝ) (M : Matrix X X ℝ)
    (t s : LineFourVertex G) :
    transportedTagBlock G c a b M t s =
      c * tagValueSelector G a t t * tagMiddleGram G M t s *
        tagValueSelector G b s s := by
  classical
  simp [transportedTagBlock, tagValueSelector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]

private theorem internal_selectors
    {u : X} {t : LineFourVertex G} (h : IsInternalAt G u t) :
    tagValueSelector G 4 t t = 1 ∧ tagValueSelector G 1 t t = 0 := by
  rw [tagValueSelector_four_diag, tagValueSelector_one_diag]
  have hI : ∃ w, IsInternalAt G w t := ⟨u, h⟩
  have hB : ¬ ∃ w, IsBoundaryAt G w t := by
    rintro ⟨w, hw⟩
    exact internal_not_boundary G h hw
  simp [hI, hB]

private theorem boundary_selectors
    {u : X} {t : LineFourVertex G} (h : IsBoundaryAt G u t) :
    tagValueSelector G 4 t t = 0 ∧ tagValueSelector G 1 t t = 1 := by
  rw [tagValueSelector_four_diag, tagValueSelector_one_diag]
  have hB : ∃ w, IsBoundaryAt G w t := ⟨u, h⟩
  have hI : ¬ ∃ w, IsInternalAt G w t := by
    rintro ⟨w, hw⟩
    exact internal_not_boundary G hw h
  simp [hI, hB]

/-- Exact value on the internal/internal rectangle. -/
theorem fourStepTagLift_apply_internal_internal
    (M : Matrix X X ℝ) {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsInternalAt G v s) :
    fourStepTagLift G M t s = M u v := by
  have htSel := internal_selectors G ht
  have hsSel := internal_selectors G hs
  have hMiddle := tagMiddleGram_apply_of_profiles G M
    (internal_hasPaddedProfile G ht) (internal_hasPaddedProfile G hs)
  rw [fourStepTagLift]
  simp only [Matrix.add_apply]
  rw [transportedTagBlock_apply, transportedTagBlock_apply,
    transportedTagBlock_apply, transportedTagBlock_apply,
    htSel.1, htSel.2, hsSel.1, hsSel.2, hMiddle]
  norm_num
  ring

/-- Exact value on the internal/boundary rectangle. -/
theorem fourStepTagLift_apply_internal_boundary
    (M : Matrix X X ℝ) {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsBoundaryAt G v s) :
    fourStepTagLift G M t s = M u v := by
  have htSel := internal_selectors G ht
  have hsSel := boundary_selectors G hs
  have hMiddle := tagMiddleGram_apply_of_profiles G M
    (internal_hasPaddedProfile G ht) (boundary_hasPaddedProfile G hs)
  rw [fourStepTagLift]
  simp only [Matrix.add_apply]
  rw [transportedTagBlock_apply, transportedTagBlock_apply,
    transportedTagBlock_apply, transportedTagBlock_apply,
    htSel.1, htSel.2, hsSel.1, hsSel.2, hMiddle]
  norm_num
  ring

/-- Exact value on the boundary/internal rectangle. -/
theorem fourStepTagLift_apply_boundary_internal
    (M : Matrix X X ℝ) {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsInternalAt G v s) :
    fourStepTagLift G M t s = M u v := by
  have htSel := boundary_selectors G ht
  have hsSel := internal_selectors G hs
  have hMiddle := tagMiddleGram_apply_of_profiles G M
    (boundary_hasPaddedProfile G ht) (internal_hasPaddedProfile G hs)
  rw [fourStepTagLift]
  simp only [Matrix.add_apply]
  rw [transportedTagBlock_apply, transportedTagBlock_apply,
    transportedTagBlock_apply, transportedTagBlock_apply,
    htSel.1, htSel.2, hsSel.1, hsSel.2, hMiddle]
  norm_num
  ring

/-- Exact value on the boundary/boundary rectangle. -/
theorem fourStepTagLift_apply_boundary_boundary
    (M : Matrix X X ℝ) {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsBoundaryAt G v s) :
    fourStepTagLift G M t s = M u v := by
  have htSel := boundary_selectors G ht
  have hsSel := boundary_selectors G hs
  have hMiddle := tagMiddleGram_apply_of_profiles G M
    (boundary_hasPaddedProfile G ht) (boundary_hasPaddedProfile G hs)
  rw [fourStepTagLift]
  simp only [Matrix.add_apply]
  rw [transportedTagBlock_apply, transportedTagBlock_apply,
    transportedTagBlock_apply, transportedTagBlock_apply,
    htSel.1, htSel.2, hsSel.1, hsSel.2, hMiddle]
  norm_num

/-- Restricted to the physical tagged carrier, the simultaneous lift is
literal pullback of the old root matrix along the tag class map. -/
theorem fourStepTagLift_forget_apply
    (M : Matrix X X ℝ) (a b : TaggedCarrier G) :
    fourStepTagLift G M (forget G a) (forget G b) =
      M (tagClass G a).1 (tagClass G b).1 := by
  cases a with
  | inl a =>
      cases b with
      | inl b => exact fourStepTagLift_apply_internal_internal G M a.2 b.2
      | inr b => exact fourStepTagLift_apply_internal_boundary G M a.2 b.2
  | inr a =>
      cases b with
      | inl b => exact fourStepTagLift_apply_boundary_internal G M a.2 b.2
      | inr b => exact fourStepTagLift_apply_boundary_boundary G M a.2 b.2

end ILGTower.Algebra.FourStepTagTransport
