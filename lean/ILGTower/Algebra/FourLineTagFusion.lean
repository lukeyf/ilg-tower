import ILGTower.Algebra.ThreeLineTagPadding

/-!
# Exact fourth-line tag fusion

Let `E_pad` be the padded centre parabolic on `L³(G)` and let
`F = Bᵀ E_pad B` on `L⁴(G)`.  This file proves the exact numerical
classification used by the paper's fourth tag step.  A fourth-line edge has
diagonal value four precisely when both endpoints are padded (the internal
tag), value one precisely when exactly one endpoint is padded (the boundary
tag), and never diagonal value two.  The off-diagonal values between tagged
fibres are respectively `4,2,2,1` when the root labels agree and zero when
they do not.

The proof explicitly uses adjacency of the two third-line endpoints: two
padded adjacent endpoints necessarily have the same root centre.  This is
the exhaustiveness argument which rules out the spurious diagonal value two.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.FourLineTagFusion

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.LineTwoCenter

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

local instance lineFourAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-! ## Padded endpoint profiles -/

/-- The fourth-line forward Gram `Bᵀ E_pad B`. -/
def tagGram : Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  forwardIncidenceLift G.lineGraph.lineGraph.lineGraph
    (paddedParabolicMatrix G)

/-- Padded endpoints of a fourth-line vertex carrying the specified label. -/
noncomputable def paddedEndpointFinset (u : X) (t : LineFourVertex G) :
    Finset (LineThreeVertex G) := by
  classical
  exact t.1.toFinset.filter (IsPaddedAt G u)

/-- A tag profile says that every padded endpoint has the displayed label
and records the exact number of such endpoints. -/
def HasPaddedProfile (u : X) (n : ℕ) (t : LineFourVertex G) : Prop :=
  (∀ eta ∈ t.1, IsPadded G eta ↔ IsPaddedAt G u eta) ∧
    (paddedEndpointFinset G u t).card = n

private theorem paddedLabel_unique
    {u v : X} {eta : LineThreeVertex G}
    (hu : IsPaddedAt G u eta) (hv : IsPaddedAt G v eta) : u = v := by
  let y := eta.1.out.1
  exact (hu y (Sym2.out_fst_mem eta.1)).symm.trans
    (hv y (Sym2.out_fst_mem eta.1))

/-- Adjacent padded third-line vertices cannot carry different root labels. -/
theorem paddedAt_labels_eq_of_adj
    {u v : X} {eta zeta : LineThreeVertex G}
    (hAdj : G.lineGraph.lineGraph.lineGraph.Adj eta zeta)
    (hEta : IsPaddedAt G u eta) (hZeta : IsPaddedAt G v zeta) :
    u = v := by
  obtain ⟨_ne, y, hyEta, hyZeta⟩ :=
    SimpleGraph.lineGraph_adj_iff_exists.mp hAdj
  exact (hEta y hyEta).symm.trans (hZeta y hyZeta)

/-- Every internal tag has two padded endpoints with its root label. -/
theorem internal_hasPaddedProfile
    {u : X} {t : LineFourVertex G} (h : IsInternalAt G u t) :
    HasPaddedProfile G u 2 t := by
  classical
  constructor
  · intro eta hEta
    constructor
    · intro _
      exact h eta hEta
    · intro hPadded
      exact ⟨u, hPadded⟩
  · unfold paddedEndpointFinset
    rw [Finset.filter_eq_self.mpr]
    · exact Sym2.card_toFinset_of_not_isDiag t.1
        (G.lineGraph.lineGraph.lineGraph.not_isDiag_of_mem_edgeSet t.2)
    · intro eta hEta
      exact h eta (Sym2.mem_toFinset.mp hEta)

/-- Every boundary tag has exactly one padded endpoint with its root label. -/
theorem boundary_hasPaddedProfile
    {u : X} {t : LineFourVertex G} (h : IsBoundaryAt G u t) :
    HasPaddedProfile G u 1 t := by
  classical
  obtain ⟨eta, hEta, hPaddedEta, hOutside⟩ := h
  constructor
  · intro zeta hZeta
    constructor
    · intro hPadded
      by_cases hEq : zeta = eta
      · simpa only [hEq] using hPaddedEta
      · exact (hOutside zeta hZeta hEq hPadded).elim
    · intro hPadded
      exact ⟨u, hPadded⟩
  · have hFilter : paddedEndpointFinset G u t = {eta} := by
      ext zeta
      unfold paddedEndpointFinset
      rw [Finset.mem_filter, Sym2.mem_toFinset, Finset.mem_singleton]
      constructor
      · rintro ⟨hZeta, hPadded⟩
        by_contra hNe
        exact hOutside zeta hZeta hNe ⟨u, hPadded⟩
      · rintro rfl
        exact ⟨hEta, hPaddedEta⟩
    rw [hFilter, Finset.card_singleton]

private theorem samePaddedCenter_iff_of_profile
    {u v : X} {m n : ℕ} {t s : LineFourVertex G}
    (ht : HasPaddedProfile G u m t)
    (hs : HasPaddedProfile G v n s)
    {eta zeta : LineThreeVertex G}
    (hEta : eta ∈ t.1) (hZeta : zeta ∈ s.1) :
    SamePaddedCenter G eta zeta ↔
      IsPaddedAt G u eta ∧ IsPaddedAt G v zeta ∧ u = v := by
  constructor
  · rintro ⟨w, hwEta, hwZeta⟩
    have huEta := (ht.1 eta hEta).mp ⟨w, hwEta⟩
    have hvZeta := (hs.1 zeta hZeta).mp ⟨w, hwZeta⟩
    exact ⟨huEta, hvZeta,
      (paddedLabel_unique G huEta hwEta).trans
        (paddedLabel_unique G hvZeta hwZeta).symm⟩
  · rintro ⟨huEta, hvZeta, rfl⟩
    exact ⟨u, huEta, hvZeta⟩

/-- The fourth-line Gram multiplies the two padded endpoint multiplicities
when the root labels agree, and is zero otherwise. -/
theorem tagGram_apply_of_profiles
    {u v : X} {m n : ℕ} {t s : LineFourVertex G}
    (ht : HasPaddedProfile G u m t)
    (hs : HasPaddedProfile G v n s) :
    tagGram G t s = if u = v then (m * n : ℕ) else 0 := by
  classical
  rw [tagGram, paddedParabolicMatrix,
    forwardIncidenceLift_predicateMatrix_apply]
  by_cases huv : u = v
  · subst v
    rw [if_pos rfl]
    have hPath :
        endpointPathFinset G.lineGraph.lineGraph.lineGraph
            (SamePaddedCenter G) t s =
          paddedEndpointFinset G u t ×ˢ
            paddedEndpointFinset G u s := by
      apply Finset.ext
      intro p
      rw [mem_endpointPathFinset_iff
        G.lineGraph.lineGraph.lineGraph (SamePaddedCenter G) t s p.1 p.2,
        Finset.mem_product]
      unfold paddedEndpointFinset
      rw [Finset.mem_filter, Finset.mem_filter,
        Sym2.mem_toFinset, Sym2.mem_toFinset]
      constructor
      · rintro ⟨hpt, hps, hRel⟩
        have hp := (samePaddedCenter_iff_of_profile G ht hs hpt hps).mp hRel
        exact ⟨⟨hpt, hp.1⟩, hps, hp.2.1⟩
      · rintro ⟨⟨hpt, hp⟩, hps, hq⟩
        exact ⟨hpt, hps, ⟨u, hp, hq⟩⟩
    rw [hPath]
    norm_cast
    rw [Finset.card_product, ht.2, hs.2]
  · rw [if_neg huv]
    have hEmpty :
        endpointPathFinset G.lineGraph.lineGraph.lineGraph
            (SamePaddedCenter G) t s = ∅ := by
      apply Finset.not_nonempty_iff_eq_empty.mp
      rintro ⟨p, hp⟩
      have hpData := (mem_endpointPathFinset_iff
          G.lineGraph.lineGraph.lineGraph (SamePaddedCenter G)
            t s p.1 p.2).mp hp
      exact huv ((samePaddedCenter_iff_of_profile G ht hs
          hpData.1 hpData.2.1).mp hpData.2.2).2.2
    rw [hEmpty]
    norm_num

/-! ## Exact `4,2,2,1` tag table -/

theorem tagGram_apply_of_internalAt
    {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsInternalAt G v s) :
    tagGram G t s = if u = v then 4 else 0 := by
  simpa using tagGram_apply_of_profiles G
    (internal_hasPaddedProfile G ht) (internal_hasPaddedProfile G hs)

theorem tagGram_apply_of_internal_boundary
    {u v : X} {t s : LineFourVertex G}
    (ht : IsInternalAt G u t) (hs : IsBoundaryAt G v s) :
    tagGram G t s = if u = v then 2 else 0 := by
  simpa using tagGram_apply_of_profiles G
    (internal_hasPaddedProfile G ht) (boundary_hasPaddedProfile G hs)

theorem tagGram_apply_of_boundary_internal
    {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsInternalAt G v s) :
    tagGram G t s = if u = v then 2 else 0 := by
  simpa using tagGram_apply_of_profiles G
    (boundary_hasPaddedProfile G ht) (internal_hasPaddedProfile G hs)

theorem tagGram_apply_of_boundaryAt
    {u v : X} {t s : LineFourVertex G}
    (ht : IsBoundaryAt G u t) (hs : IsBoundaryAt G v s) :
    tagGram G t s = if u = v then 1 else 0 := by
  simpa using tagGram_apply_of_profiles G
    (boundary_hasPaddedProfile G ht) (boundary_hasPaddedProfile G hs)

/-! ## Exhaustive diagonal classification -/

/-- Diagonal value four is exactly the internal tag domain. -/
theorem tagGram_diag_eq_four_iff (t : LineFourVertex G) :
    tagGram G t t = 4 ↔ ∃ u, IsInternalAt G u t := by
  classical
  constructor
  · intro hFour
    rw [tagGram, paddedParabolicMatrix,
      forwardIncidenceLift_predicateMatrix_eq_four_iff] at hFour
    let eta := t.1.out.1
    have hEtaMem : eta ∈ t.1 := Sym2.out_fst_mem t.1
    obtain ⟨u, hEta, _⟩ := hFour eta hEtaMem eta hEtaMem
    refine ⟨u, ?_⟩
    intro zeta hZeta
    obtain ⟨w, _hwEta, hwZeta⟩ := hFour eta hEtaMem zeta hZeta
    have huw := paddedLabel_unique G hEta _hwEta
    simpa only [huw] using hwZeta
  · rintro ⟨u, hu⟩
    simpa using tagGram_apply_of_internalAt G hu hu

/-- Diagonal value one is exactly the boundary tag domain.  In particular,
adjacency of the two physical endpoints rules out diagonal value two. -/
theorem tagGram_diag_eq_one_iff (t : LineFourVertex G) :
    tagGram G t t = 1 ↔ ∃ u, IsBoundaryAt G u t := by
  classical
  constructor
  · intro hOne
    have hCard :
        (endpointPathFinset G.lineGraph.lineGraph.lineGraph
          (SamePaddedCenter G) t t).card = 1 := by
      rw [tagGram, paddedParabolicMatrix,
        forwardIncidenceLift_predicateMatrix_apply] at hOne
      exact_mod_cast hOne
    have hNonempty :
        (endpointPathFinset G.lineGraph.lineGraph.lineGraph
          (SamePaddedCenter G) t t).Nonempty :=
      Finset.card_pos.mp (by omega)
    obtain ⟨p, hp⟩ := hNonempty
    have hpData := (mem_endpointPathFinset_iff
      G.lineGraph.lineGraph.lineGraph (SamePaddedCenter G)
        t t p.1 p.2).mp hp
    obtain ⟨u, hEta, _hOther⟩ := hpData.2.2
    refine ⟨u, p.1, hpData.1, hEta, ?_⟩
    intro zeta hZeta hNe hPaddedZeta
    obtain ⟨v, hvZeta⟩ := hPaddedZeta
    have hPair : t.1 = s(p.1, zeta) :=
      (Sym2.mem_and_mem_iff hNe.symm).mp ⟨hpData.1, hZeta⟩
    have hAdj :
        G.lineGraph.lineGraph.lineGraph.Adj p.1 zeta := by
      exact G.lineGraph.lineGraph.lineGraph.mem_edgeSet.mp (hPair ▸ t.2)
    have huv := paddedAt_labels_eq_of_adj G hAdj hEta hvZeta
    have hInternal : IsInternalAt G u t := by
      intro q hq
      rw [hPair] at hq
      rcases Sym2.mem_iff.mp hq with rfl | rfl
      · exact hEta
      · simpa only [huv] using hvZeta
    have hFour := tagGram_apply_of_internalAt G hInternal hInternal
    rw [if_pos rfl] at hFour
    linarith
  · rintro ⟨u, hu⟩
    simpa using tagGram_apply_of_boundaryAt G hu hu

/-- The excluded intermediate diagonal value, stated explicitly. -/
theorem tagGram_diag_ne_two (t : LineFourVertex G) :
    tagGram G t t ≠ 2 := by
  classical
  intro hTwo
  -- A nonempty path supplies one padded endpoint.  If the other endpoint is
  -- unpadded the path set has cardinal one; if padded, adjacency forces the
  -- same label and the path set has cardinal four.
  have hPos : 0 < tagGram G t t := by rw [hTwo]; norm_num
  obtain ⟨eta, zeta, hEtaMem, _hZetaMem, ⟨u, hEta, _hZeta⟩⟩ :=
    (forwardIncidenceLift_predicateMatrix_pos_iff
      G.lineGraph.lineGraph.lineGraph (SamePaddedCenter G) t t).mp (by
        simpa only [tagGram, paddedParabolicMatrix] using hPos)
  let other := Sym2.Mem.other hEtaMem
  have hOtherMem : other ∈ t.1 := Sym2.other_mem hEtaMem
  by_cases hOtherPadded : IsPadded G other
  · obtain ⟨v, hv⟩ := hOtherPadded
    have hNe : other ≠ eta :=
      Sym2.other_ne
        (G.lineGraph.lineGraph.lineGraph.not_isDiag_of_mem_edgeSet t.2)
        hEtaMem
    have hPair : t.1 = s(eta, other) := Sym2.other_spec hEtaMem |>.symm
    have hAdj : G.lineGraph.lineGraph.lineGraph.Adj eta other :=
      G.lineGraph.lineGraph.lineGraph.mem_edgeSet.mp (hPair ▸ t.2)
    have huv := paddedAt_labels_eq_of_adj G hAdj hEta hv
    have hInternal : IsInternalAt G u t := by
      intro q hq
      rw [hPair] at hq
      rcases Sym2.mem_iff.mp hq with rfl | rfl
      · exact hEta
      · simpa only [huv] using hv
    have hFour := tagGram_apply_of_internalAt G hInternal hInternal
    rw [if_pos rfl] at hFour
    linarith
  · have hBoundary : IsBoundaryAt G u t := by
      refine ⟨eta, hEtaMem, hEta, ?_⟩
      intro q hq hqNe hqPadded
      have hPair : t.1 = s(eta, other) := Sym2.other_spec hEtaMem |>.symm
      rw [hPair] at hq
      rcases Sym2.mem_iff.mp hq with hEq | hEq
      · exact (hqNe hEq).elim
      · exact hOtherPadded (hEq ▸ hqPadded)
    have hOne := tagGram_apply_of_boundaryAt G hBoundary hBoundary
    rw [if_pos rfl] at hOne
    linarith

end ILGTower.Algebra.FourLineTagFusion
