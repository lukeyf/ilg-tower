import ILGTower.Algebra.ForwardIncidence
import ILGTower.Graph.FourStepTagGeometry
import ILGTower.WL.HighDegreeCenterQuotient

/-!
# Exact three-line padding parabolic

This is the matrix-semantic core of the universal padding stage in the
four-step tag theorem.  Starting from the centre parabolic on `L²(G)`, one
unsigned forward incidence produces a Gram on `L³(G)`.  Its diagonal
value-four selector is exactly the padded domain, and the normalized
diagonal sandwich is exactly the parabolic whose classes are the internal
centre fibres `H_u`.

No transport claim is made here.  The theorem removes all graph-geometric
ambiguity from the first three line steps and leaves only coherent-term
provenance/transport and the fourth-line tag fusion to the compiler.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.ThreeLineTagPadding

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.ForwardIncidence
open ILGTower.CenterQuotientMediator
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

/-- Two padded third-line vertices have the same root-centre label. -/
def SamePaddedCenter (eta zeta : LineThreeVertex G) : Prop :=
  ∃ u, IsPaddedAt G u eta ∧ IsPaddedAt G u zeta

/-- Forward Gram of the second-line centre parabolic. -/
def paddedGram : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  forwardIncidenceLift G.lineGraph.lineGraph (sameCenterMatrix G)

/-- Diagonal selector of entries equal to `a`. -/
def diagonalValueSelector (a : ℝ)
    (M : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ) :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  Matrix.diagonal fun eta ↦ if M eta eta = a then 1 else 0

/-- The normalized three-line padding formula. -/
def paddedParabolicFormula :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  let Z := diagonalValueSelector G 4 (paddedGram G)
  (4 : ℝ)⁻¹ • (Z * paddedGram G * Z)

/-- Literal `0`--`1` padded parabolic. -/
def paddedParabolicMatrix :
    Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ :=
  predicateMatrix (SamePaddedCenter G)

private theorem sameCenterMatrix_apply
    (y z : LineTwoVertex G) :
    sameCenterMatrix G y z = if center G y = center G z then 1 else 0 := by
  simp [sameCenterMatrix, predicateMatrix]

/-- On two padded fibres, the unnormalized Gram is four precisely when the
fibre labels agree and zero otherwise. -/
theorem paddedGram_apply_of_paddedAt
    {u v : X} {eta zeta : LineThreeVertex G}
    (hEta : IsPaddedAt G u eta) (hZeta : IsPaddedAt G v zeta) :
    paddedGram G eta zeta = if u = v then 4 else 0 := by
  classical
  by_cases huv : u = v
  · subst v
    rw [if_pos rfl]
    change forwardIncidenceLift G.lineGraph.lineGraph
      (predicateMatrix (fun y z : LineTwoVertex G ↦ center G y = center G z))
        eta zeta = 4
    apply (forwardIncidenceLift_predicateMatrix_eq_four_iff
      G.lineGraph.lineGraph
      (fun y z : LineTwoVertex G ↦ center G y = center G z) eta zeta).mpr
    intro y hy z hz
    exact (hEta y hy).trans (hZeta z hz).symm
  · rw [paddedGram, forwardIncidenceLift_apply_eq_endpointPairSum]
    rw [if_neg huv]
    apply Finset.sum_eq_zero
    intro p hp
    rw [sameCenterMatrix_apply]
    apply if_neg
    intro hcenter
    have hpMem :=
      (mem_endpointPairs_iff G.lineGraph.lineGraph eta zeta p.1 p.2).mp hp
    exact huv ((hEta p.1 hpMem.1).symm.trans
      (hcenter.trans (hZeta p.2 hpMem.2)))

/-- A third-line vertex has diagonal Gram value four exactly when both of
its second-line parents have one common root centre. -/
theorem paddedGram_diag_eq_four_iff (eta : LineThreeVertex G) :
    paddedGram G eta eta = 4 ↔ IsPadded G eta := by
  classical
  rw [paddedGram, sameCenterMatrix]
  rw [forwardIncidenceLift_predicateMatrix_eq_four_iff]
  constructor
  · intro hall
    let u := center G eta.1.out.1
    refine ⟨u, ?_⟩
    intro y hy
    exact hall y hy eta.1.out.1 (Sym2.out_fst_mem eta.1)
  · rintro ⟨u, hu⟩ y hy z hz
    exact (hu y hy).trans (hu z hz).symm

@[simp]
theorem diagonalValueSelector_apply
    (a : ℝ) (M : Matrix (LineThreeVertex G) (LineThreeVertex G) ℝ)
    (eta zeta : LineThreeVertex G) :
    diagonalValueSelector G a M eta zeta =
      if eta = zeta then (if M eta eta = a then 1 else 0) else 0 := by
  classical
  by_cases h : eta = zeta
  · subst zeta
    simp [diagonalValueSelector]
  · simp [diagonalValueSelector, h]

/-- The value-four selector is exactly the diagonal indicator of the full
padded domain. -/
theorem diagonalValueSelector_four_apply
    (eta zeta : LineThreeVertex G) :
    diagonalValueSelector G 4 (paddedGram G) eta zeta =
      @ite ℝ (eta = zeta ∧ IsPadded G eta) (Classical.propDecidable _) 1 0 := by
  classical
  by_cases heq : eta = zeta
  · subst zeta
    rw [diagonalValueSelector_apply]
    by_cases hp : IsPadded G eta
    · have hfour := (paddedGram_diag_eq_four_iff G eta).mpr hp
      simp [hfour, hp]
    · have hnotfour : paddedGram G eta eta ≠ 4 :=
        fun h ↦ hp ((paddedGram_diag_eq_four_iff G eta).mp h)
      simp [hnotfour, hp]
  · rw [diagonalValueSelector_apply]
    simp [heq]

private theorem samePaddedCenter_iff_of_paddedAt
    {u v : X} {eta zeta : LineThreeVertex G}
    (hEta : IsPaddedAt G u eta) (hZeta : IsPaddedAt G v zeta) :
    SamePaddedCenter G eta zeta ↔ u = v := by
  constructor
  · rintro ⟨w, hwEta, hwZeta⟩
    let y := eta.1.out.1
    let z := zeta.1.out.1
    have huw : u = w :=
      (hEta y (Sym2.out_fst_mem eta.1)).symm.trans
        (hwEta y (Sym2.out_fst_mem eta.1))
    have hwv : w = v :=
      (hwZeta z (Sym2.out_fst_mem zeta.1)).symm.trans
        (hZeta z (Sym2.out_fst_mem zeta.1))
    exact huw.trans hwv
  · rintro rfl
    exact ⟨u, hEta, hZeta⟩

private theorem paddedParabolicFormula_apply
    (eta zeta : LineThreeVertex G) :
    paddedParabolicFormula G eta zeta =
      (4 : ℝ)⁻¹ *
        diagonalValueSelector G 4 (paddedGram G) eta eta *
          paddedGram G eta zeta *
            diagonalValueSelector G 4 (paddedGram G) zeta zeta := by
  classical
  simp [paddedParabolicFormula, diagonalValueSelector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]

/-- **Exact universal padding identity.** -/
theorem paddedParabolicFormula_eq_matrix :
    paddedParabolicFormula G = paddedParabolicMatrix G := by
  classical
  ext eta zeta
  rw [paddedParabolicFormula_apply]
  by_cases hEta : IsPadded G eta
  · obtain ⟨u, hu⟩ := hEta
    have hEta' : IsPadded G eta := ⟨u, hu⟩
    by_cases hZeta : IsPadded G zeta
    · obtain ⟨v, hv⟩ := hZeta
      have hZeta' : IsPadded G zeta := ⟨v, hv⟩
      rw [show diagonalValueSelector G 4 (paddedGram G) eta eta = 1 by
        rw [diagonalValueSelector_four_apply]
        simp [hEta']]
      rw [show diagonalValueSelector G 4 (paddedGram G) zeta zeta = 1 by
        rw [diagonalValueSelector_four_apply]
        simp [hZeta']]
      rw [paddedGram_apply_of_paddedAt G hu hv]
      unfold paddedParabolicMatrix predicateMatrix
      rw [samePaddedCenter_iff_of_paddedAt G hu hv]
      by_cases huv : u = v <;> simp [huv]
    · rw [show diagonalValueSelector G 4 (paddedGram G) zeta zeta = 0 by
        rw [diagonalValueSelector_four_apply]
        simp [hZeta]]
      unfold paddedParabolicMatrix predicateMatrix SamePaddedCenter
      have hRel : ¬ ∃ w, IsPaddedAt G w eta ∧ IsPaddedAt G w zeta := by
        rintro ⟨w, _hwEta, hwZeta⟩
        exact hZeta ⟨w, hwZeta⟩
      simp [hRel]
  · rw [show diagonalValueSelector G 4 (paddedGram G) eta eta = 0 by
      rw [diagonalValueSelector_four_apply]
      simp [hEta]]
    unfold paddedParabolicMatrix predicateMatrix SamePaddedCenter
    have hRel : ¬ ∃ w, IsPaddedAt G w eta ∧ IsPaddedAt G w zeta := by
      rintro ⟨w, hwEta, _hwZeta⟩
      exact hEta ⟨w, hwEta⟩
    simp [hRel]

end ILGTower.Algebra.ThreeLineTagPadding
