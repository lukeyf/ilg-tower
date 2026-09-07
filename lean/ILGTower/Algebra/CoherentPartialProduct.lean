import ILGTower.Algebra.BiBlockNormalizedProduct
import ILGTower.Algebra.CoherentTerm

/-!
# The supported partial product on one ambient carrier

Only selected endpoint rows contribute. The anchor is a full surjective
copy of the current root, while the two coarse input label maps may omit
classes. Intrinsic anchor normalization removes all history multiplicities.
The formulas below are globally supported ambient matrices and finite
coherent terms; no full Cartesian product cover is required.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CoherentPartialProduct

open scoped BigOperators
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockNormalizedProduct
open ILGTower.Algebra.CoherentTerm

variable {F V C D : Type*}
variable [Fintype F] [Fintype V] [DecidableEq F] [DecidableEq V]
variable [DecidableEq C] [DecidableEq D]

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

/-- A partial input equivalence, with its actual root domain. -/
def inputEquivalence (A : V → Prop) (classOf : V → C) : Matrix V V ℝ :=
  fun x y ↦ if A x ∧ A y ∧ classOf x = classOf y then 1 else 0

/-- Both endpoint indicators, set to zero outside the selected source rows. -/
def endpointRow (Selected : F → Prop) (left right : F → V) : Matrix F V ℝ :=
  fun p v ↦ if Selected p then
    (if left p = v then 1 else 0) + (if right p = v then 1 else 0) else 0

/-- Literal diagonal support on the ambient carrier. -/
def domainMatrix (Selected : F → Prop) : Matrix F F ℝ :=
  Matrix.diagonal fun p ↦ if Selected p then 1 else 0

/-- The endpoint row evaluated against any root matrix. -/
theorem endpointRow_mul_apply (Selected : F → Prop) (left right : F → V)
    (M : Matrix V V ℝ) (p : F) (v : V) :
    (endpointRow Selected left right * M) p v =
      if Selected p then M (left p) v + M (right p) v else 0 := by
  by_cases hp : Selected p <;>
    simp [Matrix.mul_apply, endpointRow, hp, add_mul, Finset.sum_add_distrib]

/-- Full support masks, including all unselected ambient entries. -/
theorem domainMatrix_mul_mul_apply (Selected : F → Prop)
    (M : Matrix F F ℝ) (p q : F) :
    (domainMatrix Selected * M * domainMatrix Selected) p q =
      if Selected p ∧ Selected q then M p q else 0 := by
  simp only [domainMatrix, Matrix.diagonal_mul, Matrix.mul_diagonal]
  by_cases hp : Selected p <;> by_cases hq : Selected q <;> simp [hp, hq]

/-- On selected rows, the endpoint Gram counts the two coarse label matches. -/
theorem rootGram_apply
    (Selected : F → Prop) (left right : F → V)
    (A B : V → Prop) (leftClass : V → C) (rightClass : V → D)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v))
    (p q : F) (hp : Selected p) (hq : Selected q) :
    (endpointRow Selected left right *
        (inputEquivalence A leftClass + inputEquivalence B rightClass) *
        (endpointRow Selected left right).transpose) p q =
      (if leftClass (left p) = leftClass (left q) then 1 else 0) +
      (if rightClass (right p) = rightClass (right q) then 1 else 0) := by
  have hpt := hTyped p hp
  have hqt := hTyped q hq
  have hnbl : ¬ B (left p) := fun hb ↦ hDisjoint _ ⟨hpt.1, hb⟩
  have hnar : ¬ A (right p) := fun ha ↦ hDisjoint _ ⟨ha, hpt.2⟩
  have hqbl : ¬ B (left q) := fun hb ↦ hDisjoint _ ⟨hqt.1, hb⟩
  have hqar : ¬ A (right q) := fun ha ↦ hDisjoint _ ⟨ha, hqt.2⟩
  rw [Matrix.mul_apply]
  simp_rw [endpointRow_mul_apply]
  simp [hp, hq, endpointRow, Matrix.transpose_apply, mul_add, Finset.sum_add_distrib,
    inputEquivalence, hpt.1, hpt.2, hqt.1, hqt.2, hnbl, hnar, hqbl, hqar]

/-- Value two is exactly equality of both represented coarse labels. -/
theorem rootGram_eq_two_iff
    (Selected : F → Prop) (left right : F → V)
    (A B : V → Prop) (leftClass : V → C) (rightClass : V → D)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v))
    (p q : F) (hp : Selected p) (hq : Selected q) :
    (endpointRow Selected left right *
        (inputEquivalence A leftClass + inputEquivalence B rightClass) *
        (endpointRow Selected left right).transpose) p q = 2 ↔
      leftClass (left p) = leftClass (left q) ∧
        rightClass (right p) = rightClass (right q) := by
  rw [rootGram_apply Selected left right A B leftClass rightClass
    hTyped hDisjoint p q hp hq]
  split_ifs <;> simp_all
  norm_num

/-- A complete incidence row into the entire left parent class. -/
theorem rootLeftIncidence_apply
    (Selected : F → Prop) (left right : F → V)
    (A B : V → Prop) (leftClass : V → C)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v)) (p : F) (v : V) :
    (endpointRow Selected left right * inputEquivalence A leftClass) p v =
      if Selected p ∧ A v ∧ leftClass (left p) = leftClass v then 1 else 0 := by
  rw [endpointRow_mul_apply]
  by_cases hp : Selected p
  · have ht := hTyped p hp
    have hn : ¬ A (right p) := fun ha ↦ hDisjoint _ ⟨ha, ht.2⟩
    simp [hp, inputEquivalence, ht.1, hn]
  · simp [hp]

/-- A complete incidence row into the entire right parent class. -/
theorem rootRightIncidence_apply
    (Selected : F → Prop) (left right : F → V)
    (A B : V → Prop) (rightClass : V → D)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v)) (p : F) (v : V) :
    (endpointRow Selected left right * inputEquivalence B rightClass) p v =
      if Selected p ∧ B v ∧ rightClass (right p) = rightClass v then 1 else 0 := by
  rw [endpointRow_mul_apply]
  by_cases hp : Selected p
  · have ht := hTyped p hp
    have hn : ¬ B (left p) := fun hb ↦ hDisjoint _ ⟨ht.1, hb⟩
    simp [hp, inputEquivalence, ht.2, hn]
  · simp [hp]

/-- The selected ambient product, before any binary copy. -/
def partialProduct (Q R N EA EB : Matrix F F ℝ) : Matrix F F ℝ :=
  Q * Matrix.of (fun p q ↦ if (R * N * (EA + EB) * N * R.transpose) p q = 2
    then 1 else 0) * Q

/-- Globally exact partial product on an irregular full anchor. -/
theorem partialProduct_apply
    (Selected : F → Prop) (left right : F → V)
    (anchorClass : F → V) (hAnchor : Function.Surjective anchorClass)
    (A B : V → Prop) (leftClass : V → C) (rightClass : V → D)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v)) (p q : F) :
    partialProduct (domainMatrix Selected)
        (BiBlockQuotient.inflate id anchorClass (endpointRow Selected left right))
        (normalizer anchorClass) (inflate anchorClass (inputEquivalence A leftClass))
        (inflate anchorClass (inputEquivalence B rightClass)) p q =
      if Selected p ∧ Selected q ∧ leftClass (left p) = leftClass (left q) ∧
        rightClass (right p) = rightClass (right q) then 1 else 0 := by
  unfold partialProduct
  rw [domainMatrix_mul_mul_apply]
  by_cases hp : Selected p
  · by_cases hq : Selected q
    · have hAdd : inflate anchorClass (inputEquivalence A leftClass) +
          inflate anchorClass (inputEquivalence B rightClass) =
        inflate anchorClass (inputEquivalence A leftClass + inputEquivalence B rightClass) := rfl
      rw [hAdd, inflate_sandwich_normalized id anchorClass hAnchor]
      simp only [inflate, id_eq, Matrix.of_apply, if_pos (And.intro hp hq)]
      simp only [rootGram_eq_two_iff Selected left right A B leftClass rightClass
        hTyped hDisjoint p q hp hq, hp, hq, true_and]
    · simp [hq]
  · simp [hp]

/-- Left incidence remains complete over every representative in the anchor. -/
theorem anchoredLeftIncidence_apply
    (Selected : F → Prop) (left right : F → V)
    (anchorClass : F → V) (hAnchor : Function.Surjective anchorClass)
    (A B : V → Prop) (leftClass : V → C)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v)) (p z : F) :
    (BiBlockQuotient.inflate id anchorClass (endpointRow Selected left right) *
      normalizer anchorClass * inflate anchorClass (inputEquivalence A leftClass)) p z =
      if Selected p ∧ A (anchorClass z) ∧
        leftClass (left p) = leftClass (anchorClass z) then 1 else 0 := by
  change (BiBlockQuotient.inflate id anchorClass (endpointRow Selected left right) *
    normalizer anchorClass *
    BiBlockQuotient.inflate anchorClass anchorClass (inputEquivalence A leftClass)) p z = _
  rw [inflate_mul_normalizer_mul_inflate id anchorClass hAnchor]
  exact rootLeftIncidence_apply Selected left right A B leftClass hTyped hDisjoint p _

/-- Right incidence remains complete over every representative in the anchor. -/
theorem anchoredRightIncidence_apply
    (Selected : F → Prop) (left right : F → V)
    (anchorClass : F → V) (hAnchor : Function.Surjective anchorClass)
    (A B : V → Prop) (rightClass : V → D)
    (hTyped : ∀ p, Selected p → A (left p) ∧ B (right p))
    (hDisjoint : ∀ v, ¬ (A v ∧ B v)) (p z : F) :
    (BiBlockQuotient.inflate id anchorClass (endpointRow Selected left right) *
      normalizer anchorClass * inflate anchorClass (inputEquivalence B rightClass)) p z =
      if Selected p ∧ B (anchorClass z) ∧
        rightClass (right p) = rightClass (anchorClass z) then 1 else 0 := by
  change (BiBlockQuotient.inflate id anchorClass (endpointRow Selected left right) *
    normalizer anchorClass *
    BiBlockQuotient.inflate anchorClass anchorClass (inputEquivalence B rightClass)) p z = _
  rw [inflate_mul_normalizer_mul_inflate id anchorClass hAnchor]
  exact rootRightIncidence_apply Selected left right A B rightClass hTyped hDisjoint p _

/-- The finite coherent expression for the partial product. -/
def productTerm (qQ qR qD qEA qEB : CoherentTerm) : CoherentTerm :=
  .mul (.mul qQ (valueSelector 2
    (.mul (.mul (.mul (.mul qR qD) (.add qEA qEB)) qD) (.transpose qR)))) qQ

/-- The same formula constructs either complete parent-class incidence. -/
def incidenceTerm (qR qD qE : CoherentTerm) : CoherentTerm :=
  .mul (.mul qR qD) qE

theorem productTerm_matrix (Adj : F → F → Prop) [DecidableRel Adj]
    (qQ qR qD qEA qEB : CoherentTerm) :
    matrixEval Adj (productTerm qQ qR qD qEA qEB) =
      partialProduct (matrixEval Adj qQ) (matrixEval Adj qR) (matrixEval Adj qD)
        (matrixEval Adj qEA) (matrixEval Adj qEB) := by
  rfl

theorem incidenceTerm_matrix (Adj : F → F → Prop) [DecidableRel Adj]
    (qR qD qE : CoherentTerm) :
    matrixEval Adj (incidenceTerm qR qD qE) =
      matrixEval Adj qR * matrixEval Adj qD * matrixEval Adj qE := by
  rfl

end ILGTower.Algebra.CoherentPartialProduct
