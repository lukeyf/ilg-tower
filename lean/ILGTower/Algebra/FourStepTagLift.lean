import ILGTower.Algebra.BiBlockNormalizedProduct
import ILGTower.Graph.FourStepTagGeometry

/-!
# Normalized block lifts on the physical four-step tag carrier

`FourStepTagGeometry` constructs the actual two-tag domain in `L⁴(G)` and
proves that its class map onto `V(G) × Bool` is surjective.  This file proves
the exact matrix consequences used by a tuple compiler:

* an arbitrary surjective old class map lifts to a surjective tagged class
  map;
* every old block matrix has all four rectangular tag copies, with unchanged
  entries;
* transpose and Hadamard product commute with the lift; and
* normalized composition through one fixed middle tag is exact.

The last statement is the typed form needed for simultaneous coordinate-sort
alignment.  We do not assert coherent-term realizability here; that is the
first remaining bridge from this physical/matrix construction to 3-WL
transport.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.FourStepTagLift

open ILGTower.Algebra.BiBlockNormalizedProduct
open ILGTower.Algebra.BiBlockQuotient
open ILGTower.Algebra.BlockQuotient
open ILGTower.FourStepTagGeometry

universe u v

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

variable {C : Type v} [Fintype C] [DecidableEq C]

/-- Compose an old class map with the physical root/tag label. -/
def taggedClass (classOf : X → C) : TaggedCarrier G → C × Bool :=
  fun t ↦ (classOf (tagClass G t).1, (tagClass G t).2)

@[simp]
theorem taggedClass_apply (classOf : X → C) (t : TaggedCarrier G) :
    taggedClass G classOf t =
      (classOf (tagClass G t).1, (tagClass G t).2) :=
  rfl

/-- Surjectivity of the old class grid is retained in both physical tags. -/
theorem taggedClass_surjective
    (hDegree : ∀ x, 5 ≤ G.degree x)
    (classOf : X → C) (hClass : Function.Surjective classOf) :
    Function.Surjective (taggedClass G classOf) := by
  rintro ⟨c, bit⟩
  obtain ⟨x, rfl⟩ := hClass c
  obtain ⟨t, ht⟩ := FourStepTagGeometry.tagClass_surjective G hDegree (x, bit)
  exact ⟨t, by simp only [taggedClass, ht]⟩

/-- Copy a quotient matrix across one ordered pair of tag bits. -/
def quotientTagBlock (i j : Bool) (M : Matrix C C ℝ) :
    Matrix (C × Bool) (C × Bool) ℝ :=
  fun left right ↦
    if left.2 = i ∧ right.2 = j then M left.1 right.1 else 0

@[simp]
theorem quotientTagBlock_apply (i j : Bool) (M : Matrix C C ℝ)
    (c d : C) (p q : Bool) :
    quotientTagBlock i j M (c, p) (d, q) =
      if p = i ∧ q = j then M c d else 0 :=
  rfl

/-- The physical rectangular block on one ordered pair of tag domains. -/
def physicalTagBlock (classOf : X → C) (i j : Bool)
    (M : Matrix C C ℝ) : Matrix (TaggedCarrier G) (TaggedCarrier G) ℝ :=
  BlockQuotient.inflate (taggedClass G classOf) (quotientTagBlock i j M)

@[simp]
theorem physicalTagBlock_apply
    (classOf : X → C) (i j : Bool) (M : Matrix C C ℝ)
    (s t : TaggedCarrier G) :
    physicalTagBlock G classOf i j M s t =
      if (tagClass G s).2 = i ∧ (tagClass G t).2 = j then
        M (classOf (tagClass G s).1) (classOf (tagClass G t).1)
      else 0 :=
  rfl

/-- On the requested tag rectangle the old matrix value is unchanged. -/
theorem physicalTagBlock_eq_old_value
    (classOf : X → C) (i j : Bool) (M : Matrix C C ℝ)
    (s t : TaggedCarrier G)
    (hs : (tagClass G s).2 = i) (ht : (tagClass G t).2 = j) :
    physicalTagBlock G classOf i j M s t =
      M (classOf (tagClass G s).1) (classOf (tagClass G t).1) := by
  simp [physicalTagBlock_apply, hs, ht]

/-- Summing the four support-disjoint rectangular blocks gives the
simultaneous two-tag lift from the paper. -/
def simultaneousTagLift (classOf : X → C) (M : Matrix C C ℝ) :
    Matrix (TaggedCarrier G) (TaggedCarrier G) ℝ :=
  ∑ i : Bool, ∑ j : Bool, physicalTagBlock G classOf i j M

@[simp]
theorem simultaneousTagLift_apply
    (classOf : X → C) (M : Matrix C C ℝ)
    (s t : TaggedCarrier G) :
    simultaneousTagLift G classOf M s t =
      M (classOf (tagClass G s).1) (classOf (tagClass G t).1) := by
  classical
  simp only [simultaneousTagLift, Matrix.sum_apply, physicalTagBlock_apply]
  cases hs : (tagClass G s).2 <;>
    cases ht : (tagClass G t).2 <;>
      simp

/-- The simultaneous lift is the inflation of the tag-independent quotient
matrix. -/
theorem simultaneousTagLift_eq_inflate
    (classOf : X → C) (M : Matrix C C ℝ) :
    simultaneousTagLift G classOf M =
      BlockQuotient.inflate (taggedClass G classOf)
        (fun left right ↦ M left.1 right.1) := by
  ext s t
  exact simultaneousTagLift_apply G classOf M s t

/-- Transpose commutes with every rectangular tag block, exchanging its
ordered tag pair. -/
theorem physicalTagBlock_transpose
    (classOf : X → C) (i j : Bool) (M : Matrix C C ℝ) :
    (physicalTagBlock G classOf i j M).transpose =
      physicalTagBlock G classOf j i M.transpose := by
  ext s t
  by_cases hsi : (tagClass G s).2 = j
  · by_cases htj : (tagClass G t).2 = i
    · simp [Matrix.transpose_apply, physicalTagBlock_apply, hsi, htj]
    · simp [Matrix.transpose_apply, physicalTagBlock_apply, hsi, htj]
  · by_cases htj : (tagClass G t).2 = i
    · simp [Matrix.transpose_apply, physicalTagBlock_apply, hsi, htj]
    · simp [Matrix.transpose_apply, physicalTagBlock_apply, hsi, htj]

/-- Hadamard products commute with a fixed rectangular tag block. -/
theorem physicalTagBlock_hadamard
    (classOf : X → C) (i j : Bool) (M N : Matrix C C ℝ) :
    (physicalTagBlock G classOf i j M).hadamard
        (physicalTagBlock G classOf i j N) =
      physicalTagBlock G classOf i j (M.hadamard N) := by
  ext s t
  by_cases h : (tagClass G s).2 = i ∧ (tagClass G t).2 = j
  · simp [Matrix.hadamard_apply, physicalTagBlock_apply, h]
  · simp [Matrix.hadamard_apply, physicalTagBlock_apply, h]

private theorem quotientTagBlock_mul
    (i j k : Bool) (M N : Matrix C C ℝ) :
    quotientTagBlock i j M * quotientTagBlock j k N =
      quotientTagBlock i k (M * N) := by
  classical
  ext left right
  rcases left with ⟨c, p⟩
  rcases right with ⟨d, q⟩
  by_cases hp : p = i
  · by_cases hq : q = k
    · subst p
      subst q
      simp only [Matrix.mul_apply, quotientTagBlock_apply, true_and, if_pos]
      rw [Fintype.sum_prod_type]
      simp only [quotientTagBlock]
      cases j <;> simp
    · simp [Matrix.mul_apply, quotientTagBlock, hp, hq]
  · simp [Matrix.mul_apply, quotientTagBlock, hp]

/-- **Exact normalized typed composition.**  The reciprocal fibre-size
diagonal cancels the physical multiplicity of the fixed middle tag, leaving
the literal old matrix product. -/
theorem physicalTagBlock_mul_normalized
    (hDegree : ∀ x, 5 ≤ G.degree x)
    (classOf : X → C) (hClass : Function.Surjective classOf)
    (i j k : Bool) (M N : Matrix C C ℝ) :
    physicalTagBlock G classOf i j M *
        BlockQuotient.normalizer (taggedClass G classOf) *
          physicalTagBlock G classOf j k N =
      physicalTagBlock G classOf i k (M * N) := by
  rw [show physicalTagBlock G classOf i j M =
      BiBlockQuotient.inflate (taggedClass G classOf)
        (taggedClass G classOf) (quotientTagBlock i j M) from rfl]
  rw [show physicalTagBlock G classOf j k N =
      BiBlockQuotient.inflate (taggedClass G classOf)
        (taggedClass G classOf) (quotientTagBlock j k N) from rfl]
  rw [inflate_mul_normalizer_mul_inflate
    (taggedClass G classOf) (taggedClass G classOf)
    (taggedClass_surjective G hDegree classOf hClass)
    (taggedClass G classOf) (quotientTagBlock i j M)
      (quotientTagBlock j k N)]
  rw [quotientTagBlock_mul]
  rfl

/-! ## Retagging any already embedded carrier -/

variable {A : Type*}

/-- Restrict the global tag carrier to tags whose root is an already
embedded physical carrier vertex.  The equality field is not a duplicate
choice: injectivity of `embed` makes the old carrier label unique. -/
def RetagCarrier (embed : A ↪ X) :=
  {p : A × TaggedCarrier G // (tagClass G p.2).1 = embed p.1}

/-- Forget a retagged carrier into the actual fourth line graph. -/
def retagForget (embed : A ↪ X) : RetagCarrier G embed → LineFourVertex G :=
  fun p ↦ forget G p.1.2

/-- Retagging remains physical: the restricted labelled carrier embeds into
the actual fourth line graph. -/
theorem retagForget_injective (embed : A ↪ X) :
    Function.Injective (retagForget G embed) := by
  intro p q hpq
  have htag : p.1.2 = q.1.2 := forget_injective G hpq
  have hroot : embed p.1.1 = embed q.1.1 := by
    rw [← p.2, ← q.2, htag]
  have hold : p.1.1 = q.1.1 := embed.injective hroot
  apply Subtype.ext
  exact Prod.ext hold htag

/-- The old carrier and one fresh tag bit form the exact new class grid. -/
def retagClass (embed : A ↪ X) : RetagCarrier G embed → A × Bool :=
  fun p ↦ (p.1.1, (tagClass G p.1.2).2)

/-- Every old physical carrier point receives both new tag bits. -/
theorem retagClass_surjective
    (hDegree : ∀ x, 5 ≤ G.degree x) (embed : A ↪ X) :
    Function.Surjective (retagClass G embed) := by
  rintro ⟨a, bit⟩
  obtain ⟨t, ht⟩ := FourStepTagGeometry.tagClass_surjective G hDegree (embed a, bit)
  refine ⟨⟨(a, t), by simp only [ht]⟩, ?_⟩
  simp only [retagClass, ht]

end ILGTower.Algebra.FourStepTagLift
