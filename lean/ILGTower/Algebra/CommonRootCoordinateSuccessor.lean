import ILGTower.Algebra.TupleBlockInflation

/-!
# A partial tuple successor with one common root-coordinate carrier

The old tuple classes need not cover all tuples.  A selected successor
history records one old physical representative and one representative of
the common root-coordinate carrier.  Its tuple is obtained by appending the
second endpoint's root label to the first endpoint's tuple.

Normalized composition inherits every old coordinate incidence through the
complete parent-class incidence.  Cancellation uses only the nonempty fibre
of the actual parent endpoint; it requires no surjectivity of the old tuple
map.  The fresh coordinate points to the same root carrier, so every new
coordinate cylinder uses one common root normalizer.

These are finite-matrix identities and a one-witness extension lemma.
Constructing the physical endpoint maps and shared coherent terms realizing
the incidences remains a separate geometric obligation.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CommonRootCoordinateSuccessor

open scoped BigOperators
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.TupleBlockInflation

universe u v w z

/-! ## Cancellation at a realized class -/

variable {A : Type u} {C : Type v} {P : Type w} {B : Type z}
variable [Fintype A] [Fintype C] [DecidableEq A] [DecidableEq C]

/-- The class of an actual representative is nonempty without any global
surjectivity hypothesis. -/
theorem fiberSize_at_representative_ne_zero (classOf : A → C) (a : A) :
    fiberSize classOf (classOf a) ≠ 0 := by
  letI : Nonempty (Fiber classOf (classOf a)) := ⟨⟨a, rfl⟩⟩
  exact Fintype.card_ne_zero

/-- Reciprocal class weights sum to one on the class of a given point. -/
theorem sum_reciprocal_at_representative (classOf : A → C) (a : A) :
    (∑ _x : Fiber classOf (classOf a),
      (fiberSize classOf (classOf a) : ℝ)⁻¹) = 1 := by
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact mul_inv_cancel₀
    (Nat.cast_ne_zero.mpr (fiberSize_at_representative_ne_zero classOf a))

/-- Complete incidence from a selected history to its parent class. -/
def parentClassIncidence (classOf : A → C) (parent : P → A) :
    Matrix P A ℝ :=
  fun p a ↦ if classOf (parent p) = classOf a then 1 else 0

/-- Normalization through a realized parent class copies any class-constant
row matrix.  The class map is arbitrary and may omit most classes. -/
theorem parentClassIncidence_mul_normalizer_mul
    (classOf : A → C) (parent : P → A) (M : Matrix A B ℝ)
    (hConstant : ∀ a a', classOf a = classOf a' → ∀ b, M a b = M a' b) :
    parentClassIncidence classOf parent * normalizer classOf * M =
      fun p b ↦ M (parent p) b := by
  ext p b
  have hLeft (a : A) :
      (parentClassIncidence classOf parent * normalizer classOf) p a =
        (if classOf (parent p) = classOf a then 1 else 0) *
          (fiberSize classOf (classOf a) : ℝ)⁻¹ := by
    simp [Matrix.mul_apply, parentClassIncidence, normalizer]
  rw [Matrix.mul_apply]
  simp_rw [hLeft]
  rw [← Fintype.sum_fiberwise classOf]
  rw [Finset.sum_eq_single (classOf (parent p))]
  · have hRow (a : Fiber classOf (classOf (parent p))) :
        M a.1 b = M (parent p) b :=
      hConstant a.1 (parent p) a.2 b
    calc
      _ = ∑ _a : Fiber classOf (classOf (parent p)),
          (fiberSize classOf (classOf (parent p)) : ℝ)⁻¹ * M (parent p) b := by
        apply Finset.sum_congr rfl
        intro a _ha
        rw [a.2, if_pos rfl, one_mul, hRow a]
      _ = M (parent p) b := by
        rw [← Finset.sum_mul, sum_reciprocal_at_representative, one_mul]
  · intro c _hc hne
    apply Finset.sum_eq_zero
    intro a _ha
    rw [a.2, if_neg (Ne.symm hne), zero_mul, zero_mul]
  · simp

/-! ## A partial successor and its common-coordinate incidences -/

variable {V : Type*} {m : Nat}
variable [Fintype V] [DecidableEq V]
variable [Fintype B] [DecidableEq B]
variable [Fintype P] [DecidableEq P]

/-- The tuple of one selected successor history.  No Cartesian-product
cover or tuple-class surjectivity is required. -/
def successorTupleClass
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) : P → Fin (m + 1) → V :=
  fun p ↦ Fin.snoc (tupleClass (endpointLeft p))
    (rootClass (endpointRight p))

@[simp]
theorem successorTupleClass_castSucc
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) (p : P) (i : Fin m) :
    successorTupleClass tupleClass rootClass endpointLeft endpointRight p i.castSucc =
      tupleClass (endpointLeft p) i := by
  exact Fin.snoc_castSucc _ _ _

@[simp]
theorem successorTupleClass_last
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) (p : P) :
    successorTupleClass tupleClass rootClass endpointLeft endpointRight p (Fin.last m) =
      rootClass (endpointRight p) := by
  exact Fin.snoc_last _ _

/-- Every inherited coordinate is computed by a normalized product through
the old tuple-class fibres.  Even an extremely partial old tuple map suffices. -/
theorem inheritedCoordinateIncidence_eq
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) (i : Fin m) :
    parentClassIncidence tupleClass endpointLeft * normalizer tupleClass *
        coordinateIncidenceLift tupleClass rootClass i =
      coordinateIncidenceLift
        (successorTupleClass tupleClass rootClass endpointLeft endpointRight)
        rootClass i.castSucc := by
  rw [parentClassIncidence_mul_normalizer_mul]
  · ext p b
    simp only [coordinateIncidenceLift, BiBlockQuotient.inflate_apply,
      coordinateIncidence_apply, successorTupleClass_castSucc]
  · intro a a' h b
    simp only [coordinateIncidenceLift, BiBlockQuotient.inflate_apply,
      coordinateIncidence_apply, h]

/-- The newly appended coordinate uses the existing common root carrier. -/
theorem freshCoordinateIncidence_eq
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) :
    parentClassIncidence rootClass endpointRight =
      coordinateIncidenceLift
        (successorTupleClass tupleClass rootClass endpointLeft endpointRight)
        rootClass (Fin.last m) := by
  ext p b
  simp only [parentClassIncidence, coordinateIncidenceLift,
    BiBlockQuotient.inflate_apply, coordinateIncidence_apply,
    successorTupleClass_last]

/-- The recursively constructed incidences: inherit the old coordinates and
append the fresh incidence, always with columns indexed by the same `B`. -/
def successorCoordinateIncidence
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) :
    Fin (m + 1) → Matrix P B ℝ :=
  Fin.snoc (fun i ↦ parentClassIncidence tupleClass endpointLeft *
    normalizer tupleClass * coordinateIncidenceLift tupleClass rootClass i)
    (parentClassIncidence rootClass endpointRight)

/-- All successor incidence matrices have their advertised coordinate entries. -/
theorem successorCoordinateIncidence_eq
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B) (i : Fin (m + 1)) :
    successorCoordinateIncidence tupleClass rootClass endpointLeft endpointRight i =
      coordinateIncidenceLift
        (successorTupleClass tupleClass rootClass endpointLeft endpointRight)
        rootClass i := by
  refine Fin.lastCases ?_ (fun j ↦ ?_) i
  · simpa only [successorCoordinateIncidence, Fin.snoc_last] using
      freshCoordinateIncidence_eq tupleClass rootClass endpointLeft endpointRight
  · simpa only [successorCoordinateIncidence, Fin.snoc_castSucc] using
      inheritedCoordinateIncidence_eq tupleClass rootClass endpointLeft endpointRight j

/-- A single common root normalizer computes every successor equality or
adjacency cylinder, or any other lifted root-matrix entry. -/
theorem successorCoordinateCylinder_apply
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (hRoot : Function.Surjective rootClass)
    (endpointLeft : P → A) (endpointRight : P → B)
    (i j : Fin (m + 1)) (M : Matrix V V ℝ) (p q : P) :
    (successorCoordinateIncidence tupleClass rootClass endpointLeft endpointRight i *
        normalizer rootClass * rootMatrixLift rootClass M * normalizer rootClass *
          (successorCoordinateIncidence tupleClass rootClass
            endpointLeft endpointRight j).transpose) p q =
      M (successorTupleClass tupleClass rootClass endpointLeft endpointRight p i)
        (successorTupleClass tupleClass rootClass endpointLeft endpointRight q j) := by
  rw [successorCoordinateIncidence_eq, successorCoordinateIncidence_eq]
  exact coordinateCylinder_apply _ rootClass hRoot i j M p q

/-! ## Only the chosen source extension needs a witness -/

/-- One covered physical endpoint pair extends one prescribed old tuple.
No other tuple or endpoint pair has to be represented. -/
theorem exists_successor_representative
    (tupleClass : A → Fin m → V) (rootClass : B → V)
    (endpointLeft : P → A) (endpointRight : P → B)
    (tuple : Fin (m + 1) → V) (a : A) (b : B)
    (hOld : tupleClass a = Fin.init tuple)
    (hFresh : rootClass b = tuple (Fin.last m))
    (hCovered : ∃ p, endpointLeft p = a ∧ endpointRight p = b) :
    ∃ p, successorTupleClass tupleClass rootClass endpointLeft endpointRight p = tuple := by
  obtain ⟨p, hpLeft, hpRight⟩ := hCovered
  refine ⟨p, ?_⟩
  simp only [successorTupleClass, hpLeft, hpRight, hOld, hFresh,
    Fin.snoc_init_self]

end ILGTower.Algebra.CommonRootCoordinateSuccessor
