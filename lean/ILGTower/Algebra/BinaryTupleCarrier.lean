import ILGTower.Algebra.FourStepTagLift
import ILGTower.Algebra.TupleBlockInflation

/-!
# Surjective binary products and tuple classes

This module closes the set-theoretic and normalized-matrix part of the
binary carrier recursion.  Surjective class maps are closed under binary
product and under `Fin.snoc`, including repeated class labels.  Iteration
therefore gives a surjective class map onto every ordered tuple power.

Instantiating the root carrier with the actual four-line tag carrier from
`FourStepTagGeometry` gives an unconditional finite carrier for every tuple
class and exact equality/adjacency cylinder evaluations.  This carrier is a
Cartesian product of individually physical tag carriers; the module does
not claim that the Cartesian product itself embeds into one line-tower
level.  Realizing that binary product as one coherent parabolic is the next
geodesic-carrier lemma required by the paper compiler.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.BinaryTupleCarrier

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.TupleBlockInflation
open ILGTower.FourStepTagGeometry

universe u v w

/-! ## Binary class products -/

variable {A : Type u} {B : Type v}
variable {C D : Type w}

/-- Product of two physical carriers, with the product class map. -/
def binaryClass (leftClass : A → C) (rightClass : B → D) :
    A × B → C × D :=
  Prod.map leftClass rightClass

@[simp]
theorem binaryClass_apply (leftClass : A → C) (rightClass : B → D)
    (a : A) (b : B) :
    binaryClass leftClass rightClass (a, b) =
      (leftClass a, rightClass b) :=
  rfl

/-- Every ordered pair class is nonempty, including pairs with equal labels
when `C = D`. -/
theorem binaryClass_surjective
    {leftClass : A → C} {rightClass : B → D}
    (hLeft : Function.Surjective leftClass)
    (hRight : Function.Surjective rightClass) :
    Function.Surjective (binaryClass leftClass rightClass) :=
  hLeft.prodMap hRight

variable [DecidableEq A] [DecidableEq B]

/-- Complete incidence from a product point to its left factor point. -/
def leftFactorIncidence : Matrix (A × B) A ℝ :=
  fun p a ↦ if p.1 = a then 1 else 0

/-- Complete incidence from a product point to its right factor point. -/
def rightFactorIncidence : Matrix (A × B) B ℝ :=
  fun p b ↦ if p.2 = b then 1 else 0

@[simp]
theorem leftFactorIncidence_apply (p : A × B) (a : A) :
    leftFactorIncidence p a = if p.1 = a then 1 else 0 :=
  rfl

@[simp]
theorem rightFactorIncidence_apply (p : A × B) (b : B) :
    rightFactorIncidence p b = if p.2 = b then 1 else 0 :=
  rfl

/-- The two factor incidences jointly distinguish every ordered product
point. -/
theorem eq_iff_factorIncidences_agree (p q : A × B) :
    p = q ↔
      (∀ a, leftFactorIncidence p a = leftFactorIncidence q a) ∧
      (∀ b, rightFactorIncidence p b = rightFactorIncidence q b) := by
  constructor
  · rintro rfl
    exact ⟨fun _ ↦ rfl, fun _ ↦ rfl⟩
  · rintro ⟨hLeft, hRight⟩
    apply Prod.ext
    · by_contra hne
      have h := hLeft p.1
      simp only [leftFactorIncidence_apply] at h
      by_cases hqp : q.1 = p.1
      · exact hne hqp.symm
      · simp [hqp] at h
    · by_contra hne
      have h := hRight p.2
      simp only [rightFactorIncidence_apply] at h
      by_cases hqp : q.2 = p.2
      · exact hne hqp.symm
      · simp [hqp] at h

/-! ## Successor tuple products -/

variable {V : Type w} {k : Nat}

/-- Append one fresh root coordinate to an old tuple class. -/
def successorTupleClass
    (oldClass : A → TupleCarrier k V) (rootClass : B → V) :
    A × B → TupleCarrier (k + 1) V :=
  fun p ↦ Fin.snoc (oldClass p.1) (rootClass p.2)

@[simp]
theorem successorTupleClass_castSucc
    (oldClass : A → TupleCarrier k V) (rootClass : B → V)
    (a : A) (b : B) (i : Fin k) :
    successorTupleClass oldClass rootClass (a, b) i.castSucc =
      oldClass a i := by
  exact Fin.snoc_castSucc _ _ _

@[simp]
theorem successorTupleClass_last
    (oldClass : A → TupleCarrier k V) (rootClass : B → V)
    (a : A) (b : B) :
    successorTupleClass oldClass rootClass (a, b) (Fin.last k) =
      rootClass b := by
  exact Fin.snoc_last _ _

/-- Surjectivity is preserved by the successor product.  No disequality of
coordinates is used, so repeated tuple entries are included. -/
theorem successorTupleClass_surjective
    {oldClass : A → TupleCarrier k V} {rootClass : B → V}
    (hOld : Function.Surjective oldClass)
    (hRoot : Function.Surjective rootClass) :
    Function.Surjective (successorTupleClass oldClass rootClass) := by
  intro tuple
  obtain ⟨a, ha⟩ := hOld (Fin.init tuple)
  obtain ⟨b, hb⟩ := hRoot (tuple (Fin.last k))
  refine ⟨(a, b), ?_⟩
  unfold successorTupleClass
  rw [ha, hb, Fin.snoc_init_self]

/-! ## All finite tuple powers -/

/-- Coordinatewise class map from a power of one physical root carrier. -/
def tupleClassOf (rootClass : A → V) (m : Nat) :
    (Fin m → A) → TupleCarrier m V :=
  fun tuple i ↦ rootClass (tuple i)

@[simp]
theorem tupleClassOf_apply (rootClass : A → V) (m : Nat)
    (tuple : Fin m → A) (i : Fin m) :
    tupleClassOf rootClass m tuple i = rootClass (tuple i) :=
  rfl

/-- A surjective root carrier gives a nonempty physical class for every
ordered tuple, at every arity including zero. -/
theorem tupleClassOf_surjective
    {rootClass : A → V} (hRoot : Function.Surjective rootClass) (m : Nat) :
    Function.Surjective (tupleClassOf rootClass m) := by
  exact Function.Surjective.piMap (fun _ ↦ hRoot)

/-- The direct coordinatewise construction obeys the binary successor
recurrence exactly. -/
theorem tupleClassOf_snoc
    (rootClass : A → V) (m : Nat) (old : Fin m → A) (fresh : A) :
    tupleClassOf rootClass (m + 1) (Fin.snoc old fresh) =
      Fin.snoc (tupleClassOf rootClass m old) (rootClass fresh) := by
  funext i
  refine Fin.lastCases ?_ (fun j ↦ ?_) i
  · simp [tupleClassOf]
  · simp [tupleClassOf]

/-! ## Tuple cylinders on the actual one-round tag root carrier -/

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

/-- Forget the tag bit and retain the root vertex represented by a physical
four-line tag. -/
def tagRootClass : TaggedCarrier G → X :=
  fun t ↦ (tagClass G t).1

/-- Both tags over every root make the root projection surjective. -/
theorem tagRootClass_surjective
    (hDegree : ∀ x, 5 ≤ G.degree x) :
    Function.Surjective (tagRootClass G) := by
  intro x
  obtain ⟨t, ht⟩ := FourStepTagGeometry.tagClass_surjective G hDegree (x, false)
  exact ⟨t, congrArg Prod.fst ht⟩

/-- Cartesian tuple carrier built from actual four-line tag vertices. -/
abbrev TaggedTupleCarrier (m : Nat) := Fin m → TaggedCarrier G

/-- Its root tuple class map. -/
def taggedTupleClass (m : Nat) :
    TaggedTupleCarrier G m → TupleCarrier m X :=
  tupleClassOf (tagRootClass G) m

/-- Every root tuple has a tagged representative tuple. -/
theorem taggedTupleClass_surjective
    (hDegree : ∀ x, 5 ≤ G.degree x) (m : Nat) :
    Function.Surjective (taggedTupleClass G m) :=
  tupleClassOf_surjective (tagRootClass_surjective G hDegree) m

/-- Equality cylinder on the constructed tuple carrier. -/
def taggedEqualityCylinder (m : Nat) (i j : Fin m) :
    Matrix (TaggedTupleCarrier G m) (TaggedTupleCarrier G m) ℝ :=
  coordinateCylinder (taggedTupleClass G m) (tagRootClass G) i j 1

/-- Adjacency cylinder on the constructed tuple carrier. -/
def taggedAdjacencyCylinder (m : Nat) (i j : Fin m) :
    Matrix (TaggedTupleCarrier G m) (TaggedTupleCarrier G m) ℝ :=
  coordinateCylinder (taggedTupleClass G m) (tagRootClass G) i j
    (predicateMatrix G.Adj)

/-- Exact equality-cylinder semantics. -/
theorem taggedEqualityCylinder_apply
    (hDegree : ∀ x, 5 ≤ G.degree x) (m : Nat) (i j : Fin m)
    (left right : TaggedTupleCarrier G m) :
    taggedEqualityCylinder G m i j left right =
      if tagRootClass G (left i) = tagRootClass G (right j) then 1 else 0 := by
  rw [taggedEqualityCylinder,
    coordinateCylinder_apply (taggedTupleClass G m) (tagRootClass G)
      (tagRootClass_surjective G hDegree)]
  rfl

/-- Exact graph-adjacency-cylinder semantics. -/
theorem taggedAdjacencyCylinder_apply
    (hDegree : ∀ x, 5 ≤ G.degree x) (m : Nat) (i j : Fin m)
    (left right : TaggedTupleCarrier G m) :
    taggedAdjacencyCylinder G m i j left right =
      if G.Adj (tagRootClass G (left i)) (tagRootClass G (right j))
      then 1 else 0 := by
  rw [taggedAdjacencyCylinder,
    coordinateCylinder_apply (taggedTupleClass G m) (tagRootClass G)
      (tagRootClass_surjective G hDegree)]
  simp [predicateMatrix, taggedTupleClass, tupleClassOf]

end ILGTower.Algebra.BinaryTupleCarrier
