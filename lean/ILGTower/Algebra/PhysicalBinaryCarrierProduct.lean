import ILGTower.Algebra.BinaryTupleCarrier
import ILGTower.Graph.IteratedLineGraph

/-!
# The matrix kernel of a physical binary carrier product

This file formalizes the load-bearing finite-matrix part of equations
(26)--(30) in the paper.  The carrier is not a Cartesian product: it is a
literal subtype of the vertex set of one actual iterated line graph.  A
surjective `fineClass` records the ordered endpoint pair represented by each
selected history.  The coarser product class is obtained only by composing
the two endpoint-class maps.

On this physical carrier we prove:

* the ordered sum of all colour blocks, including same-colour blocks, is
  exactly the product parabolic;
* every product class is nonempty, including repeated labels;
* the two complete coordinate incidences have the advertised block values;
* normalization by every individual fine endpoint-pair fibre gives the
  exact product of the two endpoint-class sizes, with no regularity
  hypothesis on the fine fibres.

The remaining geometric boundary is explicit: a later module must construct
the selected physical histories and prove `fineClass` surjective from the
typed endpoint-cover machinery, and then prove coherent-term provenance of
the matrices defined here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalBinaryCarrierProduct

open scoped BigOperators
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.BinaryTupleCarrier
open ILGTower.Algebra.BlockQuotient

universe u v w z

variable (G : FiniteSimpleGraph.{u}) (r : Nat)

/-- A selected carrier is literally a subtype of the vertices of `L^r(G)`.
No abstract product carrier is introduced. -/
abbrev PhysicalCarrier
    (Selected : (G.iteratedLineGraph r).Vertex → Prop) :=
  {h : (G.iteratedLineGraph r).Vertex // Selected h}

noncomputable instance physicalCarrierFintype
    (Selected : (G.iteratedLineGraph r).Vertex → Prop) :
    Fintype (PhysicalCarrier G r Selected) :=
  Fintype.ofFinite _

noncomputable instance physicalCarrierDecidableEq
    (Selected : (G.iteratedLineGraph r).Vertex → Prop) :
    DecidableEq (PhysicalCarrier G r Selected) :=
  Classical.decEq _

/-- The tautological embedding witnesses that the construction remains on
the actual later-line carrier. -/
def physicalEmbedding
    (Selected : (G.iteratedLineGraph r).Vertex → Prop) :
    PhysicalCarrier G r Selected ↪ (G.iteratedLineGraph r).Vertex :=
  Function.Embedding.subtype _

variable {L : Type v} {R : Type w} {C D : Type z}
variable [Fintype L] [Fintype R] [Fintype C] [Fintype D]
variable [DecidableEq L] [DecidableEq R] [DecidableEq C] [DecidableEq D]

variable {Selected : (G.iteratedLineGraph r).Vertex → Prop}

/-- Coarse product label of a physical fine carrier history. -/
def productClass
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    PhysicalCarrier G r Selected → C × D :=
  fun h ↦ binaryClass leftClass rightClass (fineClass h)

@[simp]
theorem productClass_apply
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h : PhysicalCarrier G r Selected) :
    productClass G r fineClass leftClass rightClass h =
      (leftClass (fineClass h).1, rightClass (fineClass h).2) :=
  rfl

/-- Fine endpoint-pair parabolic.  Its classes may have arbitrary sizes. -/
def fineParabolic
    (fineClass : PhysicalCarrier G r Selected → L × R) :
    Matrix (PhysicalCarrier G r Selected)
      (PhysicalCarrier G r Selected) ℝ :=
  inflate fineClass 1

/-- Product parabolic on the coarse ordered pair of endpoint classes. -/
def productParabolic
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (PhysicalCarrier G r Selected)
      (PhysicalCarrier G r Selected) ℝ :=
  inflate (productClass G r fineClass leftClass rightClass) 1

@[simp]
theorem productParabolic_apply
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h k : PhysicalCarrier G r Selected) :
    productParabolic G r fineClass leftClass rightClass h k =
      if productClass G r fineClass leftClass rightClass h =
          productClass G r fineClass leftClass rightClass k
      then 1 else 0 := by
  exact inflate_one_apply
    (productClass G r fineClass leftClass rightClass) h k

/-- The product class map is onto whenever the physical fine cover and the
two input class maps are onto. -/
theorem productClass_surjective
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (hFine : Function.Surjective fineClass)
    (hLeft : Function.Surjective leftClass)
    (hRight : Function.Surjective rightClass) :
    Function.Surjective
      (productClass G r fineClass leftClass rightClass) := by
  intro cd
  obtain ⟨lr, hlr⟩ :=
    binaryClass_surjective hLeft hRight cd
  obtain ⟨h, rfl⟩ := hFine lr
  exact ⟨h, hlr⟩

/-- Every ordered product class has a physical representative. -/
theorem productClass_nonempty
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (hFine : Function.Surjective fineClass)
    (hLeft : Function.Surjective leftClass)
    (hRight : Function.Surjective rightClass) (c : C) (d : D) :
    Nonempty
      (Fiber (productClass G r fineClass leftClass rightClass) (c, d)) := by
  obtain ⟨h, hh⟩ :=
    productClass_surjective G r fineClass leftClass rightClass
      hFine hLeft hRight (c, d)
  exact ⟨⟨h, hh⟩⟩

/-! ## Colour fusion: equation (26) -/

variable {I : Type*} [Fintype I] [DecidableEq I]

/-- One ordered colour rectangle, restricted to the product parabolic. -/
def colourBlock
    (colour : PhysicalCarrier G r Selected → I) (i j : I)
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (PhysicalCarrier G r Selected)
      (PhysicalCarrier G r Selected) ℝ :=
  fun h k ↦
    if colour h = i ∧ colour k = j then
      productParabolic G r fineClass leftClass rightClass h k
    else 0

/-- Ordered sum of every colour rectangle.  In particular, `i = j` is not
omitted. -/
def fusedProductParabolic
    (colour : PhysicalCarrier G r Selected → I)
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (PhysicalCarrier G r Selected)
      (PhysicalCarrier G r Selected) ℝ :=
  ∑ i : I, ∑ j : I,
    colourBlock G r colour i j fineClass leftClass rightClass

/-- **Physical product-parabolic fusion (paper (26)).**  Support-disjoint
colour blocks fuse to the literal coarse product equivalence. -/
theorem fusedProductParabolic_eq
    (colour : PhysicalCarrier G r Selected → I)
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    fusedProductParabolic G r colour fineClass leftClass rightClass =
      productParabolic G r fineClass leftClass rightClass := by
  classical
  ext h k
  simp only [fusedProductParabolic, Matrix.sum_apply, colourBlock]
  let q : ℝ :=
    productParabolic G r fineClass leftClass rightClass h k
  change (∑ i : I, ∑ j : I,
    if colour h = i ∧ colour k = j then q else 0) = q
  simp only [ite_and]
  calc
    (∑ i : I, ∑ j : I,
        if colour h = i then if colour k = j then q else 0 else 0) =
        ∑ i : I, if colour h = i then q else 0 := by
      apply Finset.sum_congr rfl
      intro i _hi
      by_cases hi : colour h = i
      · simpa only [hi, if_pos] using
          (Fintype.sum_ite_eq (colour k) (fun _ : I ↦ q))
      · simp [hi]
    _ = q := Fintype.sum_ite_eq (colour h) (fun _ : I ↦ q)

/-! ## Complete coordinate incidences: equations (29)--(30) -/

/-- Quotient-level incidence from a product class to its left class. -/
def leftQuotientIncidence : Matrix (C × D) C ℝ :=
  fun cd c ↦ if cd.1 = c then 1 else 0

/-- Quotient-level incidence from a product class to its right class. -/
def rightQuotientIncidence : Matrix (C × D) D ℝ :=
  fun cd d ↦ if cd.2 = d then 1 else 0

/-- Complete physical incidence to the left endpoint sort. -/
def leftCoordinateIncidence
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (PhysicalCarrier G r Selected) L ℝ :=
  BiBlockQuotient.inflate
    (productClass G r fineClass leftClass rightClass) leftClass
      leftQuotientIncidence

/-- Complete physical incidence to the right endpoint sort. -/
def rightCoordinateIncidence
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (PhysicalCarrier G r Selected) R ℝ :=
  BiBlockQuotient.inflate
    (productClass G r fineClass leftClass rightClass) rightClass
      rightQuotientIncidence

@[simp]
theorem leftCoordinateIncidence_apply
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h : PhysicalCarrier G r Selected) (x : L) :
    leftCoordinateIncidence G r fineClass leftClass rightClass h x =
      if leftClass (fineClass h).1 = leftClass x then 1 else 0 := by
  rfl

@[simp]
theorem rightCoordinateIncidence_apply
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h : PhysicalCarrier G r Selected) (y : R) :
    rightCoordinateIncidence G r fineClass leftClass rightClass h y =
      if rightClass (fineClass h).2 = rightClass y then 1 else 0 := by
  rfl

/-- Block form of the left incidence in paper (30). -/
theorem leftCoordinateIncidence_of_productClass
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h : PhysicalCarrier G r Selected) (x : L) (c : C) (d : D)
    (hh : productClass G r fineClass leftClass rightClass h = (c, d)) :
    leftCoordinateIncidence G r fineClass leftClass rightClass h x =
      if c = leftClass x then 1 else 0 := by
  have hc : leftClass (fineClass h).1 = c := by
    simpa only [productClass_apply] using congrArg Prod.fst hh
  rw [leftCoordinateIncidence_apply, hc]

/-- Block form of the right incidence in paper (30). -/
theorem rightCoordinateIncidence_of_productClass
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (h : PhysicalCarrier G r Selected) (y : R) (c : C) (d : D)
    (hh : productClass G r fineClass leftClass rightClass h = (c, d)) :
    rightCoordinateIncidence G r fineClass leftClass rightClass h y =
      if d = rightClass y then 1 else 0 := by
  have hd : rightClass (fineClass h).2 = d := by
    simpa only [productClass_apply] using congrArg Prod.snd hh
  rw [rightCoordinateIncidence_apply, hd]

/-! ## Fine-class normalization: equations (27)--(28) -/

/-- A product fibre is canonically the product of the two input fibres. -/
def binaryFiberEquiv
    (leftClass : L → C) (rightClass : R → D) (c : C) (d : D) :
    Fiber (binaryClass leftClass rightClass) (c, d) ≃
      Fiber leftClass c × Fiber rightClass d where
  toFun p :=
    (⟨p.1.1, congrArg Prod.fst p.2⟩,
      ⟨p.1.2, congrArg Prod.snd p.2⟩)
  invFun p :=
    ⟨(p.1.1, p.2.1), Prod.ext p.1.2 p.2.2⟩
  left_inv p := by
    apply Subtype.ext
    rfl
  right_inv p := by
    apply Prod.ext <;> apply Subtype.ext <;> rfl

/-- Exact number of endpoint pairs in one product class. -/
theorem fiberSize_binaryClass
    (leftClass : L → C) (rightClass : R → D) (c : C) (d : D) :
    fiberSize (binaryClass leftClass rightClass) (c, d) =
      fiberSize leftClass c * fiberSize rightClass d := by
  unfold fiberSize
  rw [Fintype.card_congr (binaryFiberEquiv leftClass rightClass c d),
    Fintype.card_prod]

/-- Diagonal quotient matrix recording the number of fine endpoint-pair
classes in a coarse product class. -/
def productFineMultiplicity
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (C × D) (C × D) ℝ :=
  Matrix.diagonal fun cd ↦
    (fiberSize leftClass cd.1 : ℝ) *
      (fiberSize rightClass cd.2 : ℝ)

/-- Squaring an equivalence parabolic counts its class size on every block. -/
private theorem equivalenceParabolic_square
    {X A : Type*} [Fintype X] [Fintype A]
    [DecidableEq X] [DecidableEq A]
    (classOf : X → A) :
    inflate classOf (1 : Matrix A A ℝ) * inflate classOf 1 =
      inflate classOf
        (Matrix.diagonal fun a ↦ (fiberSize classOf a : ℝ)) := by
  classical
  ext x y
  rw [Matrix.mul_apply]
  simp only [inflate_one_apply]
  by_cases hxy : classOf x = classOf y
  · rw [inflate_apply, Matrix.diagonal_apply, if_pos hxy]
    rw [← hxy]
    calc
      (∑ z : X,
          (if classOf x = classOf z then 1 else 0) *
            (if classOf z = classOf x then 1 else 0)) =
          ∑ z : X, if classOf z = classOf x then 1 else 0 := by
            apply Finset.sum_congr rfl
            intro z _hz
            by_cases hxz : classOf x = classOf z
            · simp [hxz]
            · have hzx : classOf z ≠ classOf x := Ne.symm hxz
              simp [hxz, hzx]
      _ = (fiberSize classOf (classOf x) : ℝ) := by
        rw [fiberSize, Fintype.card_subtype]
        exact
          (Finset.natCast_card_filter (R := ℝ)
            (fun z : X ↦ classOf z = classOf x) Finset.univ).symm
  · rw [inflate_apply, Matrix.diagonal_apply, if_neg hxy]
    apply Finset.sum_eq_zero
    intro z _hz
    by_cases hxz : classOf x = classOf z
    · have hzy : classOf z ≠ classOf y := fun h ↦ hxy (hxz.trans h)
      simp [hxz, hzy]
    · simp [hxz]

/-- Endpoint-pair parabolic before physical fine-fibre inflation. -/
def endpointProductParabolic
    (leftClass : L → C) (rightClass : R → D) :
    Matrix (L × R) (L × R) ℝ :=
  inflate (binaryClass leftClass rightClass) 1

/-- Its square counts exactly `|A_c| |B_d|` on the corresponding block. -/
theorem endpointProductParabolic_square
    (leftClass : L → C) (rightClass : R → D) :
    endpointProductParabolic leftClass rightClass *
        endpointProductParabolic leftClass rightClass =
      inflate (binaryClass leftClass rightClass)
        (productFineMultiplicity leftClass rightClass) := by
  rw [endpointProductParabolic,
    equivalenceParabolic_square (binaryClass leftClass rightClass)]
  congr 1
  ext cd ef
  by_cases h : cd = ef
  · subst ef
    rcases cd with ⟨c, d⟩
    simp only [Matrix.diagonal_apply, productFineMultiplicity]
    rw [fiberSize_binaryClass, Nat.cast_mul]
  · simp [productFineMultiplicity, h]

/-- The physical product parabolic is the fine-fibre inflation of the
endpoint-pair product parabolic. -/
theorem productParabolic_eq_fineInflate
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D) :
    productParabolic G r fineClass leftClass rightClass =
      inflate fineClass (endpointProductParabolic leftClass rightClass) := by
  rfl

/-- **Fine-class normalization identity (paper (27)--(28)).**  Each
individual endpoint-pair fibre contributes total normalized mass one.
Consequently a coarse product block has value exactly the product of the two
input class sizes, even when the physical fine fibres have irregular sizes. -/
theorem productParabolic_mul_fineNormalizer_mul_productParabolic
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → C) (rightClass : R → D)
    (hFine : Function.Surjective fineClass) :
    productParabolic G r fineClass leftClass rightClass *
        normalizer fineClass *
          productParabolic G r fineClass leftClass rightClass =
      inflate (productClass G r fineClass leftClass rightClass)
        (productFineMultiplicity leftClass rightClass) := by
  rw [productParabolic_eq_fineInflate]
  rw [← inflate_mul_normalized fineClass hFine]
  rw [endpointProductParabolic_square]
  rfl

/-! ## Repeated coordinates -/

variable {V : Type z} [Fintype V] [DecidableEq V]

/-- Diagonal selector of product classes with the same left and right label. -/
def repeatedClassSelector
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → V) (rightClass : R → V) :
    Matrix (PhysicalCarrier G r Selected)
      (PhysicalCarrier G r Selected) ℝ :=
  predicateMatrix fun h k ↦
    h = k ∧
      (productClass G r fineClass leftClass rightClass h).1 =
        (productClass G r fineClass leftClass rightClass h).2

@[simp]
theorem repeatedClassSelector_apply
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → V) (rightClass : R → V)
    (h k : PhysicalCarrier G r Selected) :
    repeatedClassSelector G r fineClass leftClass rightClass h k =
      if h = k ∧ leftClass (fineClass h).1 = rightClass (fineClass h).2
      then 1 else 0 := by
  simp [repeatedClassSelector, predicateMatrix, productClass, binaryClass]

/-- Repeated labels are genuine nonempty physical product classes; no
disequality assumption on the two coordinates occurs. -/
theorem repeatedProductClass_nonempty
    (fineClass : PhysicalCarrier G r Selected → L × R)
    (leftClass : L → V) (rightClass : R → V)
    (hFine : Function.Surjective fineClass)
    (hLeft : Function.Surjective leftClass)
    (hRight : Function.Surjective rightClass) (v : V) :
    Nonempty
      (Fiber (productClass G r fineClass leftClass rightClass) (v, v)) :=
  productClass_nonempty G r fineClass leftClass rightClass
    hFine hLeft hRight v v

end ILGTower.Algebra.PhysicalBinaryCarrierProduct
