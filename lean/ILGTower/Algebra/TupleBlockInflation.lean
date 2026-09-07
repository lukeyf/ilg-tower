import ILGTower.Algebra.BiBlockNormalizedProduct

/-!
# Finite tuple-block inflation and coordinate cylinders

This module checks the core finite matrix identities surrounding the final
tuple-frame stage of the tower argument (paper equations (37)--(42)) in an
abstract setting.  An ambient carrier `X` is mapped to tuple classes
`Fin m → V`, and an auxiliary coordinate carrier `Y` is mapped surjectively
to root vertices.

The normalized rectangular products construct coordinate cylinders, their
entries are the expected coordinate evaluations, finite Hadamard products of
the diagonal cylinders inflate literal tensor-entry products, and the
same-tuple parabolic together with coordinate-equality cylinders cuts out the
constant tuples.  Finally, reciprocal tuple class sizes give exact quotient
multiplication.

Nothing here constructs either class map from an iterated line graph, defines
the coherent-algebra subspace `Q_m` of equation (41), proves that the displayed
ambient matrices lie in a transported coherent algebra, or identifies frames
on two graphs.  Those are separate compiler obligations.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.TupleBlockInflation

open scoped BigOperators

local instance tupleBlockPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The literal carrier of ordered `m`-tuples. -/
abbrev TupleCarrier (m : Nat) (V : Type*) := Fin m → V

variable {m : Nat}
variable {V X Y : Type*}
variable [Fintype V] [DecidableEq V]
variable [Fintype X] [DecidableEq X]
variable [Fintype Y] [DecidableEq Y]

/-! ## Quotient-level coordinate incidence -/

/-- Incidence between a tuple and the value in its `i`-th coordinate. -/
def coordinateIncidence (i : Fin m) :
    Matrix (TupleCarrier m V) V ℝ :=
  fun tuple v ↦ if tuple i = v then 1 else 0

@[simp]
theorem coordinateIncidence_apply (i : Fin m)
    (tuple : TupleCarrier m V) (v : V) :
    coordinateIncidence i tuple v = if tuple i = v then 1 else 0 :=
  rfl

/-- Sandwiching a root matrix between two coordinate incidences reads the
specified pair of tuple coordinates. -/
theorem coordinateIncidence_mul_transpose_apply
    (i j : Fin m) (M : Matrix V V ℝ)
    (left right : TupleCarrier m V) :
    (coordinateIncidence (V := V) i * M *
      (coordinateIncidence (V := V) j).transpose)
        left right = M (left i) (right j) := by
  simp [Matrix.mul_apply, coordinateIncidence]

/-! ## Ambient coordinate cylinders -/

/-- The ambient lift of the `i`-th tuple-coordinate incidence. -/
def coordinateIncidenceLift
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (i : Fin m) : Matrix X Y ℝ :=
  BiBlockQuotient.inflate tupleClass rootClass (coordinateIncidence i)

/-- The ambient two-sided block lift of a root matrix. -/
def rootMatrixLift (rootClass : Y → V) (M : Matrix V V ℝ) :
    Matrix Y Y ℝ :=
  BiBlockQuotient.inflate rootClass rootClass M

/-- Normalized coordinate cylinder, in the form
`J_i D_i Mhat D_j J_jᵀ` from paper equation (37). -/
def coordinateCylinder
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (i j : Fin m) (M : Matrix V V ℝ) : Matrix X X ℝ :=
  coordinateIncidenceLift tupleClass rootClass i *
    BlockQuotient.normalizer rootClass *
    rootMatrixLift rootClass M * BlockQuotient.normalizer rootClass *
      (coordinateIncidenceLift tupleClass rootClass j).transpose

/-- The normalized ambient construction is exactly the tuple-block inflation
of its quotient-level incidence sandwich. -/
theorem coordinateCylinder_eq_inflate
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (hRoot : Function.Surjective rootClass)
    (i j : Fin m) (M : Matrix V V ℝ) :
    coordinateCylinder tupleClass rootClass i j M =
      BlockQuotient.inflate tupleClass
        (coordinateIncidence (V := V) i * M *
          (coordinateIncidence (V := V) j).transpose) := by
  calc
    coordinateCylinder tupleClass rootClass i j M =
        BiBlockQuotient.inflate tupleClass rootClass
            (coordinateIncidence (V := V) i * M) *
          BlockQuotient.normalizer rootClass *
            (BiBlockQuotient.inflate tupleClass rootClass
              (coordinateIncidence (V := V) j)).transpose := by
      unfold coordinateCylinder coordinateIncidenceLift rootMatrixLift
      rw [BiBlockNormalizedProduct.inflate_mul_normalizer_mul_inflate
        tupleClass rootClass hRoot rootClass
          (coordinateIncidence (V := V) i) M]
    _ = BiBlockQuotient.inflate tupleClass rootClass
            (coordinateIncidence (V := V) i * M) *
          BlockQuotient.normalizer rootClass *
            BiBlockQuotient.inflate rootClass tupleClass
              (coordinateIncidence (V := V) j).transpose := by
      rw [BiBlockNormalizedProduct.inflate_transpose]
    _ = BiBlockQuotient.inflate tupleClass tupleClass
          ((coordinateIncidence (V := V) i * M) *
            (coordinateIncidence (V := V) j).transpose) := by
      exact BiBlockNormalizedProduct.inflate_mul_normalizer_mul_inflate
        tupleClass rootClass hRoot tupleClass
          (coordinateIncidence (V := V) i * M)
            (coordinateIncidence (V := V) j).transpose
    _ = BlockQuotient.inflate tupleClass
          (coordinateIncidence (V := V) i * M *
            (coordinateIncidence (V := V) j).transpose) := rfl

/-- Exact coordinate-cylinder evaluation (paper equation (38)). -/
@[simp]
theorem coordinateCylinder_apply
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (hRoot : Function.Surjective rootClass)
    (i j : Fin m) (M : Matrix V V ℝ) (x y : X) :
    coordinateCylinder tupleClass rootClass i j M x y =
      M (tupleClass x i) (tupleClass y j) := by
  rw [coordinateCylinder_eq_inflate tupleClass rootClass hRoot]
  exact coordinateIncidence_mul_transpose_apply i j M
    (tupleClass x) (tupleClass y)

/-! ## Hadamard tensor lift -/

/-- Finite pointwise (Hadamard) product of a matrix family. -/
def hadamardFamily {ι A B : Type*} [Fintype ι]
    (F : ι → Matrix A B ℝ) : Matrix A B ℝ :=
  fun a b ↦ ∏ i, F i a b

@[simp]
theorem hadamardFamily_apply {ι A B : Type*} [Fintype ι]
    (F : ι → Matrix A B ℝ) (a : A) (b : B) :
    hadamardFamily F a b = ∏ i, F i a b :=
  rfl

/-- Entrywise presentation of the simple tensor
`M_0 ⊗ ... ⊗ M_(m-1)` on tuple pairs. -/
def tupleTensor (M : Fin m → Matrix V V ℝ) :
    Matrix (TupleCarrier m V) (TupleCarrier m V) ℝ :=
  fun left right ↦ ∏ i, M i (left i) (right i)

@[simp]
theorem tupleTensor_apply (M : Fin m → Matrix V V ℝ)
    (left right : TupleCarrier m V) :
    tupleTensor M left right = ∏ i, M i (left i) (right i) :=
  rfl

/-- The Hadamard product of the diagonal coordinate cylinders is the complete
tuple-block lift of the corresponding tensor-entry product (paper (39)). -/
theorem hadamard_coordinateCylinders_eq_inflate_tupleTensor
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (hRoot : Function.Surjective rootClass)
    (M : Fin m → Matrix V V ℝ) :
    hadamardFamily
        (fun i ↦ coordinateCylinder tupleClass rootClass i i (M i)) =
      BlockQuotient.inflate tupleClass (tupleTensor M) := by
  ext x y
  simp [hadamardFamily, tupleTensor,
    coordinateCylinder_apply tupleClass rootClass hRoot]

/-! ## Constant-tuple selector -/

/-- A tuple is constant when every coordinate equals its anchored
coordinate.  Supplying the anchor makes the definition valid at every
nonempty arity without a separate arithmetic side condition. -/
def IsConstantAt (anchor : Fin m) (tuple : TupleCarrier m V) : Prop :=
  ∀ i, tuple i = tuple anchor

/-- Quotient-level diagonal selector of constant tuples. -/
noncomputable def constantTupleDiagonal (anchor : Fin m) :
    Matrix (TupleCarrier m V) (TupleCarrier m V) ℝ :=
  by
    classical
    exact fun left right ↦
      if left = right ∧ IsConstantAt anchor left then 1 else 0

/-- The same-tuple parabolic `E_m`, inflated from quotient identity. -/
def sameTupleParabolic (tupleClass : X → TupleCarrier m V) :
    Matrix X X ℝ :=
  BlockQuotient.inflate tupleClass 1

@[simp]
theorem sameTupleParabolic_apply
    (tupleClass : X → TupleCarrier m V) (x y : X) :
    sameTupleParabolic tupleClass x y =
      if tupleClass x = tupleClass y then 1 else 0 := by
  exact BlockQuotient.inflate_one_apply tupleClass x y

/-- A finite Hadamard product restricted to a set of indices. -/
def hadamardFinset {ι A B : Type*}
    (s : Finset ι) (F : ι → Matrix A B ℝ) : Matrix A B ℝ :=
  fun a b ↦ ∏ i ∈ s, F i a b

/-- Ambient form of the constant-tuple selector.  The anchored coordinate is
removed from the product because its identity cylinder is redundant after
intersecting with `E_m`; this is the zero-based form of paper equation (40). -/
def constantTupleSelector
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (anchor : Fin m) : Matrix X X ℝ :=
  fun x y ↦ sameTupleParabolic tupleClass x y *
    hadamardFinset (Finset.univ.erase anchor)
      (fun i ↦ coordinateCylinder tupleClass rootClass anchor i 1) x y

/-- Equation (40) in literal Hadamard notation. -/
theorem constantTupleSelector_eq_hadamard
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (anchor : Fin m) :
    constantTupleSelector tupleClass rootClass anchor =
      (sameTupleParabolic tupleClass).hadamard
        (hadamardFinset (Finset.univ.erase anchor)
          (fun i ↦ coordinateCylinder tupleClass rootClass anchor i 1)) :=
  rfl

theorem constantTupleSelector_apply
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (hRoot : Function.Surjective rootClass)
    (anchor : Fin m) (x y : X) :
    constantTupleSelector tupleClass rootClass anchor x y =
      if tupleClass x = tupleClass y ∧
          IsConstantAt anchor (tupleClass x) then 1 else 0 := by
  classical
  by_cases hxy : tupleClass x = tupleClass y
  · rw [constantTupleSelector, sameTupleParabolic_apply, if_pos hxy,
      one_mul]
    by_cases hconstant : IsConstantAt anchor (tupleClass x)
    · rw [if_pos ⟨hxy, hconstant⟩]
      apply Finset.prod_eq_one
      intro i hi
      change coordinateCylinder tupleClass rootClass anchor i 1 x y = 1
      rw [coordinateCylinder_apply tupleClass rootClass hRoot,
        Matrix.one_apply, if_pos]
      exact (hconstant i).symm.trans (congrFun hxy i)
    · rw [if_neg (fun h ↦ hconstant h.2)]
      simp only [IsConstantAt, not_forall] at hconstant
      obtain ⟨i, hi⟩ := hconstant
      have hne : i ≠ anchor := by
        intro hia
        apply hi
        rw [hia]
      apply Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ i⟩)
      change coordinateCylinder tupleClass rootClass anchor i 1 x y = 0
      rw [coordinateCylinder_apply tupleClass rootClass hRoot,
        Matrix.one_apply, if_neg]
      exact fun h ↦ hi ((congrFun hxy i).trans h.symm)
  · simp [constantTupleSelector, sameTupleParabolic_apply, hxy]

/-- The constant-tuple selector is exactly the inflation of the literal
constant-tuple diagonal. -/
theorem constantTupleSelector_eq_inflate
    (tupleClass : X → TupleCarrier m V) (rootClass : Y → V)
    (hRoot : Function.Surjective rootClass) (anchor : Fin m) :
    constantTupleSelector tupleClass rootClass anchor =
      BlockQuotient.inflate tupleClass (constantTupleDiagonal anchor) := by
  ext x y
  rw [constantTupleSelector_apply tupleClass rootClass hRoot]
  rfl

/-! ## Normalized tuple quotient -/

/-- Reciprocal tuple-class sizes cancel the intermediate ambient
multiplicity, giving the exact quotient product (paper equation (42)). -/
theorem inflate_tuple_mul_normalized
    (tupleClass : X → TupleCarrier m V)
    (hTuple : Function.Surjective tupleClass)
    (M N : Matrix (TupleCarrier m V) (TupleCarrier m V) ℝ) :
    BlockQuotient.inflate tupleClass (M * N) =
      BlockQuotient.inflate tupleClass M *
        BlockQuotient.normalizer tupleClass *
        BlockQuotient.inflate tupleClass N := by
  exact BlockQuotient.inflate_mul_normalized tupleClass hTuple M N

/-- The normalized quotient representation is faithful: distinct tuple
matrices cannot have the same ambient block lift. -/
theorem inflate_tuple_injective
    (tupleClass : X → TupleCarrier m V)
    (hTuple : Function.Surjective tupleClass) :
    Function.Injective (BlockQuotient.inflate tupleClass :
      Matrix (TupleCarrier m V) (TupleCarrier m V) ℝ → Matrix X X ℝ) :=
  BlockQuotient.inflate_injective tupleClass hTuple

end ILGTower.Algebra.TupleBlockInflation
