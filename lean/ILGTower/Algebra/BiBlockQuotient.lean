import Mathlib.LinearAlgebra.Matrix.Hadamard

/-!
# Two-sided block quotients

An ambient rectangular matrix may be constant on one partition in its row
coordinate and a different partition in its column coordinate.  This module
packages the elementary but load-bearing descent statement: such a matrix is
the pullback of a unique matrix on the two quotient carriers.

Unlike `BlockQuotient`, no multiplication is asserted here.  The purpose of
the two-sided construction is to make rectangular incidence matrices descend
honestly before any normalized square quotient algebra is built.
-/

set_option autoImplicit false

namespace ILGTower.Algebra.BiBlockQuotient

variable {X Y A B R : Type*}

/-- Pull a rectangular matrix on two class carriers back to the ambient row
and column carriers. -/
def inflate (rowClass : X → A) (columnClass : Y → B)
    (M : Matrix A B R) : Matrix X Y R :=
  fun x y ↦ M (rowClass x) (columnClass y)

@[simp]
theorem inflate_apply (rowClass : X → A) (columnClass : Y → B)
    (M : Matrix A B R) (x : X) (y : Y) :
    inflate rowClass columnClass M x y =
      M (rowClass x) (columnClass y) :=
  rfl

/-- Restrict an ambient rectangular matrix to chosen representatives of its
row and column classes. -/
def recover (rowRepresentative : A → X) (columnRepresentative : B → Y)
    (P : Matrix X Y R) : Matrix A B R :=
  fun a b ↦ P (rowRepresentative a) (columnRepresentative b)

@[simp]
theorem recover_apply (rowRepresentative : A → X)
    (columnRepresentative : B → Y) (P : Matrix X Y R) (a : A) (b : B) :
    recover rowRepresentative columnRepresentative P a b =
      P (rowRepresentative a) (columnRepresentative b) :=
  rfl

/-- Sections of both class maps recover a quotient matrix exactly after
two-sided inflation. -/
@[simp]
theorem recover_inflate (rowClass : X → A) (columnClass : Y → B)
    (rowRepresentative : A → X) (columnRepresentative : B → Y)
    (hRowSection : Function.RightInverse rowRepresentative rowClass)
    (hColumnSection : Function.RightInverse columnRepresentative columnClass)
    (M : Matrix A B R) :
    recover rowRepresentative columnRepresentative
        (inflate rowClass columnClass M) = M := by
  ext a b
  simp [recover, inflate, hRowSection a, hColumnSection b]

/-- Canonical choice-based recovery along two surjective class maps. -/
noncomputable def quotientRecover (rowClass : X → A)
    (hRowSurjective : Function.Surjective rowClass)
    (columnClass : Y → B)
    (hColumnSurjective : Function.Surjective columnClass)
    (P : Matrix X Y R) : Matrix A B R :=
  recover (Function.surjInv hRowSurjective)
    (Function.surjInv hColumnSurjective) P

@[simp]
theorem quotientRecover_inflate (rowClass : X → A)
    (hRowSurjective : Function.Surjective rowClass)
    (columnClass : Y → B)
    (hColumnSurjective : Function.Surjective columnClass)
    (M : Matrix A B R) :
    quotientRecover rowClass hRowSurjective columnClass hColumnSurjective
        (inflate rowClass columnClass M) = M := by
  exact recover_inflate rowClass columnClass
    (Function.surjInv hRowSurjective)
    (Function.surjInv hColumnSurjective)
    (Function.rightInverse_surjInv hRowSurjective)
    (Function.rightInverse_surjInv hColumnSurjective) M

/-- Two-sided inflation along surjections loses no quotient information. -/
theorem inflate_injective (rowClass : X → A)
    (hRowSurjective : Function.Surjective rowClass)
    (columnClass : Y → B)
    (hColumnSurjective : Function.Surjective columnClass) :
    Function.Injective (inflate rowClass columnClass :
      Matrix A B R → Matrix X Y R) := by
  intro M N hMN
  have h := congrArg
    (quotientRecover rowClass hRowSurjective
      columnClass hColumnSurjective) hMN
  simpa using h

/-- An ambient matrix is constant on the fibres of its row-class map. -/
def RowConstant (rowClass : X → A) (P : Matrix X Y R) : Prop :=
  ∀ ⦃x x' : X⦄, rowClass x = rowClass x' →
    ∀ y : Y, P x y = P x' y

/-- An ambient matrix is constant on the fibres of its column-class map. -/
def ColumnConstant (columnClass : Y → B) (P : Matrix X Y R) : Prop :=
  ∀ x : X, ∀ ⦃y y' : Y⦄, columnClass y = columnClass y' →
    P x y = P x y'

/-- Row and column constancy are sufficient to reconstruct the ambient
matrix from its canonical two-sided quotient. -/
theorem inflate_quotientRecover_of_constant
    (rowClass : X → A) (hRowSurjective : Function.Surjective rowClass)
    (columnClass : Y → B)
    (hColumnSurjective : Function.Surjective columnClass)
    (P : Matrix X Y R)
    (hRowConstant : RowConstant rowClass P)
    (hColumnConstant : ColumnConstant columnClass P) :
    inflate rowClass columnClass
        (quotientRecover rowClass hRowSurjective
          columnClass hColumnSurjective P) = P := by
  ext x y
  let rowRepresentative := Function.surjInv hRowSurjective
  let columnRepresentative := Function.surjInv hColumnSurjective
  have hRowClass :
      rowClass (rowRepresentative (rowClass x)) = rowClass x :=
    Function.rightInverse_surjInv hRowSurjective (rowClass x)
  have hColumnClass :
      columnClass (columnRepresentative (columnClass y)) = columnClass y :=
    Function.rightInverse_surjInv hColumnSurjective (columnClass y)
  calc
    inflate rowClass columnClass
        (quotientRecover rowClass hRowSurjective
          columnClass hColumnSurjective P) x y =
        P (rowRepresentative (rowClass x))
          (columnRepresentative (columnClass y)) := by
            rfl
    _ = P x (columnRepresentative (columnClass y)) :=
      hRowConstant hRowClass _
    _ = P x y := hColumnConstant _ hColumnClass

/-- A matrix constant on both class maps has a unique rectangular quotient
whose two-sided inflation is the original matrix. -/
theorem existsUnique_quotient_of_constant
    (rowClass : X → A) (hRowSurjective : Function.Surjective rowClass)
    (columnClass : Y → B)
    (hColumnSurjective : Function.Surjective columnClass)
    (P : Matrix X Y R)
    (hRowConstant : RowConstant rowClass P)
    (hColumnConstant : ColumnConstant columnClass P) :
    ∃! Q : Matrix A B R, inflate rowClass columnClass Q = P := by
  refine ⟨quotientRecover rowClass hRowSurjective
      columnClass hColumnSurjective P,
    inflate_quotientRecover_of_constant rowClass hRowSurjective
      columnClass hColumnSurjective P hRowConstant hColumnConstant, ?_⟩
  intro Q hQ
  apply inflate_injective rowClass hRowSurjective
    columnClass hColumnSurjective
  exact hQ.trans
    (inflate_quotientRecover_of_constant rowClass hRowSurjective
      columnClass hColumnSurjective P hRowConstant hColumnConstant).symm

end ILGTower.Algebra.BiBlockQuotient
