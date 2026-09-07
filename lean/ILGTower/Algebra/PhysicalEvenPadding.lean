import ILGTower.Algebra.PhysicalBinaryCarrierProduct
import ILGTower.Graph.EvenHistoryWindows

/-!
# Physical padding by an even number of line levels

A selected physical carrier at depth `r` can be moved to depth `r + 2n`
without changing any label attached to its vertices.  The construction uses
the genuine Kneser geometry already present in `NestedCenterBlocks`: under a
degree-five prefix, the composite centre map from `L^(2n)(L^r(G))` back to
`L^r(G)` is surjective.  Its choice section is injective.  Transporting that
section across the literal iterated-line carrier equality gives an embedding
into `L^(r+2n)(G)`.

The later selected carrier is defined to be the actual range of this
embedding.  Hence it is equivalent to the original physical carrier, and an
arbitrary surjective class map--in particular an ordered endpoint-pair
label--transports to it without loss.

This is the single-carrier building block for same-parity common-level
padding.  It deliberately makes no claim about changing depth parity or
separating the images of several independently padded carriers; those require
additional geometry.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalEvenPadding

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.PhysicalBinaryCarrierProduct
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks

universe u v

/-! ## Carrier transport and the geometric section -/

/-- Splitting a literal line depth into an initial and a tail segment gives
an equivalence of the corresponding vertex carriers. -/
noncomputable def addLevelEquiv
    (G : FiniteSimpleGraph.{u}) (r s : Nat) :
    LevelVertex G (r + s) ≃ LevelVertex (G.iteratedLineGraph r) s :=
  Equiv.cast (congrArg FiniteSimpleGraph.Vertex
    (FiniteSimpleGraph.iteratedLineGraph_add G r s))

/-- A classical choice section of the root-centre projection. -/
noncomputable def evenPaddingSection
    (K : FiniteSimpleGraph.{u}) (n : Nat) (P : Prefix K n 5) :
    K.Vertex → EvenVertex K n :=
  Function.surjInv P.rootSurjectiveOfFive

@[simp]
theorem rootCenter_evenPaddingSection
    (K : FiniteSimpleGraph.{u}) (n : Nat) (P : Prefix K n 5)
    (x : K.Vertex) :
    rootCenter K n (evenPaddingSection K n P x) = x :=
  Function.surjInv_eq P.rootSurjectiveOfFive x

/-- The section is injective because the root-centre map is its left
inverse. -/
theorem evenPaddingSection_injective
    (K : FiniteSimpleGraph.{u}) (n : Nat) (P : Prefix K n 5) :
    Function.Injective (evenPaddingSection K n P) :=
  Function.injective_surjInv P.rootSurjectiveOfFive

variable (G : FiniteSimpleGraph.{u}) (r n : Nat)
variable {Selected : LevelVertex G r → Prop}

/-- Embed a selected depth-`r` history into the literal carrier at depth
`r+2n`. -/
noncomputable def evenPaddingVertex
    (P : Prefix (G.iteratedLineGraph r) n 5) :
    PhysicalCarrier G r Selected → LevelVertex G (r + 2 * n) :=
  fun h ↦
    (addLevelEquiv G r (2 * n)).symm
      (evenHistoryEquiv (G.iteratedLineGraph r) n
        (evenPaddingSection (G.iteratedLineGraph r) n P h.1))

/-- Decode the original depth-`r` root of a padded literal vertex. -/
noncomputable def evenPaddingRoot
    (z : LevelVertex G (r + 2 * n)) : LevelVertex G r :=
  rootCenter (G.iteratedLineGraph r) n
    ((evenHistoryEquiv (G.iteratedLineGraph r) n).symm
      (addLevelEquiv G r (2 * n) z))

/-- The physical padding vertex retains its original root exactly. -/
@[simp]
theorem evenPaddingRoot_evenPaddingVertex
    (P : Prefix (G.iteratedLineGraph r) n 5)
    (h : PhysicalCarrier G r Selected) :
    evenPaddingRoot G r n
      (evenPaddingVertex (Selected := Selected) G r n P h) = h.1 := by
  simp only [evenPaddingRoot, evenPaddingVertex, Equiv.apply_symm_apply,
    Equiv.symm_apply_apply, rootCenter_evenPaddingSection]

/-- Physical padding is injective. -/
theorem evenPaddingVertex_injective
    (P : Prefix (G.iteratedLineGraph r) n 5) :
    Function.Injective
      (evenPaddingVertex (Selected := Selected) G r n P) := by
  intro h k hhk
  apply Subtype.ext
  have := congrArg (evenPaddingRoot G r n) hhk
  simpa only [evenPaddingRoot_evenPaddingVertex] using this

/-! ## The selected range as a physical carrier -/

/-- The selected vertices at the later level are precisely the genuine
range of the geometric padding embedding. -/
def evenPaddedSelected
    (P : Prefix (G.iteratedLineGraph r) n 5)
    (z : LevelVertex G (r + 2 * n)) : Prop :=
  ∃ h : PhysicalCarrier G r Selected,
    evenPaddingVertex (Selected := Selected) G r n P h = z

/-- The later physical carrier cut out by the range selector. -/
abbrev EvenPaddedCarrier
    (P : Prefix (G.iteratedLineGraph r) n 5) :=
  PhysicalCarrier G (r + 2 * n)
    (evenPaddedSelected (Selected := Selected) G r n P)

/-- The original carrier is equivalent to the selected physical range at
the padded depth. -/
noncomputable def evenPaddingCarrierEquiv
    (P : Prefix (G.iteratedLineGraph r) n 5) :
    PhysicalCarrier G r Selected ≃
      EvenPaddedCarrier (Selected := Selected) G r n P :=
  Equiv.ofBijective
    (fun h ↦
      ⟨evenPaddingVertex (Selected := Selected) G r n P h, ⟨h, rfl⟩⟩)
    ⟨by
      intro h k hhk
      apply evenPaddingVertex_injective (Selected := Selected) G r n P
      exact congrArg Subtype.val hhk,
     by
      intro z
      obtain ⟨h, hh⟩ := z.2
      refine ⟨h, ?_⟩
      apply Subtype.ext
      exact hh⟩

@[simp]
theorem evenPaddingCarrierEquiv_val
    (P : Prefix (G.iteratedLineGraph r) n 5)
    (h : PhysicalCarrier G r Selected) :
    (evenPaddingCarrierEquiv (Selected := Selected) G r n P h).1 =
      evenPaddingVertex (Selected := Selected) G r n P h :=
  rfl

/-- Transport any class map along the physical padding equivalence. -/
noncomputable def evenPaddedClass
    {C : Type v} (P : Prefix (G.iteratedLineGraph r) n 5)
    (classOf : PhysicalCarrier G r Selected → C) :
    EvenPaddedCarrier (Selected := Selected) G r n P → C :=
  fun z ↦ classOf
    ((evenPaddingCarrierEquiv (Selected := Selected) G r n P).symm z)

/-- Padding preserves every class label on the nose. -/
@[simp]
theorem evenPaddedClass_evenPaddingCarrierEquiv
    {C : Type v} (P : Prefix (G.iteratedLineGraph r) n 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (h : PhysicalCarrier G r Selected) :
    evenPaddedClass (Selected := Selected) G r n P classOf
        (evenPaddingCarrierEquiv (Selected := Selected) G r n P h) =
      classOf h := by
  simp only [evenPaddedClass, Equiv.symm_apply_apply]

/-- Surjectivity of a class map is unchanged by physical even padding. -/
theorem evenPaddedClass_surjective
    {C : Type v} (P : Prefix (G.iteratedLineGraph r) n 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (hClass : Function.Surjective classOf) :
    Function.Surjective
      (evenPaddedClass (Selected := Selected) G r n P classOf) := by
  intro c
  obtain ⟨h, rfl⟩ := hClass c
  exact ⟨evenPaddingCarrierEquiv (Selected := Selected) G r n P h,
    evenPaddedClass_evenPaddingCarrierEquiv
      (Selected := Selected) G r n P classOf h⟩

/-- A surjective physical class map at depth `r` therefore has a literal
surjective realization at depth `r+2n`. -/
theorem exists_surjective_evenPaddedPhysicalClass
    {C : Type v} (P : Prefix (G.iteratedLineGraph r) n 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (hClass : Function.Surjective classOf) :
    ∃ (Selected' : LevelVertex G (r + 2 * n) → Prop)
      (classOf' : PhysicalCarrier G (r + 2 * n) Selected' → C),
      Function.Surjective classOf' := by
  exact ⟨evenPaddedSelected (Selected := Selected) G r n P,
    evenPaddedClass (Selected := Selected) G r n P classOf,
    evenPaddedClass_surjective
      (Selected := Selected) G r n P classOf hClass⟩

end ILGTower.Algebra.PhysicalEvenPadding
