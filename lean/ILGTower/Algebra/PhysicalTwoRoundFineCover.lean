import ILGTower.Algebra.PhysicalBinaryCarrierProduct
import ILGTower.Algebra.TwoRoundTagWords

/-!
# A physical surjective fine cover from two tag rounds

The two-round tag-word carrier already embeds in the literal eighth line
graph and maps onto `V(G) × (Bool × Bool)`.  Restricting `L⁸(G)` to the
range of that embedding therefore supplies the `Selected`, `fineClass`, and
surjectivity datum required by `PhysicalBinaryCarrierProduct`; they need not
be assumed separately for this canonical fine grid.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalTwoRoundFineCover

open ILGTower.Algebra.PhysicalBinaryCarrierProduct
open ILGTower.Algebra.TwoRoundTagWords
open ILGTower.Algebra.BlockQuotient
open ILGTower.NestedCenterBlocks

universe u v

variable (G : FiniteSimpleGraph.{u})

local instance coverVertexDecidableEq : DecidableEq G.Vertex :=
  Classical.decEq _

local instance coverAdjDecidable : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- The selected eighth-line vertices are exactly the physical two-round
tag-word representatives. -/
def twoRoundFineSelected (h : (G.iteratedLineGraph 8).Vertex) : Prop :=
  ∃ p : TwoRoundTaggedCarrier G.graph,
    twoRoundForget G.graph p = h

/-- The literal selected subtype of `L⁸(G)`. -/
abbrev TwoRoundFineCarrier :=
  PhysicalCarrier G 8 (twoRoundFineSelected G)

/-- Recover the unique two-round tag word represented by a selected physical
vertex.  Uniqueness follows from the checked physical embedding theorem. -/
noncomputable def representedTagWord
    (h : TwoRoundFineCarrier G) : TwoRoundTaggedCarrier G.graph :=
  Classical.choose h.2

theorem representedTagWord_forget
    (h : TwoRoundFineCarrier G) :
    twoRoundForget G.graph (representedTagWord G h) = h.1 :=
  Classical.choose_spec h.2

/-- Fine class on the physical selected subtype. -/
noncomputable def twoRoundFineClass :
    TwoRoundFineCarrier G → G.Vertex × (Bool × Bool) :=
  fun h ↦ twoRoundTagClass G.graph (representedTagWord G h)

/-- The selected physical subtype still covers every root/two-bit word.  This
is the concrete `hFine` needed by the physical binary-product kernel. -/
theorem twoRoundFineClass_surjective
    (hDegree : MinDegreeAtLeast G 5) :
    Function.Surjective (twoRoundFineClass G) := by
  intro z
  obtain ⟨p, hp⟩ := twoRoundTagClass_surjective G.graph hDegree z
  let h : TwoRoundFineCarrier G :=
    ⟨twoRoundForget G.graph p, ⟨p, rfl⟩⟩
  have hWord : representedTagWord G h = p := by
    apply twoRoundForget_injective G.graph
    exact (representedTagWord_forget G h).trans rfl
  exact ⟨h, by simp only [twoRoundFineClass, hWord, hp]⟩

/-- Existential interface: a literal selected subtype of one iterated line
graph and a surjective fine endpoint-word class map. -/
theorem exists_surjective_physical_twoRoundFineClass
    (hDegree : MinDegreeAtLeast G 5) :
    ∃ (Selected : (G.iteratedLineGraph 8).Vertex → Prop)
      (fineClass : PhysicalCarrier G 8 Selected →
        G.Vertex × (Bool × Bool)),
      Function.Surjective fineClass := by
  exact ⟨twoRoundFineSelected G, twoRoundFineClass G,
    twoRoundFineClass_surjective G hDegree⟩

/-- Direct instantiation of the product-class surjectivity theorem: no
separate `fineClass` or `hFine` premise remains. -/
theorem twoRoundProductClass_surjective
    {C D : Type v}
    [Fintype C] [Fintype D] [DecidableEq C] [DecidableEq D]
    (leftClass : G.Vertex → C) (rightClass : (Bool × Bool) → D)
    (hLeft : Function.Surjective leftClass)
    (hRight : Function.Surjective rightClass)
    (hDegree : MinDegreeAtLeast G 5) :
    Function.Surjective
      (productClass G 8 (twoRoundFineClass G) leftClass rightClass) :=
  productClass_surjective G 8 (twoRoundFineClass G)
    leftClass rightClass (twoRoundFineClass_surjective G hDegree)
      hLeft hRight

/-- The load-bearing fine-normalization identity is now unconditional apart
from the root degree hypothesis: its former `hFine` argument is discharged by
the physical two-round cover. -/
theorem twoRoundProductParabolic_mul_fineNormalizer
    {C D : Type v}
    [Fintype C] [Fintype D] [DecidableEq C] [DecidableEq D]
    (leftClass : G.Vertex → C) (rightClass : (Bool × Bool) → D)
    (hDegree : MinDegreeAtLeast G 5) :
    productParabolic G 8 (twoRoundFineClass G) leftClass rightClass *
        normalizer (twoRoundFineClass G) *
          productParabolic G 8 (twoRoundFineClass G)
            leftClass rightClass =
      inflate
        (productClass G 8 (twoRoundFineClass G) leftClass rightClass)
        (productFineMultiplicity leftClass rightClass) := by
  exact productParabolic_mul_fineNormalizer_mul_productParabolic
    G 8 (twoRoundFineClass G) leftClass rightClass
      (twoRoundFineClass_surjective G hDegree)

end ILGTower.Algebra.PhysicalTwoRoundFineCover
