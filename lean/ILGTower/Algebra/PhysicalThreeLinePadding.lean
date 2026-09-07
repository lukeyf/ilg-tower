import ILGTower.Algebra.PhysicalEvenPadding
import ILGTower.Algebra.ThreeLineTagPadding

/-!
# Physical padding by three line levels

The universal padded domain already used by the four-step tag construction
is a literal selected subtype of `L³(K)`.  This file exposes its missing
root-carrier semantics.  A padded third-line vertex has a unique root-centre
label, and minimum degree five makes the resulting label map onto
`K.Vertex` surjective.  The nonemptiness proof is graph geometric: an
internal fourth-line tag supplied by `FourStepTagGeometry` has padded
third-line endpoints.

Choosing one padded representative above each root gives an injective
section.  Applied after an arbitrary initial depth `r`, that section embeds
a selected physical carrier in the literal carrier of `L^(r+3)(G)`.
Defining the new selector to be its actual, choice-dependent range yields an
equivalence of physical carriers and preserves every attached class label
exactly.  This is the parity-changing companion to `PhysicalEvenPadding`;
no coherent definability or simultaneous disjointness of several such ranges
is claimed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalThreeLinePadding

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.PhysicalBinaryCarrierProduct
open ILGTower.Algebra.PhysicalEvenPadding
open ILGTower.Algebra.ThreeLineTagPadding
open ILGTower.FourStepTagGeometry
open ILGTower.NestedCenterBlocks

universe u v

local instance physicalThreeLineVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance physicalThreeLineAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The full physical padded domain at `L³(K)` -/

/-- The selected third-line vertices are exactly the universal padded
domain of the tag construction. -/
def threeLinePaddedSelected (K : FiniteSimpleGraph.{u})
    (eta : LevelVertex K 3) : Prop :=
  IsPadded K.graph eta

/-- The universal padded domain as a literal physical carrier in `L³(K)`. -/
abbrev ThreeLinePaddedCarrier (K : FiniteSimpleGraph.{u}) :=
  PhysicalCarrier K 3 (threeLinePaddedSelected K)

/-- A padded third-line vertex has at most one root-centre label. -/
theorem isPaddedAt_label_unique
    (K : FiniteSimpleGraph.{u}) {u v : K.Vertex}
    {eta : LevelVertex K 3}
    (hu : IsPaddedAt K.graph u eta)
    (hv : IsPaddedAt K.graph v eta) :
    u = v := by
  let y := eta.1.out.1
  exact (hu y (Sym2.out_fst_mem eta.1)).symm.trans
    (hv y (Sym2.out_fst_mem eta.1))

/-- The unique root-centre label represented by a padded third-line
vertex. -/
noncomputable def threeLinePaddedRoot
    (K : FiniteSimpleGraph.{u}) :
    ThreeLinePaddedCarrier K → K.Vertex :=
  fun eta ↦ Classical.choose eta.2

theorem threeLinePaddedRoot_spec
    (K : FiniteSimpleGraph.{u}) (eta : ThreeLinePaddedCarrier K) :
    IsPaddedAt K.graph (threeLinePaddedRoot K eta) eta.1 :=
  Classical.choose_spec eta.2

/-- Any exhibited padded label agrees with the represented root label. -/
theorem threeLinePaddedRoot_eq_of_isPaddedAt
    (K : FiniteSimpleGraph.{u}) (eta : ThreeLinePaddedCarrier K)
    (u : K.Vertex) (hu : IsPaddedAt K.graph u eta.1) :
    threeLinePaddedRoot K eta = u :=
  isPaddedAt_label_unique K (threeLinePaddedRoot_spec K eta) hu

/-- Every root vertex has a genuinely padded representative in `L³(K)`.
The witness is extracted from an internal physical tag at `L⁴(K)`. -/
theorem exists_isPaddedAt_of_minDegree_five
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) (u : K.Vertex) :
    ∃ eta : LevelVertex K 3, IsPaddedAt K.graph u eta := by
  obtain ⟨tag, htag⟩ :=
    tagClass_surjective K.graph hDegree (u, false)
  cases tag with
  | inl tag =>
      change (tag.1.1, false) = (u, false) at htag
      have hroot : tag.1.1 = u := congrArg Prod.fst htag
      let eta : LevelVertex K 3 := tag.1.2.1.out.1
      refine ⟨eta, ?_⟩
      have hpadded : IsPaddedAt K.graph tag.1.1 eta :=
        tag.2 eta (Sym2.out_fst_mem tag.1.2.1)
      simpa only [hroot] using hpadded
  | inr tag =>
      change (tag.1.1, true) = (u, false) at htag
      have := congrArg Prod.snd htag
      simp only [Bool.true_eq_false] at this

/-- The exact root-label map on the physical padded domain is onto. -/
theorem threeLinePaddedRoot_surjective
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) :
    Function.Surjective (threeLinePaddedRoot K) := by
  intro u
  obtain ⟨eta, hEta⟩ :=
    exists_isPaddedAt_of_minDegree_five K hDegree u
  let padded : ThreeLinePaddedCarrier K := ⟨eta, ⟨u, hEta⟩⟩
  exact ⟨padded,
    threeLinePaddedRoot_eq_of_isPaddedAt K padded u hEta⟩

/-- The matrix-defined value-four selector cuts out exactly this physical
padded carrier. -/
theorem threeLinePaddedSelected_iff_paddedGram_diag_eq_four
    (K : FiniteSimpleGraph.{u}) (eta : LevelVertex K 3) :
    threeLinePaddedSelected K eta ↔
      paddedGram K.graph eta eta = 4 :=
  (paddedGram_diag_eq_four_iff K.graph eta).symm

/-! ## A root section and parity-changing physical padding -/

/-- Choose one physical padded third-line representative above every root
vertex. -/
noncomputable def threeLinePaddedSection
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) :
    K.Vertex → ThreeLinePaddedCarrier K :=
  Function.surjInv (threeLinePaddedRoot_surjective K hDegree)

@[simp]
theorem threeLinePaddedRoot_section
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) (u : K.Vertex) :
    threeLinePaddedRoot K (threeLinePaddedSection K hDegree u) = u :=
  Function.surjInv_eq (threeLinePaddedRoot_surjective K hDegree) u

theorem threeLinePaddedSection_injective
    (K : FiniteSimpleGraph.{u})
    (hDegree : MinDegreeAtLeast K 5) :
    Function.Injective (threeLinePaddedSection K hDegree) :=
  Function.injective_surjInv (threeLinePaddedRoot_surjective K hDegree)

variable (G : FiniteSimpleGraph.{u}) (r : Nat)
variable {Selected : LevelVertex G r → Prop}

/-- Embed an existing selected carrier across three genuine line steps. -/
noncomputable def threeLinePaddingVertex
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5) :
    PhysicalCarrier G r Selected → LevelVertex G (r + 3) :=
  fun h ↦
    (addLevelEquiv G r 3).symm
      (threeLinePaddedSection (G.iteratedLineGraph r) hDegree h.1).1

/-- The parity-changing physical padding map is injective. -/
theorem threeLinePaddingVertex_injective
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5) :
    Function.Injective
      (threeLinePaddingVertex (Selected := Selected) G r hDegree) := by
  intro h k hhk
  apply Subtype.ext
  apply threeLinePaddedSection_injective
    (G.iteratedLineGraph r) hDegree
  apply Subtype.ext
  exact (addLevelEquiv G r 3).symm.injective hhk

/-- The selected vertices at depth `r+3` are precisely the range of the
physical three-line padding embedding. -/
def threeLinePaddingSelected
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5)
    (z : LevelVertex G (r + 3)) : Prop :=
  ∃ h : PhysicalCarrier G r Selected,
    threeLinePaddingVertex (Selected := Selected) G r hDegree h = z

/-- The literal range carrier at the parity-changed depth. -/
abbrev ThreeLinePaddingCarrier
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5) :=
  PhysicalCarrier G (r + 3)
    (threeLinePaddingSelected (Selected := Selected) G r hDegree)

/-- The original physical carrier is equivalent to its selected range
after three line steps. -/
noncomputable def threeLinePaddingCarrierEquiv
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5) :
    PhysicalCarrier G r Selected ≃
      ThreeLinePaddingCarrier (Selected := Selected) G r hDegree :=
  Equiv.ofBijective
    (fun h ↦
      ⟨threeLinePaddingVertex (Selected := Selected) G r hDegree h,
        ⟨h, rfl⟩⟩)
    ⟨by
      intro h k hhk
      have hval :
          threeLinePaddingVertex (Selected := Selected) G r hDegree h =
            threeLinePaddingVertex (Selected := Selected) G r hDegree k :=
        congrArg
          (fun z : ThreeLinePaddingCarrier
              (Selected := Selected) G r hDegree ↦ z.1) hhk
      exact threeLinePaddingVertex_injective
        (Selected := Selected) G r hDegree hval,
     by
      intro z
      obtain ⟨h, hh⟩ := z.2
      refine ⟨h, ?_⟩
      apply Subtype.ext
      exact hh⟩

/-- Transport an arbitrary class map across the parity-changing physical
carrier equivalence. -/
noncomputable def threeLinePaddedClass
    {C : Type v}
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5)
    (classOf : PhysicalCarrier G r Selected → C) :
    ThreeLinePaddingCarrier (Selected := Selected) G r hDegree → C :=
  fun z ↦ classOf
    ((threeLinePaddingCarrierEquiv
      (Selected := Selected) G r hDegree).symm z)

/-- Every old label is retained exactly on its physical padded image. -/
@[simp]
theorem threeLinePaddedClass_threeLinePaddingCarrierEquiv
    {C : Type v}
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (h : PhysicalCarrier G r Selected) :
    threeLinePaddedClass (Selected := Selected) G r hDegree classOf
        (threeLinePaddingCarrierEquiv
          (Selected := Selected) G r hDegree h) =
      classOf h := by
  simp only [threeLinePaddedClass, Equiv.symm_apply_apply]

/-- Surjectivity of an ordered endpoint label survives the three-line
parity change. -/
theorem threeLinePaddedClass_surjective
    {C : Type v}
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (hClass : Function.Surjective classOf) :
    Function.Surjective
      (threeLinePaddedClass
        (Selected := Selected) G r hDegree classOf) := by
  intro c
  obtain ⟨h, rfl⟩ := hClass c
  exact ⟨threeLinePaddingCarrierEquiv
      (Selected := Selected) G r hDegree h,
    threeLinePaddedClass_threeLinePaddingCarrierEquiv
      (Selected := Selected) G r hDegree classOf h⟩

/-- A surjective physical class map at depth `r` has a literal surjective
realization at the opposite-parity depth `r+3`. -/
theorem exists_surjective_threeLinePaddedPhysicalClass
    {C : Type v}
    (hDegree : MinDegreeAtLeast (G.iteratedLineGraph r) 5)
    (classOf : PhysicalCarrier G r Selected → C)
    (hClass : Function.Surjective classOf) :
    ∃ (Selected' : LevelVertex G (r + 3) → Prop)
      (classOf' : PhysicalCarrier G (r + 3) Selected' → C),
      Function.Surjective classOf' := by
  exact ⟨threeLinePaddingSelected
      (Selected := Selected) G r hDegree,
    threeLinePaddedClass
      (Selected := Selected) G r hDegree classOf,
    threeLinePaddedClass_surjective
      (Selected := Selected) G r hDegree classOf hClass⟩

end ILGTower.Algebra.PhysicalThreeLinePadding
