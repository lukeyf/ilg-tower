import ILGTower.Algebra.PhysicalTypedEndpointCover
import ILGTower.Algebra.BiBlockNormalizedProduct

/-!
# A partial tuple product on a single physical endpoint cover

One fixed-distance relation between disjoint sorts suffices to extend a
chosen tuple.  Its carrier here is the actual selected subtype of one
iterated line graph, constructed by `PhysicalTypedEndpointCover`.  We prove
that the desired source pair has a representative, and that the endpoint
Gram with the two input parabolics selects exactly equality of the two
coarse labels.  Neither input label map needs to be onto its entire label
type, and no other stable relation or distance is used.

The last theorem proves the same formula after an arbitrary nonempty-fibre
anchor inflation, including irregular anchor fibres.  It does not assert
coherent provenance of that anchor or of the endpoint row: the construction
of those jointly aligned coherent terms remains a separate obligation.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PhysicalPartialTupleCover

open scoped BigOperators
open ILGTower.Algebra.PhysicalTypedEndpointCover
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockNormalizedProduct
open ILGTower.ShortestPathCover

universe u v w

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance vertexDecidableEq (G : FiniteSimpleGraph.{u}) :
    DecidableEq G.Vertex := Classical.decEq _
local instance graphAdjDecidable (G : FiniteSimpleGraph.{u}) :
    DecidableRel G.graph.Adj := Classical.decRel _

variable (G : FiniteSimpleGraph.{u}) (r : Nat)
variable (S : G.Vertex → G.Vertex → Prop)
variable (A B : G.Vertex → Prop)
variable {C : Type v} {D : Type w} [DecidableEq C] [DecidableEq D]
variable (leftClass : G.Vertex → C) (rightClass : G.Vertex → D)

/-- The ordered coarse labels of the two actual endpoints.  Labels outside
their typed domains are unused. -/
def productClass (h : TypedRelationCarrier G r S) : C × D :=
  let xy := representedRelationPair G r S h
  (leftClass xy.1.1, rightClass xy.1.2)

/-- A single requested source pair, rather than every Cartesian-product
label, has a representative on the literal line-graph carrier. -/
theorem exists_productClass_representative
    (hConnected : G.graph.Connected)
    (hDistance : AtDistance G r S)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (x y : G.Vertex) (hS : S x y) :
    ∃ h : TypedRelationCarrier G r S,
      productClass G r S leftClass rightClass h =
        (leftClass x, rightClass y) := by
  obtain ⟨h, hh⟩ := representedRelationPair_surjective
    G r S A B hConnected hDistance hTyped hDisjoint ⟨(x, y), hS⟩
  refine ⟨h, ?_⟩
  simp only [productClass, hh]

/-- The endpoint row on the selected physical history subtype. -/
def endpointRow : Matrix (TypedRelationCarrier G r S) G.Vertex ℝ :=
  fun h v ↦
    (if (representedRelationPair G r S h).1.1 = v then 1 else 0) +
    (if (representedRelationPair G r S h).1.2 = v then 1 else 0)

/-- The sum of the two input parabolics, with their typed domains explicit. -/
def inputParabolics : Matrix G.Vertex G.Vertex ℝ :=
  fun x y ↦
    (if A x ∧ A y ∧ leftClass x = leftClass y then 1 else 0) +
    (if B x ∧ B y ∧ rightClass x = rightClass y then 1 else 0)

theorem endpointRow_mul_apply (M : Matrix G.Vertex G.Vertex ℝ)
    (h : TypedRelationCarrier G r S) (y : G.Vertex) :
    (endpointRow G r S * M) h y =
      M (representedRelationPair G r S h).1.1 y +
      M (representedRelationPair G r S h).1.2 y := by
  simp [Matrix.mul_apply, endpointRow, add_mul, Finset.sum_add_distrib]

/-- The endpoint Gram has one contribution for each matching coarse label.
There is no fine-cover multiplicity to count. -/
theorem endpointGram_apply
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (h k : TypedRelationCarrier G r S) :
    (endpointRow G r S * inputParabolics G A B leftClass rightClass *
      (endpointRow G r S).transpose) h k =
      (if (productClass G r S leftClass rightClass h).1 =
          (productClass G r S leftClass rightClass k).1 then 1 else 0) +
      (if (productClass G r S leftClass rightClass h).2 =
          (productClass G r S leftClass rightClass k).2 then 1 else 0) := by
  have hh := hTyped (representedRelationPair G r S h).2
  have hk := hTyped (representedRelationPair G r S k).2
  have hNotBL : ¬ B (representedRelationPair G r S h).1.1 :=
    fun hb ↦ hDisjoint _ ⟨hh.1, hb⟩
  have hNotAR : ¬ A (representedRelationPair G r S h).1.2 :=
    fun ha ↦ hDisjoint _ ⟨ha, hh.2⟩
  have kNotBL : ¬ B (representedRelationPair G r S k).1.1 :=
    fun hb ↦ hDisjoint _ ⟨hk.1, hb⟩
  have kNotAR : ¬ A (representedRelationPair G r S k).1.2 :=
    fun ha ↦ hDisjoint _ ⟨ha, hk.2⟩
  rw [Matrix.mul_apply]
  simp_rw [endpointRow_mul_apply]
  simp [Matrix.transpose_apply, endpointRow, mul_add, Finset.sum_add_distrib,
    inputParabolics, hh.1, hh.2, hk.1, hk.2,
    hNotBL, hNotAR, kNotBL, kNotAR, productClass]
  split_ifs <;> norm_num

/-- Selecting value two gives exactly the partial product parabolic. -/
theorem endpointGram_eq_two_iff
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (h k : TypedRelationCarrier G r S) :
    (endpointRow G r S * inputParabolics G A B leftClass rightClass *
      (endpointRow G r S).transpose) h k = 2 ↔
      productClass G r S leftClass rightClass h =
        productClass G r S leftClass rightClass k := by
  rw [endpointGram_apply G r S A B leftClass rightClass hTyped hDisjoint]
  rw [Prod.mk.injEq]
  split_ifs <;> simp_all
  norm_num

/-- The same exact selector after one common anchor inflation.  Only the
anchor map is onto; the partial tuple labels remain arbitrary. -/
theorem anchoredEndpointGram_eq_two_iff
    {F : Type*} [Fintype F] [DecidableEq F]
    (anchorClass : F → G.Vertex)
    (hAnchor : Function.Surjective anchorClass)
    (hTyped : ∀ {x y}, S x y → A x ∧ B y)
    (hDisjoint : ∀ x, ¬ (A x ∧ B x))
    (h k : TypedRelationCarrier G r S) :
    let R := BiBlockQuotient.inflate id anchorClass (endpointRow G r S)
    let E := inflate anchorClass (inputParabolics G A B leftClass rightClass)
    (R * normalizer anchorClass * E * normalizer anchorClass * R.transpose) h k = 2 ↔
      productClass G r S leftClass rightClass h =
        productClass G r S leftClass rightClass k := by
  dsimp only
  rw [inflate_sandwich_normalized id anchorClass hAnchor]
  exact endpointGram_eq_two_iff G r S A B leftClass rightClass hTyped hDisjoint h k

end ILGTower.Algebra.PhysicalPartialTupleCover
