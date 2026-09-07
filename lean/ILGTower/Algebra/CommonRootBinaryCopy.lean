import ILGTower.Algebra.RecoveredFourStepTagTransport

/-!
# One physical binary copy for a common root sort

The four-step tag lift copies a finite family through one actual carrier in
the fourth line graph. This file restricts each family member to its requested
ordered tag rectangle. The entries on that carrier are exactly the old entries,
with zero outside the requested rectangle. Diagonal extraction supplies the
selected tuple and root domains; these are disjoint even if their old domains
overlap. Every selected old vertex has a representative in either requested tag.

No surjectivity of a tuple-label map, product compiler, or auxiliary coherent
algebra is assumed. Coherent provenance comes from the recovered shared tag
package and its common tag-Gram selectors.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.CommonRootBinaryCopy

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourLineTagBlocks
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.RecoveredFourLineTagFusion
open ILGTower.Algebra.RecoveredFourStepTagTransport
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v w

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

/-- Tag zero is internal; tag one is boundary. -/
def tagValue : Bool → ℝ
  | false => 4
  | true => 1

/-- Restriction of an already shared lift to one ordered tag rectangle. -/
def cornerTerm (i j : Bool) (qGram qLift : CoherentTerm) : CoherentTerm :=
  .mul (.mul (tagSelectorTerm (tagValue i) qGram) qLift)
    (tagSelectorTerm (tagValue j) qGram)

/-- The domain of a selected copied parabolic is its diagonal support. -/
def copiedDomainTerm (qCorner : CoherentTerm) : CoherentTerm :=
  .hadamard .identity qCorner

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (K : SimpleGraph X) [DecidableRel K.Adj]

local instance lineAdjDecidable : DecidableRel K.lineGraph.Adj :=
  Classical.decRel _
local instance lineTwoAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineThreeAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineFourVertexDecidableEq :
    DecidableEq (LineFourVertex K) := Classical.decEq _

/-- A canonical diagonal tag mask on the actual fourth line graph. -/
def tagMask (i : Bool) : Matrix (LineFourVertex K) (LineFourVertex K) ℝ :=
  tagValueSelector K (tagValue i)

/-- The exact ambient corner, with both masks included. -/
def cornerLift (i j : Bool) (M : Matrix X X ℝ) :
    Matrix (LineFourVertex K) (LineFourVertex K) ℝ :=
  tagMask K i * fourStepTagLift K M * tagMask K j

theorem cornerTerm_matrix
    (i j : Bool) (M : Matrix X X ℝ) (qGram qLift : CoherentTerm)
    (hGram : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qGram = tagGram K)
    (hLift : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qLift = fourStepTagLift K M) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
      (cornerTerm i j qGram qLift) = cornerLift K i j M := by
  unfold cornerTerm cornerLift tagMask
  simp only [CoherentTerm.matrixEval]
  rw [tagSelectorTerm_matrix K _ qGram hGram,
    tagSelectorTerm_matrix K _ qGram hGram, hLift]

theorem tagMask_forget_diag (i : Bool) (a : TaggedCarrier K) :
    tagMask K i (forget K a) (forget K a) =
      if (tagClass K a).2 = i then 1 else 0 := by
  cases a with
  | inl a =>
      have hGram : tagGram K a.1.2 a.1.2 = 4 :=
        (tagGram_diag_eq_four_iff K a.1.2).mpr ⟨a.1.1, a.2⟩
      cases i <;> simp [tagMask, tagValue, tagValueSelector, forget, tagClass, hGram]
  | inr a =>
      have hGram : tagGram K a.1.2 a.1.2 = 1 :=
        (tagGram_diag_eq_one_iff K a.1.2).mpr ⟨a.1.1, a.2⟩
      cases i <;> simp [tagMask, tagValue, tagValueSelector, forget, tagClass, hGram]

theorem cornerLift_apply (i j : Bool) (M : Matrix X X ℝ)
    (t s : LineFourVertex K) :
    cornerLift K i j M t s =
      tagMask K i t t * fourStepTagLift K M t s * tagMask K j s s := by
  classical
  simp [cornerLift, tagMask, tagValueSelector,
    Matrix.diagonal_mul, Matrix.mul_diagonal]

/-- Exact entries everywhere on the physical tagged carrier, including the
zero values on the other three tag rectangles. -/
theorem cornerLift_forget_apply (i j : Bool) (M : Matrix X X ℝ)
    (a b : TaggedCarrier K) :
    cornerLift K i j M (forget K a) (forget K b) =
      if (tagClass K a).2 = i ∧ (tagClass K b).2 = j then
        M (tagClass K a).1 (tagClass K b).1 else 0 := by
  rw [cornerLift_apply, tagMask_forget_diag, tagMask_forget_diag,
    fourStepTagLift_forget_apply]
  split_ifs <;> simp_all

/-- The diagonal masks select actual physical tag vertices, not merely
abstract copies with the right entries. -/
theorem tagMask_ne_zero_has_representative (i : Bool) (t : LineFourVertex K)
    (ht : tagMask K i t t ≠ 0) :
    ∃ a : TaggedCarrier K, forget K a = t ∧ (tagClass K a).2 = i := by
  cases i with
  | false =>
      have hGram : tagGram K t t = 4 := by
        by_contra h
        simp [tagMask, tagValue, tagValueSelector, h] at ht
      obtain ⟨x, hx⟩ := (tagGram_diag_eq_four_iff K t).mp hGram
      exact ⟨Sum.inl ⟨(x, t), hx⟩, rfl, rfl⟩
  | true =>
      have hGram : tagGram K t t = 1 := by
        by_contra h
        simp [tagMask, tagValue, tagValueSelector, h] at ht
      obtain ⟨x, hx⟩ := (tagGram_diag_eq_one_iff K t).mp hGram
      exact ⟨Sum.inr ⟨(x, t), hx⟩, rfl, rfl⟩

/-- Every nonzero ambient entry belongs to the stated physical rectangle. -/
theorem cornerLift_ne_zero_has_representatives
    (i j : Bool) (M : Matrix X X ℝ) (t s : LineFourVertex K)
    (h : cornerLift K i j M t s ≠ 0) :
    (∃ a : TaggedCarrier K, forget K a = t ∧ (tagClass K a).2 = i) ∧
    (∃ b : TaggedCarrier K, forget K b = s ∧ (tagClass K b).2 = j) := by
  rw [cornerLift_apply] at h
  exact ⟨tagMask_ne_zero_has_representative K i t
      ((mul_ne_zero_iff.mp (mul_ne_zero_iff.mp h).1).1),
    tagMask_ne_zero_has_representative K j s (mul_ne_zero_iff.mp h).2⟩

/-- A selected copied domain, without assuming that the old selected sets
are disjoint or that their class-label maps are onto. -/
def InCopiedDomain (i : Bool) (selected : X → Prop) (a : TaggedCarrier K) : Prop :=
  (tagClass K a).2 = i ∧ selected (tagClass K a).1

/-- A selected old parabolic is copied as exactly the same equality of
class labels on the selected tag. The labels may represent only a partial
tuple domain; there is no onto assumption on `classOf`. -/
theorem cornerLift_selected_parabolic
    {C : Type*} [DecidableEq C]
    (i : Bool) (selected : X → Prop) (classOf : X → C)
    (E : Matrix X X ℝ)
    (hE : ∀ x y, E x y =
      if selected x ∧ selected y ∧ classOf x = classOf y then 1 else 0)
    (a b : TaggedCarrier K) :
    cornerLift K i i E (forget K a) (forget K b) =
      if InCopiedDomain K i selected a ∧ InCopiedDomain K i selected b ∧
        classOf (tagClass K a).1 = classOf (tagClass K b).1 then 1 else 0 := by
  rw [cornerLift_forget_apply, hE]
  unfold InCopiedDomain
  split_ifs <;> simp_all

/-- Every old selected vertex has a physical representative in either tag. -/
theorem exists_copied_representative
    (hDegree : ∀ x, 5 ≤ K.degree x) (i : Bool) (selected : X → Prop)
    (x : X) (hx : selected x) :
    ∃ a : TaggedCarrier K,
      InCopiedDomain K i selected a ∧ (tagClass K a).1 = x := by
  obtain ⟨a, ha⟩ := tagClass_surjective K hDegree (x, i)
  exact ⟨a, by simp [InCopiedDomain, ha, hx], by simp [ha]⟩

/-- Tag-zero tuples and tag-one roots cannot coincide as physical vertices,
even when their old selected domains overlap. -/
theorem copied_domains_physically_disjoint
    (tuples roots : X → Prop) (a b : TaggedCarrier K)
    (ha : InCopiedDomain K false tuples a)
    (hb : InCopiedDomain K true roots b) :
    forget K a ≠ forget K b := by
  intro hab
  have heq := forget_injective K hab
  subst b
  exact Bool.false_ne_true (ha.1.symm.trans hb.1)

/-- Diagonal extraction produces precisely the selected copied domain. -/
theorem copiedDomainTerm_forget_diag
    (i : Bool) (selected : X → Prop) [DecidablePred selected]
    (E : Matrix X X ℝ) (qCorner : CoherentTerm)
    (hE : ∀ x, E x x = if selected x then 1 else 0)
    (hCorner : CoherentTerm.matrixEval
      K.lineGraph.lineGraph.lineGraph.lineGraph.Adj qCorner = cornerLift K i i E)
    (a : TaggedCarrier K) :
    CoherentTerm.matrixEval K.lineGraph.lineGraph.lineGraph.lineGraph.Adj
      (copiedDomainTerm qCorner) (forget K a) (forget K a) =
      if InCopiedDomain K i selected a then 1 else 0 := by
  classical
  simp only [copiedDomainTerm, CoherentTerm.matrixEval, Matrix.hadamard_apply,
    predicateMatrix, hCorner]
  rw [cornerLift_forget_apply, hE]
  unfold InCopiedDomain
  split_ifs <;> simp_all

/-! ## One recovered finite package for arbitrary requested corners -/

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

local instance recoveredVertexDecidableEq (A : FiniteSimpleGraph) :
    DecidableEq A.Vertex := Classical.decEq _
local instance recoveredAdjDecidable (A : FiniteSimpleGraph) :
    DecidableRel A.graph.Adj := Classical.decRel _

/-- All requested corners are coherent terms on one shared actual tag
carrier, simultaneously on both graphs. In particular one may request
`(false,false)` for a partial tuple parabolic, `(true,true)` for the common
root parabolic and its identity/adjacency lifts, and `(false,true)` for every
coordinate incidence. The old matrices are otherwise arbitrary. -/
theorem exists_finite_commonRootBinaryCopyTerms
    {I : Type w} [Fintype I]
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H)
    (rootTerms : I → CoherentTerm) (corners : I → Bool × Bool) :
    ∃ (qTagged : CoherentTerm) (qCorner : I → CoherentTerm),
      CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix G.graph ∧
      CoherentTerm.matrixEval
        H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix H.graph ∧
      (∀ i, CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (corners i).1 (corners i).2
          (CoherentTerm.matrixEval G.graph.Adj (rootTerms i))) ∧
      (∀ i, CoherentTerm.matrixEval
        H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift H.graph (corners i).1 (corners i).2
          (CoherentTerm.matrixEval H.graph.Adj (rootTerms i))) := by
  obtain ⟨qTagged, qLift, hTaggedG, hTaggedH, hLiftG, hLiftH⟩ :=
    exists_finite_jointlyAlignedTagPackage_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll rootTerms
  obtain ⟨qGram, hGramG, hGramH⟩ :=
    exists_tagGramTerm_of_connected_minDegree_five_allDepth
      G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  refine ⟨qTagged, fun i ↦ cornerTerm (corners i).1 (corners i).2 qGram (qLift i),
    hTaggedG, hTaggedH, ?_, ?_⟩
  · intro i
    exact cornerTerm_matrix G.graph _ _ _ qGram (qLift i) hGramG (hLiftG i)
  · intro i
    exact cornerTerm_matrix H.graph _ _ _ qGram (qLift i) hGramH (hLiftH i)

/-- Explicit selected-domain outputs for two distinguished members of the
same finite package. Apply this with tuple corner `(false,false)` and root
corner `(true,true)`. `copiedDomainTerm_forget_diag` identifies the returned
domains, and `copied_domains_physically_disjoint` proves their disjointness.
The remaining members can include every coordinate incidence and both root
matrix lifts, without any independently chosen tag carrier. -/
theorem exists_finite_commonRootBinaryCopyTerms_with_domains
    {I : Type w} [Fintype I]
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H)
    (rootTerms : I → CoherentTerm) (corners : I → Bool × Bool)
    (tupleIndex rootIndex : I) :
    ∃ (qTagged : CoherentTerm) (qCorner : I → CoherentTerm)
      (qTupleDomain qRootDomain : CoherentTerm),
      CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix G.graph ∧
      CoherentTerm.matrixEval
        H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagged =
        taggedParabolicMatrix H.graph ∧
      (∀ i, CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (corners i).1 (corners i).2
          (CoherentTerm.matrixEval G.graph.Adj (rootTerms i))) ∧
      (∀ i, CoherentTerm.matrixEval
        H.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift H.graph (corners i).1 (corners i).2
          (CoherentTerm.matrixEval H.graph.Adj (rootTerms i))) ∧
      qTupleDomain = copiedDomainTerm (qCorner tupleIndex) ∧
      qRootDomain = copiedDomainTerm (qCorner rootIndex) := by
  obtain ⟨qTagged, qCorner, hTaggedG, hTaggedH, hCornerG, hCornerH⟩ :=
    exists_finite_commonRootBinaryCopyTerms G H hConnectedG hConnectedH
      hDegreeG hDegreeH hAll rootTerms corners
  exact ⟨qTagged, qCorner, copiedDomainTerm (qCorner tupleIndex),
    copiedDomainTerm (qCorner rootIndex),
    hTaggedG, hTaggedH, hCornerG, hCornerH, rfl, rfl⟩

end ILGTower.Algebra.CommonRootBinaryCopy
