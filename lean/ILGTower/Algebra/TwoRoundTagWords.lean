import ILGTower.Algebra.RecoveredFourStepTagTransport

/-!
# Two physical rounds of canonical tag words

Two applications of the checked four-step construction give four tag words
on actual eighth-line vertices.  The dependent carrier below remembers a
first-round physical tag vertex and a second-round tag whose root is exactly
that vertex.  Its class map onto `V(G) × Bool × Bool` is surjective, its
forgetful map into `L⁸(G)` is injective, the within-bit restriction is the
literal class parabolic, and every twice-lifted matrix retains its root value.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.TwoRoundTagWords

open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourLineTagBlocks
open ILGTower.Algebra.FourLineTagFusion
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.RecoveredFourLineTagFusion
open ILGTower.Algebra.RecoveredFourStepTagTransport
open ILGTower.FourStepTagGeometry

universe u

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (G : SimpleGraph X) [DecidableRel G.Adj]

local instance lineAdjDecidable : DecidableRel G.lineGraph.Adj :=
  Classical.decRel _

local instance lineTwoAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.Adj :=
  Classical.decRel _

local instance lineThreeAdjDecidable :
    DecidableRel G.lineGraph.lineGraph.lineGraph.Adj :=
  Classical.decRel _

/-- The graph after one four-step tag round. -/
abbrev OnceGraph :=
  G.lineGraph.lineGraph.lineGraph.lineGraph

local instance onceAdjDecidable : DecidableRel (OnceGraph G).Adj :=
  Classical.decRel _

local instance onceVertexFintype : Fintype (LineFourVertex G) :=
  G.lineGraph.lineGraph.lineGraph.fintypeEdgeSet

local instance onceVertexDecidableEq : DecidableEq (LineFourVertex G) :=
  Classical.decEq _

/-! ## Within-bit restriction of an arbitrary one-round lift -/

/-- Keep only the two within-tag diagonal blocks of a simultaneous lift. -/
def withinTagLift (M : Matrix X X ℝ) :
    Matrix (LineFourVertex G) (LineFourVertex G) ℝ :=
  tagValueSelector G 4 * fourStepTagLift G M * tagValueSelector G 4 +
    tagValueSelector G 1 * fourStepTagLift G M * tagValueSelector G 1

/-- Coherent syntax for restricting a recovered simultaneous lift to its two
within-tag blocks. -/
def withinTagRestrictionTerm
    (qTagGram qAll : CoherentTerm) : CoherentTerm :=
  let Z4 := RecoveredFourLineTagFusion.tagSelectorTerm 4 qTagGram
  let Z1 := RecoveredFourLineTagFusion.tagSelectorTerm 1 qTagGram
  .add (.mul (.mul Z4 qAll) Z4) (.mul (.mul Z1 qAll) Z1)

theorem withinTagRestrictionTerm_matrix
    (M : Matrix X X ℝ) (qTagGram qAll : CoherentTerm)
    (hTag : CoherentTerm.matrixEval
      G.lineGraph.lineGraph.lineGraph.lineGraph.Adj qTagGram = tagGram G)
    (hAll : CoherentTerm.matrixEval
      G.lineGraph.lineGraph.lineGraph.lineGraph.Adj qAll =
        fourStepTagLift G M) :
    CoherentTerm.matrixEval G.lineGraph.lineGraph.lineGraph.lineGraph.Adj
        (withinTagRestrictionTerm qTagGram qAll) = withinTagLift G M := by
  unfold withinTagRestrictionTerm withinTagLift
  simp only [CoherentTerm.matrixEval]
  rw [RecoveredFourLineTagFusion.tagSelectorTerm_matrix G 4 qTagGram hTag,
    RecoveredFourLineTagFusion.tagSelectorTerm_matrix G 1 qTagGram hTag,
    hAll]

private theorem internal_not_boundary
    {u v : X} {t : LineFourVertex G}
    (hu : IsInternalAt G u t) (hv : IsBoundaryAt G v t) : False := by
  have hFour := (tagGram_diag_eq_four_iff G t).mpr ⟨u, hu⟩
  have hOne := (tagGram_diag_eq_one_iff G t).mpr ⟨v, hv⟩
  linarith

private theorem internal_selectors
    {u : X} {t : LineFourVertex G} (h : IsInternalAt G u t) :
    tagValueSelector G 4 t t = 1 ∧ tagValueSelector G 1 t t = 0 := by
  rw [tagValueSelector_four_diag, tagValueSelector_one_diag]
  have hI : ∃ w, IsInternalAt G w t := ⟨u, h⟩
  have hB : ¬ ∃ w, IsBoundaryAt G w t := by
    rintro ⟨w, hw⟩
    exact internal_not_boundary G h hw
  simp [hI, hB]

private theorem boundary_selectors
    {u : X} {t : LineFourVertex G} (h : IsBoundaryAt G u t) :
    tagValueSelector G 4 t t = 0 ∧ tagValueSelector G 1 t t = 1 := by
  rw [tagValueSelector_four_diag, tagValueSelector_one_diag]
  have hB : ∃ w, IsBoundaryAt G w t := ⟨u, h⟩
  have hI : ¬ ∃ w, IsInternalAt G w t := by
    rintro ⟨w, hw⟩
    exact internal_not_boundary G hw h
  simp [hI, hB]

private theorem diagonal_sandwich_apply
    (Z M : Matrix (LineFourVertex G) (LineFourVertex G) ℝ)
    (hZ : ∀ t s, t ≠ s → Z t s = 0)
    (t s : LineFourVertex G) :
    (Z * M * Z) t s = Z t t * M t s * Z s s := by
  classical
  rw [Matrix.mul_apply]
  calc
    (∑ x, (Z * M) t x * Z x s) = (Z * M) t s * Z s s := by
      rw [Finset.sum_eq_single s]
      · intro x _hx hxs
        rw [hZ x s hxs]
        ring
      · intro hs
        exact (hs (Finset.mem_univ s)).elim
    _ = Z t t * M t s * Z s s := by
      rw [Matrix.mul_apply, Finset.sum_eq_single t]
      · intro x _hx hxt
        rw [hZ t x hxt.symm]
        ring
      · intro ht
        exact (ht (Finset.mem_univ t)).elim

private theorem selector_offdiag (a : ℝ) (t s : LineFourVertex G)
    (h : t ≠ s) : tagValueSelector G a t s = 0 := by
  rw [tagValueSelector_apply]
  simp [h]

/-- Restricted to physical one-round tags, the within-tag matrix preserves
the old value exactly when the tag bits agree. -/
theorem withinTagLift_forget_apply
    (M : Matrix X X ℝ) (a b : TaggedCarrier G) :
    withinTagLift G M (forget G a) (forget G b) =
      if (tagClass G a).2 = (tagClass G b).2 then
        M (tagClass G a).1 (tagClass G b).1 else 0 := by
  classical
  unfold withinTagLift
  rw [Matrix.add_apply,
    diagonal_sandwich_apply G _ _ (selector_offdiag G 4) _ _,
    diagonal_sandwich_apply G _ _ (selector_offdiag G 1) _ _,
    fourStepTagLift_forget_apply]
  cases a with
  | inl a =>
      cases b with
      | inl b =>
          have ha := internal_selectors G a.2
          have hb := internal_selectors G b.2
          simp only [forget, tagClass]
          rw [ha.1, hb.1, ha.2, hb.2]
          simp
      | inr b =>
          have ha := internal_selectors G a.2
          have hb := boundary_selectors G b.2
          simp only [forget, tagClass]
          rw [ha.1, hb.1, ha.2, hb.2]
          simp
  | inr a =>
      cases b with
      | inl b =>
          have ha := boundary_selectors G a.2
          have hb := internal_selectors G b.2
          simp only [forget, tagClass]
          rw [ha.1, hb.1, ha.2, hb.2]
          simp
      | inr b =>
          have ha := boundary_selectors G a.2
          have hb := boundary_selectors G b.2
          simp only [forget, tagClass]
          rw [ha.1, hb.1, ha.2, hb.2]
          simp

/-! ## The actual eighth-line four-word carrier -/

/-- A second-round tag whose root is exactly the chosen first-round tag
vertex. -/
def TwoRoundTaggedCarrier :=
  {p : TaggedCarrier G × TaggedCarrier (OnceGraph G) //
    (tagClass (OnceGraph G) p.2).1 = forget G p.1}

noncomputable instance twoRoundTaggedCarrierFintype :
    Fintype (TwoRoundTaggedCarrier G) := by
  classical
  exact Fintype.subtype
    (Finset.univ.filter (fun p :
      TaggedCarrier G × TaggedCarrier (OnceGraph G) ↦
        (tagClass (OnceGraph G) p.2).1 = forget G p.1)) (by simp)

noncomputable instance twoRoundTaggedCarrierDecidableEq :
    DecidableEq (TwoRoundTaggedCarrier G) :=
  Classical.decEq _

/-- Four-word class map. -/
def twoRoundTagClass : TwoRoundTaggedCarrier G → X × (Bool × Bool) :=
  fun p ↦ ((tagClass G p.1.1).1,
    ((tagClass G p.1.1).2, (tagClass (OnceGraph G) p.1.2).2))

/-- Forget into the actual vertex carrier of `L⁸(G)`. -/
def twoRoundForget : TwoRoundTaggedCarrier G →
    LineFourVertex (OnceGraph G) :=
  fun p ↦ forget (OnceGraph G) p.1.2

theorem twoRoundForget_injective :
    Function.Injective (twoRoundForget G) := by
  intro p q hpq
  have hSecond : p.1.2 = q.1.2 :=
    forget_injective (OnceGraph G) hpq
  have hFirstForget : forget G p.1.1 = forget G q.1.1 := by
    calc
      forget G p.1.1 = (tagClass (OnceGraph G) p.1.2).1 := p.2.symm
      _ = (tagClass (OnceGraph G) q.1.2).1 := by rw [hSecond]
      _ = forget G q.1.1 := q.2
  have hFirst : p.1.1 = q.1.1 := forget_injective G hFirstForget
  apply Subtype.ext
  exact Prod.ext hFirst hSecond

/-- Every root and every two-bit word has a physical eighth-line
representative. -/
private theorem degree_eq_of_neighborFintypes
    {Z : Type u} (F : SimpleGraph Z) (z : Z)
    (i j : Fintype (F.neighborSet z)) :
    @SimpleGraph.degree Z F z i = @SimpleGraph.degree Z F z j := by
  calc
    @SimpleGraph.degree Z F z i = @Fintype.card (F.neighborSet z) i :=
      (@SimpleGraph.card_neighborSet_eq_degree Z F z i).symm
    _ = @Fintype.card (F.neighborSet z) j :=
      @Fintype.card_congr _ _ i j (Equiv.refl _)
    _ = @SimpleGraph.degree Z F z j :=
      @SimpleGraph.card_neighborSet_eq_degree Z F z j

set_option maxHeartbeats 1000000 in
-- Four definitional line-graph reductions otherwise exhaust the project default.
theorem onceGraph_minDegree_five
    (hDegree : ∀ u, 5 ≤ G.degree u) :
    ∀ x, 5 ≤ (OnceGraph G).degree x := by
  let K : FiniteSimpleGraph :=
    { Vertex := X
      graph := G
      vertexFintype := inferInstance }
  have hDegreeK : ILGTower.NestedCenterBlocks.MinDegreeAtLeast K 5 := by
    intro x
    calc
      5 ≤ @SimpleGraph.degree X G x
          (inferInstance : Fintype (G.neighborSet x)) := hDegree x
      _ = _ :=
        degree_eq_of_neighborFintypes G x _ _
  have h := HighDegreeTail.minDegree_five_iteratedLineGraph K hDegreeK 4
  intro x
  have hx := h x
  calc
    5 ≤ _ := hx
    _ = @SimpleGraph.degree (LineFourVertex G) (OnceGraph G) x _ :=
      degree_eq_of_neighborFintypes (OnceGraph G) x _ _

/-- Every root and every two-bit word has a physical eighth-line
representative.  The one root minimum-degree hypothesis supplies both tag
rounds. -/
theorem twoRoundTagClass_surjective
    (hDegree : ∀ u, 5 ≤ G.degree u) :
    Function.Surjective (twoRoundTagClass G) := by
  rintro ⟨u, b₁, b₂⟩
  obtain ⟨a, ha⟩ := tagClass_surjective G hDegree (u, b₁)
  obtain ⟨b, hb⟩ := tagClass_surjective (OnceGraph G)
    (onceGraph_minDegree_five G hDegree)
    (forget G a, b₂)
  refine ⟨⟨(a, b), ?_⟩, ?_⟩
  · exact congrArg Prod.fst hb
  · simp only [twoRoundTagClass, ha, hb]

/-- The twice-lifted arbitrary matrix retains its original root value on the
physical four-word carrier. -/
theorem twoRoundTagLift_forget_apply
    (M : Matrix X X ℝ) (p q : TwoRoundTaggedCarrier G) :
    fourStepTagLift (OnceGraph G) (fourStepTagLift G M)
        (twoRoundForget G p) (twoRoundForget G q) =
      M (twoRoundTagClass G p).1 (twoRoundTagClass G q).1 := by
  change fourStepTagLift (OnceGraph G) (fourStepTagLift G M)
      (forget (OnceGraph G) p.1.2) (forget (OnceGraph G) q.1.2) = _
  rw [fourStepTagLift_forget_apply (OnceGraph G)]
  rw [p.2, q.2]
  exact fourStepTagLift_forget_apply G M p.1.1 q.1.1

/-- Four-word parabolic on `L⁸(G)`. -/
def twoRoundTaggedParabolic :
    Matrix (LineFourVertex (OnceGraph G))
      (LineFourVertex (OnceGraph G)) ℝ :=
  withinTagLift (OnceGraph G) (taggedParabolicMatrix G)

/-- Exact class-map bridge for the four-word parabolic. -/
theorem twoRoundTaggedParabolic_forget_apply
    (p q : TwoRoundTaggedCarrier G) :
    twoRoundTaggedParabolic G (twoRoundForget G p) (twoRoundForget G q) =
      if twoRoundTagClass G p = twoRoundTagClass G q then 1 else 0 := by
  classical
  rw [twoRoundTaggedParabolic]
  change withinTagLift (OnceGraph G) (taggedParabolicMatrix G)
      (forget (OnceGraph G) p.1.2) (forget (OnceGraph G) q.1.2) = _
  rw [withinTagLift_forget_apply]
  rw [p.2, q.2, taggedParabolicMatrix_forget_apply]
  by_cases hFirst : tagClass G p.1.1 = tagClass G q.1.1
  · have hRoot : (tagClass G p.1.1).1 = (tagClass G q.1.1).1 :=
      congrArg Prod.fst hFirst
    have hBit₁ : (tagClass G p.1.1).2 = (tagClass G q.1.1).2 :=
      congrArg Prod.snd hFirst
    by_cases hBit₂ : (tagClass (OnceGraph G) p.1.2).2 =
        (tagClass (OnceGraph G) q.1.2).2
    · have hClass : twoRoundTagClass G p = twoRoundTagClass G q := by
        unfold twoRoundTagClass
        rw [hRoot, hBit₁, hBit₂]
      simp [hFirst, hBit₂, hClass]
    · have hClass : twoRoundTagClass G p ≠ twoRoundTagClass G q := by
        intro h
        exact hBit₂ (congrArg (fun z ↦ z.2.2) h)
      simp [hBit₂, hClass]
  · have hClass : twoRoundTagClass G p ≠ twoRoundTagClass G q := by
      intro h
      unfold twoRoundTagClass at h
      apply hFirst
      apply Prod.ext
      · exact congrArg (fun z ↦ z.1) h
      · exact congrArg (fun z ↦ z.2.1) h
    simp [hFirst, hClass]

/-- Restriction is literally identity inflation along the four-word class
map. -/
theorem twoRoundTaggedParabolic_restrict_eq_inflate_one :
    (fun p q : TwoRoundTaggedCarrier G ↦
      twoRoundTaggedParabolic G (twoRoundForget G p) (twoRoundForget G q)) =
      inflate (twoRoundTagClass G)
        (1 : Matrix (X × (Bool × Bool)) (X × (Bool × Bool)) ℝ) := by
  ext p q
  rw [twoRoundTaggedParabolic_forget_apply]
  exact (inflate_one_apply (twoRoundTagClass G) p q).symm

end ILGTower.Algebra.TwoRoundTagWords
