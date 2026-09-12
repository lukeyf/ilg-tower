import ILGTower.Algebra.TwoRoundTagWords

/-!
# Arbitrarily many jointly aligned physical tag words

The existing one-round construction is iterated on the actual current graph.
At each successor the new tag's root is required to be exactly the previous
physical representative.  This gives an injective embedding into the literal
`4*k` line level and one common root/word class grid.  No independently chosen
class correspondence, abstract Cartesian-product carrier, or completeness
assumption enters the construction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.FinitePhysicalTagWords

open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.Algebra.RecoveredFourStepTagTransport
open ILGTower.Algebra.TwoRoundTagWords
open ILGTower.FourStepTagGeometry
open ILGTower.NestedCenterBlocks

universe u v w

local instance tagWordVertexDecidableEq (K : FiniteSimpleGraph.{u}) :
    DecidableEq K.Vertex := Classical.decEq _

local instance tagWordAdjDecidable (K : FiniteSimpleGraph.{u}) :
    DecidableRel K.graph.Adj := Classical.decRel _

/-- A literal four-line window, retaining convenient definitional equality. -/
def tagGraph (G : FiniteSimpleGraph.{u}) : Nat → FiniteSimpleGraph.{u}
  | 0 => G
  | k + 1 => (tagGraph G k).lineGraph.lineGraph.lineGraph.lineGraph

theorem tagGraph_eq_iteratedLineGraph (G : FiniteSimpleGraph.{u}) (k : Nat) :
    tagGraph G k = G.iteratedLineGraph (4 * k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Nat.mul_succ, FiniteSimpleGraph.iteratedLineGraph_add]
      change (tagGraph G k).lineGraph.lineGraph.lineGraph.lineGraph =
        (G.iteratedLineGraph (4 * k)).lineGraph.lineGraph.lineGraph.lineGraph
      rw [ih]

/-- Words are grown by appending one bit, so no numerical coding choices
are needed in the physical carrier construction. -/
def Word : Nat → Type
  | 0 => PUnit
  | k + 1 => Word k × Bool

instance wordFintype : (k : Nat) → Fintype (Word k)
  | 0 => inferInstanceAs (Fintype PUnit)
  | k + 1 => @instFintypeProd (Word k) Bool (wordFintype k) inferInstance

/-- Data of an actual physical stage.  The embedding is into the current
line graph; the label only records the already determined root and tag word. -/
structure Stage (G : FiniteSimpleGraph.{u}) (k : Nat) where
  Carrier : Type u
  carrierFintype : Fintype Carrier
  embedding : Carrier ↪ (tagGraph G k).Vertex
  label : Carrier → G.Vertex × Word k

attribute [instance] Stage.carrierFintype

/-- Add the next physical tag, requiring its root to coincide with the
previous physical representative. -/
def nextStage {G : FiniteSimpleGraph.{u}} {k : Nat}
    (S : Stage G k) : Stage G (k + 1) := by
  classical
  let K := tagGraph G k
  let C := {p : S.Carrier × TaggedCarrier K.graph //
    (tagClass K.graph p.2).1 = S.embedding p.1}
  letI : Fintype C := Fintype.ofFinite _
  refine
    { Carrier := C
      carrierFintype := inferInstance
      embedding :=
        { toFun := fun p ↦ forget K.graph p.1.2
          inj' := ?_ }
      label := fun p ↦ ((S.label p.1.1).1,
        ((S.label p.1.1).2, (tagClass K.graph p.1.2).2)) }
  intro p q hpq
  have hSecond : p.1.2 = q.1.2 := forget_injective K.graph hpq
  have hFirst : p.1.1 = q.1.1 := by
    apply S.embedding.injective
    calc
      S.embedding p.1.1 = (tagClass K.graph p.1.2).1 := p.2.symm
      _ = (tagClass K.graph q.1.2).1 := by rw [hSecond]
      _ = S.embedding q.1.1 := q.2
  exact Subtype.ext (Prod.ext hFirst hSecond)

/-- The iterated physical stages, beginning with the root vertices. -/
def stage (G : FiniteSimpleGraph.{u}) : (k : Nat) → Stage G k
  | 0 =>
      { Carrier := G.Vertex
        carrierFintype := inferInstance
        embedding := Function.Embedding.refl _
        label := fun x ↦ (x, PUnit.unit) }
  | k + 1 => nextStage (stage G k)

/-- The constructed carrier embeds in the literal `4*k` line graph. -/
def physicalEmbedding (G : FiniteSimpleGraph.{u}) (k : Nat) :
    (stage G k).Carrier ↪ (G.iteratedLineGraph (4 * k)).Vertex :=
  (stage G k).embedding.trans
    (Equiv.cast (congrArg FiniteSimpleGraph.Vertex
      (tagGraph_eq_iteratedLineGraph G k))).toEmbedding

theorem tagGraph_minDegree_five
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5) (k : Nat) :
    MinDegreeAtLeast (tagGraph G k) 5 := by
  rw [tagGraph_eq_iteratedLineGraph]
  exact HighDegreeTail.minDegree_five_iteratedLineGraph G hDegree (4 * k)

/-- Every root vertex and every word has a physical representative at the
same line depth.  The previous representative is matched by literal equality
to the next tag's root, rather than by an independently chosen class map. -/
theorem stage_label_surjective
    (G : FiniteSimpleGraph.{u}) (hDegree : MinDegreeAtLeast G 5) :
    ∀ k, Function.Surjective (stage G k).label := by
  intro k
  induction k with
  | zero =>
      rintro ⟨x, word⟩
      cases word
      exact ⟨x, rfl⟩
  | succ k ih =>
      rintro ⟨x, word, bit⟩
      obtain ⟨a, ha⟩ := ih (x, word)
      obtain ⟨b, hb⟩ := tagClass_surjective (tagGraph G k).graph
        (tagGraph_minDegree_five G hDegree k)
        ((stage G k).embedding a, bit)
      refine ⟨⟨(a, b), congrArg Prod.fst hb⟩, ?_⟩
      change ((stage G k).label a |>.1,
        ((stage G k).label a |>.2, (tagClass (tagGraph G k).graph b).2)) = _
      rw [ha, hb]
      rfl

/-- Matrix lift through the very same physical stages. -/
def matrixLift (G : FiniteSimpleGraph.{u}) :
    (k : Nat) → Matrix G.Vertex G.Vertex ℝ →
      Matrix (tagGraph G k).Vertex (tagGraph G k).Vertex ℝ
  | 0, M => M
  | k + 1, M => fourStepTagLift (tagGraph G k).graph (matrixLift G k M)

/-- Every ordered tag rectangle retains the original matrix entry, for any
number of physical tag rounds. -/
theorem matrixLift_embedding_apply
    (G : FiniteSimpleGraph.{u}) (k : Nat) (M : Matrix G.Vertex G.Vertex ℝ)
    (p q : (stage G k).Carrier) :
    matrixLift G k M ((stage G k).embedding p) ((stage G k).embedding q) =
      M ((stage G k).label p).1 ((stage G k).label q).1 := by
  induction k with
  | zero => rfl
  | succ k ih =>
      change fourStepTagLift (tagGraph G k).graph (matrixLift G k M)
        (forget (tagGraph G k).graph p.1.2)
        (forget (tagGraph G k).graph q.1.2) = _
      rw [fourStepTagLift_forget_apply, p.2, q.2]
      exact ih p.1.1 q.1.1

end ILGTower.Algebra.FinitePhysicalTagWords
