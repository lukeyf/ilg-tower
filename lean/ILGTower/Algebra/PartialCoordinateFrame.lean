import ILGTower.Algebra.CommonRootBinaryCopy

/-!
# Partial coordinate frames on actual line-graph carriers

A frame uses one common root sort and a possibly partial tuple sort. All
relations are ordinary coherent terms with global ambient matrix semantics:
vertices outside a sort have zero rows and columns in its relations. Only the
root-label map is required to be onto. A requested tuple witness is separate.

The binary-copy labels below are recovered from the actual injective physical
tag carrier. They give global, rather than carrier-restricted, corner formulas
and provide the base frame after four line transformations.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PartialCoordinateFrame

open ILGProof.BackwardTransfer
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.CommonRootBinaryCopy
open ILGTower.Algebra.FourStepTagTransport
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v w z

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance finiteVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance finiteAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- A matrix on labelled selected sorts, extended by zero everywhere else. -/
def optionMatrix {A : Type u} {B : Type v} {C : Type w} {D : Type z}
    (left : A → Option C) (right : B → Option D) (M : C → D → ℝ) :
    Matrix A B ℝ :=
  fun a b ↦ match left a, right b with
    | some c, some d => M c d
    | _, _ => 0

/-- The finite terms are shared by source and target frames. -/
structure FrameTerms (m : Nat) where
  tupleEq : CoherentTerm
  rootEq : CoherentTerm
  rootAdj : CoherentTerm
  coordinate : Fin m → CoherentTerm

/-- One common-root partial coordinate frame. No tuple-surjectivity field
appears: a construction may retain only the tuples needed for one witness. -/
structure Frame (root : FiniteSimpleGraph.{u}) (ambient : FiniteSimpleGraph.{v})
    (m : Nat) (terms : FrameTerms m) where
  tupleLabel : ambient.Vertex → Option (Fin m → root.Vertex)
  rootLabel : ambient.Vertex → Option root.Vertex
  root_surjective : ∀ x, ∃ p, rootLabel p = some x
  domains_disjoint : ∀ p t x, tupleLabel p = some t → rootLabel p = some x → False
  tupleEq_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.tupleEq =
    optionMatrix tupleLabel tupleLabel (fun t s ↦ if t = s then 1 else 0)
  rootEq_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.rootEq =
    optionMatrix rootLabel rootLabel (fun x y ↦ if x = y then 1 else 0)
  rootAdj_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.rootAdj =
    optionMatrix rootLabel rootLabel (fun x y ↦ if root.graph.Adj x y then 1 else 0)
  coordinate_spec : ∀ i,
    CoherentTerm.matrixEval ambient.graph.Adj (terms.coordinate i) =
      optionMatrix tupleLabel rootLabel (fun t x ↦ if t i = x then 1 else 0)

/-- A source witness does not assert the existence of any other tuple. -/
def Frame.Represents {root : FiniteSimpleGraph.{u}} {ambient : FiniteSimpleGraph.{v}}
    {m : Nat} {terms : FrameTerms m} (F : Frame root ambient m terms)
    (t : Fin m → root.Vertex) : Prop :=
  ∃ p, F.tupleLabel p = some t

section PhysicalLabels

variable {X : Type u} [Fintype X] [DecidableEq X]
variable (K : SimpleGraph X) [DecidableRel K.Adj]

local instance lineAdjDecidable : DecidableRel K.lineGraph.Adj := Classical.decRel _
local instance lineTwoAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineThreeAdjDecidable :
    DecidableRel K.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance lineFourVertexDecidableEq :
    DecidableEq (LineFourVertex K) := Classical.decEq _

/-- The unique tag class of an actual fourth-line vertex, or `none` outside
the physical tagged carrier. -/
def physicalTagLabel (p : LineFourVertex K) : Option (X × Bool) :=
  if h : ∃ a : TaggedCarrier K, forget K a = p then
    some (tagClass K (Classical.choose h)) else none

theorem physicalTagLabel_forget (a : TaggedCarrier K) :
    physicalTagLabel K (forget K a) = some (tagClass K a) := by
  have h : ∃ b : TaggedCarrier K, forget K b = forget K a := ⟨a, rfl⟩
  unfold physicalTagLabel
  rw [dif_pos h]
  exact congrArg (fun b ↦ some (tagClass K b))
    (forget_injective K (Classical.choose_spec h))

/-- Global selected root label for one of the two tags. -/
def tagRootLabel (i : Bool) (p : LineFourVertex K) : Option X :=
  (physicalTagLabel K p).bind fun xi ↦ if xi.2 = i then some xi.1 else none

theorem tagRootLabel_forget (i : Bool) (a : TaggedCarrier K) :
    tagRootLabel K i (forget K a) =
      if (tagClass K a).2 = i then some (tagClass K a).1 else none := by
  simp [tagRootLabel, physicalTagLabel_forget]

theorem tagRootLabel_none_of_not_physical (i : Bool) (p : LineFourVertex K)
    (hp : ¬ ∃ a : TaggedCarrier K, forget K a = p) :
    tagRootLabel K i p = none := by
  simp [tagRootLabel, physicalTagLabel, hp]

/-- Every root vertex is still represented in each global tag sort. -/
theorem tagRootLabel_surjective
    (hDegree : ∀ x, 5 ≤ K.degree x) (i : Bool) (x : X) :
    ∃ p, tagRootLabel K i p = some x := by
  obtain ⟨a, ha⟩ := tagClass_surjective K hDegree (x, i)
  exact ⟨forget K a, by simp [tagRootLabel_forget, ha]⟩

theorem tagRootLabel_disjoint (p : LineFourVertex K) (x y : X)
    (hx : tagRootLabel K false p = some x)
    (hy : tagRootLabel K true p = some y) : False := by
  unfold tagRootLabel at hx hy
  cases h : physicalTagLabel K p with
  | none => simp [h] at hx
  | some xi =>
      rcases xi with ⟨z, i⟩
      cases i <;> simp [h] at hx hy

/-- Global corner semantics, including all vertices outside the physical
tagged carrier. This is the provenance bridge needed by a frame successor. -/
theorem cornerLift_eq_optionMatrix (i j : Bool) (M : Matrix X X ℝ) :
    cornerLift K i j M = optionMatrix (tagRootLabel K i) (tagRootLabel K j) M := by
  ext p q
  by_cases hp : ∃ a : TaggedCarrier K, forget K a = p
  · obtain ⟨a, rfl⟩ := hp
    by_cases hq : ∃ b : TaggedCarrier K, forget K b = q
    · obtain ⟨b, rfl⟩ := hq
      rw [cornerLift_forget_apply]
      simp only [optionMatrix, tagRootLabel_forget]
      split_ifs <;> simp_all
    · have hZero : cornerLift K i j M (forget K a) q = 0 := by
        by_contra h
        obtain ⟨b, hb, _⟩ := (cornerLift_ne_zero_has_representatives K i j M _ _ h).2
        exact hq ⟨b, hb⟩
      rw [hZero]
      simp [optionMatrix, tagRootLabel_none_of_not_physical K j q hq]
  · have hZero : cornerLift K i j M p q = 0 := by
      by_contra h
      obtain ⟨a, ha, _⟩ := (cornerLift_ne_zero_has_representatives K i j M _ _ h).1
      exact hp ⟨a, ha⟩
    rw [hZero]
    simp [optionMatrix, tagRootLabel_none_of_not_physical K i p hp]

/-- Copy an arbitrary old partial label map into one physical tag. -/
def copyLabel {C : Type v} (i : Bool) (label : X → Option C)
    (p : LineFourVertex K) : Option C :=
  (tagRootLabel K i p).bind label

/-- Binary copying preserves every old labelled matrix with zero support
outside its selected source and target sorts. -/
theorem cornerLift_optionMatrix
    {C : Type v} {D : Type w} (i j : Bool)
    (left : X → Option C) (right : X → Option D) (M : C → D → ℝ) :
    cornerLift K i j (optionMatrix left right M) =
      optionMatrix (copyLabel K i left) (copyLabel K j right) M := by
  rw [cornerLift_eq_optionMatrix]
  ext p q
  unfold optionMatrix copyLabel
  cases tagRootLabel K i p with
  | none => rfl
  | some x =>
      cases tagRootLabel K j q with
      | none =>
          dsimp only [Option.bind]
          cases left x <;> rfl
      | some y => rfl

theorem copyLabel_representative {C : Type v}
    (hDegree : ∀ x, 5 ≤ K.degree x) (i : Bool) (label : X → Option C)
    (x : X) (c : C) (hx : label x = some c) :
    ∃ p, copyLabel K i label p = some c := by
  obtain ⟨p, hp⟩ := tagRootLabel_surjective K hDegree i x
  exact ⟨p, by simp [copyLabel, hp, hx]⟩

theorem copyLabel_disjoint {C : Type v} {D : Type w}
    (left : X → Option C) (right : X → Option D)
    (p : LineFourVertex K) (c : C) (d : D)
    (hc : copyLabel K false left p = some c)
    (hd : copyLabel K true right p = some d) : False := by
  unfold copyLabel at hc hd
  cases hLeft : tagRootLabel K false p with
  | none => simp [hLeft] at hc
  | some x =>
      cases hRight : tagRootLabel K true p with
      | none => simp [hRight] at hd
      | some y => exact tagRootLabel_disjoint K p x y hLeft hRight

end PhysicalLabels

end ILGTower.Algebra.PartialCoordinateFrame
