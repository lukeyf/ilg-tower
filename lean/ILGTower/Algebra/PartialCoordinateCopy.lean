import ILGTower.Algebra.PartialCoordinateFrame

/-!
# Closing a partial-coordinate successor by one physical binary copy

An endpoint construction first yields a preframe: all common-root coordinate
identities hold globally, but the tuple and root domains may overlap. One
shared four-line copy separates the two sorts while preserving their exact
matrix entries, every root representative, and every existing tuple witness.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PartialCoordinateFrame

open ILGProof.BackwardTransfer
open ILGTower.Algebra.CommonRootBinaryCopy
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v w z

local instance copyPropDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance copyFiniteVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance copyFiniteAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- The global coordinate data immediately before separating the two sorts.
Only disjointness is omitted from `Frame`; root coverage and all ordinary
coherent matrix semantics are still explicit requirements. -/
structure PreFrame (root : FiniteSimpleGraph.{u}) (ambient : FiniteSimpleGraph.{v})
    (m : Nat) (terms : FrameTerms m) where
  tupleLabel : ambient.Vertex → Option (Fin m → root.Vertex)
  rootLabel : ambient.Vertex → Option root.Vertex
  root_surjective : ∀ x, ∃ p, rootLabel p = some x
  tupleEq_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.tupleEq =
    optionMatrix tupleLabel tupleLabel (fun t s ↦ if t = s then 1 else 0)
  rootEq_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.rootEq =
    optionMatrix rootLabel rootLabel (fun x y ↦ if x = y then 1 else 0)
  rootAdj_spec : CoherentTerm.matrixEval ambient.graph.Adj terms.rootAdj =
    optionMatrix rootLabel rootLabel (fun x y ↦ if root.graph.Adj x y then 1 else 0)
  coordinate_spec : ∀ i,
    CoherentTerm.matrixEval ambient.graph.Adj (terms.coordinate i) =
      optionMatrix tupleLabel rootLabel (fun t x ↦ if t i = x then 1 else 0)

def PreFrame.Represents
    {root : FiniteSimpleGraph.{u}} {ambient : FiniteSimpleGraph.{v}}
    {m : Nat} {terms : FrameTerms m} (P : PreFrame root ambient m terms)
    (t : Fin m → root.Vertex) : Prop := ∃ p, P.tupleLabel p = some t

/-- A finished frame can also be used as a preframe. -/
def Frame.toPreFrame
    {root : FiniteSimpleGraph.{u}} {ambient : FiniteSimpleGraph.{v}}
    {m : Nat} {terms : FrameTerms m} (F : Frame root ambient m terms) :
    PreFrame root ambient m terms where
  tupleLabel := F.tupleLabel
  rootLabel := F.rootLabel
  root_surjective := F.root_surjective
  tupleEq_spec := F.tupleEq_spec
  rootEq_spec := F.rootEq_spec
  rootAdj_spec := F.rootAdj_spec
  coordinate_spec := F.coordinate_spec

/-- A finite family containing every old coordinate and all three root/tuple
relations. -/
def copyFamilyTerm {m : Nat} (terms : FrameTerms m) : Fin m ⊕ Fin 3 → CoherentTerm
  | .inl i => terms.coordinate i
  | .inr i => if i = 0 then terms.tupleEq else
      if i = 1 then terms.rootEq else terms.rootAdj

def copyFamilyCorner {m : Nat} : Fin m ⊕ Fin 3 → Bool × Bool
  | .inl _ => (false, true)
  | .inr i => if i = 0 then (false, false) else (true, true)

def copiedFrameTerms {m : Nat} (qCorner : Fin m ⊕ Fin 3 → CoherentTerm) :
    FrameTerms m where
  tupleEq := qCorner (.inr 0)
  rootEq := qCorner (.inr 1)
  rootAdj := qCorner (.inr 2)
  coordinate := fun i ↦ qCorner (.inl i)

variable {root : FiniteSimpleGraph.{u}} (G : FiniteSimpleGraph.{v})
variable {m : Nat} {terms : FrameTerms m}

local instance copyLineAdjDecidable : DecidableRel G.graph.lineGraph.Adj :=
  Classical.decRel _
local instance copyLineTwoAdjDecidable :
    DecidableRel G.graph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance copyLineThreeAdjDecidable :
    DecidableRel G.graph.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance copyLineFourVertexDecidableEq :
    DecidableEq (LineFourVertex G.graph) := Classical.decEq _

/-- The actual disjoint frame produced on the fourth line graph from a
global, possibly overlapping preframe. -/
def copiedFrame (P : PreFrame root G m terms)
    (hDegree : MinDegreeAtLeast G 5)
    (qCorner : Fin m ⊕ Fin 3 → CoherentTerm)
    (hCorner : ∀ i, CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (copyFamilyCorner i).1 (copyFamilyCorner i).2
          (CoherentTerm.matrixEval G.graph.Adj (copyFamilyTerm terms i))) :
    Frame root (G.iteratedLineGraph 4) m (copiedFrameTerms qCorner) where
  tupleLabel := copyLabel G.graph false P.tupleLabel
  rootLabel := copyLabel G.graph true P.rootLabel
  root_surjective := by
    intro x
    obtain ⟨p, hp⟩ := P.root_surjective x
    exact copyLabel_representative G.graph hDegree true P.rootLabel p x hp
  domains_disjoint := copyLabel_disjoint G.graph P.tupleLabel P.rootLabel
  tupleEq_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 0)) = _
    have h0 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 0)) =
        cornerLift G.graph false false (CoherentTerm.matrixEval G.graph.Adj terms.tupleEq) := by
      simpa [copyFamilyCorner, copyFamilyTerm] using hCorner (.inr 0)
    rw [h0, P.tupleEq_spec, cornerLift_optionMatrix]
    rfl
  rootEq_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 1)) = _
    have h1 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 1)) =
        cornerLift G.graph true true (CoherentTerm.matrixEval G.graph.Adj terms.rootEq) := by
      simpa [copyFamilyCorner, copyFamilyTerm] using hCorner (.inr 1)
    rw [h1, P.rootEq_spec, cornerLift_optionMatrix]
    rfl
  rootAdj_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 2)) = _
    have h2 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inr 2)) =
        cornerLift G.graph true true (CoherentTerm.matrixEval G.graph.Adj terms.rootAdj) := by
      simpa [copyFamilyCorner, copyFamilyTerm, Fin.ext_iff] using hCorner (.inr 2)
    rw [h2, P.rootAdj_spec, cornerLift_optionMatrix]
    rfl
  coordinate_spec := by
    intro i
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner (.inl i)) = _
    have hi := hCorner (.inl i)
    simp only [copyFamilyCorner, copyFamilyTerm] at hi
    rw [hi, P.coordinate_spec i, cornerLift_optionMatrix]
    rfl

/-- Existing tuple witnesses survive the actual four-line copy. -/
theorem copiedFrame_represents (P : PreFrame root G m terms)
    (hDegree : MinDegreeAtLeast G 5)
    (qCorner : Fin m ⊕ Fin 3 → CoherentTerm)
    (hCorner : ∀ i, CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (copyFamilyCorner i).1 (copyFamilyCorner i).2
          (CoherentTerm.matrixEval G.graph.Adj (copyFamilyTerm terms i)))
    (t : Fin m → root.Vertex) (ht : P.Represents t) :
    (copiedFrame G P hDegree qCorner hCorner).Represents t := by
  obtain ⟨p, hp⟩ := ht
  exact copyLabel_representative G.graph hDegree false P.tupleLabel p t hp

/-- Both preframes pass through one finite shared coherent family. The
output uses actual fourth line graphs and preserves every existing tuple
witness, while keeping the same common-root meanings for all coordinates. -/
theorem exists_joint_copiedFrames
    {rootH : FiniteSimpleGraph.{w}} (H : FiniteSimpleGraph.{z})
    (PG : PreFrame root G m terms) (PH : PreFrame rootH H m terms)
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ (newTerms : FrameTerms m)
      (FG : Frame root (G.iteratedLineGraph 4) m newTerms)
      (FH : Frame rootH (H.iteratedLineGraph 4) m newTerms),
      (∀ t, PG.Represents t → FG.Represents t) ∧
      (∀ t, PH.Represents t → FH.Represents t) := by
  obtain ⟨_qTagged, qCorner, _hTaggedG, _hTaggedH, hCornerG, hCornerH⟩ :=
    exists_finite_commonRootBinaryCopyTerms G H hConnectedG hConnectedH
      hDegreeG hDegreeH hAll (copyFamilyTerm terms) copyFamilyCorner
  exact ⟨copiedFrameTerms qCorner, copiedFrame G PG hDegreeG qCorner hCornerG,
    copiedFrame H PH hDegreeH qCorner hCornerH,
    copiedFrame_represents G PG hDegreeG qCorner hCornerG,
    copiedFrame_represents H PH hDegreeH qCorner hCornerH⟩

end ILGTower.Algebra.PartialCoordinateFrame
