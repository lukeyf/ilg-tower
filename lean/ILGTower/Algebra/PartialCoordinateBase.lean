import ILGTower.Algebra.PartialCoordinateFrame

/-!
# The actual four-line base coordinate frame

One binary copy of the original identity parabolic supplies a one-coordinate
tuple sort in tag zero and a common root sort in tag one. The same finite
family supplies root equality, root adjacency, and the coordinate incidence.
No initial two-line padding beyond the four-step copy is necessary.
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
open ILGTower.FourStepTagGeometry
open ILGTower.HighDegreeOddCompiler
open ILGTower.NestedCenterBlocks

universe u v

local instance basePropDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance baseFiniteVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance baseFiniteAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- The one-coordinate tuple with entry `x`. -/
def singletonTuple {X : Type u} (x : X) : Fin 1 → X := fun _ ↦ x

@[simp]
theorem singletonTuple_eq_iff {X : Type u} (x y : X) :
    singletonTuple x = singletonTuple y ↔ x = y := by
  constructor
  · intro h
    exact congrFun h 0
  · rintro rfl
    rfl

/-- Tuple equality, root equality, root adjacency, and one coordinate. -/
def baseFamilyTerm (i : Fin 4) : CoherentTerm :=
  if i = 2 then .adjacency else .identity

def baseFamilyCorner (i : Fin 4) : Bool × Bool :=
  if i = 0 then (false, false) else
    if i = 3 then (false, true) else (true, true)

/-- Frame syntax extracted from one shared finite corner family. -/
def baseFrameTerms (qCorner : Fin 4 → CoherentTerm) : FrameTerms 1 where
  tupleEq := qCorner 0
  rootEq := qCorner 1
  rootAdj := qCorner 2
  coordinate := fun _ ↦ qCorner 3

variable (G : FiniteSimpleGraph.{u})

local instance baseLineAdjDecidable : DecidableRel G.graph.lineGraph.Adj :=
  Classical.decRel _
local instance baseLineTwoAdjDecidable :
    DecidableRel G.graph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance baseLineThreeAdjDecidable :
    DecidableRel G.graph.lineGraph.lineGraph.lineGraph.Adj := Classical.decRel _
local instance baseLineFourVertexDecidableEq :
    DecidableEq (LineFourVertex G.graph) := Classical.decEq _

/-- An actual frame on `G₄`, from the coherent terms returned by one binary
copy. All four matrix equalities are global on the ambient fourth line graph. -/
def baseFrame
    (hDegree : MinDegreeAtLeast G 5) (qCorner : Fin 4 → CoherentTerm)
    (hCorner : ∀ i, CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (baseFamilyCorner i).1 (baseFamilyCorner i).2
          (CoherentTerm.matrixEval G.graph.Adj (baseFamilyTerm i))) :
    Frame G (G.iteratedLineGraph 4) 1 (baseFrameTerms qCorner) where
  tupleLabel := copyLabel G.graph false (fun x ↦ some (singletonTuple x))
  rootLabel := copyLabel G.graph true some
  root_surjective := fun x ↦ copyLabel_representative G.graph hDegree true some x x rfl
  domains_disjoint := copyLabel_disjoint G.graph
    (fun x ↦ some (singletonTuple x)) some
  tupleEq_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 0) = _
    have h0 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 0) =
        cornerLift G.graph false false (CoherentTerm.matrixEval G.graph.Adj .identity) := by
      simpa [baseFamilyCorner, baseFamilyTerm, Fin.ext_iff] using hCorner 0
    rw [h0]
    have hIdentity : CoherentTerm.matrixEval G.graph.Adj .identity =
        optionMatrix (fun x : G.Vertex ↦ some (singletonTuple x))
          (fun x ↦ some (singletonTuple x)) (fun t s ↦ if t = s then 1 else 0) := by
      ext x y
      simp [CoherentTerm.matrixEval, predicateMatrix, optionMatrix]
    rw [hIdentity, cornerLift_optionMatrix]
    rfl
  rootEq_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 1) = _
    have h1 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 1) =
        cornerLift G.graph true true (CoherentTerm.matrixEval G.graph.Adj .identity) := by
      simpa [baseFamilyCorner, baseFamilyTerm, Fin.ext_iff] using hCorner 1
    rw [h1]
    have hIdentity : CoherentTerm.matrixEval G.graph.Adj .identity =
        optionMatrix (some : G.Vertex → Option G.Vertex) some
          (fun x y ↦ if x = y then 1 else 0) := by
      ext x y
      simp [CoherentTerm.matrixEval, predicateMatrix, optionMatrix]
    rw [hIdentity, cornerLift_optionMatrix]
    rfl
  rootAdj_spec := by
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 2) = _
    have h2 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 2) =
        cornerLift G.graph true true (CoherentTerm.matrixEval G.graph.Adj .adjacency) := by
      simpa [baseFamilyCorner, baseFamilyTerm, Fin.ext_iff] using hCorner 2
    rw [h2]
    have hAdjacency : CoherentTerm.matrixEval G.graph.Adj .adjacency =
        optionMatrix (some : G.Vertex → Option G.Vertex) some
          (fun x y ↦ if G.graph.Adj x y then 1 else 0) := by
      ext x y
      simp [CoherentTerm.matrixEval, predicateMatrix, optionMatrix]
    rw [hAdjacency, cornerLift_optionMatrix]
    rfl
  coordinate_spec := by
    intro i
    change CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 3) = _
    have h3 : CoherentTerm.matrixEval
        G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner 3) =
        cornerLift G.graph false true (CoherentTerm.matrixEval G.graph.Adj .identity) := by
      simpa [baseFamilyCorner, baseFamilyTerm, Fin.ext_iff] using hCorner 3
    rw [h3]
    have hIdentity : CoherentTerm.matrixEval G.graph.Adj .identity =
        optionMatrix (fun x : G.Vertex ↦ some (singletonTuple x)) some
          (fun t y ↦ if t i = y then 1 else 0) := by
      ext x y
      simp [CoherentTerm.matrixEval, predicateMatrix, optionMatrix, singletonTuple]
    rw [hIdentity, cornerLift_optionMatrix]
    rfl

theorem baseFrame_represents
    (hDegree : MinDegreeAtLeast G 5) (qCorner : Fin 4 → CoherentTerm)
    (hCorner : ∀ i, CoherentTerm.matrixEval
      G.graph.lineGraph.lineGraph.lineGraph.lineGraph.Adj (qCorner i) =
        cornerLift G.graph (baseFamilyCorner i).1 (baseFamilyCorner i).2
          (CoherentTerm.matrixEval G.graph.Adj (baseFamilyTerm i)))
    (x : G.Vertex) :
    (baseFrame G hDegree qCorner hCorner).Represents (singletonTuple x) :=
  copyLabel_representative G.graph hDegree false
    (fun y ↦ some (singletonTuple y)) x (singletonTuple x) rfl

/-- A single shared four-line construction gives source and target frames,
and every requested first coordinate has a physical source representative. -/
theorem exists_joint_baseFrames
    (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∃ (terms : FrameTerms 1)
      (FG : Frame G (G.iteratedLineGraph 4) 1 terms)
      (FH : Frame H (H.iteratedLineGraph 4) 1 terms),
      (∀ x, FG.Represents (singletonTuple x)) ∧
      (∀ y, FH.Represents (singletonTuple y)) := by
  obtain ⟨_qTagged, qCorner, _hTaggedG, _hTaggedH, hCornerG, hCornerH⟩ :=
    exists_finite_commonRootBinaryCopyTerms G H hConnectedG hConnectedH
      hDegreeG hDegreeH hAll baseFamilyTerm baseFamilyCorner
  exact ⟨baseFrameTerms qCorner, baseFrame G hDegreeG qCorner hCornerG,
    baseFrame H hDegreeH qCorner hCornerH,
    baseFrame_represents G hDegreeG qCorner hCornerG,
    baseFrame_represents H hDegreeH qCorner hCornerH⟩

end ILGTower.Algebra.PartialCoordinateFrame
