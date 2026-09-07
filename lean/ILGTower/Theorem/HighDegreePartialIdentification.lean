import ILGTower.Algebra.PartialCoordinateBase
import ILGTower.Algebra.PartialCoordinateCopy
import ILGTower.Algebra.PartialCoordinateExtension
import ILGTower.Graph.HighDegreeTail
import ILGTower.Theorem.ConditionalReduction
import ILGTower.WL.FiniteTopExtraction
import ILGTower.WL.IsolatedVertexInvariant
import ILGTower.WL.PartialFrameExtraction

/-!
# High-degree identification through one partial coordinate witness

The current-carrier packet retains the two actual finite graphs, their
connectedness and minimum degree, all-depth equivalence, one shared coordinate
frame syntax, and the prescribed source tuple witness. Total line-depth
arithmetic is unnecessary: each actual construction preserves all-depth
equivalence at the new current carriers.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.HighDegreePartialIdentification

open ILGTower.Algebra
open ILGTower.Algebra.PartialCoordinateFrame
open ILGTower.NestedCenterBlocks

universe u v

local instance identificationPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p
local instance identificationVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance identificationAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

/-- The source and target have actual current carriers, but the coordinate
labels continue to refer to the original fixed root graphs. -/
structure JointState (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (m : Nat) (tuple : Fin m → G.Vertex) where
  currentG : FiniteSimpleGraph.{u}
  currentH : FiniteSimpleGraph.{v}
  connectedG : currentG.graph.Connected
  connectedH : currentH.graph.Connected
  degreeG : MinDegreeAtLeast currentG 5
  degreeH : MinDegreeAtLeast currentH 5
  allDepth : AllDepthThreeWLEquivalent currentG currentH
  terms : FrameTerms m
  source : Frame G currentG m terms
  target : Frame H currentH m terms
  represents : source.Represents tuple

variable (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})

/-- The initial packet is constructed by the actual four-line binary copy
of the original graph, with any requested first source coordinate. -/
theorem exists_initialState
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) (x : G.Vertex) :
    Nonempty (JointState G H 1 (singletonTuple x)) := by
  obtain ⟨terms, FG, FH, hRepresentG, _hRepresentH⟩ :=
    exists_joint_baseFrames G H hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact ⟨{
    currentG := G.iteratedLineGraph 4
    currentH := H.iteratedLineGraph 4
    connectedG := (HighDegreeTail.connected_tower_of_minDegree_five
      G hConnectedG hDegreeG 4).1
    connectedH := (HighDegreeTail.connected_tower_of_minDegree_five
      H hConnectedH hDegreeH 4).1
    degreeG := HighDegreeTail.minDegree_five_iteratedLineGraph G hDegreeG 4
    degreeH := HighDegreeTail.minDegree_five_iteratedLineGraph H hDegreeH 4
    allDepth := hAll.shift 4
    terms := terms
    source := FG
    target := FH
    represents := hRepresentG x }⟩

/-- The actual coherent endpoint construction extends the prescribed tuple;
the actual four-line copy then restores disjoint tuple and root domains. -/
theorem exists_extendedState {m : Nat} (tuple : Fin (m + 1) → G.Vertex)
    (s : JointState G H m (Fin.init tuple)) :
    Nonempty (JointState G H (m + 1) tuple) := by
  obtain ⟨k, _preTerms, PG, PH, hRepresentative, hConnectedG, hConnectedH,
      hDegreeG, hDegreeH, hAll⟩ :=
    Algebra.PartialCoordinateExtension.exists_jointPreFrames
      s.currentG s.currentH s.source s.target
      s.connectedG s.connectedH s.degreeG s.degreeH s.allDepth tuple s.represents
  obtain ⟨terms, FG, FH, hPreserveG, _hPreserveH⟩ :=
    exists_joint_copiedFrames (evenLevel s.currentG k) (evenLevel s.currentH k)
      PG PH hConnectedG hConnectedH hDegreeG hDegreeH hAll
  exact ⟨{
    currentG := (evenLevel s.currentG k).iteratedLineGraph 4
    currentH := (evenLevel s.currentH k).iteratedLineGraph 4
    connectedG := (HighDegreeTail.connected_tower_of_minDegree_five
      (evenLevel s.currentG k) hConnectedG hDegreeG 4).1
    connectedH := (HighDegreeTail.connected_tower_of_minDegree_five
      (evenLevel s.currentH k) hConnectedH hDegreeH 4).1
    degreeG := HighDegreeTail.minDegree_five_iteratedLineGraph
      (evenLevel s.currentG k) hDegreeG 4
    degreeH := HighDegreeTail.minDegree_five_iteratedLineGraph
      (evenLevel s.currentH k) hDegreeH 4
    allDepth := hAll.shift 4
    terms := terms
    source := FG
    target := FH
    represents := hPreserveG tuple hRepresentative }⟩

/-- A finite induction constructs any single prescribed nonempty source
tuple. Every step invokes the actual endpoint and binary-copy constructions;
no abstract successor or tuple-completeness hypothesis is supplied. -/
theorem exists_prescribedTuple_state
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) :
    ∀ m, 0 < m → ∀ tuple : Fin m → G.Vertex,
      Nonempty (JointState G H m tuple) := by
  intro m
  induction m with
  | zero =>
      intro hm
      omega
  | succ m ih =>
      intro _hm tuple
      cases m with
      | zero =>
          have hTuple : singletonTuple (tuple 0) = tuple := by
            funext i
            have hi : i = (0 : Fin 1) := Subsingleton.elim _ _
            subst i
            rfl
          simpa only [hTuple] using exists_initialState G H
            hConnectedG hConnectedH hDegreeG hDegreeH hAll (tuple 0)
      | succ m =>
          obtain ⟨s⟩ := ih (Nat.succ_pos m) (Fin.init tuple)
          exact exists_extendedState G H tuple s

/-- Once the prescribed tuple enumerates the root vertices, the checked
frame extraction applies at the current carrier without further lifting. -/
theorem JointState.isomorphic
    [Nonempty G.Vertex] [Nonempty H.Vertex]
    (hcard : Fintype.card G.Vertex = Fintype.card H.Vertex)
    (enumeration : Fin (Fintype.card G.Vertex) ≃ G.Vertex)
    (s : JointState G H (Fintype.card G.Vertex) enumeration) :
    G.Isomorphic H := by
  have hThree : ThreeWLEquivalent s.currentG s.currentH := by
    simpa only [LevelThreeWLEquivalent, FiniteSimpleGraph.iteratedLineGraph_zero]
      using s.allDepth 0
  exact PartialFrameExtraction.isomorphic_of_sharedFrames G H
    s.currentG s.currentH hcard
    (IsolatedVertexInvariant.exactPairEquivalent_of_threeWLEquivalent hThree)
    s.terms s.source s.target enumeration s.represents

/-- **High-degree identification from the actual finite construction.**
An enumeration is built by the checked base and successor, and its final
ordinary coherent coordinate matrices determine the root isomorphism. -/
theorem isomorphic_of_connected_minDegree_five_allDepth
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hAll : AllDepthThreeWLEquivalent G H) : G.Isomorphic H := by
  letI : Nonempty G.Vertex := hConnectedG.nonempty
  letI : Nonempty H.Vertex := hConnectedH.nonempty
  have hThree : ThreeWLEquivalent G H := by
    simpa only [LevelThreeWLEquivalent, FiniteSimpleGraph.iteratedLineGraph_zero]
      using hAll 0
  have hcard := card_eq_of_threeWLEquivalent hThree
  let enumeration : Fin (Fintype.card G.Vertex) ≃ G.Vertex :=
    (Fintype.equivFin G.Vertex).symm
  obtain ⟨s⟩ := exists_prescribedTuple_state G H hConnectedG hConnectedH
    hDegreeG hDegreeH hAll (Fintype.card G.Vertex) Fintype.card_pos enumeration
  exact JointState.isomorphic G H hcard enumeration s

/-- Nonisomorphic connected high-degree roots have an actual finite
separating line depth. The depth may depend on the pair. -/
theorem exists_separating_depth
    (hConnectedG : G.graph.Connected) (hConnectedH : H.graph.Connected)
    (hDegreeG : MinDegreeAtLeast G 5) (hDegreeH : MinDegreeAtLeast H 5)
    (hNotIso : ¬ G.Isomorphic H) :
    ∃ r, ¬ LevelThreeWLEquivalent r G H := by
  by_contra h
  push Not at h
  exact hNotIso (isomorphic_of_connected_minDegree_five_allDepth G H
    hConnectedG hConnectedH hDegreeG hDegreeH h)

end ILGTower.HighDegreePartialIdentification
