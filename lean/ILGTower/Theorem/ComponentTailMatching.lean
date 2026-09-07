import ILGTower.Combinatorics.NestedMatching
import ILGTower.Graph.EvenLevelResidualConditions
import ILGTower.Graph.HighDegreeTail
import ILGTower.Theorem.WhitneyDescent

/-!
# One persistent matching for finite families of tower components

At each line depth, component-parabolic transport may choose a different
perfect matching between two finite families of connected components.  In a
minimum-degree-five tail, backward transfer makes the admissible matching
relations descending.  The finite nested-matching lemma then selects one
matching that works at every depth.

This module assembles those already checked ingredients for actual packaged
line towers.  Component-parabolic matching, connected high-degree
completeness, and the classical Whitney dichotomy remain explicit arguments;
the theorem does not assume the tuple compiler or assert any missing global
result.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace ComponentTailMatching

open FiniteSimpleGraph
open NestedCenterBlocks

universe a b u v w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- A finite matching chosen independently at every tail depth can be made
persistent, provided the component roots already lie in the connected
minimum-degree-five regime.  Every matched pair is then isomorphic under an
explicit connected high-degree completeness theorem. -/
theorem exists_persistent_isomorphic_matching
    {A : Type a} {B : Type b} [Finite A] [Finite B]
    (G : A → FiniteSimpleGraph.{u})
    (H : B → FiniteSimpleGraph.{v})
    (hConnectedG : ∀ i, (G i).graph.Connected)
    (hConnectedH : ∀ j, (H j).graph.Connected)
    (hDegreeG : ∀ i, MinDegreeAtLeast (G i) 5)
    (hDegreeH : ∀ j, MinDegreeAtLeast (H j) 5)
    (hMatching : ∀ r, NestedMatching.HasPerfectMatching
      (fun i j ↦ LevelThreeWLEquivalent r (G i) (H j)))
    (hHighDegreeComplete :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y) :
    ∃ e : A ≃ B, ∀ i, (G i).Isomorphic (H (e i)) := by
  have hGeneralG : ∀ i r,
      ILGProof.PairRefinement.WhitneyGeneral
        ((G i).iteratedLineGraph r).graph := by
    intro i r
    obtain ⟨hConn, _hEdge, hDeg⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        (G i) (hConnectedG i) (hDegreeG i) r
    exact
      EvenLevelResidualConditions.whitneyGeneral_of_connected_minDegree_four
        ((G i).iteratedLineGraph r).graph hConn
        (fun x ↦ le_trans (by omega) (hDeg x))
  have hGeneralH : ∀ j r,
      ILGProof.PairRefinement.WhitneyGeneral
        ((H j).iteratedLineGraph r).graph := by
    intro j r
    obtain ⟨hConn, _hEdge, hDeg⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        (H j) (hConnectedH j) (hDegreeH j) r
    exact
      EvenLevelResidualConditions.whitneyGeneral_of_connected_minDegree_four
        ((H j).iteratedLineGraph r).graph hConn
        (fun x ↦ le_trans (by omega) (hDeg x))
  have hSucc : ∀ r i j,
      LevelThreeWLEquivalent (r + 1) (G i) (H j) →
        LevelThreeWLEquivalent r (G i) (H j) := by
    intro r i j hNext
    exact levelThreeWLEquivalent_of_succ_of_whitneyGeneral
      (G i) (H j) r (hGeneralG i r) (hGeneralH j r) hNext
  obtain ⟨e, he⟩ :=
    NestedMatching.exists_supportsPerfectMatching_all_of_succ
      (fun r i j ↦ LevelThreeWLEquivalent r (G i) (H j))
      hSucc hMatching
  refine ⟨e, fun i ↦ ?_⟩
  have hAll : AllDepthThreeWLEquivalent (G i) (H (e i)) :=
    fun r ↦ he r i
  exact hHighDegreeComplete (G i) (H (e i))
    (hConnectedG i) (hConnectedH (e i))
    (hDegreeG i) (hDegreeH (e i)) hAll

/-- Full finite-family reduction around one common high-degree shift.

The depthwise component matchings produce a single isomorphism matching of
the shifted components.  Checked high-tail Whitney descent then carries that
same matching through the finite prefix to the original component roots. -/
theorem exists_root_isomorphic_matching_of_common_shift
    {A : Type a} {B : Type b} [Finite A] [Finite B]
    (G : A → FiniteSimpleGraph.{u})
    (H : B → FiniteSimpleGraph.{v}) (s : Nat)
    (hConnectedG : ∀ i, ((G i).iteratedLineGraph s).graph.Connected)
    (hConnectedH : ∀ j, ((H j).iteratedLineGraph s).graph.Connected)
    (hDegreeG : ∀ i,
      MinDegreeAtLeast ((G i).iteratedLineGraph s) 5)
    (hDegreeH : ∀ j,
      MinDegreeAtLeast ((H j).iteratedLineGraph s) 5)
    (hMatching : ∀ r, NestedMatching.HasPerfectMatching
      (fun i j ↦ LevelThreeWLEquivalent r
        ((G i).iteratedLineGraph s) ((H j).iteratedLineGraph s)))
    (hHighDegreeComplete :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y)
    (hWhitney : ∀ i j r, r < s →
      ((G i).iteratedLineGraph (r + 1)).Isomorphic
          ((H j).iteratedLineGraph (r + 1)) →
        ((G i).iteratedLineGraph r).Isomorphic
            ((H j).iteratedLineGraph r) ∨
          WhitneyDescent.IsWhitneyExceptional
            ((G i).iteratedLineGraph r)
            ((H j).iteratedLineGraph r)) :
    ∃ e : A ≃ B, ∀ i, (G i).Isomorphic (H (e i)) := by
  obtain ⟨e, hTailIso⟩ := exists_persistent_isomorphic_matching
    (fun i ↦ (G i).iteratedLineGraph s)
    (fun j ↦ (H j).iteratedLineGraph s)
    hConnectedG hConnectedH hDegreeG hDegreeH hMatching
    hHighDegreeComplete
  refine ⟨e, fun i ↦ ?_⟩
  exact WhitneyDescent.isomorphic_of_highDegree_tail_of_whitney_dichotomy
    (G i) (H (e i)) s (hTailIso i) (hDegreeG i)
      (hWhitney i (e i))

end ComponentTailMatching
end ILGTower
