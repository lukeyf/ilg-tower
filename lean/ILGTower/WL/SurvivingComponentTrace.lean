import ILGTower.WL.FixedComponentTowerMatching

/-!
# Partial component traces through a line-graph tower

Unlike `FixedComponentTowerMatching.componentFamilyTrace`, this file does
not assume that every root component survives forever.  At a fixed depth it
indexes the ambient components by exactly those root components whose own
line tower still has a vertex.  This is the cancellation-free carrier needed
when prolific components coexist with paths or isolated vertices.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace SurvivingComponentTrace

open ComponentParabolicMatching
open FixedComponentTowerMatching
open LineComponentCorrespondence

universe u w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-- A root component is visible at depth `r` precisely when its own
`r`-fold line graph has a vertex. -/
def SurvivesToDepth (G : FiniteSimpleGraph.{u})
    (r : Nat) (K : G.graph.ConnectedComponent) : Prop :=
  Nonempty ((componentGraph G K).iteratedLineGraph r).Vertex

abbrev SurvivingRootComponent (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  {K : G.graph.ConnectedComponent // SurvivesToDepth G r K}

/-- A root component containing an edge has a nonempty induced edge set.
This is the converse of
`rootComponentHasEdge_of_componentGraph_edgeSet_nonempty`. -/
theorem componentGraph_edgeSet_nonempty_of_rootComponentHasEdge
    (G : FiniteSimpleGraph.{u}) (K : G.graph.ConnectedComponent)
    (hK : RootComponentHasEdge G.graph K) :
    (componentGraph G K).graph.edgeSet.Nonempty := by
  let C := correspondingLineComponent G K hK
  let z : (componentGraph G.lineGraph C).Vertex := ⟨C.out, C.out_eq⟩
  let a := (componentLineCorrespondingIso G K hK).symm z
  exact ⟨a.1, a.2⟩

/-- At depth `r`, a partial family trace is an equivalence from the root
components that survive to that depth onto all ambient components, together
with the natural induced-graph isomorphism. -/
abbrev PartialComponentFamilyTrace (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  Σ e : SurvivingRootComponent G r ≃
      (G.iteratedLineGraph r).graph.ConnectedComponent,
    ∀ K : SurvivingRootComponent G r,
      ((componentGraph G K.1).iteratedLineGraph r).graph ≃g
        (componentGraph (G.iteratedLineGraph r) (e K)).graph

/-- **Exact surviving-component trace.**  Every ambient component at depth
`r` has one and only one root ancestor, and that ancestor is exactly a root
component whose own tower has a vertex at depth `r`. -/
noncomputable def partialComponentFamilyTrace
    (G : FiniteSimpleGraph.{u}) :
    (r : Nat) → PartialComponentFamilyTrace G r
  | 0 => by
      let e : SurvivingRootComponent G 0 ≃
          G.graph.ConnectedComponent :=
        { toFun := fun K ↦ K.1
          invFun := fun K ↦ ⟨K, by
            change Nonempty (componentGraph G K).Vertex
            exact ⟨⟨K.out, K.out_eq⟩⟩⟩
          left_inv := by intro K; cases K; rfl
          right_inv := by intro _; rfl }
      refine ⟨e, ?_⟩
      intro K
      change (componentGraph G K.1).graph ≃g
        (componentGraph G (e K)).graph
      exact SimpleGraph.Iso.refl
  | r + 1 => by
      let previous := partialComponentFamilyTrace G r
      let previousRoot (K : SurvivingRootComponent G (r + 1)) :
          SurvivingRootComponent G r :=
        ⟨K.1, iteratedLineGraph_vertex_nonempty_of_le
          (componentGraph G K.1) (Nat.le_succ r) K.2⟩
      have sourceEdge (K : SurvivingRootComponent G (r + 1)) :
          ((componentGraph G K.1).iteratedLineGraph r).graph.edgeSet.Nonempty := by
        have h := K.2
        unfold SurvivesToDepth at h
        rw [FiniteSimpleGraph.iteratedLineGraph_succ] at h
        obtain ⟨a⟩ := h
        exact ⟨a.1, a.2⟩
      have ambientRootEdge (K : SurvivingRootComponent G (r + 1)) :
          RootComponentHasEdge (G.iteratedLineGraph r).graph
            (previous.1 (previousRoot K)) := by
        let a := (previous.2 (previousRoot K)).mapEdgeSet
          ⟨(sourceEdge K).choose, (sourceEdge K).choose_spec⟩
        exact rootComponentHasEdge_of_componentGraph_edgeSet_nonempty
          (G.iteratedLineGraph r) (previous.1 (previousRoot K))
          ⟨a.1, a.2⟩
      let nextFun (K : SurvivingRootComponent G (r + 1)) :
          (G.iteratedLineGraph (r + 1)).graph.ConnectedComponent :=
        correspondingLineComponent (G.iteratedLineGraph r)
          (previous.1 (previousRoot K)) (ambientRootEdge K)
      have nextFun_injective : Function.Injective nextFun := by
        intro K L hKL
        have hCurrent : previous.1 (previousRoot K) =
            previous.1 (previousRoot L) := by
          have hMapped := congrArg
            (lineComponentEquivEdgefulRootComponent
              (G.iteratedLineGraph r).graph) hKL
          have hVal := congrArg (fun C : EdgefulRootComponent
            (G.iteratedLineGraph r).graph ↦ C.1) hMapped
          simpa only [nextFun, correspondingLineComponent,
            Equiv.apply_symm_apply] using hVal
        have hPrevious : previousRoot K = previousRoot L :=
          previous.1.injective hCurrent
        apply Subtype.ext
        have hVal := congrArg
          (fun M : SurvivingRootComponent G r ↦ M.1) hPrevious
        simpa only [previousRoot] using hVal
      have nextFun_surjective : Function.Surjective nextFun := by
        intro D
        let edgeful := lineComponentEquivEdgefulRootComponent
          (G.iteratedLineGraph r).graph D
        let previousK := previous.1.symm edgeful.1
        have hPreviousEq : previous.1 previousK = edgeful.1 :=
          previous.1.apply_symm_apply edgeful.1
        have hAmbientComponentEdge :
            (componentGraph (G.iteratedLineGraph r)
              (previous.1 previousK)).graph.edgeSet.Nonempty := by
          rw [hPreviousEq]
          exact componentGraph_edgeSet_nonempty_of_rootComponentHasEdge
            (G.iteratedLineGraph r) edgeful.1 edgeful.2
        let a := (previous.2 previousK).symm.mapEdgeSet
          ⟨hAmbientComponentEdge.choose,
            hAmbientComponentEdge.choose_spec⟩
        have hNextSurvives : SurvivesToDepth G (r + 1) previousK.1 := by
          unfold SurvivesToDepth
          rw [FiniteSimpleGraph.iteratedLineGraph_succ]
          exact ⟨a⟩
        let K : SurvivingRootComponent G (r + 1) :=
          ⟨previousK.1, hNextSurvives⟩
        refine ⟨K, ?_⟩
        have hPreviousRoot : previousRoot K = previousK := by
          apply Subtype.ext
          rfl
        have hRoot : previous.1 (previousRoot K) = edgeful.1 := by
          rw [hPreviousRoot]
          exact hPreviousEq
        apply (lineComponentEquivEdgefulRootComponent
          (G.iteratedLineGraph r).graph).injective
        apply Subtype.ext
        simpa only [nextFun, correspondingLineComponent,
          Equiv.apply_symm_apply] using hRoot
      let nextEquiv : SurvivingRootComponent G (r + 1) ≃
          (G.iteratedLineGraph (r + 1)).graph.ConnectedComponent :=
        Equiv.ofBijective nextFun
          ⟨nextFun_injective, nextFun_surjective⟩
      refine ⟨nextEquiv, ?_⟩
      intro K
      let stepIso := componentLineCorrespondingIso
        (G.iteratedLineGraph r) (previous.1 (previousRoot K))
          (ambientRootEdge K)
      have composed := stepIso.comp (previous.2 (previousRoot K)).lineGraph
      rw [FiniteSimpleGraph.iteratedLineGraph_succ]
      change ((componentGraph G K.1).iteratedLineGraph r).graph.lineGraph ≃g
        (componentGraph (G.iteratedLineGraph r).lineGraph
          (nextEquiv K)).graph
      exact composed

/-- Public carrier equivalence of the partial trace. -/
noncomputable def survivingComponentEquiv
    (G : FiniteSimpleGraph.{u}) (r : Nat) :
    SurvivingRootComponent G r ≃
      (G.iteratedLineGraph r).graph.ConnectedComponent :=
  (partialComponentFamilyTrace G r).1

/-- Public naturality isomorphism of the partial trace. -/
noncomputable def survivingComponentIso
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (K : SurvivingRootComponent G r) :
    ((componentGraph G K.1).iteratedLineGraph r).graph ≃g
      (componentGraph (G.iteratedLineGraph r)
        (survivingComponentEquiv G r K)).graph :=
  (partialComponentFamilyTrace G r).2 K

end SurvivingComponentTrace
end ILGTower
