import ILGTower.Graph.EvenLevelResidualConditions
import ILGTower.Graph.HighDegreeTail
import ILGTower.Theorem.WhitneyDescent
import ILGTower.WL.ComponentParabolicMatching

/-!
# Following fixed connected components through the line-graph tower

The component-parabolic theorem produces a perfect matching on the component
carrier present at each ambient line depth.  To use finite matching
compactness, the carriers must first be made independent of the depth.  This
file constructs that reindexing, including the graph isomorphism between the
iterated line graph of a fixed root component and its induced ambient
component at every level.

The construction assumes genuine survival of the fixed component towers:
every level has an edge.  This is later discharged from the checked
eventual-connected-minimum-degree-three condition.  No component matching or
tower equivalence is stored as an assumption in a structure.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace FixedComponentTowerMatching

open ILGProof.PairRefinement
open NestedCenterBlocks
open ComponentParabolicMatching
open LineComponentCorrespondence

universe u v w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Edgeful component carriers -/

/-- An edge of an induced component gives an ambient edge whose root
component is exactly that component. -/
theorem rootComponentHasEdge_of_componentGraph_edgeSet_nonempty
    (G : FiniteSimpleGraph.{u}) (C : G.graph.ConnectedComponent)
    (hEdge : (componentGraph G C).graph.edgeSet.Nonempty) :
    RootComponentHasEdge G.graph C := by
  obtain ⟨a, ha⟩ := hEdge
  let x : (componentGraph G C).Vertex := a.out.1
  let y : (componentGraph G C).Vertex := a.out.2
  have hxyComponent : (componentGraph G C).graph.Adj x y := by
    rw [← (componentGraph G C).graph.mem_edgeSet]
    simpa only [x, y, a.out_eq] using ha
  have hxy : G.graph.Adj x.1 y.1 := by
    exact (componentGraph_adj_iff G C x y).1 hxyComponent
  let e : G.graph.edgeSet := ⟨s(x.1, y.1), hxy⟩
  refine ⟨e, ?_⟩
  calc
    edgeRootComponent G.graph e = G.graph.connectedComponentMk x.1 :=
      edgeRootComponent_eq_of_mem G.graph e (by
        change x.1 ∈ s(x.1, y.1)
        simp)
    _ = C := x.2

/-- If every component is edgeful, forgetting the edge witness is an
equivalence from all components to edgeful components. -/
noncomputable def componentEquivEdgeful
    (G : FiniteSimpleGraph.{u})
    (hEdge : ∀ C : G.graph.ConnectedComponent,
      RootComponentHasEdge G.graph C) :
    G.graph.ConnectedComponent ≃ EdgefulRootComponent G.graph where
  toFun C := ⟨C, hEdge C⟩
  invFun C := C.1
  left_inv _ := rfl
  right_inv C := by cases C; rfl

/-- When all current components have an edge, the canonical line-component
correspondence becomes an equivalence on the whole component carrier. -/
noncomputable def componentSuccessorEquiv
    (G : FiniteSimpleGraph.{u})
    (hEdge : ∀ C : G.graph.ConnectedComponent,
      RootComponentHasEdge G.graph C) :
    G.graph.ConnectedComponent ≃ G.lineGraph.graph.ConnectedComponent :=
  (componentEquivEdgeful G hEdge).trans
    (lineComponentEquivEdgefulRootComponent G.graph).symm

@[simp]
theorem componentSuccessorEquiv_apply
    (G : FiniteSimpleGraph.{u})
    (hEdge : ∀ C : G.graph.ConnectedComponent,
      RootComponentHasEdge G.graph C)
    (C : G.graph.ConnectedComponent) :
    componentSuccessorEquiv G hEdge C =
      correspondingLineComponent G C (hEdge C) :=
  rfl

/-! ## A coherent trace of every root component -/

/-- At depth `r`, a family trace consists of an equivalence between the
fixed root-component carrier and the ambient component carrier at that
depth, together with the naturality isomorphism on every corresponding
induced graph. -/
abbrev ComponentFamilyTrace (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  Σ e : G.graph.ConnectedComponent ≃
      (G.iteratedLineGraph r).graph.ConnectedComponent,
    ∀ K : G.graph.ConnectedComponent,
      ((componentGraph G K).iteratedLineGraph r).graph ≃g
        (componentGraph (G.iteratedLineGraph r) (e K)).graph

/-- **Fixed-component tower naturality.**  If every iterated line graph of
every root component still has an edge, all root components can be followed
canonically through the ambient tower.  The successor proof transports a
source edge across the already constructed graph isomorphism, uses it to
show that the ambient component survives, and then composes the checked
one-step component-line naturality isomorphism. -/
noncomputable def componentFamilyTrace
    (G : FiniteSimpleGraph.{u})
    (hSurvives : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty) :
    (r : Nat) → ComponentFamilyTrace G r
  | 0 => by
      refine ⟨Equiv.refl _, ?_⟩
      intro K
      change (componentGraph G K).graph ≃g (componentGraph G K).graph
      exact (SimpleGraph.Iso.refl :
        (componentGraph G K).graph ≃g (componentGraph G K).graph)
  | r + 1 => by
      let previous := componentFamilyTrace G hSurvives r
      have hAmbientEdge : ∀ C :
          (G.iteratedLineGraph r).graph.ConnectedComponent,
          RootComponentHasEdge (G.iteratedLineGraph r).graph C := by
        intro C
        let K := previous.1.symm C
        obtain ⟨a, ha⟩ := hSurvives K r
        let a' := (previous.2 K).mapEdgeSet ⟨a, ha⟩
        have hComponentEdge :
            (componentGraph (G.iteratedLineGraph r) C).graph.edgeSet.Nonempty := by
          have ha' :
              (componentGraph (G.iteratedLineGraph r)
                (previous.1 K)).graph.edgeSet.Nonempty :=
            ⟨a'.1, a'.2⟩
          have hKC : previous.1 K = C := by
            exact previous.1.apply_symm_apply C
          rw [hKC] at ha'
          exact ha'
        exact rootComponentHasEdge_of_componentGraph_edgeSet_nonempty
          (G.iteratedLineGraph r) C hComponentEdge
      let step := componentSuccessorEquiv
        (G.iteratedLineGraph r) hAmbientEdge
      let nextEquiv : G.graph.ConnectedComponent ≃
          (G.iteratedLineGraph (r + 1)).graph.ConnectedComponent := by
        simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using
          previous.1.trans step
      refine ⟨nextEquiv, ?_⟩
      intro K
      let stepIso := componentLineCorrespondingIso
        (G.iteratedLineGraph r) (previous.1 K)
          (hAmbientEdge (previous.1 K))
      have composed := stepIso.comp (previous.2 K).lineGraph
      rw [FiniteSimpleGraph.iteratedLineGraph_succ]
      have hNext : nextEquiv K =
          correspondingLineComponent (G.iteratedLineGraph r)
            (previous.1 K) (hAmbientEdge (previous.1 K)) := by
        change componentSuccessorEquiv
          (G.iteratedLineGraph r) hAmbientEdge (previous.1 K) = _
        exact componentSuccessorEquiv_apply
          (G.iteratedLineGraph r) hAmbientEdge (previous.1 K)
      rw [hNext]
      change ((componentGraph G K).iteratedLineGraph r).graph.lineGraph ≃g
        (componentGraph (G.iteratedLineGraph r).lineGraph
          (correspondingLineComponent (G.iteratedLineGraph r)
            (previous.1 K) (hAmbientEdge (previous.1 K)))).graph
      exact composed

/-- The component-carrier equivalence extracted from the family trace. -/
noncomputable def componentTowerEquiv
    (G : FiniteSimpleGraph.{u})
    (hSurvives : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (r : Nat) :
    G.graph.ConnectedComponent ≃
      (G.iteratedLineGraph r).graph.ConnectedComponent :=
  (componentFamilyTrace G hSurvives r).1

/-- The graph-isomorphism part of the fixed-component family trace. -/
noncomputable def componentTowerIso
    (G : FiniteSimpleGraph.{u})
    (hSurvives : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (r : Nat) (K : G.graph.ConnectedComponent) :
    ((componentGraph G K).iteratedLineGraph r).graph ≃g
      (componentGraph (G.iteratedLineGraph r)
        (componentTowerEquiv G hSurvives r K)).graph :=
  (componentFamilyTrace G hSurvives r).2 K

/-! ## Survival supplied by eventual high degree -/

/-- Nonemptiness of a later line level implies nonemptiness of every earlier
vertex carrier. -/
theorem iteratedLineGraph_vertex_nonempty_of_le
    (K : FiniteSimpleGraph.{u}) {r s : Nat} (hrs : r ≤ s)
    (hLater : Nonempty (K.iteratedLineGraph s).Vertex) :
    Nonempty (K.iteratedLineGraph r).Vertex := by
  induction s, hrs using Nat.le_induction with
  | base => exact hLater
  | succ s _hrs ih =>
      apply ih
      rw [FiniteSimpleGraph.iteratedLineGraph_succ] at hLater
      obtain ⟨e⟩ := hLater
      exact ⟨e.1.out.1⟩

/-- Once a finite tower reaches a connected minimum-degree-three level, no
earlier or later component level can lose all its edges.  Before the witness
stage this follows by peeling one vertex from the later line carrier; after
the witness it is the checked closed high-degree-tail theorem. -/
theorem edgeSet_nonempty_all_of_eventuallyConnectedMinDegreeThree
    (K : FiniteSimpleGraph.{u})
    (hEventually : HighDegreeTail.EventuallyConnectedMinDegreeThree K) :
    ∀ r, (K.iteratedLineGraph r).graph.edgeSet.Nonempty := by
  obtain ⟨s, hConnectedS, hDegreeS⟩ := hEventually
  intro r
  by_cases hrs : r < s
  · have hVertexNext :
        Nonempty (K.iteratedLineGraph (r + 1)).Vertex :=
      iteratedLineGraph_vertex_nonempty_of_le K
        (Nat.succ_le_of_lt hrs) hConnectedS.nonempty
    rw [FiniteSimpleGraph.iteratedLineGraph_succ] at hVertexNext
    obtain ⟨e⟩ := hVertexNext
    exact ⟨e.1, e.2⟩
  · have hsr : s ≤ r := Nat.le_of_not_gt hrs
    let d := r - s
    have hsd : s + d = r := Nat.add_sub_of_le hsr
    obtain ⟨_hConnected, hEdge, _hDegree⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_three
        (K.iteratedLineGraph s) hConnectedS hDegreeS d
    rw [← hsd, FiniteSimpleGraph.iteratedLineGraph_add]
    exact hEdge

/-- Componentwise eventual high degree supplies exactly the survival
hypothesis consumed by `componentFamilyTrace`. -/
theorem component_survival_of_all_eventual
    (G : FiniteSimpleGraph.{u})
    (hEventually : ∀ K : G.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph G K)) :
    ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty := by
  intro K
  exact edgeSet_nonempty_all_of_eventuallyConnectedMinDegreeThree
    (componentGraph G K) (hEventually K)

/-! ## Conjugating ambient component matchings to fixed roots -/

/-- At each depth, ambient all-depth equivalence gives a perfect matching
between the *fixed root-component carriers*, provided every fixed component
survives.  The proof conjugates the ambient matching by the two family-trace
equivalences and transports its 3-WL certificate across the naturality
isomorphisms. -/
theorem hasPerfectMatching_fixed_components_at_depth_of_survival
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hSurvivesG : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (hSurvivesH : ∀ (L : H.graph.ConnectedComponent) (r : Nat),
      ((componentGraph H L).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (r : Nat) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        LevelThreeWLEquivalent r
          (componentGraph G K) (componentGraph H L)) := by
  obtain ⟨m, hm⟩ :=
    hasPerfectMatching_components_at_depth_of_allDepth h r
  let eG := componentTowerEquiv G hSurvivesG r
  let eH := componentTowerEquiv H hSurvivesH r
  let matching : G.graph.ConnectedComponent ≃
      H.graph.ConnectedComponent := eG.trans (m.trans eH.symm)
  refine ⟨matching, ?_⟩
  intro K
  have hIndex : eH (matching K) = m (eG K) := by
    change eH (eH.symm (m (eG K))) = m (eG K)
    exact eH.apply_symm_apply (m (eG K))
  have hLeft : ThreeWLEquivalent
      ((componentGraph G K).iteratedLineGraph r)
      (componentGraph (G.iteratedLineGraph r) (eG K)) :=
    ThreeWLEquivalent.of_iso (componentTowerIso G hSurvivesG r K)
  have hMiddle : ThreeWLEquivalent
      (componentGraph (G.iteratedLineGraph r) (eG K))
      (componentGraph (H.iteratedLineGraph r) (eH (matching K))) := by
    rw [hIndex]
    exact hm (eG K)
  have hRight : ThreeWLEquivalent
      (componentGraph (H.iteratedLineGraph r) (eH (matching K)))
      ((componentGraph H (matching K)).iteratedLineGraph r) :=
    ThreeWLEquivalent.of_iso
      (componentTowerIso H hSurvivesH r (matching K)).symm
  change ThreeWLEquivalent
    ((componentGraph G K).iteratedLineGraph r)
    ((componentGraph H (matching K)).iteratedLineGraph r)
  exact (hLeft.trans hMiddle).trans hRight

/-- Eventual high degree on every root component discharges the survival
premises of the fixed-carrier depthwise matching theorem. -/
theorem hasPerfectMatching_fixed_components_at_depth_of_all_eventual
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hEventuallyG : ∀ K : G.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph G K))
    (hEventuallyH : ∀ L : H.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph H L))
    (r : Nat) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        LevelThreeWLEquivalent r
          (componentGraph G K) (componentGraph H L)) :=
  hasPerfectMatching_fixed_components_at_depth_of_survival h
    (component_survival_of_all_eventual G hEventuallyG)
    (component_survival_of_all_eventual H hEventuallyH) r

/-! ## One persistent matching -/

/-- The fixed-carrier depth relations are descending whenever every fixed
component level is Whitney-general.  Finite nested matching then selects one
component equivalence that works at every line depth. -/
theorem hasPerfectMatching_fixed_components_allDepth_of_survival
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hSurvivesG : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      ((componentGraph G K).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (hSurvivesH : ∀ (L : H.graph.ConnectedComponent) (r : Nat),
      ((componentGraph H L).iteratedLineGraph r).graph.edgeSet.Nonempty)
    (hGeneralG : ∀ (K : G.graph.ConnectedComponent) (r : Nat),
      WhitneyGeneral ((componentGraph G K).iteratedLineGraph r).graph)
    (hGeneralH : ∀ (L : H.graph.ConnectedComponent) (r : Nat),
      WhitneyGeneral ((componentGraph H L).iteratedLineGraph r).graph) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        AllDepthThreeWLEquivalent
          (componentGraph G K) (componentGraph H L)) := by
  let R := fun r (K : G.graph.ConnectedComponent)
      (L : H.graph.ConnectedComponent) ↦
    LevelThreeWLEquivalent r (componentGraph G K) (componentGraph H L)
  have hMatching : ∀ r, NestedMatching.HasPerfectMatching (R r) :=
    hasPerfectMatching_fixed_components_at_depth_of_survival
      h hSurvivesG hSurvivesH
  have hSucc : ∀ r K L, R (r + 1) K L → R r K L := by
    intro r K L hNext
    exact levelThreeWLEquivalent_of_succ_of_whitneyGeneral
      (componentGraph G K) (componentGraph H L) r
      (hGeneralG K r) (hGeneralH L r) hNext
  obtain ⟨matching, hmatching⟩ :=
    NestedMatching.exists_supportsPerfectMatching_all_of_succ R
      hSucc hMatching
  refine ⟨matching, ?_⟩
  intro K r
  exact hmatching r K

/-- Connectedness propagates along a tower whose every level has an edge. -/
theorem iteratedLineGraph_connected_of_connected_of_edgeful
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected)
    (hEdge : ∀ r, (K.iteratedLineGraph r).graph.edgeSet.Nonempty) :
    ∀ r, (K.iteratedLineGraph r).graph.Connected := by
  intro r
  induction r with
  | zero => simpa using hConnected
  | succ r ih =>
      rw [FiniteSimpleGraph.iteratedLineGraph_succ]
      exact LineGeometry.FiniteSimpleGraph.lineGraph_connected
        (K.iteratedLineGraph r) ih (hEdge r)

/-- Eventual connected minimum degree three is inherited by every shifted
root of the same line tower. -/
theorem eventuallyConnectedMinDegreeThree_iteratedLineGraph
    (K : FiniteSimpleGraph.{u})
    (hEventually : HighDegreeTail.EventuallyConnectedMinDegreeThree K)
    (r : Nat) :
    HighDegreeTail.EventuallyConnectedMinDegreeThree
      (K.iteratedLineGraph r) := by
  obtain ⟨s, hConnectedS, hDegreeS⟩ := hEventually
  by_cases hrs : r ≤ s
  · let d := s - r
    have hrd : r + d = s := Nat.add_sub_of_le hrs
    refine ⟨d, ?_, ?_⟩
    · rw [← FiniteSimpleGraph.iteratedLineGraph_add K r d, hrd]
      exact hConnectedS
    · rw [← FiniteSimpleGraph.iteratedLineGraph_add K r d, hrd]
      exact hDegreeS
  · have hsr : s ≤ r := Nat.le_of_lt (Nat.lt_of_not_ge hrs)
    let d := r - s
    have hsd : s + d = r := Nat.add_sub_of_le hsr
    obtain ⟨hConnectedR, _hEdgeR, hDegreeR⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_three
        (K.iteratedLineGraph s) hConnectedS hDegreeS d
    have hPower : 0 < 2 ^ d := pow_pos (by norm_num) d
    have hGraphEq :
        (K.iteratedLineGraph s).iteratedLineGraph d =
          K.iteratedLineGraph r := by
      rw [← FiniteSimpleGraph.iteratedLineGraph_add K s d, hsd]
    have hConnectedR' : (K.iteratedLineGraph r).graph.Connected := by
      rw [← hGraphEq]
      exact hConnectedR
    have hDegreeR' :
        MinDegreeAtLeast (K.iteratedLineGraph r) (2 ^ d + 2) := by
      rw [← hGraphEq]
      exact hDegreeR
    refine ⟨0, ?_, ?_⟩
    · simpa only [FiniteSimpleGraph.iteratedLineGraph_zero] using hConnectedR'
    · rw [FiniteSimpleGraph.iteratedLineGraph_zero]
      intro x
      have hx : 2 ^ d + 2 ≤
          (K.iteratedLineGraph r).graph.degree x := hDegreeR' x
      omega

/-- A graph isomorphic to the triangle cannot have minimum degree three. -/
theorem not_minDegree_three_of_isomorphic_triangle
    (K : FiniteSimpleGraph.{u})
    (hIso : K.Isomorphic WhitneyDescent.triangle) :
    ¬ MinDegreeAtLeast K 3 := by
  intro hDegree
  obtain ⟨e⟩ := hIso
  let z : WhitneyDescent.triangle.Vertex := (0 : Fin 3)
  have hThree : 3 ≤ K.graph.degree (e.symm z) := hDegree (e.symm z)
  have hDegreeEq :
      WhitneyDescent.triangle.graph.degree (e (e.symm z)) =
        K.graph.degree (e.symm z) :=
    e.degree_eq (e.symm z)
  rw [e.apply_symm_apply] at hDegreeEq
  have hTriangleDegree : WhitneyDescent.triangle.graph.degree z = 2 := by
    have hz : WhitneyDescent.triangle.graph.IsUniversal z := by
      change (⊤ : SimpleGraph (Fin 3)).IsUniversal (0 : Fin 3)
      exact SimpleGraph.IsUniversal.top
    have hd :=
      (WhitneyDescent.triangle.graph.degree_eq_card_sub_one z).2 hz
    have hcard : Fintype.card WhitneyDescent.triangle.Vertex = 3 := by
      change Fintype.card (Fin 3) = 3
      simp
    calc
      WhitneyDescent.triangle.graph.degree z =
          Fintype.card WhitneyDescent.triangle.Vertex - 1 := hd
      _ = 2 := by rw [hcard]
  omega

/-- A graph isomorphic to the claw cannot have minimum degree three. -/
theorem not_minDegree_three_of_isomorphic_claw
    (K : FiniteSimpleGraph.{u})
    (hIso : K.Isomorphic WhitneyDescent.claw) :
    ¬ MinDegreeAtLeast K 3 := by
  letI clawAdjDecidable :
      DecidableRel WhitneyDescent.claw.graph.Adj := by
    change DecidableRel clawGraph.Adj
    exact clawGraphAdjDecidable
  intro hDegree
  obtain ⟨e⟩ := hIso
  let z : WhitneyDescent.claw.Vertex := (1 : Fin 4)
  have hThree : 3 ≤ K.graph.degree (e.symm z) := hDegree (e.symm z)
  have hDegreeEq :
      WhitneyDescent.claw.graph.degree (e (e.symm z)) =
        K.graph.degree (e.symm z) :=
    e.degree_eq (e.symm z)
  rw [e.apply_symm_apply] at hDegreeEq
  have hClawDegree : WhitneyDescent.claw.graph.degree z = 1 := by
    decide +kernel
  omega

/-- Neither side of Whitney's exceptional pair can ever enter the connected
minimum-degree-three regime. -/
theorem not_eventuallyConnectedMinDegreeThree_of_isomorphic_triangle
    (K : FiniteSimpleGraph.{u})
    (hIso : K.Isomorphic WhitneyDescent.triangle) :
    ¬ HighDegreeTail.EventuallyConnectedMinDegreeThree K := by
  rintro ⟨s, _hConnected, hDegree⟩
  exact not_minDegree_three_of_isomorphic_triangle
    (K.iteratedLineGraph s)
    (WhitneyDescent.iteratedLineGraph_isomorphic_triangle_of_isomorphic_triangle
      hIso s) hDegree

theorem not_eventuallyConnectedMinDegreeThree_of_isomorphic_claw
    (K : FiniteSimpleGraph.{u})
    (hIso : K.Isomorphic WhitneyDescent.claw) :
    ¬ HighDegreeTail.EventuallyConnectedMinDegreeThree K := by
  rintro ⟨s, _hConnected, hDegree⟩
  cases s with
  | zero =>
      exact not_minDegree_three_of_isomorphic_claw K hIso hDegree
  | succ s =>
      exact not_minDegree_three_of_isomorphic_triangle
        (K.iteratedLineGraph (s + 1))
        (WhitneyDescent.iteratedLineGraph_succ_isomorphic_triangle_of_isomorphic_claw
          hIso s) hDegree

/-- A connected component whose tower eventually reaches minimum degree
three is Whitney-general at every line depth.  Eventuality gives edgeful
survival and hence connectedness; the preceding lemmas exclude the triangle
and claw at every shifted root. -/
theorem whitneyGeneral_iteratedLineGraph_of_eventually
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected)
    (hEventually : HighDegreeTail.EventuallyConnectedMinDegreeThree K) :
    ∀ r, WhitneyGeneral (K.iteratedLineGraph r).graph := by
  let hEdge :=
    edgeSet_nonempty_all_of_eventuallyConnectedMinDegreeThree K hEventually
  have hConnectedAll :=
    iteratedLineGraph_connected_of_connected_of_edgeful K hConnected hEdge
  intro r
  have hEventuallyR :=
    eventuallyConnectedMinDegreeThree_iteratedLineGraph K hEventually r
  refine ⟨hConnectedAll r, ?_, ?_⟩
  · intro hTriangle
    apply not_eventuallyConnectedMinDegreeThree_of_isomorphic_triangle
      (K.iteratedLineGraph r)
    · exact hTriangle
    · exact hEventuallyR
  · intro hClaw
    apply not_eventuallyConnectedMinDegreeThree_of_isomorphic_claw
      (K.iteratedLineGraph r)
    · exact hClaw
    · exact hEventuallyR

/-- **Persistent prolific-component matching.**  If every connected
component on both sides enters the eventual high-degree branch, one literal
component equivalence is all-depth 3-WL equivalent on every matched pair. -/
theorem hasPerfectMatching_fixed_components_allDepth_of_all_eventual
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hEventuallyG : ∀ K : G.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph G K))
    (hEventuallyH : ∀ L : H.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph H L)) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        AllDepthThreeWLEquivalent
          (componentGraph G K) (componentGraph H L)) := by
  apply hasPerfectMatching_fixed_components_allDepth_of_survival h
    (component_survival_of_all_eventual G hEventuallyG)
    (component_survival_of_all_eventual H hEventuallyH)
  · intro K
    exact whitneyGeneral_iteratedLineGraph_of_eventually
      (componentGraph G K) (componentGraph_connected G K) (hEventuallyG K)
  · intro L
    exact whitneyGeneral_iteratedLineGraph_of_eventually
      (componentGraph H L) (componentGraph_connected H L) (hEventuallyH L)

/-- Exact `FinalTowerAssembly` relation in the all-prolific case.  The
conditional persistence clause is stronger here: the selected matching is
all-depth equivalent without using either implication premise. -/
theorem hasPerfectMatching_finalAssemblyRelation_of_all_eventual
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hEventuallyG : ∀ K : G.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph G K))
    (hEventuallyH : ∀ L : H.graph.ConnectedComponent,
      HighDegreeTail.EventuallyConnectedMinDegreeThree
        (componentGraph H L)) :
    NestedMatching.HasPerfectMatching
      (fun (K : G.graph.ConnectedComponent)
          (L : H.graph.ConnectedComponent) ↦
        ThreeWLEquivalent (componentGraph G K) (componentGraph H L) ∧
          (HighDegreeTail.EventuallyConnectedMinDegreeThree
              (componentGraph G K) →
            HighDegreeTail.EventuallyConnectedMinDegreeThree
              (componentGraph H L) →
            AllDepthThreeWLEquivalent
              (componentGraph G K) (componentGraph H L))) := by
  obtain ⟨matching, hmatching⟩ :=
    hasPerfectMatching_fixed_components_allDepth_of_all_eventual
      h hEventuallyG hEventuallyH
  refine ⟨matching, fun K ↦ ?_⟩
  exact ⟨(levelThreeWLEquivalent_zero
      (componentGraph G K) (componentGraph H (matching K))).1
        (hmatching K 0),
    fun _hG _hH ↦ hmatching K⟩

end FixedComponentTowerMatching
end ILGTower
