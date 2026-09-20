import ILGTower.Graph.NonprolificCanonicalPaths
import ILGTower.WL.SurvivingComponentTrace
import Mathlib.Logic.Equiv.Fintype

/-!
# Persistent matching for mixed prolific and nonprolific components

This file removes the all-components-survive hypothesis from the persistent
component matching.  A common high-degree stage identifies the prolific
roots exactly with the ambient components of minimum degree at least five.
The ambient stable-3-WL matching preserves that degree predicate, so it
restricts before finite matching compactness is applied.  Nonprolific roots
are then reattached using the root component matching.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower
namespace MixedComponentTowerMatching

open ComponentParabolicMatching
open FixedComponentTowerMatching
open SurvivingComponentTrace
open NonprolificClassification
open NestedCenterBlocks

universe u v w

local instance packagedVertexDecidableEq
    (K : FiniteSimpleGraph.{w}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance packagedAdjDecidable
    (K : FiniteSimpleGraph.{w}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

abbrev ProlificRootComponent (G : FiniteSimpleGraph.{u}) :=
  {K : G.graph.ConnectedComponent //
    HighDegreeTail.EventuallyConnectedMinDegreeThree (componentGraph G K)}

abbrev HighDegreeAmbientComponent (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  {C : (G.iteratedLineGraph r).graph.ConnectedComponent //
    MinDegreeAtLeast (componentGraph (G.iteratedLineGraph r) C) 5}

/-- Pointwise minimum degree is transported by graph isomorphism. -/
theorem minDegreeAtLeast_of_iso
    {A : FiniteSimpleGraph.{u}} {B : FiniteSimpleGraph.{v}}
    (e : A.graph ≃g B.graph) {d : Nat}
    (hA : MinDegreeAtLeast A d) : MinDegreeAtLeast B d := by
  classical
  intro y
  have h := hA (e.symm y)
  have hd : B.graph.degree y = A.graph.degree (e.symm y) := by
    calc
      B.graph.degree y = B.graph.degree (e (e.symm y)) := by
        rw [e.apply_symm_apply]
      _ = A.graph.degree (e.symm y) := e.degree_eq (e.symm y)
  omega

/-- Stable paper-3-WL transports pointwise minimum degree. -/
theorem minDegreeAtLeast_of_threeWLEquivalent
    {A : FiniteSimpleGraph.{u}} {B : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent A B) {d : Nat}
    (hA : MinDegreeAtLeast A d) : MinDegreeAtLeast B d := by
  classical
  intro y
  let e := IsolatedVertexInvariant.degreePreservingVertexEquiv h
  obtain ⟨x, rfl⟩ := e.surjective y
  rw [IsolatedVertexInvariant.degreePreservingVertexEquiv_degree_eq]
  exact hA x

/-- Eventual entry into the degree-three regime is invariant under graph
isomorphism. -/
theorem eventuallyConnectedMinDegreeThree_of_iso
    {A : FiniteSimpleGraph.{u}} {B : FiniteSimpleGraph.{v}}
    (hIso : A.Isomorphic B)
    (hA : HighDegreeTail.EventuallyConnectedMinDegreeThree A) :
    HighDegreeTail.EventuallyConnectedMinDegreeThree B := by
  obtain ⟨r, hConnected, hDegree⟩ := hA
  obtain ⟨e⟩ := hIso.iteratedLineGraph r
  refine ⟨r, e.connected_iff.mp hConnected, ?_⟩
  exact minDegreeAtLeast_of_iso e hDegree

/-- Every prolific root survives at every line depth. -/
theorem prolific_survives
    (G : FiniteSimpleGraph.{u}) (K : ProlificRootComponent G) (r : Nat) :
    SurvivesToDepth G r K.1 := by
  obtain ⟨a, ha⟩ :=
    edgeSet_nonempty_all_of_eventuallyConnectedMinDegreeThree
      (componentGraph G K.1) K.2 r
  exact ⟨a.out.1⟩

/-- If every prolific root has minimum degree five at depth `r`, the partial
component trace restricts to an equivalence between prolific roots and the
minimum-degree-five ambient components.  The reverse implication uses only
connectedness of induced components: a high-degree ambient component itself
witnesses eventuality of its root ancestor. -/
noncomputable def prolificRootEquivHighDegreeAmbient
    (G : FiniteSimpleGraph.{u}) (r : Nat)
    (hDegree : ∀ K : ProlificRootComponent G,
      MinDegreeAtLeast ((componentGraph G K.1).iteratedLineGraph r) 5) :
    ProlificRootComponent G ≃ HighDegreeAmbientComponent G r := by
  let trace := survivingComponentEquiv G r
  let forward (K : ProlificRootComponent G) :
      HighDegreeAmbientComponent G r := by
    let SK : SurvivingRootComponent G r :=
      ⟨K.1, prolific_survives G K r⟩
    refine ⟨trace SK, ?_⟩
    exact minDegreeAtLeast_of_iso (survivingComponentIso G r SK)
      (hDegree K)
  have forward_injective : Function.Injective forward := by
    intro K L hKL
    apply Subtype.ext
    have hAmbient := congrArg
      (fun C : HighDegreeAmbientComponent G r ↦ C.1) hKL
    have hSurviving :
        (⟨K.1, prolific_survives G K r⟩ : SurvivingRootComponent G r) =
          ⟨L.1, prolific_survives G L r⟩ := trace.injective hAmbient
    have hVal := congrArg
      (fun M : SurvivingRootComponent G r ↦ M.1) hSurviving
    exact hVal
  have forward_surjective : Function.Surjective forward := by
    intro C
    let SK := trace.symm C.1
    have hIso := survivingComponentIso G r SK
    have hTrace : trace SK = C.1 := trace.apply_symm_apply C.1
    have hConnected :
        ((componentGraph G SK.1).iteratedLineGraph r).graph.Connected :=
      hIso.connected_iff.mpr (by
        rw [hTrace]
        exact componentGraph_connected (G.iteratedLineGraph r) C.1)
    have hDegreeRoot :
        MinDegreeAtLeast ((componentGraph G SK.1).iteratedLineGraph r) 5 :=
      minDegreeAtLeast_of_iso hIso.symm (by
        rw [hTrace]
        exact C.2)
    have hEventually :
        HighDegreeTail.EventuallyConnectedMinDegreeThree
          (componentGraph G SK.1) := by
      refine ⟨r, hConnected, fun x ↦ ?_⟩
      exact le_trans (by omega) (hDegreeRoot x)
    let K : ProlificRootComponent G := ⟨SK.1, hEventually⟩
    refine ⟨K, ?_⟩
    apply Subtype.ext
    change trace
      (⟨K.1, prolific_survives G K r⟩ : SurvivingRootComponent G r) = C.1
    have hSK :
        (⟨K.1, prolific_survives G K r⟩ : SurvivingRootComponent G r) =
          SK := by
      apply Subtype.ext
      rfl
    rw [hSK]
    exact trace.apply_symm_apply C.1
  exact Equiv.ofBijective forward ⟨forward_injective, forward_surjective⟩

/-! ## One common high-degree stage for the prolific subfamilies -/

/-- The two finite prolific component families admit one common line depth
at which every member is connected and has minimum degree at least five.
The sum `sG + sH` avoids any dependent rewriting around a maximum. -/
theorem exists_common_prolific_component_stage
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    ∃ S,
      (∀ K : ProlificRootComponent G,
        ((componentGraph G K.1).iteratedLineGraph S).graph.Connected ∧
          MinDegreeAtLeast
            ((componentGraph G K.1).iteratedLineGraph S) 5) ∧
      (∀ L : ProlificRootComponent H,
        ((componentGraph H L.1).iteratedLineGraph S).graph.Connected ∧
          MinDegreeAtLeast
            ((componentGraph H L.1).iteratedLineGraph S) 5) := by
  obtain ⟨sG, hsG⟩ :=
    HighDegreeTail.exists_common_connected_minDegree_five_tail_family
      (fun K : ProlificRootComponent G ↦ componentGraph G K.1)
      (fun K ↦ K.2)
  obtain ⟨sH, hsH⟩ :=
    HighDegreeTail.exists_common_connected_minDegree_five_tail_family
      (fun L : ProlificRootComponent H ↦ componentGraph H L.1)
      (fun L ↦ L.2)
  refine ⟨sG + sH, ?_, ?_⟩
  · intro K
    obtain ⟨hConnected, _hEdge, hDegree⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        ((componentGraph G K.1).iteratedLineGraph sG)
        (hsG K).1 (hsG K).2 sH
    constructor
    · rw [FiniteSimpleGraph.iteratedLineGraph_add]
      exact hConnected
    · rw [FiniteSimpleGraph.iteratedLineGraph_add]
      exact hDegree
  · intro L
    obtain ⟨hConnected, _hEdge, hDegree⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        ((componentGraph H L.1).iteratedLineGraph sH)
        (hsH L).1 (hsH L).2 sG
    constructor
    · rw [Nat.add_comm, FiniteSimpleGraph.iteratedLineGraph_add]
      exact hConnected
    · rw [Nat.add_comm, FiniteSimpleGraph.iteratedLineGraph_add]
      exact hDegree

/-- At every offset after a common high-degree stage, the ambient component
matching restricts to a perfect matching of the fixed prolific root
carriers. -/
theorem hasPerfectMatching_prolific_components_at_tailDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) (S r : Nat)
    (hStageG : ∀ K : ProlificRootComponent G,
      ((componentGraph G K.1).iteratedLineGraph S).graph.Connected ∧
        MinDegreeAtLeast ((componentGraph G K.1).iteratedLineGraph S) 5)
    (hStageH : ∀ L : ProlificRootComponent H,
      ((componentGraph H L.1).iteratedLineGraph S).graph.Connected ∧
        MinDegreeAtLeast ((componentGraph H L.1).iteratedLineGraph S) 5) :
    NestedMatching.HasPerfectMatching
      (fun (K : ProlificRootComponent G)
          (L : ProlificRootComponent H) ↦
        LevelThreeWLEquivalent (S + r)
          (componentGraph G K.1) (componentGraph H L.1)) := by
  let n := S + r
  have hDegreeG : ∀ K : ProlificRootComponent G,
      MinDegreeAtLeast ((componentGraph G K.1).iteratedLineGraph n) 5 := by
    intro K
    obtain ⟨_hConnected, _hEdge, hDegree⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        ((componentGraph G K.1).iteratedLineGraph S)
        (hStageG K).1 (hStageG K).2 r
    simpa only [n, FiniteSimpleGraph.iteratedLineGraph_add] using hDegree
  have hDegreeH : ∀ L : ProlificRootComponent H,
      MinDegreeAtLeast ((componentGraph H L.1).iteratedLineGraph n) 5 := by
    intro L
    obtain ⟨_hConnected, _hEdge, hDegree⟩ :=
      HighDegreeTail.connected_tower_of_minDegree_five
        ((componentGraph H L.1).iteratedLineGraph S)
        (hStageH L).1 (hStageH L).2 r
    simpa only [n, FiniteSimpleGraph.iteratedLineGraph_add] using hDegree
  let eG := prolificRootEquivHighDegreeAmbient G n hDegreeG
  let eH := prolificRootEquivHighDegreeAmbient H n hDegreeH
  obtain ⟨m, hm⟩ :=
    hasPerfectMatching_components_at_depth_of_allDepth h n
  have hHigh : ∀ C : (G.iteratedLineGraph n).graph.ConnectedComponent,
      MinDegreeAtLeast (componentGraph (G.iteratedLineGraph n) C) 5 ↔
        MinDegreeAtLeast
          (componentGraph (H.iteratedLineGraph n) (m C)) 5 := by
    intro C
    constructor
    · exact minDegreeAtLeast_of_threeWLEquivalent (hm C)
    · exact minDegreeAtLeast_of_threeWLEquivalent (hm C).symm
  let mHigh : HighDegreeAmbientComponent G n ≃
      HighDegreeAmbientComponent H n := m.subtypeEquiv hHigh
  let matching : ProlificRootComponent G ≃ ProlificRootComponent H :=
    eG.trans (mHigh.trans eH.symm)
  refine ⟨matching, ?_⟩
  intro K
  let SK : SurvivingRootComponent G n :=
    ⟨K.1, prolific_survives G K n⟩
  let L := matching K
  let SL : SurvivingRootComponent H n :=
    ⟨L.1, prolific_survives H L n⟩
  have hIndex : eH L = mHigh (eG K) := by
    change eH (eH.symm (mHigh (eG K))) = mHigh (eG K)
    exact eH.apply_symm_apply (mHigh (eG K))
  have hLeft : ThreeWLEquivalent
      ((componentGraph G K.1).iteratedLineGraph n)
      (componentGraph (G.iteratedLineGraph n) (eG K).1) := by
    exact ThreeWLEquivalent.of_iso (survivingComponentIso G n SK)
  have hMiddle : ThreeWLEquivalent
      (componentGraph (G.iteratedLineGraph n) (eG K).1)
      (componentGraph (H.iteratedLineGraph n) (eH L).1) := by
    rw [hIndex]
    exact hm (eG K).1
  have hRight : ThreeWLEquivalent
      (componentGraph (H.iteratedLineGraph n) (eH L).1)
      ((componentGraph H L.1).iteratedLineGraph n) := by
    exact ThreeWLEquivalent.of_iso
      (survivingComponentIso H n SL).symm
  change ThreeWLEquivalent
    ((componentGraph G K.1).iteratedLineGraph n)
    ((componentGraph H L.1).iteratedLineGraph n)
  exact (hLeft.trans hMiddle).trans hRight

/-! ## Persistent prolific matching and reattachment of the complement -/

/-- Finite matching compactness on the common high-degree tail produces one
literal matching of prolific root components that works at every depth,
including the finite prefix by checked Whitney-general backward transfer. -/
theorem hasPerfectMatching_prolific_components_allDepth
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H) :
    NestedMatching.HasPerfectMatching
      (fun (K : ProlificRootComponent G)
          (L : ProlificRootComponent H) ↦
        AllDepthThreeWLEquivalent
          (componentGraph G K.1) (componentGraph H L.1)) := by
  obtain ⟨S, hStageG, hStageH⟩ :=
    exists_common_prolific_component_stage G H
  let R := fun r (K : ProlificRootComponent G)
      (L : ProlificRootComponent H) ↦
    LevelThreeWLEquivalent (S + r)
      (componentGraph G K.1) (componentGraph H L.1)
  have hGeneralG : ∀ (K : ProlificRootComponent G) (r : Nat),
      ILGProof.PairRefinement.WhitneyGeneral
        ((componentGraph G K.1).iteratedLineGraph r).graph := by
    intro K
    exact whitneyGeneral_iteratedLineGraph_of_eventually
      (componentGraph G K.1) (componentGraph_connected G K.1) K.2
  have hGeneralH : ∀ (L : ProlificRootComponent H) (r : Nat),
      ILGProof.PairRefinement.WhitneyGeneral
        ((componentGraph H L.1).iteratedLineGraph r).graph := by
    intro L
    exact whitneyGeneral_iteratedLineGraph_of_eventually
      (componentGraph H L.1) (componentGraph_connected H L.1) L.2
  have hSucc : ∀ r K L, R (r + 1) K L → R r K L := by
    intro r K L hNext
    exact levelThreeWLEquivalent_of_succ_of_whitneyGeneral
      (componentGraph G K.1) (componentGraph H L.1) (S + r)
      (hGeneralG K (S + r)) (hGeneralH L (S + r)) (by
        simpa only [R, Nat.add_assoc] using hNext)
  have hMatching : ∀ r, NestedMatching.HasPerfectMatching (R r) := by
    intro r
    exact hasPerfectMatching_prolific_components_at_tailDepth
      h S r hStageG hStageH
  obtain ⟨matching, hmatching⟩ :=
    NestedMatching.exists_supportsPerfectMatching_all_of_succ
      R hSucc hMatching
  refine ⟨matching, ?_⟩
  intro K q
  have hDown : ∀ {a b : Nat}, a ≤ b →
      LevelThreeWLEquivalent b
          (componentGraph G K.1) (componentGraph H (matching K).1) →
        LevelThreeWLEquivalent a
          (componentGraph G K.1) (componentGraph H (matching K).1) := by
    intro a b hab hLevel
    induction b, hab using Nat.le_induction with
    | base => exact hLevel
    | succ b _hab ih =>
        exact ih (levelThreeWLEquivalent_of_succ_of_whitneyGeneral
          (componentGraph G K.1) (componentGraph H (matching K).1) b
          (hGeneralG K b) (hGeneralH (matching K) b) hLevel)
  by_cases hq : S ≤ q
  · let d := q - S
    have hSd : S + d = q := Nat.add_sub_of_le hq
    simpa only [R, hSd] using hmatching d K
  · have hqS : q ≤ S := Nat.le_of_not_ge hq
    have hAtS : LevelThreeWLEquivalent S
        (componentGraph G K.1) (componentGraph H (matching K).1) := by
      simpa only [R, Nat.add_zero] using hmatching 0 K
    exact hDown hqS hAtS

/-- A root component matching can be chosen so that eventuality is preserved
in both directions.  If a mate is canonical, checked nonprolific rigidity
makes the pair isomorphic and eventuality transports across that isomorphism;
otherwise the supplied growth implication applies directly. -/
theorem hasPerfectMatching_root_components_preserving_eventuality
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (hRoot : ThreeWLEquivalent G H)
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y) :
    ∃ m : G.graph.ConnectedComponent ≃ H.graph.ConnectedComponent,
      ∀ K,
        ThreeWLEquivalent (componentGraph G K) (componentGraph H (m K)) ∧
          (HighDegreeTail.EventuallyConnectedMinDegreeThree
              (componentGraph G K) ↔
            HighDegreeTail.EventuallyConnectedMinDegreeThree
              (componentGraph H (m K))) := by
  obtain ⟨m, hm⟩ := hasPerfectMatching_components_of_threeWLEquivalent hRoot
  refine ⟨m, fun K ↦ ⟨hm K, ?_⟩⟩
  constructor
  · intro hEventuallyG
    by_cases hCanonicalH :
        IsCanonicalNonprolific (componentGraph H (m K)).graph
    · have hIso :=
        isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
          (hm K) (componentGraph_connected G K)
          (componentGraph_connected H (m K))
          (Or.inr (certifiedNonprolific_of_canonical
            (componentGraph H (m K)).graph hCanonicalH))
      exact eventuallyConnectedMinDegreeThree_of_iso hIso hEventuallyG
    · exact hGrowthH (componentGraph H (m K))
        (componentGraph_connected H (m K)) hCanonicalH
  · intro hEventuallyH
    by_cases hCanonicalG : IsCanonicalNonprolific (componentGraph G K).graph
    · have hIso :=
        isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
          (hm K) (componentGraph_connected G K)
          (componentGraph_connected H (m K))
          (certifiedNonprolific_of_canonical
            (componentGraph G K).graph hCanonicalG)
      exact eventuallyConnectedMinDegreeThree_of_iso hIso.symm hEventuallyH
    · exact hGrowthG (componentGraph G K)
        (componentGraph_connected G K) hCanonicalG

/-- **Mixed prolific/nonprolific persistent component matching.**  This is
the component-matching premise of `PartialFrameFinalAssembly`: root 3-WL holds on every
matched component, while all-depth persistence is required only when both
members enter the eventual high-degree branch. -/
theorem hasPerfectMatching_finalAssemblyRelation
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : AllDepthThreeWLEquivalent G H)
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y) :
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
  classical
  obtain ⟨prolificMatching, hProlific⟩ :=
    hasPerfectMatching_prolific_components_allDepth h
  obtain ⟨rootMatching, hRoot⟩ :=
    hasPerfectMatching_root_components_preserving_eventuality
      ((levelThreeWLEquivalent_zero G H).1 (h 0)) hGrowthG hGrowthH
  let pG := fun K : G.graph.ConnectedComponent ↦
    HighDegreeTail.EventuallyConnectedMinDegreeThree (componentGraph G K)
  let pH := fun L : H.graph.ConnectedComponent ↦
    HighDegreeTail.EventuallyConnectedMinDegreeThree (componentGraph H L)
  let nonprolificMatching : {K // ¬pG K} ≃ {L // ¬pH L} :=
    rootMatching.subtypeEquiv fun K ↦ not_congr (hRoot K).2
  let matching : G.graph.ConnectedComponent ≃ H.graph.ConnectedComponent :=
    (Equiv.sumCompl pG).symm.trans
      ((prolificMatching.sumCongr nonprolificMatching).trans
        (Equiv.sumCompl pH))
  refine ⟨matching, ?_⟩
  intro K
  by_cases hEventually : pG K
  · let KP : ProlificRootComponent G := ⟨K, hEventually⟩
    have hApply : matching K = (prolificMatching KP).1 := by
      simp only [matching, Equiv.trans_apply,
        Equiv.sumCompl_symm_apply_of_pos hEventually,
        Equiv.sumCongr_apply, Sum.map_inl, Equiv.sumCompl_apply_inl]
      congr 1
    rw [hApply]
    have hAll := hProlific KP
    exact ⟨(levelThreeWLEquivalent_zero
      (componentGraph G K)
      (componentGraph H (prolificMatching KP).1)).1 (hAll 0),
        fun _hG _hH ↦ hAll⟩
  · have hApply : matching K = rootMatching K := by
      simp only [matching, Equiv.trans_apply,
        Equiv.sumCompl_symm_apply_of_neg hEventually,
        Equiv.sumCongr_apply, Sum.map_inr, Equiv.sumCompl_apply_inr,
        nonprolificMatching, Equiv.subtypeEquiv_apply]
    rw [hApply]
    exact ⟨(hRoot K).1, fun hG _hH ↦ (hEventually hG).elim⟩

/-- Quantified spelling matching the first argument of
`PartialFrameFinalAssembly.isomorphic_of_componentMatching_growth_identification_whitney`.
Thus the component-matching premise is no longer an independent gap once the
two universe instances of the explicit growth implication are supplied. -/
theorem prolificPersistentComponentMatching_of_growth
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y) :
    ∀ (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}),
      AllDepthThreeWLEquivalent G H →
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
  intro G H h
  exact hasPerfectMatching_finalAssemblyRelation h hGrowthG hGrowthH

end MixedComponentTowerMatching
end ILGTower
