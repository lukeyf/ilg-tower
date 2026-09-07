import ILGTower.Graph.ComponentIsoAssembly
import ILGTower.Graph.HighDegreeTail
import ILGTower.Graph.NonprolificCanonicalPaths
import ILGTower.Theorem.WhitneyDescent
import ILGTower.WL.ComponentParabolicMatching
import ILGTower.WL.FiniteTopExtraction
import ILGTower.WL.MixedComponentTowerMatching

/-!
# Final assembly of the Line-WL tower argument

This module closes all logical bookkeeping between the presently checked
parts of the proof and the exact proposition `LineWLTowerStatement`.  The
low-level assembly theorem has four explicit inputs:

* a component matching that is persistent only on pairs whose two members
  enter the prolific high-degree branch;
* the published eventual-growth theorem for connected graphs outside the
  canonical nonprolific families;
* the high-degree tuple compiler, whose output is full-width stable tuple
  equivalence rather than a graph isomorphism; and
* Whitney's connected line-root dichotomy.

The final corollary discharges the first input using the checked partial
surviving-component trace and mixed-component matching.  Thus its remaining
inputs are the published eventual-growth implication (at the two universes),
the high-degree compiler, and Whitney's dichotomy.  None is hidden in a
typeclass, an axiom, or a theorem-valued structure.  The elementary
nonprolific cases, synchronization of prolific tails, finite-top extraction,
exclusion of the Whitney exception, and final componentwise graph-isomorphism
assembly are all checked below.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.FinalTowerAssembly

open ILGProof.Framework
open ILGTower.ComponentParabolicMatching
open ILGTower.NestedCenterBlocks
open ILGTower.NonprolificClassification

universe u v

/-! ## Connectivity of the finite prefix below a nonempty line level -/

/-- If a connected graph has a vertex at line depth `S`, every line level up
to `S` is connected.  Nonemptiness at the later level supplies an edge at
the preceding level, so connectedness propagates one line step at a time.

This lemma is used only to feed the connected form of Whitney's theorem; it
does not assume eventual growth or a minimum-degree bound. -/
private theorem iteratedLineGraph_connected_of_le_of_later_nonempty
    (K : FiniteSimpleGraph.{u}) (hConnected : K.graph.Connected) :
    ∀ S, Nonempty (K.iteratedLineGraph S).Vertex →
      ∀ r, r ≤ S → (K.iteratedLineGraph r).graph.Connected := by
  intro S
  induction S with
  | zero =>
      intro _hVertex r hr
      have hr0 : r = 0 := by omega
      subst r
      simpa using hConnected
  | succ S ih =>
      intro hLater
      have hEdge :
          (K.iteratedLineGraph S).graph.edgeSet.Nonempty := by
        rw [FiniteSimpleGraph.iteratedLineGraph_succ] at hLater
        change Nonempty (K.iteratedLineGraph S).graph.edgeSet at hLater
        obtain ⟨e⟩ := hLater
        exact ⟨e.1, e.2⟩
      have hVertex : Nonempty (K.iteratedLineGraph S).Vertex := by
        obtain ⟨e, _he⟩ := hEdge
        exact ⟨e.out.1⟩
      have hPrefix := ih hVertex
      intro r hr
      by_cases hrs : r = S + 1
      · subst r
        rw [FiniteSimpleGraph.iteratedLineGraph_succ]
        exact LineGeometry.FiniteSimpleGraph.lineGraph_connected
          (K.iteratedLineGraph S) (hPrefix S (Nat.le_refl S)) hEdge
      · exact hPrefix r (by omega)

/-! ## Connected component theorem -/

/-- **Connected final assembly.**  For a connected all-depth-equivalent
pair, the exact prolific/nonprolific alternatives, a full-width compiler in
the minimum-degree-five branch, and connected Whitney descent imply an
actual graph isomorphism.

The compiler premise deliberately concludes only stable full-width tuple
equivalence.  The conversion of that data to an isomorphism is the checked
finite-top theorem `isomorphic_of_threeWL_of_fullWidth_stable`. -/
theorem connected_isomorphic_of_classification_compiler_whitney
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hGrowthG : ¬ IsCanonicalNonprolific G.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree G)
    (hGrowthH : ¬ IsCanonicalNonprolific H.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree H)
    (hHighDegreeCompiler :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y →
          StableGraphTupleRefinementEquivalent
            (k := Fintype.card X.Vertex) X.graph Y.graph)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨
            WhitneyDescent.IsWhitneyExceptional X Y) :
    G.Isomorphic H := by
  have hRoot : ThreeWLEquivalent G H :=
    (levelThreeWLEquivalent_zero G H).1 (hAll 0)
  by_cases hNonprolificG : IsCanonicalNonprolific G.graph
  · exact isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
      hRoot hConnectedG hConnectedH
        (certifiedNonprolific_of_canonical G.graph hNonprolificG)
  · have hEventuallyG := hGrowthG hNonprolificG
    by_cases hNonprolificH : IsCanonicalNonprolific H.graph
    · exact
        isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
        hRoot hConnectedG hConnectedH
          (Or.inr (certifiedNonprolific_of_canonical H.graph hNonprolificH))
    · have hEventuallyH := hGrowthH hNonprolificH
      obtain ⟨S, hConnectedGS, hConnectedHS, hDegreeGS, hDegreeHS⟩ :=
        HighDegreeTail.exists_common_connected_minDegree_five_tail
          G H hEventuallyG hEventuallyH
      have hShifted : AllDepthThreeWLEquivalent
          (G.iteratedLineGraph S) (H.iteratedLineGraph S) :=
        hAll.shift S
      have hFull := hHighDegreeCompiler
        (G.iteratedLineGraph S) (H.iteratedLineGraph S)
        hConnectedGS hConnectedHS hDegreeGS hDegreeHS hShifted
      have hTailIso :
          (G.iteratedLineGraph S).Isomorphic
            (H.iteratedLineGraph S) :=
        isomorphic_of_threeWL_of_fullWidth_stable
          (G.iteratedLineGraph S) (H.iteratedLineGraph S)
          ((levelThreeWLEquivalent_zero
            (G.iteratedLineGraph S) (H.iteratedLineGraph S)).1
              (hShifted 0)) hFull
      have hLaterG : Nonempty (G.iteratedLineGraph S).Vertex :=
        hConnectedGS.nonempty
      have hLaterH : Nonempty (H.iteratedLineGraph S).Vertex :=
        hConnectedHS.nonempty
      apply WhitneyDescent.isomorphic_of_highDegree_tail_of_whitney_dichotomy
        G H S hTailIso hDegreeGS
      intro r hr hLine
      exact hWhitney
        (G.iteratedLineGraph r) (H.iteratedLineGraph r)
        (iteratedLineGraph_connected_of_le_of_later_nonempty
          G hConnectedG S hLaterG r (Nat.le_of_lt hr))
        (iteratedLineGraph_connected_of_le_of_later_nonempty
          H hConnectedH S hLaterH r (Nat.le_of_lt hr))
        (by
          simpa only [FiniteSimpleGraph.iteratedLineGraph_succ] using hLine)

/-! ## Arbitrary finite graphs -/

/-- A component matching, together with the connected inputs above for every
component, assembles to an isomorphism of arbitrary finite graphs.  The
matching asks for root 3-WL equivalence on every pair, but all-depth
persistence only when both paired components enter the eventual high-degree
branch.  Thus no tail information is demanded for a path, cycle, singleton,
or claw: root 3-WL already closes those checked cases.

Repeated isomorphic components and isolated vertices are handled by the
literal component equivalence in `hComponentMatching` and by
`ComponentIsoAssembly.graphIso_of_componentwise_nonempty`. -/
theorem isomorphic_of_componentMatching_classification_compiler_whitney
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hComponentMatching :
      NestedMatching.HasPerfectMatching
        (fun (K : G.graph.ConnectedComponent)
            (L : H.graph.ConnectedComponent) ↦
          ThreeWLEquivalent (componentGraph G K) (componentGraph H L) ∧
            (HighDegreeTail.EventuallyConnectedMinDegreeThree
                (componentGraph G K) →
              HighDegreeTail.EventuallyConnectedMinDegreeThree
                (componentGraph H L) →
              AllDepthThreeWLEquivalent
                (componentGraph G K) (componentGraph H L))))
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hHighDegreeCompiler :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y →
          StableGraphTupleRefinementEquivalent
            (k := Fintype.card X.Vertex) X.graph Y.graph)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨
            WhitneyDescent.IsWhitneyExceptional X Y) :
    G.Isomorphic H := by
  obtain ⟨componentEquiv, hComponentEquiv⟩ := hComponentMatching
  exact ComponentIsoAssembly.graphIso_of_componentwise_nonempty
    G.graph H.graph componentEquiv (fun K ↦ by
      let X := componentGraph G K
      let Y := componentGraph H (componentEquiv K)
      have hConnectedX : X.graph.Connected := componentGraph_connected G K
      have hConnectedY : Y.graph.Connected :=
        componentGraph_connected H (componentEquiv K)
      have hPair := hComponentEquiv K
      by_cases hNonprolificX : IsCanonicalNonprolific X.graph
      · exact
          isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
            hPair.1 hConnectedX hConnectedY
              (certifiedNonprolific_of_canonical X.graph hNonprolificX)
      · have hEventuallyX := hGrowthG X hConnectedX hNonprolificX
        by_cases hNonprolificY : IsCanonicalNonprolific Y.graph
        · exact
            isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
              hPair.1 hConnectedX hConnectedY
                (Or.inr
                  (certifiedNonprolific_of_canonical Y.graph hNonprolificY))
        · have hEventuallyY := hGrowthH Y hConnectedY hNonprolificY
          exact connected_isomorphic_of_classification_compiler_whitney
            X Y hConnectedX hConnectedY
            (hPair.2 hEventuallyX hEventuallyY)
            (fun _ ↦ hEventuallyX) (fun _ ↦ hEventuallyY)
            hHighDegreeCompiler hWhitney)

/-! ## Exact formal target -/

/-- **Final implication to the exact formal target.**  Once the
prolific-persistent component matching, the two universe instances of the
published eventual-growth theorem, the high-degree full-width compiler, and
Whitney's connected
dichotomy are supplied, the proposition defined by
`ILGTower.LineWLTowerStatement` is proved verbatim. -/
theorem lineWLTowerStatement_of_componentMatching_classification_compiler_whitney
    (hProlificPersistentComponentMatching :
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
                    (componentGraph G K) (componentGraph H L))))
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hHighDegreeCompiler :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y →
          StableGraphTupleRefinementEquivalent
            (k := Fintype.card X.Vertex) X.graph Y.graph)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨
            WhitneyDescent.IsWhitneyExceptional X Y) :
    LineWLTowerStatement.{u, v} := by
  intro G H hAll
  exact isomorphic_of_componentMatching_classification_compiler_whitney
    G H (hProlificPersistentComponentMatching G H hAll)
      hGrowthG hGrowthH hHighDegreeCompiler hWhitney

/-- **Reduced exact formal target.**  The mixed prolific/nonprolific
component matching is constructed internally from the same two eventual
growth implications used by the connected proof.  Consequently the exact
tower statement now has only three substantive external proof blocks:
eventual growth, the high-degree full-width compiler, and Whitney's connected
inverse-line dichotomy. -/
theorem lineWLTowerStatement_of_classification_compiler_whitney
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hHighDegreeCompiler :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y →
          StableGraphTupleRefinementEquivalent
            (k := Fintype.card X.Vertex) X.graph Y.graph)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨
            WhitneyDescent.IsWhitneyExceptional X Y) :
    LineWLTowerStatement.{u, v} :=
  lineWLTowerStatement_of_componentMatching_classification_compiler_whitney
    (MixedComponentTowerMatching.prolificPersistentComponentMatching_of_growth
      hGrowthG hGrowthH)
    hGrowthG hGrowthH hHighDegreeCompiler hWhitney

end ILGTower.FinalTowerAssembly
