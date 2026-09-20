import ILGTower.Graph.ComponentIsoAssembly
import ILGTower.Graph.NonprolificCanonicalPaths
import ILGTower.Theorem.WhitneyDescent
import ILGTower.WL.MixedComponentTowerMatching
import ILGTower.Theorem.HighDegreePartialIdentification

/-!
# Final assembly using the constructed partial-coordinate compiler

The connected and component bookkeeping below follows the checked final
assembly, but the high-degree branch uses the actual identification theorem
proved by the physical partial-coordinate construction.  The final export
retains only the explicit classical eventual-growth and connected Whitney
statements.  In particular, no tuple compiler, endpoint carrier, coordinate
frame, component-matching theorem, or graph-identification conclusion is
assumed by that final export.

The two classical inputs are the eventual minimum-degree growth implication
from Hartke--Higgins, *Minimum Degree Growth of the Iterated Line Graph*
(Ars Combinatoria 69, 2003, 275--283), and the connected inverse-line
dichotomy from Whitney, *Congruent Graphs and the Connectivity of Graphs*
(American Journal of Mathematics 54, 1932, 150--168).  Their exact logical
forms appear as ordinary explicit arguments, not as imported axioms.

Publisher sources:
https://combinatorialpress.com/ars-articles/volume-069-ars-articles/minimum-degree-growth-of-the-iterated-line-graph/
https://www.jstor.org/stable/2371086
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.PartialFrameFinalAssembly

open ILGTower.ComponentParabolicMatching
open ILGTower.NestedCenterBlocks
open ILGTower.NonprolificClassification

universe u v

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

/-- Connected assembly from the classical growth and Whitney statements,
using an explicit high-degree identification theorem.  The final export
below supplies this theorem from the actual partial-frame construction. -/
theorem connected_isomorphic_of_growth_identification_whitney
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hAll : AllDepthThreeWLEquivalent G H)
    (hGrowthG : ¬ IsCanonicalNonprolific G.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree G)
    (hGrowthH : ¬ IsCanonicalNonprolific H.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree H)
    (hHighDegreeIso :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y)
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
      have hTailIso := hHighDegreeIso
        (G.iteratedLineGraph S) (H.iteratedLineGraph S)
        hConnectedGS hConnectedHS hDegreeGS hDegreeHS hShifted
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
theorem isomorphic_of_componentMatching_growth_identification_whitney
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
    (hHighDegreeIso :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y)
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
          exact connected_isomorphic_of_growth_identification_whitney
            X Y hConnectedX hConnectedY
            (hPair.2 hEventuallyX hEventuallyY)
            (fun _ ↦ hEventuallyX) (fun _ ↦ hEventuallyY)
            hHighDegreeIso hWhitney)


/-- All finite components are matched internally, including disappearing
nonprolific components and repeated isomorphic components. -/
theorem lineWLTowerStatement_of_growth_identification_whitney
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hHighDegreeIso :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        MinDegreeAtLeast X 5 → MinDegreeAtLeast Y 5 →
        AllDepthThreeWLEquivalent X Y → X.Isomorphic Y)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y) :
    LineWLTowerStatement.{u, v} := by
  intro G H hAll
  exact isomorphic_of_componentMatching_growth_identification_whitney G H
    (MixedComponentTowerMatching.prolificPersistentComponentMatching_of_growth
      hGrowthG hGrowthH G H hAll)
    hGrowthG hGrowthH hHighDegreeIso hWhitney

/-- **All-graph final statement with the new compiler discharged.**
The only external mathematical inputs are the explicitly cited classical
growth implication and Whitney dichotomy.  The physical high-degree
construction, component matching, and all remaining descent are checked. -/
theorem lineWLTowerStatement_of_growth_whitney
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y) :
    LineWLTowerStatement.{u, v} :=
  lineWLTowerStatement_of_growth_identification_whitney hGrowthG hGrowthH
    HighDegreePartialIdentification.isomorphic_of_connected_minDegree_five_allDepth
    hWhitney

/-- Consequently every pair of nonisomorphic finite graphs has a finite
separating line depth, under only the two stated classical inputs. -/
theorem exists_separating_depth_of_growth_whitney
    (hGrowthG : ∀ X : FiniteSimpleGraph.{u},
      X.graph.Connected → ¬ IsCanonicalNonprolific X.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hGrowthH : ∀ Y : FiniteSimpleGraph.{v},
      Y.graph.Connected → ¬ IsCanonicalNonprolific Y.graph →
        HighDegreeTail.EventuallyConnectedMinDegreeThree Y)
    (hWhitney :
      ∀ (X : FiniteSimpleGraph.{u}) (Y : FiniteSimpleGraph.{v}),
        X.graph.Connected → Y.graph.Connected →
        X.lineGraph.Isomorphic Y.lineGraph →
          X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hNotIso : ¬ G.Isomorphic H) : ∃ r, ¬ LevelThreeWLEquivalent r G H := by
  by_contra h
  push Not at h
  exact hNotIso ((lineWLTowerStatement_of_growth_whitney hGrowthG hGrowthH hWhitney)
    G H h)

end ILGTower.PartialFrameFinalAssembly
