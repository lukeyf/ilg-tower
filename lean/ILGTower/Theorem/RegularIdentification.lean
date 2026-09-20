import ILGTower.Theorem.PartialFrameFinalAssembly
import ILGTower.Theorem.RegularDepthHierarchy

/-!
# Identification and strictness on connected regular graphs

Regular graphs of degree at least three already satisfy the growth threshold.
The general eventual-growth theorem is therefore unnecessary on this domain.
Whitney reconstruction and finite-depth survivors remain explicit inputs.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.RegularIdentification

open RegularDepthHierarchy

universe u

/-- On the regular hierarchy domain, all-depth identification needs Whitney
reconstruction but no external minimum-degree growth theorem. -/
theorem isomorphic_of_allDepth_of_whitney
    (hWhitney : ∀ (X Y : FiniteSimpleGraph.{u}),
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (G H : FiniteSimpleGraph.{u})
    (hG : ConnectedRegularAtLeastThree G)
    (hH : ConnectedRegularAtLeastThree H)
    (hAll : AllDepthThreeWLEquivalent G H) : G.Isomorphic H := by
  apply PartialFrameFinalAssembly.connected_isomorphic_of_growth_identification_whitney
    G H hG.1 hH.1 hAll
  · exact fun _ ↦ ⟨0, hG.1, minDegreeAtLeast_three hG⟩
  · exact fun _ ↦ ⟨0, hH.1, minDegreeAtLeast_three hH⟩
  · exact HighDegreePartialIdentification.isomorphic_of_connected_minDegree_five_allDepth
  · exact hWhitney

/-- The strict hierarchy follows from Whitney reconstruction and witnesses
surviving each finite depth. All other graph and hierarchy steps are proved. -/
theorem strictHierarchy_of_whitney_survivors
    (hWhitney : ∀ (X Y : FiniteSimpleGraph.{u}),
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (hSurvivor : ∀ r, ∃ (G H : FiniteSimpleGraph.{u}),
      ConnectedRegularAtLeastThree G ∧ ConnectedRegularAtLeastThree H ∧
      ¬ G.Isomorphic H ∧ LevelThreeWLEquivalent r G H) :
    ∀ r, ∃ (G H : FiniteSimpleGraph.{u}),
      ConnectedRegularAtLeastThree G ∧ ConnectedRegularAtLeastThree H ∧
      CumulativeThreeWLEquivalent r G H ∧
        ¬ CumulativeThreeWLEquivalent (r + 1) G H :=
  cumulativeThreeWLEquivalent_strict
    (isomorphic_of_allDepth_of_whitney hWhitney) hSurvivor

end ILGTower.RegularIdentification
