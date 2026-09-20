import ILGTower.Logic.LineInterpretation
import ILGTower.Logic.PublishedCountingInputs
import ILGTower.Logic.TaggedCopies
import ILGTower.Logic.InterpretationTransfer
import ILGTower.Theorem.RegularIdentification

/-!
# Hard prefixes derived from root counting hardness

The line-history interpretation and finite-copy preservation are proved
internally. The remaining inputs are the published general interpretation
theorem, the ordinary 3-WL/counting-logic correspondence, and root CFI
hardness. No survival property of line graphs is assumed.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.HardPrefixes

open Counting RegularDepthHierarchy

/-- Counting-logic pullback for all finite simple graphs, including empty
roots and line levels. The variable budget is linear in the line depth. -/
theorem counting_pullback
    (hOtto : OttoInterpretationTransfer)
    (G H : FiniteSimpleGraph.{0}) (r q : Nat) (hq : 2 ≤ q)
    (hEq : GraphEquivalent ((r + 1) * q) G H) :
    GraphEquivalent q (G.iteratedLineGraph r) (H.iteratedLineGraph r) := by
  exact hOtto.all (by omega) hq (LineInterpretation.interpretation r)
    (LineInterpretation.input G r) (LineInterpretation.input H r)
    (G.iteratedLineGraph r) (H.iteratedLineGraph r)
    (LineInterpretation.realizes G r) (LineInterpretation.realizes H r)
    (equivalent_tagged (graphStructure G) (graphStructure H) hEq)

/-- The finite line-depth prefix is bounded above by counting logic with
`3*(R+1)` variables. Under the paper's convention this is `(3R+2)`-FWL. -/
theorem cumulative_equivalent_of_counting
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (G H : FiniteSimpleGraph.{0}) (R : Nat)
    (hEq : GraphEquivalent (3 * (R + 1)) G H) :
    CumulativeThreeWLEquivalent R G H := by
  intro r hr
  apply (hWL (G.iteratedLineGraph r) (H.iteratedLineGraph r)).mp
  apply counting_pullback hOtto G H r 3 (by omega)
  exact hEq.mono (by omega)

/-- Theorem 4, with a linear order bound retained for the cost analysis.
Only published root-graph hardness is supplied externally. -/
theorem exists_linear_cubic_hard_prefixes
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (hCFI : LinearCubicCFILowerBound) :
    ∃ C : Nat, 1 ≤ C ∧ ∀ R : Nat, ∃ G H : FiniteSimpleGraph.{0},
      ConnectedCubic G ∧ ConnectedCubic H ∧
      Fintype.card G.Vertex = Fintype.card H.Vertex ∧
      3 * (R + 1) ≤ Fintype.card G.Vertex ∧
      Fintype.card G.Vertex ≤ C * (3 * (R + 1)) ∧
      ¬ G.Isomorphic H ∧ CumulativeThreeWLEquivalent R G H := by
  obtain ⟨C, hC, hFamily⟩ := hCFI
  refine ⟨C, hC, ?_⟩
  intro R
  obtain ⟨G, H, hG, hH, hOrder, hLower, hUpper, hNotIso, hEq⟩ :=
    hFamily (3 * (R + 1)) (by omega)
  refine ⟨G, H, hG, hH, hOrder, hLower, hUpper, hNotIso, ?_⟩
  exact cumulative_equivalent_of_counting hOtto hWL G H R hEq

/-- Arbitrarily long hard prefixes on connected nonisomorphic cubic graphs. -/
theorem exists_cubic_hard_prefix
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (hCFI : LinearCubicCFILowerBound) (R : Nat) :
    ∃ G H : FiniteSimpleGraph.{0}, ConnectedCubic G ∧ ConnectedCubic H ∧
      ¬ G.Isomorphic H ∧ CumulativeThreeWLEquivalent R G H := by
  obtain ⟨_C, _hC, hFamily⟩ := exists_linear_cubic_hard_prefixes hOtto hWL hCFI
  obtain ⟨G, H, hG, hH, _hOrder, _hLower, _hUpper, hNotIso, hPrefix⟩ := hFamily R
  exact ⟨G, H, hG, hH, hNotIso, hPrefix⟩

/-- Strictness no longer assumes line-depth survivors. The construction above
supplies them from the published CFI and interpretation results. -/
theorem strict_hierarchy
    (hOtto : OttoInterpretationTransfer) (hWL : ThreeWLCharacterization)
    (hCFI : LinearCubicCFILowerBound)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y) :
    ∀ r, ∃ G H : FiniteSimpleGraph.{0},
      ConnectedRegularAtLeastThree G ∧ ConnectedRegularAtLeastThree H ∧
      CumulativeThreeWLEquivalent r G H ∧
        ¬ CumulativeThreeWLEquivalent (r + 1) G H := by
  apply RegularIdentification.strictHierarchy_of_whitney_survivors hWhitney
  intro r
  obtain ⟨G, H, hG, hH, hNotIso, hPrefix⟩ := exists_cubic_hard_prefix hOtto hWL hCFI r
  exact ⟨G, H, hG.regularDomain, hH.regularDomain, hNotIso, hPrefix r (Nat.le_refl r)⟩

end ILGTower.HardPrefixes
