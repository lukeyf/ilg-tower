import ILGTower.Neural.GraphAdapter
import ILGTower.Theorem.HardPrefixes

/-!
# Universal identification and strict improvement for adapter families

These are expressivity statements about a family of encoders. They assert
the existence of separating parameters, not successful training or separation
by every member of that family.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Neural.GraphAdapter

open UniversalAdapter NonprolificClassification

universe v w

/-- The root/top adapter separates every nonisomorphic pair at some finite
depth, conditional only on the two classical graph inputs and the specified
backbone family's equivalence to 3-WL. -/
theorem universal_identification
    {Θ : Type v} {E : Type w}
    (encoder : Θ → FiniteSimpleGraph.{0} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (hGrowth : ∀ X : FiniteSimpleGraph.{0}, X.graph.Connected →
      ¬ IsCanonicalNonprolific X.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (G H : FiniteSimpleGraph.{0}) (hNotIso : ¬ G.Isomorphic H) :
    ∃ r θ, rootTop encoder (fun K ↦ K.iteratedLineGraph r) θ G ≠
      rootTop encoder (fun K ↦ K.iteratedLineGraph r) θ H := by
  obtain ⟨r, hr⟩ := PartialFrameFinalAssembly.exists_separating_depth_of_growth_whitney
    hGrowth hGrowth hWhitney G H hNotIso
  obtain ⟨θ, hθ⟩ := (exists_separating_encoder_iff encoder hencoder r G H).mpr
    (fun h ↦ hr (h r (Nat.le_refl r)))
  exact ⟨r, θ, hθ⟩

/-- Each extra depth separates a pair missed by every model at the preceding
depth. The root CFI and interpretation inputs are explicitly published facts;
the line-depth witnesses are constructed in `HardPrefixes`. -/
theorem strict_depth_improvement
    {Θ : Type v} {E : Type w}
    (encoder : Θ → FiniteSimpleGraph.{0} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (hOtto : Counting.OttoInterpretationTransfer)
    (hWL : Counting.ThreeWLCharacterization)
    (hCFI : Counting.LinearCubicCFILowerBound)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (r : Nat) :
    ∃ G H : FiniteSimpleGraph.{0},
      Indistinguishable (rootTop encoder (fun K ↦ K.iteratedLineGraph r)) G H ∧
      ∃ θ, rootTop encoder (fun K ↦ K.iteratedLineGraph (r + 1)) θ G ≠
        rootTop encoder (fun K ↦ K.iteratedLineGraph (r + 1)) θ H := by
  obtain ⟨G, H, _hG, _hH, hPrefix, hNext⟩ :=
    HardPrefixes.strict_hierarchy hOtto hWL hCFI hWhitney r
  exact ⟨G, H, (rootTop_iff_cumulative encoder hencoder r G H).mpr hPrefix,
    (exists_separating_encoder_iff encoder hencoder (r + 1) G H).mpr hNext⟩

/-- The connected order/top family has the same universal guarantee. -/
theorem connected_universal_identification
    {Θ : Type v} {E : Type w} [Nonempty Θ]
    (encoder : Θ → FiniteSimpleGraph.{0} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (hGrowth : ∀ X : FiniteSimpleGraph.{0}, X.graph.Connected →
      ¬ IsCanonicalNonprolific X.graph →
      HighDegreeTail.EventuallyConnectedMinDegreeThree X)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (G H : FiniteSimpleGraph.{0}) (hG : G.graph.Connected) (hH : H.graph.Connected)
    (hNotIso : ¬ G.Isomorphic H) :
    ∃ r θ,
      orderTop encoder (fun K ↦ K.iteratedLineGraph r) (fun K ↦ Fintype.card K.Vertex) θ G ≠
      orderTop encoder (fun K ↦ K.iteratedLineGraph r) (fun K ↦ Fintype.card K.Vertex) θ H := by
  classical
  obtain ⟨r, hr⟩ := PartialFrameFinalAssembly.exists_separating_depth_of_growth_whitney
    hGrowth hGrowth hWhitney G H hNotIso
  have hNotPrefix : ¬ CumulativeThreeWLEquivalent r G H :=
    fun h ↦ hr (h r (Nat.le_refl r))
  rw [← orderTop_iff_cumulative encoder hencoder r G H hG hH] at hNotPrefix
  simp only [Indistinguishable, not_forall] at hNotPrefix
  obtain ⟨θ, hθ⟩ := hNotPrefix
  exact ⟨r, θ, hθ⟩

/-- Strictness also holds inside the connected domain. -/
theorem connected_strict_depth_improvement
    {Θ : Type v} {E : Type w} [Nonempty Θ]
    (encoder : Θ → FiniteSimpleGraph.{0} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (hOtto : Counting.OttoInterpretationTransfer)
    (hWL : Counting.ThreeWLCharacterization)
    (hCFI : Counting.LinearCubicCFILowerBound)
    (hWhitney : ∀ X Y : FiniteSimpleGraph.{0},
      X.graph.Connected → Y.graph.Connected →
      X.lineGraph.Isomorphic Y.lineGraph →
        X.Isomorphic Y ∨ WhitneyDescent.IsWhitneyExceptional X Y)
    (r : Nat) :
    ∃ G H : FiniteSimpleGraph.{0}, G.graph.Connected ∧ H.graph.Connected ∧
      Indistinguishable (orderTop encoder (fun K ↦ K.iteratedLineGraph r)
        (fun K ↦ Fintype.card K.Vertex)) G H ∧
      ∃ θ,
        orderTop encoder (fun K ↦ K.iteratedLineGraph (r + 1))
          (fun K ↦ Fintype.card K.Vertex) θ G ≠
        orderTop encoder (fun K ↦ K.iteratedLineGraph (r + 1))
          (fun K ↦ Fintype.card K.Vertex) θ H := by
  classical
  obtain ⟨G, H, hG, hH, hPrefix, hNext⟩ :=
    HardPrefixes.strict_hierarchy hOtto hWL hCFI hWhitney r
  have hOld := (orderTop_iff_cumulative encoder hencoder r G H hG.1 hH.1).mpr hPrefix
  rw [← orderTop_iff_cumulative encoder hencoder (r + 1) G H hG.1 hH.1] at hNext
  simp only [Indistinguishable, not_forall] at hNext
  exact ⟨G, H, hG.1, hH.1, hOld, hNext⟩

end ILGTower.Neural.GraphAdapter
