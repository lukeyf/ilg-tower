import ILGTower.Neural.UniversalAdapter
import ILGTower.Theorem.ConnectedOrderCriterion

/-!
# The line graph adapter on finite graphs

The endpoint premise is supplied by the proved graph theorem. The only model
assumption is family-level equivalence to stable 3-WL; no claim is made about
every parameter choice or finite-precision execution.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Neural.GraphAdapter

open UniversalAdapter

universe u v w

/-- Evaluating one shared encoder on the root and final line graph has
exactly the distinguishing power of all levels through `r`. -/
theorem rootTop_iff_cumulative
    {Θ : Type v} {E : Type w}
    (encoder : Θ → FiniteSimpleGraph.{u} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (r : Nat) (G H : FiniteSimpleGraph.{u}) :
    Indistinguishable (rootTop encoder (fun K ↦ K.iteratedLineGraph r)) G H ↔
      CumulativeThreeWLEquivalent r G H := by
  rw [EndpointSignatureCriterion.cumulativeThreeWLEquivalent_iff_root_and_top]
  constructor
  · intro h
    exact ⟨(hencoder G H).mp (fun θ ↦ congrArg Prod.fst (h θ)),
      (hencoder _ _).mp (fun θ ↦ congrArg Prod.snd (h θ))⟩
  · rintro ⟨hRoot, hTop⟩ θ
    exact Prod.ext ((hencoder G H).mpr hRoot θ) ((hencoder _ _).mpr hTop θ)

/-- Separation by the family means that some parameter choice separates the
pair, rather than every parameter choice. -/
theorem exists_separating_encoder_iff
    {Θ : Type v} {E : Type w}
    (encoder : Θ → FiniteSimpleGraph.{u} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (r : Nat) (G H : FiniteSimpleGraph.{u}) :
    (∃ θ, rootTop encoder (fun K ↦ K.iteratedLineGraph r) θ G ≠
      rootTop encoder (fun K ↦ K.iteratedLineGraph r) θ H) ↔
      ¬ CumulativeThreeWLEquivalent r G H := by
  classical
  rw [← rootTop_iff_cumulative encoder hencoder r G H]
  simp only [Indistinguishable, not_forall]

/-- On connected graphs, append the root order to the final encoding.
The endpoint and connected backward-transfer facts are proved internally. -/
theorem orderTop_iff_cumulative
    {Θ : Type v} {E : Type w} [Nonempty Θ]
    (encoder : Θ → FiniteSimpleGraph.{u} → E)
    (hencoder : ∀ G H, Indistinguishable encoder G H ↔ ThreeWLEquivalent G H)
    (r : Nat) (G H : FiniteSimpleGraph.{u})
    (hG : G.graph.Connected) (hH : H.graph.Connected) :
    Indistinguishable
      (orderTop encoder (fun K ↦ K.iteratedLineGraph r) (fun K ↦ Fintype.card K.Vertex))
      G H ↔ CumulativeThreeWLEquivalent r G H := by
  rw [ConnectedOrderCriterion.cumulativeThreeWLEquivalent_iff_order_and_top G H hG hH r]
  constructor
  · intro h
    obtain ⟨θ⟩ := (inferInstance : Nonempty Θ)
    exact ⟨congrArg Prod.snd (h θ),
      (hencoder _ _).mp (fun θ ↦ congrArg Prod.fst (h θ))⟩
  · rintro ⟨hOrder, hTop⟩ θ
    exact Prod.ext ((hencoder _ _).mpr hTop θ) hOrder

end ILGTower.Neural.GraphAdapter
