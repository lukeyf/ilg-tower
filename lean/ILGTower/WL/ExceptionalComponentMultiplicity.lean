import ILGTower.Graph.NonprolificCanonicalPaths
import ILGTower.WL.ComponentParabolicMatching

/-!
# Exceptional-component multiplicities under stable paper-3-WL

The all-graph one-step criterion counts triangle and claw components with
multiplicity.  This module records the unconditional forward invariant needed
by that criterion: stable paper-3-WL preserves the exact number of components
isomorphic to either exceptional Whitney root.

The proof does not collapse repeated isomorphic components to an existence
statement.  It starts from the checked component-parabolic perfect matching,
uses the checked rigidity of certified nonprolific components on each matched
pair, and restricts the component equivalence to the corresponding isomorphism
classes.  Isolated components are paired by the existing degree-zero
invariant.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace ExceptionalComponentMultiplicity

open ILGProof.PairRefinement
open ILGTower.ComponentParabolicMatching
open ILGTower.IsolatedVertexInvariant
open ILGTower.NonprolificClassification

universe u v

/-- Connected components whose induced graph is a triangle. -/
abbrev TriangleComponent (G : FiniteSimpleGraph.{u}) :=
  {K : G.graph.ConnectedComponent //
    Nonempty (K.toSimpleGraph ≃g k3Graph)}

/-- Connected components whose induced graph is a claw. -/
abbrev ClawComponent (G : FiniteSimpleGraph.{u}) :=
  {K : G.graph.ConnectedComponent //
    Nonempty (K.toSimpleGraph ≃g clawGraph)}

noncomputable instance triangleComponentFintype
    (G : FiniteSimpleGraph.{u}) : Fintype (TriangleComponent G) :=
  Fintype.ofFinite _

noncomputable instance clawComponentFintype
    (G : FiniteSimpleGraph.{u}) : Fintype (ClawComponent G) :=
  Fintype.ofFinite _

/-- The number of triangle connected components, with multiplicity. -/
noncomputable def triangleComponentMultiplicity
    (G : FiniteSimpleGraph.{u}) : Nat :=
  Fintype.card (TriangleComponent G)

/-- The number of claw connected components, with multiplicity. -/
noncomputable def clawComponentMultiplicity
    (G : FiniteSimpleGraph.{u}) : Nat :=
  Fintype.card (ClawComponent G)

/-- Isomorphism to a fixed graph is invariant under replacing a component by
an isomorphic component. -/
private theorem isomorphicTo_iff_of_isomorphic
    {X : Type u} {Y : Type v} {Z : Type*}
    {G : SimpleGraph X} {H : SimpleGraph Y} {R : SimpleGraph Z}
    (hGH : Nonempty (G ≃g H)) :
    Nonempty (G ≃g R) ↔ Nonempty (H ≃g R) := by
  constructor
  · rintro ⟨eGR⟩
    obtain ⟨eGH⟩ := hGH
    exact ⟨eGR.comp eGH.symm⟩
  · rintro ⟨eHR⟩
    obtain ⟨eGH⟩ := hGH
    exact ⟨eHR.comp eGH⟩

/-- A graph isomorphic to the claw has the certified nonprolific witness used
by component rigidity. -/
private theorem certifiedNonprolific_of_isomorphic_claw
    {X : Type*} [Finite X] (G : SimpleGraph X)
    (h : Nonempty (G ≃g clawGraph)) :
    CertifiedNonprolific G :=
  Or.inr <| Or.inr <| Or.inr <| Or.inr h

/-- The concrete triangle is two-regular. -/
private theorem k3Graph_twoRegular : TwoRegular k3Graph := by
  intro x
  rw [← Set.fintypeCard_eq_ncard,
    SimpleGraph.card_neighborSet_eq_degree]
  norm_num [k3Graph]

/-- A graph isomorphic to the triangle has the certified nonprolific witness
used by component rigidity. -/
private theorem certifiedNonprolific_of_isomorphic_k3
    {X : Type*} [Finite X] (G : SimpleGraph X)
    (h : Nonempty (G ≃g k3Graph)) :
    CertifiedNonprolific G := by
  obtain ⟨e⟩ := h
  exact Or.inr <| Or.inr <| Or.inr <| Or.inl
    (twoRegular_of_iso e.symm k3Graph_twoRegular)

/-- Stable paper-3-WL restricts its multiplicity-correct component matching
to an equivalence of claw components. -/
noncomputable def clawComponentEquiv_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    ClawComponent G ≃ ClawComponent H := by
  classical
  let hex := hasPerfectMatching_components_with_nonprolific_rigidity h
  let m := Classical.choose hex
  have hm := Classical.choose_spec hex
  exact m.subtypeEquiv fun K ↦ by
    constructor
    · intro hClaw
      have hIso := (hm K).2 <| Or.inl <|
        certifiedNonprolific_of_isomorphic_claw K.toSimpleGraph hClaw
      exact (isomorphicTo_iff_of_isomorphic hIso).mp hClaw
    · intro hClaw
      have hIso := (hm K).2 <| Or.inr <|
        certifiedNonprolific_of_isomorphic_claw
          (m K).toSimpleGraph hClaw
      exact (isomorphicTo_iff_of_isomorphic hIso).mpr hClaw

/-- Stable paper-3-WL preserves the exact claw-component multiplicity. -/
theorem clawComponentMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    clawComponentMultiplicity G = clawComponentMultiplicity H := by
  exact Fintype.card_congr (clawComponentEquiv_of_threeWLEquivalent h)

/-- Stable paper-3-WL restricts its multiplicity-correct component matching
to an equivalence of triangle components. -/
noncomputable def triangleComponentEquiv_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    TriangleComponent G ≃ TriangleComponent H := by
  classical
  let hex := hasPerfectMatching_components_with_nonprolific_rigidity h
  let m := Classical.choose hex
  have hm := Classical.choose_spec hex
  exact m.subtypeEquiv fun K ↦ by
    constructor
    · intro hTriangle
      have hIso := (hm K).2 <| Or.inl <|
        certifiedNonprolific_of_isomorphic_k3 K.toSimpleGraph hTriangle
      exact (isomorphicTo_iff_of_isomorphic hIso).mp hTriangle
    · intro hTriangle
      have hIso := (hm K).2 <| Or.inr <|
        certifiedNonprolific_of_isomorphic_k3
          (m K).toSimpleGraph hTriangle
      exact (isomorphicTo_iff_of_isomorphic hIso).mpr hTriangle

/-- Stable paper-3-WL preserves the exact triangle-component multiplicity. -/
theorem triangleComponentMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    triangleComponentMultiplicity G = triangleComponentMultiplicity H := by
  exact Fintype.card_congr (triangleComponentEquiv_of_threeWLEquivalent h)

/-- The full forward multiplicity condition from the manuscript's
`isolates + claws` condition. -/
theorem isolated_and_clawMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card (IsolatedConnectedComponent G) =
        Fintype.card (IsolatedConnectedComponent H) ∧
      clawComponentMultiplicity G = clawComponentMultiplicity H :=
  ⟨card_isolatedConnectedComponent_eq_of_threeWLEquivalent h,
    clawComponentMultiplicity_eq_of_threeWLEquivalent h⟩

/-- The full forward multiplicity condition from the manuscript's
`isolates + triangles` condition. -/
theorem isolated_and_triangleMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) :
    Fintype.card (IsolatedConnectedComponent G) =
        Fintype.card (IsolatedConnectedComponent H) ∧
      triangleComponentMultiplicity G = triangleComponentMultiplicity H :=
  ⟨card_isolatedConnectedComponent_eq_of_threeWLEquivalent h,
    triangleComponentMultiplicity_eq_of_threeWLEquivalent h⟩

end ExceptionalComponentMultiplicity
end ILGTower
