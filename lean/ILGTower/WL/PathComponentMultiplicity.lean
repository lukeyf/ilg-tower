import ILGTower.Graph.NonprolificCanonicalPaths
import ILGTower.WL.ComponentParabolicMatching

/-!
# Path-component multiplicities under stable paper-3-WL

The endpoint-only tower reduction needs to remember exactly the information
that a positive line step can erase.  At level `j`, those disappearing
isolates come from root components isomorphic to the path on `j+1` vertices.
This module proves the required root invariant: stable paper-3-WL preserves
the multiplicity of every nonempty path component.

Repeated isomorphic components are retained.  The proof restricts the
checked multiplicity-correct component matching and invokes the checked
rigidity of certified nonprolific components on either side.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower
namespace PathComponentMultiplicity

open ILGTower.ComponentParabolicMatching
open ILGTower.NonprolificClassification

universe u v

/-- Connected components isomorphic to the canonical path on `n` vertices. -/
abbrev PathComponent (G : FiniteSimpleGraph.{u}) (n : Nat) :=
  {K : G.graph.ConnectedComponent //
    Nonempty (K.toSimpleGraph ≃g SimpleGraph.pathGraph n)}

noncomputable instance pathComponentFintype
    (G : FiniteSimpleGraph.{u}) (n : Nat) :
    Fintype (PathComponent G n) :=
  Fintype.ofFinite _

/-- The number of path components of order `n`, with multiplicity. -/
noncomputable def pathComponentMultiplicity
    (G : FiniteSimpleGraph.{u}) (n : Nat) : Nat :=
  Fintype.card (PathComponent G n)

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

/-- Stable paper-3-WL restricts its component matching to an equivalence of
the path components of every prescribed positive order. -/
noncomputable def pathComponentEquiv_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (n : Nat) (hn : 0 < n) :
    PathComponent G n ≃ PathComponent H n := by
  classical
  let hex := hasPerfectMatching_components_with_nonprolific_rigidity h
  let m := Classical.choose hex
  have hm := Classical.choose_spec hex
  exact m.subtypeEquiv fun K ↦ by
    constructor
    · intro hPath
      have hIso := (hm K).2 <| Or.inl <|
        certifiedNonprolific_of_isomorphic_nonempty_pathGraph
          K.toSimpleGraph hn hPath
      exact (isomorphicTo_iff_of_isomorphic hIso).mp hPath
    · intro hPath
      have hIso := (hm K).2 <| Or.inr <|
        certifiedNonprolific_of_isomorphic_nonempty_pathGraph
          (m K).toSimpleGraph hn hPath
      exact (isomorphicTo_iff_of_isomorphic hIso).mpr hPath

/-- Stable paper-3-WL preserves the exact multiplicity of every nonempty
path component. -/
theorem pathComponentMultiplicity_eq_of_threeWLEquivalent
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) (n : Nat) (hn : 0 < n) :
    pathComponentMultiplicity G n = pathComponentMultiplicity H n := by
  exact Fintype.card_congr
    (pathComponentEquiv_of_threeWLEquivalent h n hn)

end PathComponentMultiplicity
end ILGTower
