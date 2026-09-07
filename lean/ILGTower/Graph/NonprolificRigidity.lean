import ILGTower.Graph.NonprolificPathRigidity

/-!
# Unified rigidity of the elementary nonprolific families

This module packages the checked rigidity certificates used after the paper's
external nonprolific classification: `K₁`, the base-case `K₂` adapter, a path
endpoint-degree pattern, a connected two-regular graph, or the claw.  The
certificate is kept structural; it does not hide either a desired isomorphism
conclusion or the still-separate exhaustiveness/classification input.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.NonprolificClassification

open ILGProof.PairRefinement

universe u v

/-- A concrete certificate for one of the elementary connected nonprolific
families used in the tower proof.  Connectedness is deliberately kept outside
the definition because it is a shared premise of the component theorem. -/
def CertifiedNonprolific {X : Type u} [Finite X]
    (G : SimpleGraph X) : Prop :=
  Nonempty (G ≃g k1Graph) ∨
    Nonempty (G ≃g k2Graph) ∨
      (∃ a b, PathDegreePattern G a b) ∨
        TwoRegular G ∨
          Nonempty (G ≃g clawGraph)

/-- Stable paper-3-WL determines every certified nonprolific connected graph
among connected targets. -/
theorem isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hNonprolific : CertifiedNonprolific G.graph) :
    G.Isomorphic H := by
  rcases hNonprolific with hK1 | hK2 | hPath | hCycle | hClaw
  · exact isomorphic_of_threeWLEquivalent_of_isomorphic_k1 h hK1
  · exact isomorphic_of_threeWLEquivalent_of_isomorphic_k2
      h hConnectedH hK2
  · obtain ⟨a, b, hPattern⟩ := hPath
    exact isomorphic_of_threeWLEquivalent_of_connected_pathDegreePattern
      h hConnectedG hConnectedH hPattern
  · exact isomorphic_of_threeWLEquivalent_of_connected_twoRegular
      h hConnectedG hConnectedH hCycle
  · exact isomorphic_of_threeWLEquivalent_of_isomorphic_claw h hClaw

/-- Symmetric form: it is enough that either member of a connected
3-WL-equivalent pair has a nonprolific certificate. -/
theorem isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific_either
    {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H)
    (hConnectedG : G.graph.Connected)
    (hConnectedH : H.graph.Connected)
    (hNonprolific : CertifiedNonprolific G.graph ∨
      CertifiedNonprolific H.graph) :
    G.Isomorphic H := by
  rcases hNonprolific with hG | hH
  · exact isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
      h hConnectedG hConnectedH hG
  · obtain ⟨e⟩ :=
      isomorphic_of_threeWLEquivalent_of_connected_certifiedNonprolific
        h.symm hConnectedH hConnectedG hH
    exact ⟨e.symm⟩

end ILGTower.NonprolificClassification
