import Mathlib.Combinatorics.SimpleGraph.Connectivity.Finite

/-!
# Assembling graph isomorphisms componentwise

The disconnected tower proof ends with a bijection of connected components
and an isomorphism on every paired component.  This file proves that those
data assemble to one graph isomorphism.  The construction passes through the
literal sigma type of component supports, so repeated isomorphic components
and isolated vertices require no representative choices.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.ComponentIsoAssembly

universe u v

/-- Every vertex belongs to exactly one connected-component support. -/
def vertexComponentSigmaEquiv
    {X : Type u} (G : SimpleGraph X) :
    X ≃ (Σ K : G.ConnectedComponent, K) where
  toFun x := ⟨G.connectedComponentMk x, ⟨x,
    SimpleGraph.ConnectedComponent.connectedComponentMk_mem⟩⟩
  invFun p := p.2.1
  left_inv _ := rfl
  right_inv p := by
    rcases p with ⟨K, ⟨x, hx⟩⟩
    have hK : G.connectedComponentMk x = K := hx
    subst K
    rfl

/-- The vertex equivalence obtained by applying the supplied graph
isomorphism independently inside every paired component. -/
def componentwiseVertexEquiv
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K, K.toSimpleGraph ≃g (e K).toSimpleGraph) :
    X ≃ Y :=
  (vertexComponentSigmaEquiv G).trans <|
    (Equiv.sigmaCongr e (fun K ↦ (componentIso K).toEquiv)).trans
      (vertexComponentSigmaEquiv H).symm

@[simp]
theorem componentwiseVertexEquiv_apply
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K, K.toSimpleGraph ≃g (e K).toSimpleGraph)
    (x : X) :
    componentwiseVertexEquiv G H e componentIso x =
      ((componentIso (G.connectedComponentMk x))
        ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem⟩).1 :=
  rfl

theorem componentwiseVertexEquiv_apply_of_mem
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K, K.toSimpleGraph ≃g (e K).toSimpleGraph)
    (K : G.ConnectedComponent) (x : X) (hx : x ∈ K) :
    componentwiseVertexEquiv G H e componentIso x =
      ((componentIso K) ⟨x, hx⟩).1 := by
  have hK : G.connectedComponentMk x = K := hx
  subst K
  rfl

@[simp]
theorem connectedComponentMk_componentwiseVertexEquiv
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K, K.toSimpleGraph ≃g (e K).toSimpleGraph)
    (x : X) :
    H.connectedComponentMk
        (componentwiseVertexEquiv G H e componentIso x) =
      e (G.connectedComponentMk x) := by
  change H.connectedComponentMk
      (((componentIso (G.connectedComponentMk x))
        ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem⟩).1) =
    e (G.connectedComponentMk x)
  exact ((componentIso (G.connectedComponentMk x))
    ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem⟩).2

/-- **Componentwise assembly.**  A component bijection together with a graph
isomorphism on every paired support induces an isomorphism of the full
graphs. -/
theorem graphIso_of_componentwise
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K, K.toSimpleGraph ≃g (e K).toSimpleGraph) :
    Nonempty (G ≃g H) := by
  let f := componentwiseVertexEquiv G H e componentIso
  refine ⟨{ __ := f, map_rel_iff' := ?_ }⟩
  intro x y
  let K := G.connectedComponentMk x
  by_cases hxyComponent : G.connectedComponentMk y = K
  · rw [show f x = ((componentIso K)
        ⟨x, SimpleGraph.ConnectedComponent.connectedComponentMk_mem⟩).1 by
          exact componentwiseVertexEquiv_apply_of_mem G H e componentIso
            K x SimpleGraph.ConnectedComponent.connectedComponentMk_mem]
    rw [show f y = ((componentIso K) ⟨y, hxyComponent⟩).1 by
      exact componentwiseVertexEquiv_apply_of_mem G H e componentIso
        K y hxyComponent]
    exact (componentIso K).map_rel_iff
  · have hNotG : ¬ G.Adj x y := by
      intro hxy
      apply hxyComponent
      exact SimpleGraph.ConnectedComponent.connectedComponentMk_eq_of_adj
        hxy.symm
    have hTargetComponents :
        H.connectedComponentMk (f x) ≠ H.connectedComponentMk (f y) := by
      intro hEq
      apply hxyComponent
      have hMapped :
          e (G.connectedComponentMk x) =
            e (G.connectedComponentMk y) := by
        simpa only [f,
          connectedComponentMk_componentwiseVertexEquiv] using hEq
      exact (e.injective hMapped).symm
    have hNotH : ¬ H.Adj (f x) (f y) := by
      intro hxy
      apply hTargetComponents
      exact SimpleGraph.ConnectedComponent.connectedComponentMk_eq_of_adj
        hxy
    exact iff_of_false hNotH hNotG

/-- Choice-packaged form used by theorem statements that naturally produce
component isomorphisms under `Nonempty`. -/
theorem graphIso_of_componentwise_nonempty
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G.ConnectedComponent ≃ H.ConnectedComponent)
    (componentIso : ∀ K,
      Nonempty (K.toSimpleGraph ≃g (e K).toSimpleGraph)) :
    Nonempty (G ≃g H) := by
  exact graphIso_of_componentwise G H e
    (fun K ↦ Classical.choice (componentIso K))

end ILGTower.ComponentIsoAssembly
