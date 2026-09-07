import ILGTower.Algebra.CoherentTerm
import ILGTower.Theorem.Statement

/-!
# Shared physical endpoint-frame interface

This records the concrete output of the parity-specific endpoint
construction.  Its anchor and two endpoint maps are maps on the actual
ambient graph.  The terms have global semantics, and every requested root
pair has a representative.  The existence theorem constructing this data is
separate from this data type; declaring this type is not a completeness
claim.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Algebra.PhysicalEndpointFrame

local instance propDecidable (p : Prop) : Decidable p := Classical.propDecidable p

structure Terms where
  domain : CoherentTerm
  row : CoherentTerm
  inflate : CoherentTerm → CoherentTerm

universe u v

structure Frame (root : FiniteSimpleGraph.{u}) (ambient : FiniteSimpleGraph.{v})
    (S : root.Vertex → root.Vertex → Prop) (terms : Terms) where
  selected : ambient.Vertex → Prop
  left : ambient.Vertex → root.Vertex
  right : ambient.Vertex → root.Vertex
  anchor : ambient.Vertex → root.Vertex
  anchor_surjective : Function.Surjective anchor
  domain_spec : ∀ p q,
    CoherentTerm.matrixEval ambient.graph.Adj terms.domain p q =
      if p = q ∧ selected p then 1 else 0
  row_spec : ∀ p z,
    CoherentTerm.matrixEval ambient.graph.Adj terms.row p z =
      if selected p then
        (if anchor z = left p then 1 else 0) +
        (if anchor z = right p then 1 else 0)
      else 0
  typed : ∀ p, selected p → S (left p) (right p)
  covers : ∀ x y, S x y → ∃ p, selected p ∧ left p = x ∧ right p = y
  inflate_spec : ∀ t p q,
    CoherentTerm.matrixEval ambient.graph.Adj (terms.inflate t) p q =
      CoherentTerm.matrixEval root.graph.Adj t (anchor p) (anchor q)

/-- Extend the uniquely witnessed ordered endpoint pair off the selected
domain.  Only the selected values enter the matrix semantics. -/
def of_uniqueWitnesses
    (root : FiniteSimpleGraph.{u}) (ambient : FiniteSimpleGraph.{v})
    (S : root.Vertex → root.Vertex → Prop) (terms : Terms)
    (defaultRoot : root.Vertex) (Selected : ambient.Vertex → Prop)
    (Witness : ambient.Vertex → root.Vertex → root.Vertex → Prop)
    (anchor : ambient.Vertex → root.Vertex)
    (hAnchor : Function.Surjective anchor)
    (hExists : ∀ p, Selected p → ∃ x y, Witness p x y)
    (hUnique : ∀ p x y x' y', Witness p x y → Witness p x' y' → x = x' ∧ y = y')
    (hTyped : ∀ p x y, Witness p x y → S x y)
    (hCover : ∀ x y, S x y → ∃ p, Selected p ∧ Witness p x y)
    (hDomain : ∀ p q, CoherentTerm.matrixEval ambient.graph.Adj terms.domain p q =
      if p = q ∧ Selected p then 1 else 0)
    (hRow : ∀ p z x y, Selected p → Witness p x y →
      CoherentTerm.matrixEval ambient.graph.Adj terms.row p z =
        (if anchor z = x then 1 else 0) + (if anchor z = y then 1 else 0))
    (hZeroRow : ∀ p z, ¬ Selected p →
      CoherentTerm.matrixEval ambient.graph.Adj terms.row p z = 0)
    (hInflate : ∀ t p q,
      CoherentTerm.matrixEval ambient.graph.Adj (terms.inflate t) p q =
        CoherentTerm.matrixEval root.graph.Adj t (anchor p) (anchor q)) :
    Frame root ambient S terms := by
  let left : ambient.Vertex → root.Vertex := fun p ↦
    if hp : Selected p then Classical.choose (hExists p hp) else defaultRoot
  let right : ambient.Vertex → root.Vertex := fun p ↦
    if hp : Selected p then Classical.choose (Classical.choose_spec (hExists p hp)) else defaultRoot
  have hWitness : ∀ p, Selected p → Witness p (left p) (right p) := by
    intro p hp
    simpa only [left, right, dif_pos hp] using
      Classical.choose_spec (Classical.choose_spec (hExists p hp))
  refine ⟨Selected, left, right, anchor, hAnchor, hDomain, ?_, ?_, ?_, hInflate⟩
  · intro p z
    by_cases hp : Selected p
    · rw [if_pos hp]
      exact hRow p z _ _ hp (hWitness p hp)
    · rw [if_neg hp]
      exact hZeroRow p z hp
  · intro p hp
    exact hTyped p _ _ (hWitness p hp)
  · intro x y hS
    obtain ⟨p, hp, hw⟩ := hCover x y hS
    exact ⟨p, hp, hUnique p _ _ x y (hWitness p hp) hw⟩

end ILGTower.Algebra.PhysicalEndpointFrame
