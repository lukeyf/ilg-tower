import ILGTower.Graph.OrientedLineHistory
import ILGTower.Graph.HistoryTemplates

/-!
# A compact quantifier-free interpretation of iterated line graphs

At depth `r`, one template and `r + 1` root vertices describe a fully
oriented ancestry. The template catalogue is finite and independent of the
input graph. Valid codes map onto the actual vertices of `L^r(G)`.

Domain membership, equality of decoded vertices, and their adjacency are
given by explicit Boolean formulas using only root equality and adjacency.
Distinct codes may represent the same line vertex; the equality formula
defines precisely this quotient.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.CompactHistoryInterpretation

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.OrientedLineHistory

universe u

/-- The graph-independent finite catalogue for a fixed line depth. -/
abbrev Template (r : Nat) := HistorySyntax.Tree (Fin (r + 1)) r

instance templateFintype (r : Nat) : Fintype (Template r) := Fintype.ofFinite _

/-- A template with a root assignment satisfying its ancestry constraints. -/
def Code (G : FiniteSimpleGraph.{u}) (r : Nat) : Type u :=
  {c : Template r × (Fin (r + 1) → G.Vertex) //
    HistorySyntax.Valid G.graph r (HistorySyntax.map c.2 r c.1)}

instance codeFintype (G : FiniteSimpleGraph.{u}) (r : Nat) : Fintype (Code G r) := by
  classical
  unfold Code
  infer_instance

/-- Expand the template using its root-vertex assignment. -/
def expanded (G : FiniteSimpleGraph.{u}) (r : Nat) (c : Code G r) :
    HistorySyntax.Tree G.Vertex r := HistorySyntax.map c.1.2 r c.1.1

/-- Decode a valid compact code as a fully oriented actual history. -/
def decodeHistory (G : FiniteSimpleGraph.{u}) (r : Nat) (c : Code G r) : History G r :=
  (historyEquivValidTree G r).symm ⟨expanded G r c, c.2⟩

/-- Decode the actual vertex of `L^r(G)`, forgetting all presentation choices. -/
def decode (G : FiniteSimpleGraph.{u}) (r : Nat) (c : Code G r) : LevelVertex G r :=
  (decodeHistory G r c).1

theorem leafTree_decode (G : FiniteSimpleGraph.{u}) (r : Nat) (c : Code G r) :
    leafTree G r (decode G r c) (decodeHistory G r c).2 = expanded G r c := by
  exact congrArg Subtype.val
    ((historyEquivValidTree G r).apply_symm_apply ⟨expanded G r c, c.2⟩)

/-- Every actual iterated line vertex has a compact code with `r + 1` variables. -/
theorem decode_surjective (G : FiniteSimpleGraph.{u}) (r : Nat) :
    Function.Surjective (decode G r) := by
  classical
  intro h
  obtain ⟨c⟩ := fiber_nonempty G r h
  obtain ⟨t, assignment, ht⟩ :=
    HistorySyntax.exists_bounded_representation r (r + 1) (leafTree G r h c)
      (card_support_leafTree_le G r h c)
  have hv : HistorySyntax.Valid G.graph r (HistorySyntax.map assignment r t) := by
    rw [ht]
    exact valid_leafTree G r h c
  let code : Code G r := ⟨(t, assignment), hv⟩
  refine ⟨code, ?_⟩
  have he : decodeHistory G r code = (⟨h, c⟩ : History G r) :=
    leafTree_injective G r ((leafTree_decode G r code).trans ht)
  exact congrArg Sigma.fst he

/-- The ancestry equality formula identifies exactly equal decoded vertices. -/
theorem equal_iff_decode_eq (G : FiniteSimpleGraph.{u}) (r : Nat)
    (a b : Code G r) :
    HistorySyntax.Equal r (expanded G r a) (expanded G r b) ↔
      decode G r a = decode G r b := by
  rw [← leafTree_decode G r a, ← leafTree_decode G r b]
  exact equal_leafTree_iff G r _ _ _ _

/-- The ancestry adjacency formula is exactly the actual line-graph relation. -/
theorem adjacent_iff_decode_adj (G : FiniteSimpleGraph.{u}) (r : Nat)
    (a b : Code G r) :
    HistorySyntax.Adjacent G.graph r (expanded G r a) (expanded G r b) ↔
      (levelGraph G r).Adj (decode G r a) (decode G r b) := by
  rw [← leafTree_decode G r a, ← leafTree_decode G r b]
  exact adjacent_leafTree_iff G r _ _ _ _

/-- The domain formula for one template uses only its `r + 1` root variables. -/
def domainFormula (r : Nat) (t : Template r) : HistorySyntax.Formula (Fin (r + 1)) :=
  HistorySyntax.validFormula r t

theorem eval_domainFormula (G : FiniteSimpleGraph.{u}) (r : Nat)
    (t : Template r) (assignment : Fin (r + 1) → G.Vertex) :
    (domainFormula r t).eval G.graph assignment ↔
      HistorySyntax.Valid G.graph r (HistorySyntax.map assignment r t) :=
  HistorySyntax.eval_validFormula G.graph assignment r t

/-- Two disjoint blocks of root variables describe a pair of compact codes. -/
abbrev PairVariable (r : Nat) := Fin (r + 1) ⊕ Fin (r + 1)

def equalityFormula (r : Nat) (s t : Template r) : HistorySyntax.Formula (PairVariable r) :=
  HistorySyntax.equalFormula r
    (HistorySyntax.map Sum.inl r s) (HistorySyntax.map Sum.inr r t)

def adjacencyFormula (r : Nat) (s t : Template r) : HistorySyntax.Formula (PairVariable r) :=
  HistorySyntax.adjacentFormula r
    (HistorySyntax.map Sum.inl r s) (HistorySyntax.map Sum.inr r t)

/-- Explicit quantifier-free equality on the compact code domain. -/
theorem eval_equalityFormula (G : FiniteSimpleGraph.{u}) (r : Nat)
    (a b : Code G r) :
    (equalityFormula r a.1.1 b.1.1).eval G.graph (Sum.elim a.1.2 b.1.2) ↔
      decode G r a = decode G r b := by
  unfold equalityFormula
  rw [HistorySyntax.eval_equalFormula, HistorySyntax.map_comp, HistorySyntax.map_comp]
  exact equal_iff_decode_eq G r a b

/-- Explicit quantifier-free adjacency on the compact code domain. -/
theorem eval_adjacencyFormula (G : FiniteSimpleGraph.{u}) (r : Nat)
    (a b : Code G r) :
    (adjacencyFormula r a.1.1 b.1.1).eval G.graph (Sum.elim a.1.2 b.1.2) ↔
      (levelGraph G r).Adj (decode G r a) (decode G r b) := by
  unfold adjacencyFormula
  rw [HistorySyntax.eval_adjacentFormula, HistorySyntax.map_comp, HistorySyntax.map_comp]
  exact adjacent_iff_decode_adj G r a b

end ILGTower.CompactHistoryInterpretation
