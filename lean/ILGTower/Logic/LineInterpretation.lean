import ILGTower.Logic.Interpretation
import ILGTower.Logic.TaggedStructure
import ILGTower.Graph.CompactHistoryInterpretation

/-!
# A fixed-arity interpretation of iterated line graphs

A finite tag records the ancestry template. The interpretation uses exactly
`r + 1` tagged root vertices. Its formulas enforce a common tag within each
block and then evaluate the compact ancestry formulas on the underlying
root vertices. The resulting quotient is the actual graph `L^r(G)`.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.Counting.LineInterpretation

open CompactHistoryInterpretation

private def anyQF {R : Signature} {ι : Type} : List (QF R ι) → QF R ι
  | [] => .neg .truth
  | p :: ps => .disj p (anyQF ps)

private def allQF {R : Signature} {ι : Type} : List (QF R ι) → QF R ι
  | [] => .truth
  | p :: ps => .conj p (allQF ps)

private theorem eval_anyQF {R : Signature} {ι : Type} (A : Structure R)
    (v : ι → A.Carrier) (ps : List (QF R ι)) :
    (anyQF ps).eval A v ↔ ∃ p ∈ ps, p.eval A v := by
  induction ps with
  | nil => simp [anyQF, QF.eval]
  | cons p ps ih => simp [anyQF, QF.eval, ih]

private theorem eval_allQF {R : Signature} {ι : Type} (A : Structure R)
    (v : ι → A.Carrier) (ps : List (QF R ι)) :
    (allQF ps).eval A v ↔ ∀ p ∈ ps, p.eval A v := by
  induction ps with
  | nil => simp [allQF, QF.eval]
  | cons p ps ih => simp [allQF, QF.eval, ih]

private def anyFinite {R : Signature} {ι X : Type} [Fintype X]
    (p : X → QF R ι) : QF R ι := anyQF (Finset.univ.toList.map p)

private def allFinite {R : Signature} {ι X : Type} [Fintype X]
    (p : X → QF R ι) : QF R ι := allQF (Finset.univ.toList.map p)

private theorem eval_anyFinite {R : Signature} {ι X : Type} [Fintype X]
    (A : Structure R) (v : ι → A.Carrier) (p : X → QF R ι) :
    (anyFinite p).eval A v ↔ ∃ x, (p x).eval A v := by
  simp [anyFinite, eval_anyQF]

private theorem eval_allFinite {R : Signature} {ι X : Type} [Fintype X]
    (A : Structure R) (v : ι → A.Carrier) (p : X → QF R ι) :
    (allFinite p).eval A v ↔ ∀ x, (p x).eval A v := by
  simp [allFinite, eval_allQF]

abbrev SignatureAt (r : Nat) := TaggedSignature GraphRelation (Template r)

abbrev input (G : FiniteSimpleGraph.{0}) (r : Nat) : Structure (SignatureAt r) :=
  tagged (graphStructure G) (Template r)

/-- Root equality ignores the finite template tags. -/
def liftFormula {r : Nat} {ι : Type} : HistorySyntax.Formula ι → QF (SignatureAt r) ι
  | .truth => .truth
  | .eq i j => .relation .sameBase ![i, j]
  | .edge i j => .relation (.base .edge) ![i, j]
  | .and p q => .conj (liftFormula p) (liftFormula q)
  | .or p q => .disj (liftFormula p) (liftFormula q)
  | .not p => .neg (liftFormula p)

theorem eval_liftFormula (G : FiniteSimpleGraph.{0}) (r : Nat) {ι : Type}
    (v : ι → (input G r).Carrier) (p : HistorySyntax.Formula ι) :
    (liftFormula p).eval (input G r) v ↔
      p.eval G.graph (fun i ↦ (v i).2) := by
  induction p with
  | truth => rfl
  | eq i j => rfl
  | edge i j =>
      simp [liftFormula, QF.eval, input, tagged, graphStructure, HistorySyntax.Formula.eval]
  | and p q ihp ihq => exact and_congr ihp ihq
  | or p q ihp ihq => exact or_congr ihp ihq
  | not p ih => exact not_congr ih

/-- All coordinates in one ancestry block use the same template. -/
def blockTags (r : Nat) (t : Template r) : QF (SignatureAt r) (Fin (r + 1)) :=
  allFinite fun i ↦ .relation (.tag t) (fun _ ↦ i)

theorem eval_blockTags (G : FiniteSimpleGraph.{0}) (r : Nat)
    (t : Template r) (v : Fin (r + 1) → (input G r).Carrier) :
    (blockTags r t).eval (input G r) v ↔ ∀ i, (v i).1 = t := by
  rw [blockTags, eval_allFinite]
  rfl

def domain (r : Nat) : QF (SignatureAt r) (Fin (r + 1)) :=
  anyFinite fun t : Template r ↦
    .conj (blockTags r t) (liftFormula (domainFormula r t))

def binaryFormula (r : Nat)
    (p : Template r → Template r → HistorySyntax.Formula (PairVariable r)) :
    QF (SignatureAt r) (PairVariable r) :=
  anyFinite fun t : Template r ↦ anyFinite fun u : Template r ↦
    .conj (.conj ((blockTags r t).rename Sum.inl) ((blockTags r u).rename Sum.inr))
      (liftFormula (p t u))

/-- The fixed-arity interpretation, independent of the input graph. -/
def interpretation (r : Nat) : GraphInterpretation (SignatureAt r) (r + 1) where
  domain := domain r
  equal := binaryFormula r (equalityFormula r)
  edge := binaryFormula r (adjacencyFormula r)

theorem eval_domain (G : FiniteSimpleGraph.{0}) (r : Nat)
    (v : Fin (r + 1) → (input G r).Carrier) :
    (domain r).eval (input G r) v ↔
      ∃ t : Template r, (∀ i, (v i).1 = t) ∧
        HistorySyntax.Valid G.graph r (HistorySyntax.map (fun i ↦ (v i).2) r t) := by
  simp only [domain, eval_anyFinite, QF.eval, eval_blockTags, eval_liftFormula,
    eval_domainFormula]
  rfl

theorem eval_binaryFormula (G : FiniteSimpleGraph.{0}) (r : Nat)
    (a b : Fin (r + 1) → (input G r).Carrier)
    (p : Template r → Template r → HistorySyntax.Formula (PairVariable r)) :
    (binaryFormula r p).eval (input G r) (Sum.elim a b) ↔
      ∃ t u : Template r, ((∀ i, (a i).1 = t) ∧ (∀ i, (b i).1 = u)) ∧
        (p t u).eval G.graph (Sum.elim (fun i ↦ (a i).2) (fun i ↦ (b i).2)) := by
  simp only [binaryFormula, eval_anyFinite, QF.eval, QF.eval_rename,
    eval_blockTags, eval_liftFormula]
  have hv : (fun i ↦ (Sum.elim a b i).2) =
      Sum.elim (fun i ↦ (a i).2) (fun i ↦ (b i).2) := by
    funext i
    cases i <;> rfl
  rw [hv]
  rfl

/-- Extract the compact ancestry code from a tuple in the interpreted domain. -/
def toCode (G : FiniteSimpleGraph.{0}) (r : Nat)
    (a : (interpretation r).Domain (input G r)) : Code G r := by
  refine ⟨((a.1 0).1, fun i ↦ (a.1 i).2), ?_⟩
  obtain ⟨t, ht, hv⟩ := (eval_domain G r a.1).mp a.2
  exact (ht 0).symm ▸ hv

theorem toCode_tags (G : FiniteSimpleGraph.{0}) (r : Nat)
    (a : (interpretation r).Domain (input G r)) :
    ∀ i, (a.1 i).1 = (toCode G r a).1.1 := by
  obtain ⟨t, ht, _hv⟩ := (eval_domain G r a.1).mp a.2
  intro i
  exact (ht i).trans (ht 0).symm

theorem eval_binary_on_domain (G : FiniteSimpleGraph.{0}) (r : Nat)
    (a b : (interpretation r).Domain (input G r))
    (p : Template r → Template r → HistorySyntax.Formula (PairVariable r)) :
    (binaryFormula r p).eval (input G r) (Sum.elim a.1 b.1) ↔
      (p (toCode G r a).1.1 (toCode G r b).1.1).eval G.graph
        (Sum.elim (toCode G r a).1.2 (toCode G r b).1.2) := by
  rw [eval_binaryFormula]
  constructor
  · rintro ⟨t, u, ⟨ht, hu⟩, hp⟩
    have hta : t = (toCode G r a).1.1 := (ht 0).symm
    have hub : u = (toCode G r b).1.1 := (hu 0).symm
    change (p (toCode G r a).1.1 (toCode G r b).1.1).eval G.graph
      (Sum.elim (fun i ↦ (a.1 i).2) (fun i ↦ (b.1 i).2))
    simpa only [hta, hub] using hp
  · intro hp
    exact ⟨_, _, ⟨toCode_tags G r a, toCode_tags G r b⟩, hp⟩

/-- Every compact code gives an element of the interpreted domain. -/
def ofCode (G : FiniteSimpleGraph.{0}) (r : Nat) (c : Code G r) :
    (interpretation r).Domain (input G r) := by
  refine ⟨fun i ↦ (c.1.1, c.1.2 i), ?_⟩
  apply (eval_domain G r _).mpr
  exact ⟨c.1.1, fun _ ↦ rfl, c.2⟩

theorem toCode_ofCode (G : FiniteSimpleGraph.{0}) (r : Nat) (c : Code G r) :
    toCode G r (ofCode G r c) = c := Subtype.ext rfl

/-- The fixed interpretation realizes the actual iterated line graph, including
empty graphs and empty line levels. -/
def realizes (G : FiniteSimpleGraph.{0}) (r : Nat) :
    (interpretation r).Realizes (input G r) (G.iteratedLineGraph r) where
  decode a := decode G r (toCode G r a)
  surjective := by
    intro h
    obtain ⟨c, hc⟩ := decode_surjective G r h
    refine ⟨ofCode G r c, ?_⟩
    change decode G r (toCode G r (ofCode G r c)) = h
    rw [toCode_ofCode]
    exact hc
  equal_iff a b := by
    change (binaryFormula r (equalityFormula r)).eval _ _ ↔ _
    rw [eval_binary_on_domain]
    exact eval_equalityFormula G r _ _
  edge_iff a b := by
    change (binaryFormula r (adjacencyFormula r)).eval _ _ ↔ _
    rw [eval_binary_on_domain]
    exact eval_adjacencyFormula G r _ _

end ILGTower.Counting.LineInterpretation
