import ILGTower.Logic.Counting
import ILGTower.Graph.IteratedLineGraph

/-!
# Quantifier-free graph interpretations and the published transfer interface

The interface `OttoInterpretationTransfer` states the graph-valued,
quantifier-free case of Otto, *Bounded Variable Logics and Counting*,
Lecture Notes in Logic 9, Lemma 1.50 (p. 43), with generalized interpretations
as in Definition 1.44. It is an explicit hypothesis, not a proved theorem.

The input and interpreted domains are nonempty, the input vocabulary is
finite, and at least two output variables are available. An interpretation
is witnessed by concrete formulas and a surjective decoder whose equality
and adjacency agree with those formulas. No line-graph statement occurs
in the published hypothesis.
-/

set_option autoImplicit false

namespace ILGTower.Counting

/-- The signature of uncolored graphs contains one binary edge relation. -/
inductive GraphRelation : Signature where
  | edge : GraphRelation 2

instance : Finite (Sigma GraphRelation) := by
  apply Finite.of_surjective (fun _ : Unit ↦ (⟨2, GraphRelation.edge⟩ : Sigma GraphRelation))
  rintro ⟨n, r⟩
  cases r
  exact ⟨(), rfl⟩

def graphStructure (G : FiniteSimpleGraph.{0}) : Structure GraphRelation where
  Carrier := G.Vertex
  carrierFintype := G.vertexFintype
  rel := fun {_} relation args ↦ match relation with
    | .edge => G.graph.Adj (args 0) (args 1)

/-- Literal counting-logic equivalence of the finite uncolored graphs. -/
def GraphEquivalent (k : Nat) (G H : FiniteSimpleGraph.{0}) : Prop :=
  Equivalent k (graphStructure G) (graphStructure H)

/-- Boolean formulas with no quantifiers and an arbitrary variable index type. -/
inductive QF (R : Signature) (ι : Type) where
  | truth : QF R ι
  | equal : ι → ι → QF R ι
  | relation {n : Nat} : R n → (Fin n → ι) → QF R ι
  | neg : QF R ι → QF R ι
  | conj : QF R ι → QF R ι → QF R ι
  | disj : QF R ι → QF R ι → QF R ι

namespace QF

def eval {R : Signature} {ι : Type}
    (A : Structure R) (assignment : ι → A.Carrier) : QF R ι → Prop
  | .truth => True
  | .equal i j => assignment i = assignment j
  | .relation r xs => A.rel r (assignment ∘ xs)
  | .neg p => ¬ eval A assignment p
  | .conj p q => eval A assignment p ∧ eval A assignment q
  | .disj p q => eval A assignment p ∨ eval A assignment q

def rename {R : Signature} {ι κ : Type} (f : ι → κ) : QF R ι → QF R κ
  | .truth => .truth
  | .equal i j => .equal (f i) (f j)
  | .relation r xs => .relation r (f ∘ xs)
  | .neg p => .neg (rename f p)
  | .conj p q => .conj (rename f p) (rename f q)
  | .disj p q => .disj (rename f p) (rename f q)

@[simp]
theorem eval_rename {R : Signature} {ι κ : Type}
    (A : Structure R) (assignment : κ → A.Carrier) (f : ι → κ) (p : QF R ι) :
    (p.rename f).eval A assignment ↔ p.eval A (assignment ∘ f) := by
  induction p with
  | truth => rfl
  | equal => rfl
  | relation => rfl
  | neg p ih => exact not_congr ih
  | conj p q ihp ihq => exact and_congr ihp ihq
  | disj p q ihp ihq => exact or_congr ihp ihq

/-- Embed a quantifier-free formula into the actual finite-variable syntax. -/
def toFormula {R : Signature} {k : Nat} : QF R (Fin k) → Formula R k
  | .truth => Formula.truth
  | .equal i j => .equal i j
  | .relation r xs => .relation r xs
  | .neg p => .neg p.toFormula
  | .conj p q => .conj p.toFormula q.toFormula
  | .disj p q => Formula.disj p.toFormula q.toFormula

@[simp]
theorem eval_toFormula {R : Signature} {k : Nat}
    (A : Structure R) (assignment : Fin k → A.Carrier) (p : QF R (Fin k)) :
    p.toFormula.eval A (fun i ↦ some (assignment i)) ↔ p.eval A assignment := by
  induction p with
  | truth => simp [toFormula, eval]
  | equal i j => simp [toFormula, Formula.eval, eval, eq_comm]
  | relation r xs =>
      simp only [toFormula, Formula.eval, Option.some.injEq, eval]
      constructor
      · rintro ⟨args, hargs, hrel⟩
        have he : args = assignment ∘ xs := funext fun i ↦ (hargs i).symm
        simpa only [he] using hrel
      · intro hrel
        exact ⟨assignment ∘ xs, fun _ ↦ rfl, hrel⟩
  | neg p ih => exact not_congr ih
  | conj p q ihp ihq => exact and_congr ihp ihq
  | disj p q ihp ihq =>
      rw [toFormula, Formula.eval_disj]
      exact or_congr ihp ihq

end QF

/-- An `m`-dimensional interpretation of a graph in a relational structure. -/
structure GraphInterpretation (R : Signature) (m : Nat) where
  domain : QF R (Fin m)
  equal : QF R (Fin m ⊕ Fin m)
  edge : QF R (Fin m ⊕ Fin m)

namespace GraphInterpretation

def Domain {R : Signature} {m : Nat}
    (I : GraphInterpretation R m) (A : Structure R) :=
  {assignment : Fin m → A.Carrier // I.domain.eval A assignment}

/-- The explicit quotient domain is precisely the target graph. -/
structure Realizes {R : Signature} {m : Nat}
    (I : GraphInterpretation R m) (A : Structure R) (G : FiniteSimpleGraph.{0}) where
  decode : I.Domain A → G.Vertex
  surjective : Function.Surjective decode
  equal_iff : ∀ a b : I.Domain A,
    I.equal.eval A (Sum.elim a.1 b.1) ↔ decode a = decode b
  edge_iff : ∀ a b : I.Domain A,
    I.edge.eval A (Sum.elim a.1 b.1) ↔ G.graph.Adj (decode a) (decode b)

end GraphInterpretation

/-- The cited, graph-valued instance of Otto's generalized interpretation
theorem. This proposition is supplied explicitly to downstream proofs. -/
def OttoInterpretationTransfer : Prop :=
  ∀ (R : Signature), Finite (Sigma R) →
    ∀ (m q : Nat), 1 ≤ m → 2 ≤ q →
      ∀ (I : GraphInterpretation R m) (A B : Structure R)
        (G H : FiniteSimpleGraph.{0}),
        Nonempty A.Carrier → Nonempty B.Carrier →
        Nonempty G.Vertex → Nonempty H.Vertex →
        I.Realizes A G → I.Realizes B H →
        Equivalent (m * q) A B → GraphEquivalent q G H

end ILGTower.Counting
