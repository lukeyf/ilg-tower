import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Data.Finset.Image
import Mathlib.Data.Fintype.Prod

/-!
# Finite syntax for oriented line histories

A depth-`r` tree records the ordered binary ancestry of a line vertex.
Its leaves are root vertices. Equality of the represented unordered
histories and adjacency at positive depth depend only on leaf equalities.
Validity additionally checks the root edges. The formulas below make this
dependence explicit without introducing a counting-logic syntax.
-/

set_option autoImplicit false

namespace ILGTower.HistorySyntax

universe u v w

/-- A complete binary tree with `2^r` root-vertex occurrences. -/
def Tree (α : Type u) : Nat → Type u
  | 0 => α
  | r + 1 => Tree α r × Tree α r

instance treeInhabited {α : Type u} [Inhabited α] : ∀ r, Inhabited (Tree α r)
  | 0 => inferInstanceAs (Inhabited α)
  | r + 1 => by
      haveI := treeInhabited (α := α) r
      exact inferInstanceAs (Inhabited (Tree α r × Tree α r))

instance treeFinite {α : Type u} [Finite α] : ∀ r, Finite (Tree α r)
  | 0 => inferInstanceAs (Finite α)
  | r + 1 => by
      haveI := treeFinite (α := α) r
      exact inferInstanceAs (Finite (Tree α r × Tree α r))

/-- Relabel every leaf occurrence, retaining all ordered ancestry. -/
def map {α : Type u} {β : Type v} (f : α → β) :
    (r : Nat) → Tree α r → Tree β r
  | 0, x => f x
  | r + 1, x => (map f r x.1, map f r x.2)

@[simp]
theorem map_id {α : Type u} (r : Nat) (x : Tree α r) :
    map id r x = x := by
  induction r with
  | zero => rfl
  | succ r ih => exact Prod.ext (ih x.1) (ih x.2)

@[simp]
theorem map_comp {α : Type u} {β : Type v} {γ : Type w}
    (f : α → β) (g : β → γ) (r : Nat) (x : Tree α r) :
    map g r (map f r x) = map (g ∘ f) r x := by
  induction r with
  | zero => rfl
  | succ r ih => exact Prod.ext (ih x.1) (ih x.2)

/-- Distinct root labels occurring in the ancestry. -/
def support {α : Type u} [DecidableEq α] : (r : Nat) → Tree α r → Finset α
  | 0, x => {x}
  | r + 1, x => support r x.1 ∪ support r x.2

@[simp]
theorem support_map {α : Type u} {β : Type v}
    [DecidableEq α] [DecidableEq β] (f : α → β) (r : Nat) (x : Tree α r) :
    support r (map f r x) = (support r x).image f := by
  induction r with
  | zero => exact (Finset.image_singleton f x).symm
  | succ r ih => simp only [support, map, ih, Finset.image_union]

/-- Equality after forgetting the order of both children at every node. -/
def Equal {α : Type u} : (r : Nat) → Tree α r → Tree α r → Prop
  | 0, x, y => x = y
  | r + 1, x, y =>
      (Equal r x.1 y.1 ∧ Equal r x.2 y.2) ∨
      (Equal r x.1 y.2 ∧ Equal r x.2 y.1)

/-- The line adjacency rule in ancestry syntax. -/
def Adjacent {α : Type u} (G : SimpleGraph α) :
    (r : Nat) → Tree α r → Tree α r → Prop
  | 0, x, y => G.Adj x y
  | r + 1, x, y =>
      ¬ Equal (r + 1) x y ∧
      (Equal r x.1 y.1 ∨ Equal r x.1 y.2 ∨
        Equal r x.2 y.1 ∨ Equal r x.2 y.2)

/-- Every internal pair must be an edge of the preceding line graph. -/
def Valid {α : Type u} (G : SimpleGraph α) : (r : Nat) → Tree α r → Prop
  | 0, _ => True
  | r + 1, x => Valid G r x.1 ∧ Valid G r x.2 ∧ Adjacent G r x.1 x.2

/-- Finite Boolean formulas over root equality and root adjacency. -/
inductive Formula (ι : Type u) where
  | truth : Formula ι
  | eq : ι → ι → Formula ι
  | edge : ι → ι → Formula ι
  | and : Formula ι → Formula ι → Formula ι
  | or : Formula ι → Formula ι → Formula ι
  | not : Formula ι → Formula ι

def Formula.eval {ι : Type u} {α : Type v}
    (G : SimpleGraph α) (assignment : ι → α) : Formula ι → Prop
  | .truth => True
  | .eq i j => assignment i = assignment j
  | .edge i j => G.Adj (assignment i) (assignment j)
  | .and p q => p.eval G assignment ∧ q.eval G assignment
  | .or p q => p.eval G assignment ∨ q.eval G assignment
  | .not p => ¬ p.eval G assignment

def equalFormula {ι : Type u} : (r : Nat) → Tree ι r → Tree ι r → Formula ι
  | 0, x, y => .eq x y
  | r + 1, x, y =>
      .or (.and (equalFormula r x.1 y.1) (equalFormula r x.2 y.2))
        (.and (equalFormula r x.1 y.2) (equalFormula r x.2 y.1))

def adjacentFormula {ι : Type u} :
    (r : Nat) → Tree ι r → Tree ι r → Formula ι
  | 0, x, y => .edge x y
  | r + 1, x, y =>
      .and (.not (equalFormula (r + 1) x y))
        (.or (equalFormula r x.1 y.1)
          (.or (equalFormula r x.1 y.2)
            (.or (equalFormula r x.2 y.1) (equalFormula r x.2 y.2))))

def validFormula {ι : Type u} : (r : Nat) → Tree ι r → Formula ι
  | 0, _ => .truth
  | r + 1, x =>
      .and (validFormula r x.1)
        (.and (validFormula r x.2) (adjacentFormula r x.1 x.2))

@[simp]
theorem eval_equalFormula {ι : Type u} {α : Type v}
    (G : SimpleGraph α) (assignment : ι → α) (r : Nat) (x y : Tree ι r) :
    (equalFormula r x y).eval G assignment ↔
      Equal r (map assignment r x) (map assignment r y) := by
  induction r with
  | zero => rfl
  | succ r ih => simp only [equalFormula, Formula.eval, map, Equal, ih]

@[simp]
theorem eval_adjacentFormula {ι : Type u} {α : Type v}
    (G : SimpleGraph α) (assignment : ι → α) (r : Nat) (x y : Tree ι r) :
    (adjacentFormula r x y).eval G assignment ↔
      Adjacent G r (map assignment r x) (map assignment r y) := by
  cases r with
  | zero => rfl
  | succ r => simp only [adjacentFormula, Formula.eval, eval_equalFormula, Adjacent, map]

@[simp]
theorem eval_validFormula {ι : Type u} {α : Type v}
    (G : SimpleGraph α) (assignment : ι → α) (r : Nat) (x : Tree ι r) :
    (validFormula r x).eval G assignment ↔ Valid G r (map assignment r x) := by
  induction r with
  | zero => rfl
  | succ r ih => simp only [validFormula, Formula.eval, eval_adjacentFormula, Valid, map, ih]

end ILGTower.HistorySyntax
