import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Set.Card

/-! Finite-variable counting logic over finite relational structures.

Partial valuations allow sentences to be evaluated on empty structures too.
Counting binds one of the existing variable names; it does not enlarge the
variable supply. -/

namespace ILGTower.Counting

abbrev Signature := ℕ → Type

structure Structure (R : Signature) where
  Carrier : Type
  [carrierFintype : Fintype Carrier]
  rel : {n : ℕ} → R n → (Fin n → Carrier) → Prop

attribute [instance] Structure.carrierFintype

inductive Formula (R : Signature) (k : ℕ) where
  | falsum : Formula R k
  | equal : Fin k → Fin k → Formula R k
  | relation {n : ℕ} : R n → (Fin n → Fin k) → Formula R k
  | neg : Formula R k → Formula R k
  | conj : Formula R k → Formula R k → Formula R k
  | atLeast : Fin k → ℕ → Formula R k → Formula R k

namespace Formula

variable {R : Signature} {k : ℕ}

def eval (A : Structure R) (v : Fin k → Option A.Carrier) : Formula R k → Prop
  | .falsum => False
  | .equal i j => ∃ a, v i = some a ∧ v j = some a
  | .relation r xs => ∃ as, (∀ i, v (xs i) = some (as i)) ∧ A.rel r as
  | .neg p => ¬ eval A v p
  | .conj p q => eval A v p ∧ eval A v q
  | .atLeast i n p => n ≤ Nat.card {a : A.Carrier //
      eval A (Function.update v i (some a)) p}

def freeVars : Formula R k → Finset (Fin k)
  | .falsum => ∅
  | .equal i j => {i, j}
  | .relation _ xs => Finset.univ.image xs
  | .neg p => p.freeVars
  | .conj p q => p.freeVars ∪ q.freeVars
  | .atLeast i _ p => p.freeVars.erase i

def Closed (p : Formula R k) : Prop := p.freeVars = ∅

/-- The value of a formula depends only on its free variables. -/
theorem eval_congr (A : Structure R) (p : Formula R k)
    (v w : Fin k → Option A.Carrier)
    (h : ∀ i ∈ p.freeVars, v i = w i) : p.eval A v ↔ p.eval A w := by
  induction p generalizing v w with
  | falsum => rfl
  | equal i j =>
    have hi := h i (by simp [freeVars])
    have hj := h j (by simp [freeVars])
    simp only [eval, hi, hj]
  | relation r xs =>
    have hx (i) := h (xs i) (by simp [freeVars])
    simp only [eval, hx]
  | neg p ih => exact not_congr (ih v w h)
  | conj p q ihp ihq =>
    exact and_congr (ihp v w (fun i hi => h i (Finset.mem_union_left _ hi)))
      (ihq v w (fun i hi => h i (Finset.mem_union_right _ hi)))
  | atLeast i n p ih =>
    have hc : Nat.card {a : A.Carrier // p.eval A (Function.update v i (some a))} =
        Nat.card {a : A.Carrier // p.eval A (Function.update w i (some a))} := by
      apply Nat.card_congr
      apply Equiv.subtypeEquivRight
      intro a
      apply ih
      intro j hj
      by_cases hji : j = i
      · subst j; simp
      · simpa only [Function.update_of_ne hji] using
          h j (Finset.mem_erase.mpr ⟨hji, hj⟩)
    change (_ ≤ _) ↔ (_ ≤ _)
    rw [hc]

/-- In particular a closed sentence has no dependence on a partial valuation. -/
theorem eval_closed (A : Structure R) (p : Formula R k) (hp : p.Closed)
    (v w : Fin k → Option A.Carrier) : p.eval A v ↔ p.eval A w := by
  apply eval_congr
  intro i hi
  change p.freeVars = ∅ at hp
  simp [hp] at hi

def truth : Formula R k := .neg .falsum

def disj (p q : Formula R k) : Formula R k := .neg (.conj (.neg p) (.neg q))

def all : List (Formula R k) → Formula R k
  | [] => truth
  | p :: ps => .conj p (all ps)

def any : List (Formula R k) → Formula R k
  | [] => .falsum
  | p :: ps => disj p (any ps)

@[simp] theorem eval_truth (A : Structure R) (v : Fin k → Option A.Carrier) :
    eval A v truth := by simp [truth, eval]

@[simp] theorem eval_disj (A : Structure R) (v : Fin k → Option A.Carrier)
    (p q : Formula R k) : eval A v (disj p q) ↔ eval A v p ∨ eval A v q := by
  classical
  simp only [disj, eval, not_and_or, not_not]

@[simp] theorem eval_all (A : Structure R) (v : Fin k → Option A.Carrier)
    (ps : List (Formula R k)) : eval A v (all ps) ↔ ∀ p ∈ ps, eval A v p := by
  induction ps with
  | nil => simp [all]
  | cons p ps ih => simp [all, eval, ih]

@[simp] theorem eval_any (A : Structure R) (v : Fin k → Option A.Carrier)
    (ps : List (Formula R k)) : eval A v (any ps) ↔ ∃ p ∈ ps, eval A v p := by
  induction ps with
  | nil => simp [any, eval]
  | cons p ps ih => simp [any, ih]

theorem freeVars_all_subset (ps : List (Formula R k)) (s : Finset (Fin k))
    (h : ∀ p ∈ ps, p.freeVars ⊆ s) : (all ps).freeVars ⊆ s := by
  induction ps with
  | nil => simp [all, truth, freeVars]
  | cons p ps ih =>
    simpa [all, freeVars] using
      Finset.union_subset (h p (by simp)) (ih (by intro q hq; exact h q (by simp [hq])))

theorem freeVars_any_subset (ps : List (Formula R k)) (s : Finset (Fin k))
    (h : ∀ p ∈ ps, p.freeVars ⊆ s) : (any ps).freeVars ⊆ s := by
  induction ps with
  | nil => simp [any, freeVars]
  | cons p ps ih =>
    simpa [any, disj, freeVars] using
      Finset.union_subset (h p (by simp)) (ih (by intro q hq; exact h q (by simp [hq])))

end Formula

def Equivalent {R : Signature} (k : ℕ) (A B : Structure R) : Prop :=
  ∀ p : Formula R k, p.Closed →
    (p.eval A (fun _ => none) ↔ p.eval B (fun _ => none))

end ILGTower.Counting
