import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Finset.Lattice.Fold

/-!
# A finite nested-matching compactness lemma

For relations between two fixed finite carriers, a perfect bipartite matching
is represented by an equivalence whose graph lies in the relation.  If a
descending sequence of relations has such a matching at every finite level,
then one matching lies in every relation simultaneously.

This is a genuinely finite argument: if no matching survived forever, take
the maximum of one failing level for each of the finitely many equivalences.
Any matching at that maximum level gives a contradiction.
-/

set_option autoImplicit false

namespace ILGTower

universe u v

namespace NestedMatching

/-- An equivalence is a perfect matching supported by a bipartite relation. -/
def SupportsPerfectMatching {α : Type u} {β : Type v}
    (R : α → β → Prop) (e : α ≃ β) : Prop :=
  ∀ a, R a (e a)

/-- A bipartite relation admits a perfect matching. -/
def HasPerfectMatching {α : Type u} {β : Type v}
    (R : α → β → Prop) : Prop :=
  ∃ e : α ≃ β, SupportsPerfectMatching R e

/-- A matching supported at a later level is supported at every earlier
level of a descending family. -/
theorem supportsPerfectMatching_of_le
    {α : Type u} {β : Type v} {R : Nat → α → β → Prop}
    (hDescending : ∀ ⦃m n⦄, m ≤ n → ∀ ⦃a b⦄, R n a b → R m a b)
    {m n : Nat} (hmn : m ≤ n) {e : α ≃ β}
    (he : SupportsPerfectMatching (R n) e) :
    SupportsPerfectMatching (R m) e := by
  intro a
  exact hDescending hmn (he a)

/-- **Finite nested-matching lemma.** If every member of a descending
sequence of bipartite relations on fixed finite carriers admits a perfect
matching, one perfect matching is supported at every level simultaneously. -/
theorem exists_supportsPerfectMatching_all
    {α : Type u} {β : Type v} [Finite α] [Finite β]
    (R : Nat → α → β → Prop)
    (hDescending : ∀ ⦃m n⦄, m ≤ n → ∀ ⦃a b⦄, R n a b → R m a b)
    (hMatching : ∀ n, HasPerfectMatching (R n)) :
    ∃ e : α ≃ β, ∀ n, SupportsPerfectMatching (R n) e := by
  classical
  letI : Fintype α := Fintype.ofFinite α
  letI : Fintype β := Fintype.ofFinite β
  by_contra hCommon
  push Not at hCommon
  let badLevel : (α ≃ β) → Nat := fun e => (hCommon e).choose
  let bound : Nat := Finset.univ.sup badLevel
  obtain ⟨e, he⟩ := hMatching bound
  have hBad := (hCommon e).choose_spec
  have hLevelLe : badLevel e ≤ bound := by
    exact Finset.le_sup (f := badLevel) (Finset.mem_univ e)
  have heBad : SupportsPerfectMatching (R (badLevel e)) e :=
    supportsPerfectMatching_of_le hDescending hLevelLe he
  exact hBad heBad

/-- Public graph-theoretic spelling of the finite nested-matching lemma.
The carriers may in particular be `Fin p` and `Fin q`; if every descending
relation has a perfect matching, the conclusion itself forces `p = q`. -/
theorem exists_perfectMatching_all_levels
    {α : Type u} {β : Type v} [Finite α] [Finite β]
    (R : Nat → α → β → Prop)
    (hDescending : ∀ ⦃m n⦄, m ≤ n → ∀ ⦃a b⦄, R n a b → R m a b)
    (hMatching : ∀ n, HasPerfectMatching (R n)) :
    ∃ e : α ≃ β, ∀ n a, R n a (e a) :=
  exists_supportsPerfectMatching_all R hDescending hMatching

/-- The same nested-matching conclusion from the common one-step formulation
of descending relations. -/
theorem exists_supportsPerfectMatching_all_of_succ
    {α : Type u} {β : Type v} [Finite α] [Finite β]
    (R : Nat → α → β → Prop)
    (hSucc : ∀ n ⦃a b⦄, R (n + 1) a b → R n a b)
    (hMatching : ∀ n, HasPerfectMatching (R n)) :
    ∃ e : α ≃ β, ∀ n, SupportsPerfectMatching (R n) e := by
  apply exists_supportsPerfectMatching_all R
  · intro m n hmn a b hab
    induction n, hmn using Nat.le_induction with
    | base => exact hab
    | succ n hmn ih => exact ih (hSucc n hab)
  · exact hMatching

end NestedMatching

end ILGTower
