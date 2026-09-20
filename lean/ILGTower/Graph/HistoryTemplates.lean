import ILGTower.Graph.HistorySyntax
import Mathlib.Data.Fintype.EquivFin

/-!
# Finite templates for histories with bounded root support

Every ancestry tree using at most `m` different root vertices can be
represented by a tree over `Fin m` and an assignment of its `m` variables.
The finite template catalogue depends only on depth and `m`, not on the
input graph. Unused coordinates may repeat a root vertex.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.HistorySyntax

universe u v

/-- Restrict leaf labels to a finite set containing every occurrence. -/
def restrict {α : Type u} [DecidableEq α] (s : Finset α) :
    (r : Nat) → (x : Tree α r) → support r x ⊆ s → Tree s r
  | 0, x, hx => ⟨x, hx (Finset.mem_singleton_self x)⟩
  | r + 1, x, hx =>
      (restrict s r x.1 (fun _ ha ↦ hx (Finset.mem_union_left _ ha)),
        restrict s r x.2 (fun _ ha ↦ hx (Finset.mem_union_right _ ha)))

@[simp]
theorem map_restrict {α : Type u} [DecidableEq α]
    (s : Finset α) (r : Nat) (x : Tree α r) (hx : support r x ⊆ s) :
    map Subtype.val r (restrict s r x hx) = x := by
  induction r with
  | zero => rfl
  | succ r ih =>
      exact Prod.ext (ih x.1 _) (ih x.2 _)

/-- Any ancestry over an infinite root type still has a finite label set. -/
theorem exists_finite_representation {α : Type u} [DecidableEq α]
    (r : Nat) (x : Tree α r) :
    ∃ (t : Tree (Fin (support r x).card) r)
      (assignment : Fin (support r x).card → α),
      Function.Injective assignment ∧ map assignment r t = x := by
  let s := support r x
  let e := s.equivFin
  refine ⟨map e r (restrict s r x (Finset.Subset.refl _)),
    fun i ↦ (e.symm i).val, ?_, ?_⟩
  · intro i j hij
    exact e.symm.injective (Subtype.ext hij)
  · rw [map_comp]
    have he : (fun i ↦ (e.symm i).val) ∘ e = Subtype.val := by
      funext a
      exact congrArg Subtype.val (e.symm_apply_apply a)
    rw [he]
    exact map_restrict s r x (Finset.Subset.refl _)

theorem support_nonempty {α : Type u} [DecidableEq α]
    (r : Nat) (x : Tree α r) : (support r x).Nonempty := by
  induction r with
  | zero => exact Finset.singleton_nonempty _
  | succ r ih => exact Finset.Nonempty.mono Finset.subset_union_left (ih x.1)

/-- A uniform variable budget gives one finite template catalogue. -/
theorem exists_bounded_representation {α : Type u} [DecidableEq α]
    (r m : Nat) (x : Tree α r) (hbound : (support r x).card ≤ m) :
    ∃ (t : Tree (Fin m) r) (assignment : Fin m → α),
      map assignment r t = x := by
  obtain ⟨t, assignment, _hinj, ht⟩ := exists_finite_representation r x
  obtain ⟨a, _ha⟩ := support_nonempty r x
  let extension : Fin m → α := fun i ↦
    if h : i.val < (support r x).card then assignment ⟨i.val, h⟩ else a
  refine ⟨map (Fin.castLE hbound) r t, extension, ?_⟩
  rw [map_comp]
  have he : extension ∘ Fin.castLE hbound = assignment := by
    funext i
    simp [extension]
  rw [he]
  exact ht

end ILGTower.HistorySyntax
