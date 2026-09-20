import ILGTower.Logic.Counting

/-! Renaming and monotonicity of the finite variable budget. -/

namespace ILGTower.Counting

namespace Formula

variable {R : Signature} {k l : ℕ}

def rename (f : Fin k → Fin l) : Formula R k → Formula R l
  | .falsum => .falsum
  | .equal i j => .equal (f i) (f j)
  | .relation r xs => .relation r (f ∘ xs)
  | .neg p => .neg (rename f p)
  | .conj p q => .conj (rename f p) (rename f q)
  | .atLeast i n p => .atLeast (f i) n (rename f p)

theorem eval_rename (A : Structure R) (f : Fin k → Fin l)
    (hf : Function.Injective f) (p : Formula R k)
    (v : Fin l → Option A.Carrier) :
    (p.rename f).eval A v ↔ p.eval A (v ∘ f) := by
  induction p generalizing v with
  | falsum => rfl
  | equal i j => rfl
  | relation r xs => rfl
  | neg p ih => exact not_congr (ih v)
  | conj p q ihp ihq => exact and_congr (ihp v) (ihq v)
  | atLeast i n p ih =>
    have hu (a : A.Carrier) :
        (Function.update v (f i) (some a)) ∘ f =
          Function.update (v ∘ f) i (some a) := by
      funext j
      by_cases h : j = i
      · subst j; simp
      · simp [Function.comp_def, Function.update_of_ne h,
          Function.update_of_ne (hf.ne h)]
    have hc : Nat.card {a : A.Carrier //
          (p.rename f).eval A (Function.update v (f i) (some a))} =
        Nat.card {a : A.Carrier // p.eval A (Function.update (v ∘ f) i (some a))} := by
      apply Nat.card_congr
      exact Equiv.subtypeEquivRight fun a => by rw [ih, hu]
    change (_ ≤ _) ↔ (_ ≤ _)
    rw [hc]

theorem freeVars_rename_subset (f : Fin k → Fin l) (p : Formula R k) :
    (p.rename f).freeVars ⊆ p.freeVars.image f := by
  induction p with
  | falsum => simp [rename, freeVars]
  | equal i j => simp [rename, freeVars]
  | relation r xs => simp [rename, freeVars, Finset.image_image, Function.comp_def]
  | neg p ih => exact ih
  | conj p q ihp ihq =>
    simpa only [rename, freeVars, Finset.image_union] using
      Finset.union_subset_union ihp ihq
  | atLeast i n p ih =>
    intro a ha
    obtain ⟨hne, hm⟩ := Finset.mem_erase.mp ha
    obtain ⟨j, hj, hja⟩ := Finset.mem_image.mp (ih hm)
    apply Finset.mem_image.mpr
    refine ⟨j, Finset.mem_erase.mpr ⟨?_, hj⟩, hja⟩
    intro hji
    exact hne (hja.symm.trans (congrArg f hji))

theorem closed_rename (f : Fin k → Fin l) (p : Formula R k)
    (h : p.Closed) : (p.rename f).Closed := by
  change p.freeVars = ∅ at h
  exact Finset.eq_empty_iff_forall_notMem.mpr fun a ha => by
    have := freeVars_rename_subset f p ha
    simp [h] at this

end Formula

theorem Equivalent.refl {R : Signature} (k : ℕ) (A : Structure R) :
    Equivalent k A A := fun _ _ => Iff.rfl

theorem Equivalent.symm {R : Signature} {k : ℕ} {A B : Structure R}
    (h : Equivalent k A B) : Equivalent k B A := fun p hp => (h p hp).symm

theorem Equivalent.trans {R : Signature} {k : ℕ} {A B C : Structure R}
    (h : Equivalent k A B) (h' : Equivalent k B C) : Equivalent k A C :=
  fun p hp => (h p hp).trans (h' p hp)

theorem Equivalent.mono {R : Signature} {k l : ℕ} {A B : Structure R}
    (h : Equivalent l A B) (hkl : k ≤ l) : Equivalent k A B := by
  intro p hp
  have he := h (p.rename (Fin.castLE hkl)) (p.closed_rename _ hp)
  simp only [Formula.eval_rename _ _ (Fin.castLE_injective hkl)] at he
  exact he

/-- One available variable already determines the order of a finite structure. -/
theorem Equivalent.card_eq {R : Signature} {k : ℕ} {A B : Structure R}
    (h : Equivalent k A B) (hk : 0 < k) : Fintype.card A.Carrier = Fintype.card B.Carrier := by
  have hn (n : ℕ) : (n ≤ Fintype.card A.Carrier) ↔ (n ≤ Fintype.card B.Carrier) := by
    have ht := h (.atLeast ⟨0, hk⟩ n Formula.truth)
      (by simp [Formula.Closed, Formula.freeVars, Formula.truth])
    simpa [Formula.eval, Formula.truth, Nat.card_eq_fintype_card] using ht
  exact Nat.le_antisymm ((hn _).mp le_rfl) ((hn _).mpr le_rfl)

theorem Equivalent.nonempty_iff {R : Signature} {k : ℕ} {A B : Structure R}
    (h : Equivalent k A B) (hk : 0 < k) : Nonempty A.Carrier ↔ Nonempty B.Carrier := by
  rw [← Fintype.card_pos_iff, ← Fintype.card_pos_iff, h.card_eq hk]

end ILGTower.Counting
