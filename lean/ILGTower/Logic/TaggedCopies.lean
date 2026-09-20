import ILGTower.Logic.TaggedStructure
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Logic.Equiv.Prod
import Mathlib.Tactic.FinCases

/-! Fixed finite copies preserve finite-variable counting equivalence.

The tags are a fixed finite set, not additional colors chosen on the input.
The proof expands each counting quantifier into finitely many allocations of
its threshold among the copies. No additional variable names are needed. -/

namespace ILGTower.Counting

def bindTags {T X : Type} {k : ℕ} (tags : Fin k → Option T)
    (v : Fin k → Option X) (i : Fin k) : Option (T × X) :=
  (tags i).bind fun t => (v i).map fun a => (t, a)

@[simp] theorem bindTags_eq_some {T X : Type} {k : ℕ}
    (tags : Fin k → Option T) (v : Fin k → Option X)
    (i : Fin k) (t : T) (a : X) :
    bindTags tags v i = some (t, a) ↔ tags i = some t ∧ v i = some a := by
  cases ht : tags i <;> cases hv : v i <;> simp [bindTags, ht, hv]

theorem bindTags_update {T X : Type} {k : ℕ}
    (tags : Fin k → Option T) (v : Fin k → Option X)
    (i : Fin k) (t : T) (a : X) :
    bindTags (Function.update tags i (some t)) (Function.update v i (some a)) =
      Function.update (bindTags tags v) i (some (t, a)) := by
  funext j
  by_cases h : j = i
  · subst j; simp [bindTags]
  · simp [bindTags, Function.update_of_ne h]

/-- Finite sums reach a fixed threshold iff a bounded allocation reaches it. -/
theorem threshold_sum_iff {T : Type} [Fintype T] (c : T → ℕ) (n : ℕ) :
    n ≤ ∑ t, c t ↔ ∃ b : T → Fin (n + 1),
      n ≤ ∑ t, (b t).val ∧ ∀ t, (b t).val ≤ c t := by
  classical
  constructor
  · intro h
    by_cases hx : ∃ t, n ≤ c t
    · obtain ⟨t, ht⟩ := hx
      refine ⟨fun u => if u = t then ⟨n, Nat.lt_succ_self n⟩ else 0, ?_, ?_⟩
      · simpa only [apply_ite (fun x : Fin (n + 1) => x.val), Fin.val_zero,
          Finset.sum_ite_eq', Finset.mem_univ, if_true] using le_rfl (a := n)
      · intro u; by_cases hu : u = t <;> simp [hu, ht]
    · have hc : ∀ t, c t < n + 1 := by
        intro t
        have := not_le.mp (fun hct => hx ⟨t, hct⟩)
        omega
      exact ⟨fun t => ⟨c t, hc t⟩, h, fun _ => le_rfl⟩
  · rintro ⟨b, hb, hbc⟩
    exact hb.trans (Finset.sum_le_sum fun t _ => hbc t)

theorem card_subtype_prod {T X : Type} [Fintype T] [Finite X]
    (p : T × X → Prop) :
    Nat.card {x : T × X // p x} = ∑ t, Nat.card {a : X // p (t, a)} := by
  classical
  letI := Fintype.ofFinite X
  rw [Nat.card_congr (Equiv.subtypeProdEquivSigmaSubtype fun t a => p (t, a))]
  simp [Nat.card_eq_fintype_card]

namespace Formula

variable {R : Signature} {T : Type} [Fintype T] {k : ℕ}

attribute [local instance] Classical.propDecidable

noncomputable def fromTagged (tags : Fin k → Option T) :
    Formula (TaggedSignature R T) k → Formula R k
  | .falsum => .falsum
  | .equal i j => if tags i = tags j ∧ (tags i).isSome then .equal i j else .falsum
  | .relation (.base r) xs =>
      if ∀ j, (tags (xs j)).isSome then .relation r xs else .falsum
  | .relation (.tag t) xs => if tags (xs 0) = some t then .equal (xs 0) (xs 0) else .falsum
  | .relation .sameBase xs =>
      if (tags (xs 0)).isSome ∧ (tags (xs 1)).isSome then
        .equal (xs 0) (xs 1) else .falsum
  | .neg p => .neg (fromTagged tags p)
  | .conj p q => .conj (fromTagged tags p) (fromTagged tags q)
  | .atLeast i n p => any ((Finset.univ.filter
      (fun b : T → Fin (n + 1) => n ≤ ∑ t, (b t).val)).toList.map fun b =>
        all (Finset.univ.toList.map fun t =>
          .atLeast i (b t).val (fromTagged (Function.update tags i (some t)) p)))

theorem eval_fromTagged (A : Structure R) (p : Formula (TaggedSignature R T) k)
    (tags : Fin k → Option T) (v : Fin k → Option A.Carrier) :
    (fromTagged tags p).eval A v ↔ p.eval (tagged A T) (bindTags tags v) := by
  classical
  induction p generalizing tags v with
  | falsum => rfl
  | equal i j =>
    by_cases h : tags i = tags j ∧ (tags i).isSome
    · obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h.2
      have htj : tags j = some t := h.1.symm.trans ht
      simp only [fromTagged, if_pos h, eval]
      constructor
      · rintro ⟨a, hi, hj⟩
        exact ⟨(t, a), (bindTags_eq_some _ _ _ _ _).mpr ⟨ht, hi⟩,
          (bindTags_eq_some _ _ _ _ _).mpr ⟨htj, hj⟩⟩
      · rintro ⟨⟨u, a⟩, hi, hj⟩
        exact ⟨a, ((bindTags_eq_some _ _ _ _ _).mp hi).2,
          ((bindTags_eq_some _ _ _ _ _).mp hj).2⟩
    · simp only [fromTagged, if_neg h, eval, false_iff]
      rintro ⟨⟨t, a⟩, hi, hj⟩
      obtain ⟨hti, _⟩ := (bindTags_eq_some _ _ _ _ _).mp hi
      obtain ⟨htj, _⟩ := (bindTags_eq_some _ _ _ _ _).mp hj
      exact h ⟨hti.trans htj.symm, by simp [hti]⟩
  | @relation n r xs =>
    cases r with
    | base r =>
      by_cases h : ∀ j, (tags (xs j)).isSome
      · simp only [fromTagged, if_pos h, eval]
        constructor
        · rintro ⟨as, hv, hr⟩
          choose ts hts using fun j => Option.isSome_iff_exists.mp (h j)
          refine ⟨fun j => (ts j, as j), ?_, hr⟩
          intro j
          exact (bindTags_eq_some _ _ _ _ _).mpr ⟨hts j, hv j⟩
        · rintro ⟨as, hv, hr⟩
          refine ⟨fun j => (as j).2, ?_, hr⟩
          intro j
          exact ((bindTags_eq_some _ _ _ _ _).mp (hv j)).2
      · simp only [fromTagged, if_neg h, eval, false_iff]
        rintro ⟨as, hv, _⟩
        apply h
        intro j
        have ht := ((bindTags_eq_some _ _ _ _ _).mp (hv j)).1
        simp [ht]
    | tag t =>
      by_cases h : tags (xs 0) = some t
      · simp only [fromTagged, if_pos h, eval]
        constructor
        · rintro ⟨a, ha, _⟩
          refine ⟨fun _ => (t, a), ?_, rfl⟩
          intro j
          have hj : j = 0 := Fin.eq_zero j
          subst j
          exact (bindTags_eq_some _ _ _ _ _).mpr ⟨h, ha⟩
        · rintro ⟨as, hv, _⟩
          have ha := ((bindTags_eq_some _ _ _ _ _).mp (hv 0)).2
          exact ⟨(as 0).2, ha, ha⟩
      · simp only [fromTagged, if_neg h, eval, false_iff]
        rintro ⟨as, hv, hr⟩
        have ht := ((bindTags_eq_some _ _ _ _ _).mp (hv 0)).1
        exact h (ht.trans (congrArg some hr))
    | sameBase =>
      by_cases h : (tags (xs 0)).isSome ∧ (tags (xs 1)).isSome
      · simp only [fromTagged, if_pos h, eval]
        constructor
        · rintro ⟨a, ha, hb⟩
          obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h.1
          obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp h.2
          refine ⟨(fun j : Fin 2 => if j = 0 then (t, a) else (u, a)), ?_, rfl⟩
          intro j
          fin_cases j
          · exact (bindTags_eq_some _ _ _ _ _).mpr ⟨ht, ha⟩
          · exact (bindTags_eq_some _ _ _ _ _).mpr ⟨hu, hb⟩
        · rintro ⟨as, hv, hr⟩
          have ha := ((bindTags_eq_some _ _ _ _ _).mp (hv 0)).2
          have hb := ((bindTags_eq_some _ _ _ _ _).mp (hv 1)).2
          exact ⟨(as 0).2, ha, hb.trans (congrArg some hr.symm)⟩
      · simp only [fromTagged, if_neg h, eval, false_iff]
        rintro ⟨as, hv, _⟩
        have ht := ((bindTags_eq_some _ _ _ _ _).mp (hv 0)).1
        have hu := ((bindTags_eq_some _ _ _ _ _).mp (hv 1)).1
        exact h ⟨by simp [ht], by simp [hu]⟩
  | neg p ih => simpa only [fromTagged, eval] using not_congr (ih tags v)
  | conj p q ihp ihq =>
    simpa only [fromTagged, eval] using and_congr (ihp tags v) (ihq tags v)
  | atLeast i n p ih =>
    have hc (t : T) :
        Nat.card {a : A.Carrier //
          (fromTagged (Function.update tags i (some t)) p).eval A
            (Function.update v i (some a))} =
        Nat.card {a : A.Carrier // p.eval (tagged A T)
            (Function.update (bindTags tags v) i (some (t, a)))} := by
      apply Nat.card_congr
      exact Equiv.subtypeEquivRight fun a => by
        rw [ih, bindTags_update]
    simp only [fromTagged, eval_any]
    change _ ↔ n ≤ Nat.card {x : T × A.Carrier //
      p.eval (tagged A T) (Function.update (bindTags tags v) i (some x))}
    rw [card_subtype_prod, threshold_sum_iff]
    constructor
    · rintro ⟨f, hf, he⟩
      obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hf
      refine ⟨b, (Finset.mem_filter.mp (Finset.mem_toList.mp hb)).2, ?_⟩
      intro t
      have ht := (eval_all A v _).mp he _
        (List.mem_map.mpr ⟨t, Finset.mem_toList.mpr (Finset.mem_univ _), rfl⟩)
      simpa only [eval, hc] using ht
    · rintro ⟨b, hb, hbt⟩
      refine ⟨_, List.mem_map.mpr ⟨b, ?_, rfl⟩, ?_⟩
      · exact Finset.mem_toList.mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hb⟩)
      · apply (eval_all A v _).mpr
        intro f hf
        obtain ⟨t, _, rfl⟩ := List.mem_map.mp hf
        simpa only [eval, hc] using hbt t

theorem freeVars_fromTagged_subset (p : Formula (TaggedSignature R T) k)
    (tags : Fin k → Option T) : (fromTagged tags p).freeVars ⊆ p.freeVars := by
  classical
  induction p generalizing tags with
  | falsum => exact Finset.Subset.refl _
  | equal i j =>
    simp only [fromTagged]
    split <;> simp [freeVars]
  | @relation n r xs =>
    cases r with
    | base r =>
      simp only [fromTagged]
      split <;> simp [freeVars]
    | tag t =>
      simp only [fromTagged]
      split
      · simp [freeVars]
      · simp [freeVars]
    | sameBase =>
      simp only [fromTagged]
      split
      · intro i hi
        simp only [freeVars, Finset.mem_insert, Finset.mem_singleton] at hi
        rcases hi with rfl | rfl
        · exact Finset.mem_image.mpr ⟨0, Finset.mem_univ _, rfl⟩
        · exact Finset.mem_image.mpr ⟨1, Finset.mem_univ _, rfl⟩
      · simp [freeVars]
  | neg p ih => exact ih tags
  | conj p q ihp ihq => exact Finset.union_subset_union (ihp tags) (ihq tags)
  | atLeast i n p ih =>
    apply freeVars_any_subset
    intro a ha
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp ha
    apply freeVars_all_subset
    intro a ha
    obtain ⟨t, _, rfl⟩ := List.mem_map.mp ha
    exact Finset.erase_subset_erase i (ih _)

theorem closed_fromTagged (p : Formula (TaggedSignature R T) k)
    (hp : p.Closed) (tags : Fin k → Option T) : (fromTagged tags p).Closed := by
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro i hi
  have := freeVars_fromTagged_subset p tags hi
  change p.freeVars = ∅ at hp
  simp [hp] at this

end Formula

/-- Fixed finite tagged copies preserve the same counting-variable bound. -/
theorem equivalent_tagged {R : Signature} {T : Type} [Fintype T] {k : ℕ}
    (A B : Structure R) (h : Equivalent k A B) :
    Equivalent k (tagged A T) (tagged B T) := by
  intro p hp
  have ht := h (p.fromTagged (fun _ => none)) (p.closed_fromTagged hp _)
  simp only [Formula.eval_fromTagged] at ht
  exact ht

end ILGTower.Counting
