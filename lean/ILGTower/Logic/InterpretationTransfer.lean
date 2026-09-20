import ILGTower.Logic.Interpretation
import ILGTower.Logic.CountingRenaming

/-! Removing empty-domain side conditions from the published interpretation
transfer. Nonemptiness of the interpretation domain is expressed by closing
its defining formula with the same variable supply. -/

namespace ILGTower.Counting

namespace Formula

variable {R : Signature} {k : ℕ}

def existsClose (xs : List (Fin k)) (p : Formula R k) : Formula R k :=
  xs.foldr (fun i q => .atLeast i 1 q) p

theorem eval_existsOne (A : Structure R) (v : Fin k → Option A.Carrier)
    (i : Fin k) (p : Formula R k) :
    (Formula.atLeast i 1 p).eval A v ↔ ∃ a, p.eval A (Function.update v i (some a)) := by
  classical
  simp [eval, Nat.card_eq_fintype_card, Nat.succ_le_iff, Fintype.card_pos_iff]

theorem eval_existsClose (A : Structure R) (v : Fin k → Option A.Carrier)
    (xs : List (Fin k)) (p : Formula R k) :
    (existsClose xs p).eval A v ↔ ∃ w : Fin k → Option A.Carrier,
      (∀ i ∈ xs, (w i).isSome) ∧ (∀ i ∉ xs, w i = v i) ∧ p.eval A w := by
  induction xs generalizing v with
  | nil =>
    constructor
    · intro h; exact ⟨v, by simp, by simp, h⟩
    · rintro ⟨w, _, hw, hp⟩
      have he : w = v := funext fun i => hw i (by simp)
      simpa only [he, existsClose, List.foldr_nil] using hp
  | cons i xs ih =>
    change (Formula.atLeast i 1 (existsClose xs p)).eval A v ↔ _
    rw [eval_existsOne]
    constructor
    · rintro ⟨a, ha⟩
      obtain ⟨w, hsome, hout, hp⟩ := (ih _).mp ha
      refine ⟨w, ?_, ?_, hp⟩
      · intro j hj
        rcases List.mem_cons.mp hj with hji | hj
        · subst j
          by_cases hi : i ∈ xs
          · exact hsome i hi
          · rw [hout i hi]; simp
        · exact hsome j hj
      · intro j hj
        have hji : j ≠ i := fun h => hj (by simp [h])
        have hjxs : j ∉ xs := fun h => hj (List.mem_cons_of_mem i h)
        simpa [Function.update_of_ne hji] using hout j hjxs
    · rintro ⟨w, hsome, hout, hp⟩
      obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp (hsome i (by simp))
      refine ⟨a, (ih _).mpr ⟨w, ?_, ?_, hp⟩⟩
      · intro j hj; exact hsome j (List.mem_cons_of_mem i hj)
      · intro j hj
        by_cases hji : j = i
        · subst j; simpa using ha
        · simpa [Function.update_of_ne hji] using
            hout j (by simp [hji, hj])

theorem freeVars_existsClose (xs : List (Fin k)) (p : Formula R k) :
    (existsClose xs p).freeVars = p.freeVars \ xs.toFinset := by
  induction xs with
  | nil => simp [existsClose]
  | cons i xs ih =>
    change ((existsClose xs p).freeVars.erase i) = _
    rw [ih]
    ext j
    simp [and_left_comm]

theorem closed_existsClose_all (p : Formula R k) :
    (existsClose Finset.univ.toList p).Closed := by
  simp [Closed, freeVars_existsClose]

theorem eval_existsClose_all (A : Structure R) (p : Formula R k)
    (v : Fin k → Option A.Carrier) :
    (existsClose Finset.univ.toList p).eval A v ↔
      ∃ assignment : Fin k → A.Carrier, p.eval A (fun i => some (assignment i)) := by
  classical
  rw [eval_existsClose]
  constructor
  · rintro ⟨w, hw, _, hp⟩
    have hx : ∀ i, ∃ a, w i = some a := by
      intro i
      exact Option.isSome_iff_exists.mp (hw i (by simp))
    choose assignment ha using hx
    refine ⟨assignment, ?_⟩
    have he : w = fun i => some (assignment i) := funext ha
    simpa [he] using hp
  · rintro ⟨assignment, hp⟩
    exact ⟨(fun i => some (assignment i)), by simp, by simp, hp⟩

end Formula

namespace GraphInterpretation

noncomputable def domainSentence {R : Signature} {m : ℕ} (I : GraphInterpretation R m) :
    Formula R m := Formula.existsClose Finset.univ.toList I.domain.toFormula

theorem closed_domainSentence {R : Signature} {m : ℕ} (I : GraphInterpretation R m) :
    I.domainSentence.Closed := Formula.closed_existsClose_all _

theorem eval_domainSentence {R : Signature} {m : ℕ} (I : GraphInterpretation R m)
    (A : Structure R) :
    I.domainSentence.eval A (fun _ => none) ↔ Nonempty (I.Domain A) := by
  rw [domainSentence, Formula.eval_existsClose_all]
  simp only [QF.eval_toFormula, Domain, nonempty_subtype]

theorem domain_nonempty_iff {R : Signature} {m : ℕ} (I : GraphInterpretation R m)
    {A B : Structure R} (h : Equivalent m A B) :
    Nonempty (I.Domain A) ↔ Nonempty (I.Domain B) := by
  simpa only [eval_domainSentence] using h I.domainSentence I.closed_domainSentence

theorem Realizes.nonempty_iff {R : Signature} {m : ℕ}
    {I : GraphInterpretation R m} {A : Structure R} {G : FiniteSimpleGraph.{0}}
    (h : I.Realizes A G) : Nonempty (I.Domain A) ↔ Nonempty G.Vertex := by
  constructor
  · rintro ⟨a⟩; exact ⟨h.decode a⟩
  · rintro ⟨g⟩
    obtain ⟨a, _⟩ := h.surjective g
    exact ⟨a⟩

end GraphInterpretation

theorem graphEquivalent_of_isEmpty (q : ℕ) (G H : FiniteSimpleGraph.{0})
    [IsEmpty G.Vertex] [IsEmpty H.Vertex] : GraphEquivalent q G H := by
  intro p hp
  clear hp
  induction p with
  | falsum => rfl
  | equal i j => simp [Formula.eval]
  | relation r xs =>
    cases r
    simp [Formula.eval, graphStructure]
  | neg p ih => exact not_congr ih
  | conj p q ihp ihq => exact and_congr ihp ihq
  | atLeast i n p ih =>
    simp [Formula.eval, graphStructure]

/-- The published nonempty interpretation theorem suffices for every finite
source and target graph. Empty domains are handled by the defining formula. -/
theorem OttoInterpretationTransfer.all (hotto : OttoInterpretationTransfer)
    {R : Signature} [Finite (Sigma R)] {m q : ℕ} (hm : 1 ≤ m) (hq : 2 ≤ q)
    (I : GraphInterpretation R m) (A B : Structure R) (G H : FiniteSimpleGraph.{0})
    (hA : I.Realizes A G) (hB : I.Realizes B H) (h : Equivalent (m * q) A B) :
    GraphEquivalent q G H := by
  classical
  have hmq : m ≤ m * q := Nat.le_mul_of_pos_right m (by omega)
  have hne : Nonempty G.Vertex ↔ Nonempty H.Vertex :=
    hA.nonempty_iff.symm.trans ((I.domain_nonempty_iff (h.mono hmq)).trans hB.nonempty_iff)
  by_cases hG : Nonempty G.Vertex
  · have hH := hne.mp hG
    obtain ⟨a⟩ := hA.nonempty_iff.mpr hG
    obtain ⟨b⟩ := hB.nonempty_iff.mpr hH
    exact hotto R inferInstance m q hm hq I A B G H
      ⟨a.1 ⟨0, by omega⟩⟩ ⟨b.1 ⟨0, by omega⟩⟩ hG hH hA hB h
  · have hH : ¬ Nonempty H.Vertex := fun hh => hG (hne.mpr hh)
    letI : IsEmpty G.Vertex := not_nonempty_iff.mp hG
    letI : IsEmpty H.Vertex := not_nonempty_iff.mp hH
    exact graphEquivalent_of_isEmpty q G H

end ILGTower.Counting
