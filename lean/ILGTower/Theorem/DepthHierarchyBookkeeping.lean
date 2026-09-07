import ILGTower.Theorem.ConditionalReduction

/-!
# Checked bookkeeping for the strict line-depth hierarchy

The paper's strict-hierarchy argument has two logically separate parts.  Its
CFI/counting-logic construction supplies nonisomorphic survivors at every
finite depth, while tower rigidity rules out survival at all depths.  Between
those inputs lies an elementary but load-bearing plateau argument.

This module checks that argument without pretending to prove either external
input.  It first proves an abstract pullback-sequence plateau lemma, then
instantiates the pullback identity with the literal iterated line graph.  The
final theorem shows that line-closed finite-depth survivors plus all-depth
rigidity force a strict cumulative step at every depth.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower
namespace DepthHierarchyBookkeeping

universe u

variable {A : Type u}

/-- A relation sequence obtained by pulling each level back along one fixed
map.  For the line tower, `step` is the line-graph operation. -/
def PullbackSequence
    (step : A → A) (E : Nat → A → A → Prop) : Prop :=
  ∀ r x y, E (r + 1) x y ↔ E r (step x) (step y)

/-- A domain is closed under the map that generates the pullback sequence. -/
def ClosedUnder (step : A → A) (D : A → Prop) : Prop :=
  ∀ x, D x → D (step x)

/-- Equality of two levels after restricting both arguments to `D`. -/
def RelationEqualOn
    (D : A → Prop) (E : Nat → A → A → Prop)
    (r s : Nat) : Prop :=
  ∀ x y, D x → D y → (E r x y ↔ E s x y)

/-- Exact-depth equivalence descends by one step on the restricted domain. -/
def DescendingOn
    (D : A → Prop) (E : Nat → A → A → Prop) : Prop :=
  ∀ r x y, D x → D y → E (r + 1) x y → E r x y

theorem relationEqualOn_refl
    (D : A → Prop) (E : Nat → A → A → Prop) (r : Nat) :
    RelationEqualOn D E r r := by
  intro x y _hx _hy
  rfl

theorem relationEqualOn_trans
    {D : A → Prop} {E : Nat → A → A → Prop} {r s t : Nat}
    (hrs : RelationEqualOn D E r s)
    (hst : RelationEqualOn D E s t) :
    RelationEqualOn D E r t := by
  intro x y hx hy
  exact (hrs x y hx hy).trans (hst x y hx hy)

/-- Pulling a level equality back once produces the equality at the next two
levels.  Domain closure is the only side condition. -/
theorem relationEqualOn_succ_of_pullback
    {step : A → A} {D : A → Prop} {E : Nat → A → A → Prop}
    (hPullback : PullbackSequence step E)
    (hClosed : ClosedUnder step D) {r : Nat}
    (hEq : RelationEqualOn D E r (r + 1)) :
    RelationEqualOn D E (r + 1) (r + 2) := by
  intro x y hx hy
  calc
    E (r + 1) x y ↔ E r (step x) (step y) :=
      hPullback r x y
    _ ↔ E (r + 1) (step x) (step y) :=
      hEq (step x) (step y) (hClosed x hx) (hClosed y hy)
    _ ↔ E (r + 2) x y := by
      simpa only [Nat.add_assoc, Nat.reduceAdd] using
        (hPullback (r + 1) x y).symm

/-- **Plateau lemma.**  In a pullback relation sequence on a line-closed
domain, equality of two consecutive levels forces equality with every later
level. -/
theorem plateau
    {step : A → A} {D : A → Prop} {E : Nat → A → A → Prop}
    (hPullback : PullbackSequence step E)
    (hClosed : ClosedUnder step D) {r : Nat}
    (hEq : RelationEqualOn D E r (r + 1)) :
    ∀ t, r ≤ t → RelationEqualOn D E r t := by
  have hAdjacent : ∀ k,
      RelationEqualOn D E (r + k) (r + k + 1) := by
    intro k
    induction k with
    | zero => simpa only [Nat.add_zero] using hEq
    | succ k ih =>
        simpa only [Nat.add_succ] using
          relationEqualOn_succ_of_pullback hPullback hClosed ih
  intro t hrt
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hrt
  clear hrt
  induction k with
  | zero => exact relationEqualOn_refl D E r
  | succ k ih =>
      simpa only [Nat.add_succ] using
        relationEqualOn_trans ih (hAdjacent k)

/-- Repeated one-step descent carries a level-`r` relation to every earlier
level `s ≤ r`. -/
theorem lower_of_descendingOn
    {D : A → Prop} {E : Nat → A → A → Prop}
    (hDescending : DescendingOn D E)
    {s r : Nat} (hsr : s ≤ r) {x y : A}
    (hx : D x) (hy : D y) (hr : E r x y) :
    E s x y := by
  induction r with
  | zero =>
      have hs : s = 0 := by omega
      simpa only [hs] using hr
  | succ r ih =>
      by_cases hs : s = r + 1
      · simpa only [hs] using hr
      · apply ih (by omega)
        exact hDescending r x y hx hy hr

/-- Abstract strictness engine.  Finite-depth nonisomorphic survivors and
all-depth rigidity force a strict relation drop at every step; one-step
descent then makes that witness agree at every earlier level as well. -/
theorem exists_cumulative_strict_step
    {step : A → A} {D : A → Prop} {E : Nat → A → A → Prop}
    {Iso : A → A → Prop}
    (hPullback : PullbackSequence step E)
    (hClosed : ClosedUnder step D)
    (hDescending : DescendingOn D E)
    (hRigid : ∀ x y, D x → D y → (∀ r, E r x y) → Iso x y)
    (hSurvivor : ∀ r, ∃ x y,
      D x ∧ D y ∧ ¬ Iso x y ∧ E r x y) :
    ∀ r, ∃ x y,
      D x ∧ D y ∧
        (∀ s, s ≤ r → E s x y) ∧ ¬ E (r + 1) x y := by
  classical
  intro r
  have hStrict : ∃ x y,
      D x ∧ D y ∧ E r x y ∧ ¬ E (r + 1) x y := by
    by_contra hNone
    have hEq : RelationEqualOn D E r (r + 1) := by
      intro x y hx hy
      constructor
      · intro hr
        by_contra hNext
        exact hNone ⟨x, y, hx, hy, hr, hNext⟩
      · exact hDescending r x y hx hy
    obtain ⟨x, y, hx, hy, hNotIso, hr⟩ := hSurvivor r
    have hAll : ∀ t, E t x y := by
      intro t
      rcases le_total t r with htr | hrt
      · exact lower_of_descendingOn hDescending htr hx hy hr
      · exact (plateau hPullback hClosed hEq t hrt x y hx hy).mp hr
    exact hNotIso (hRigid x y hx hy hAll)
  obtain ⟨x, y, hx, hy, hr, hNotNext⟩ := hStrict
  exact ⟨x, y, hx, hy,
    fun s hsr ↦ lower_of_descendingOn hDescending hsr hx hy hr,
    hNotNext⟩

/-! ## Literal line-tower specialization -/

/-- Exact line depth is the pullback of the preceding exact-depth relation
along the packaged line-graph operation. -/
theorem levelThreeWLEquivalent_pullbackSequence :
    PullbackSequence
      FiniteSimpleGraph.lineGraph
      (fun r G H ↦ LevelThreeWLEquivalent r G H) := by
  intro r G H
  simpa only [FiniteSimpleGraph.iteratedLineGraph_succ,
    FiniteSimpleGraph.iteratedLineGraph_zero, Nat.add_comm] using
    (levelThreeWLEquivalent_iteratedLineGraph G H 1 r).symm

/-- Paper-facing strictness bookkeeping on any line-closed graph class.  The
two still-substantive inputs are visible: `hRigid` is tower rigidity on the
class, and `hSurvivor` is the hard-prefix construction. -/
theorem cumulativeThreeWLEquivalent_strict_on_lineClosed
    (D : FiniteSimpleGraph.{u} → Prop)
    (hClosed : ∀ G, D G → D G.lineGraph)
    (hDescending : ∀ r G H, D G → D H →
      LevelThreeWLEquivalent (r + 1) G H →
        LevelThreeWLEquivalent r G H)
    (hRigid : ∀ G H, D G → D H →
      AllDepthThreeWLEquivalent G H → G.Isomorphic H)
    (hSurvivor : ∀ r, ∃ G H,
      D G ∧ D H ∧ ¬ G.Isomorphic H ∧
        LevelThreeWLEquivalent r G H) :
    ∀ r, ∃ G H,
      D G ∧ D H ∧
        CumulativeThreeWLEquivalent r G H ∧
          ¬ CumulativeThreeWLEquivalent (r + 1) G H := by
  intro r
  obtain ⟨G, H, hG, hH, hEarlier, hNext⟩ :=
    exists_cumulative_strict_step
      levelThreeWLEquivalent_pullbackSequence hClosed hDescending
      hRigid hSurvivor r
  refine ⟨G, H, hG, hH, ?_, ?_⟩
  · exact hEarlier
  · intro hCumulative
    exact hNext (hCumulative (r + 1) (Nat.le_refl _))

end DepthHierarchyBookkeeping
end ILGTower
