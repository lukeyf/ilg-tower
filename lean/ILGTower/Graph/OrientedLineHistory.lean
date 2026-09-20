import ILGTower.Graph.LineHistorySupport
import ILGTower.Graph.HistorySyntax

/-!
# Fully oriented histories of iterated line vertices

A line vertex is an unordered pair of distinct parent vertices.  A fully
oriented history orders that pair and independently orders every parent
occurrence recursively.  Repeated occurrences are separate choices.

The types below lie over the actual vertices of the iterated line graph.
Every vertex at depth `r` has the same number of fully oriented histories,
given by `a 0 = 1` and `a (r + 1) = 2 * (a r)^2`.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.OrientedLineHistory

open scoped BigOperators
open ILGTower.Algebra.IteratedForwardIncidence

universe u

/-- The two ordered presentations of a line vertex. -/
def Orientation (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) : Type u :=
  {p : LevelVertex G r × LevelVertex G r // s(p.1, p.2) = h.1}

instance orientationFintype (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) : Fintype (Orientation G r h) := by
  classical
  unfold Orientation
  infer_instance

/-- The two orientations are distinct because simple-graph edges have no loops. -/
theorem card_orientation (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G (r + 1)) : Fintype.card (Orientation G r h) = 2 := by
  classical
  obtain ⟨⟨a, b⟩, hp⟩ := Sym2.mk_surjective h.1
  have hp' : s(a, b) = h.1 := hp
  have hab : a ≠ b := by
    have hadj : (levelGraph G r).Adj a b := by
      rw [← SimpleGraph.mem_edgeSet, hp']
      exact h.2
    exact hadj.ne
  change Fintype.card {p : LevelVertex G r × LevelVertex G r //
    s(p.1, p.2) = h.1} = 2
  rw [Fintype.card_subtype]
  have hfilter :
      (Finset.univ.filter fun p : LevelVertex G r × LevelVertex G r ↦
        s(p.1, p.2) = h.1) = {(a, b), (b, a)} := by
    ext p
    rw [← hp']
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Sym2.eq_iff, Finset.mem_insert, Finset.mem_singleton, Prod.ext_iff]
  rw [hfilter, Finset.card_insert_of_notMem]
  · simp
  · simp [hab]

/-- Recursive orientation choices above a particular iterated line vertex. -/
def Fiber (G : FiniteSimpleGraph.{u}) :
    (r : Nat) → LevelVertex G r → Type u
  | 0, _ => PUnit
  | r + 1, h =>
      (p : Orientation G r h) ×
        (Fiber G r p.1.1 × Fiber G r p.1.2)

instance fiberFintype (G : FiniteSimpleGraph.{u}) :
    (r : Nat) → (h : LevelVertex G r) → Fintype (Fiber G r h)
  | 0, _ => inferInstanceAs (Fintype PUnit)
  | r + 1, h => by
      letI (x : LevelVertex G r) : Fintype (Fiber G r x) := fiberFintype G r x
      unfold Fiber
      infer_instance

/-- Number of independent orientation choices at a fixed depth. -/
def multiplicity : Nat → Nat
  | 0 => 1
  | r + 1 => 2 * multiplicity r ^ 2

theorem multiplicity_pos (r : Nat) : 0 < multiplicity r := by
  induction r with
  | zero => decide
  | succ r ih => simp only [multiplicity]; positivity

theorem multiplicity_eq_pow (r : Nat) :
    multiplicity r = 2 ^ (2 ^ r - 1) := by
  induction r with
  | zero => simp [multiplicity]
  | succ r ih =>
      rw [multiplicity, ih, ← pow_mul, ← pow_succ']
      congr 1
      have hpos : 0 < 2 ^ r := by positivity
      rw [pow_succ]
      omega

/-- Every actual depth-`r` vertex has the same number of oriented histories. -/
theorem card_fiber (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (h : LevelVertex G r),
      Fintype.card (Fiber G r h) = multiplicity r := by
  intro r
  induction r with
  | zero => intro h; simp [Fiber, multiplicity]
  | succ r ih =>
      intro h
      change Fintype.card ((p : Orientation G r h) ×
        (Fiber G r p.1.1 × Fiber G r p.1.2)) = _
      simp only [Fintype.card_sigma, Fintype.card_prod, ih]
      simp [card_orientation, multiplicity, pow_two]

/-- A history consists of its underlying line vertex and all orientation choices. -/
abbrev History (G : FiniteSimpleGraph.{u}) (r : Nat) :=
  (h : LevelVertex G r) × Fiber G r h

/-- Forget every orientation choice. -/
def forget (G : FiniteSimpleGraph.{u}) (r : Nat) :
    History G r → LevelVertex G r := Sigma.fst

theorem fiber_nonempty (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) : Nonempty (Fiber G r h) := by
  apply Fintype.card_pos_iff.mp
  rw [card_fiber]
  exact multiplicity_pos r

theorem forget_surjective (G : FiniteSimpleGraph.{u}) (r : Nat) :
    Function.Surjective (forget G r) := by
  intro h
  obtain ⟨c⟩ := fiber_nonempty G r h
  exact ⟨⟨h, c⟩, rfl⟩

/-- The literal preimage of the forgetting map is its dependent history fiber. -/
def forgetFiberEquiv (G : FiniteSimpleGraph.{u}) (r : Nat) (h : LevelVertex G r) :
    {c : History G r // forget G r c = h} ≃ Fiber G r h where
  toFun c := c.2 ▸ c.1.2
  invFun c := ⟨⟨h, c⟩, rfl⟩
  left_inv := by
    rintro ⟨⟨h', c⟩, he⟩
    change h' = h at he
    cases he
    rfl
  right_inv _ := rfl

/-- Forgetting orientation is a uniform finite-to-one map. -/
theorem card_forgetFiber (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) :
    Nat.card {c : History G r // forget G r c = h} = multiplicity r := by
  rw [Nat.card_congr (forgetFiberEquiv G r h), Nat.card_eq_fintype_card, card_fiber]

/-- Total history counts differ from line-vertex counts by a depth-only factor. -/
theorem card_history (G : FiniteSimpleGraph.{u}) (r : Nat) :
    Fintype.card (History G r) =
      Fintype.card (LevelVertex G r) * multiplicity r := by
  simp [History, Fintype.card_sigma, card_fiber]

/-- The ordered root-vertex occurrences in a fully oriented history. -/
def leafTree (G : FiniteSimpleGraph.{u}) :
    (r : Nat) → (h : LevelVertex G r) → Fiber G r h →
      HistorySyntax.Tree G.Vertex r
  | 0, h, _ => h
  | r + 1, _, c =>
      (leafTree G r c.1.1.1 c.2.1, leafTree G r c.1.1.2 c.2.2)

/-- Syntax equality forgets exactly the orientation choices. -/
theorem equal_leafTree_iff (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (a b : LevelVertex G r) (ca : Fiber G r a) (cb : Fiber G r b),
      HistorySyntax.Equal r (leafTree G r a ca) (leafTree G r b cb) ↔ a = b := by
  intro r
  induction r with
  | zero => intros; rfl
  | succ r ih =>
      intro a b ca cb
      simp only [leafTree, HistorySyntax.Equal, ih]
      rw [← Sym2.eq_iff, ca.1.2, cb.1.2]
      exact Subtype.val_inj

/-- Syntax adjacency agrees with adjacency in the actual iterated line graph. -/
theorem adjacent_leafTree_iff (G : FiniteSimpleGraph.{u}) (r : Nat)
    (a b : LevelVertex G r) (ca : Fiber G r a) (cb : Fiber G r b) :
    HistorySyntax.Adjacent G.graph r (leafTree G r a ca) (leafTree G r b cb) ↔
      (levelGraph G r).Adj a b := by
  cases r with
  | zero => rfl
  | succ r =>
      change (¬ HistorySyntax.Equal (r + 1) (leafTree G (r + 1) a ca)
          (leafTree G (r + 1) b cb) ∧ _) ↔ _
      rw [equal_leafTree_iff]
      simp only [leafTree, equal_leafTree_iff]
      change _ ↔ (levelGraph G r).lineGraph.Adj a b
      rw [SimpleGraph.lineGraph_adj_iff_exists]
      simp only [← ca.1.2, ← cb.1.2, Sym2.mem_iff]
      aesop

/-- Every oriented history obeys all adjacency requirements in its ancestry. -/
theorem valid_leafTree (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (h : LevelVertex G r) (c : Fiber G r h),
      HistorySyntax.Valid G.graph r (leafTree G r h c) := by
  intro r
  induction r with
  | zero => intros; trivial
  | succ r ih =>
      intro h c
      refine ⟨ih c.1.1.1 c.2.1, ih c.1.1.2 c.2.2, ?_⟩
      simp only [leafTree]
      rw [adjacent_leafTree_iff, ← SimpleGraph.mem_edgeSet, c.1.2]
      exact h.2

/-- The syntactic leaf support is exactly the graph-theoretic root support. -/
theorem support_leafTree (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (h : LevelVertex G r) (c : Fiber G r h),
      @HistorySyntax.support G.Vertex (Classical.decEq _) r (leafTree G r h c) =
        LineHistorySupport.rootSupport G r h := by
  classical
  intro r
  induction r with
  | zero =>
      intro h c
      ext x
      change x ∈ ({(show G.Vertex from h)} : Finset G.Vertex) ↔
        x ∈ LineHistorySupport.rootSupport G 0 h
      exact Finset.mem_singleton.trans (LineHistorySupport.mem_rootSupport_zero_iff G h x).symm
  | succ r ih =>
      intro h c
      simp only [leafTree, HistorySyntax.support, ih]
      exact (LineHistorySupport.rootSupport_succ_of_eq_mk
        G r h c.1.1.1 c.1.1.2 c.1.2.symm).symm

/-- A fully oriented ancestry still uses at most `r + 1` distinct root vertices. -/
theorem card_support_leafTree_le (G : FiniteSimpleGraph.{u}) (r : Nat)
    (h : LevelVertex G r) (c : Fiber G r h) :
    (@HistorySyntax.support G.Vertex (Classical.decEq _) r (leafTree G r h c)).card ≤
      r + 1 := by
  rw [support_leafTree]
  exact LineHistorySupport.card_rootSupport_le_succ G r h

/-- A fully oriented history determines its ordered tree without losing choices. -/
theorem leafTree_injective (G : FiniteSimpleGraph.{u}) :
    ∀ r, Function.Injective (fun h : History G r ↦ leafTree G r h.1 h.2) := by
  intro r
  induction r with
  | zero =>
      rintro ⟨a, ca⟩ ⟨b, cb⟩ hab
      change a = b at hab
      subst b
      congr
  | succ r ih =>
      rintro ⟨⟨ea, hea⟩, ⟨⟨⟨a₁, a₂⟩, ha⟩, ca₁, ca₂⟩⟩
        ⟨⟨eb, heb⟩, ⟨⟨⟨b₁, b₂⟩, hb⟩, cb₁, cb₂⟩⟩ hab
      have hleft : (⟨a₁, ca₁⟩ : History G r) = ⟨b₁, cb₁⟩ :=
        ih (congrArg Prod.fst hab)
      have hright : (⟨a₂, ca₂⟩ : History G r) = ⟨b₂, cb₂⟩ :=
        ih (congrArg Prod.snd hab)
      cases hleft
      cases hright
      cases ha.symm.trans hb
      rfl

/-- Every syntactically valid ancestry is an orientation of an actual line vertex. -/
theorem exists_leafTree_of_valid (G : FiniteSimpleGraph.{u}) :
    ∀ (r : Nat) (t : HistorySyntax.Tree G.Vertex r),
      HistorySyntax.Valid G.graph r t →
      ∃ (h : LevelVertex G r) (c : Fiber G r h), leafTree G r h c = t := by
  intro r
  induction r with
  | zero => intro t _; exact ⟨t, PUnit.unit, rfl⟩
  | succ r ih =>
      rintro ⟨t₁, t₂⟩ ⟨hv₁, hv₂, hadj⟩
      obtain ⟨h₁, c₁, hc₁⟩ := ih t₁ hv₁
      obtain ⟨h₂, c₂, hc₂⟩ := ih t₂ hv₂
      have he : (levelGraph G r).Adj h₁ h₂ := by
        apply (adjacent_leafTree_iff G r h₁ h₂ c₁ c₂).mp
        simpa only [hc₁, hc₂] using hadj
      let h : LevelVertex G (r + 1) :=
        ⟨s(h₁, h₂), by simpa only [SimpleGraph.mem_edgeSet] using he⟩
      refine ⟨h, ⟨⟨(h₁, h₂), rfl⟩, c₁, c₂⟩, ?_⟩
      exact Prod.ext hc₁ hc₂

/-- Exact identification of oriented histories with the valid finite syntax. -/
def historyEquivValidTree (G : FiniteSimpleGraph.{u}) (r : Nat) :
    History G r ≃ {t : HistorySyntax.Tree G.Vertex r // HistorySyntax.Valid G.graph r t} :=
  Equiv.ofBijective
    (fun h ↦ ⟨leafTree G r h.1 h.2, valid_leafTree G r h.1 h.2⟩)
    ⟨fun _ _ h ↦ leafTree_injective G r (congrArg Subtype.val h), by
      rintro ⟨t, ht⟩
      obtain ⟨h, c, hc⟩ := exists_leafTree_of_valid G r t ht
      exact ⟨⟨h, c⟩, Subtype.ext hc⟩⟩

end ILGTower.OrientedLineHistory
