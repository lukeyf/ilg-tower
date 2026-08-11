import Mathlib.Order.Interval.Finset.Nat
import ILGTower.Graph.EvenHistoryWindows

/-!
# Simple paths are covered by genuine line histories

The shortest-path selector developed elsewhere starts with a line history and
recognises when its root support is a path.  This file proves the converse
existence statement.  Every simple root walk of length `r` determines an
actual vertex of the dependent carrier `L^r(G)` whose root support is exactly
the vertex support of the walk.

The proof does not assume the desired history.  It constructs, simultaneously,
one depth-`d` history for every consecutive length-`d` window of the given
path.  Consecutive windows give distinct histories (their root supports differ
at the first path vertex) and share their middle history.  They are therefore
adjacent in the genuine line graph and form the next dependent carrier.

No shortestness assumption is needed: simplicity of the walk is enough.  In
particular, the result applies to every geodesic.  A final corollary transports
the witness of length `2m` through the exact `evenHistoryEquiv` carrier.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.GeodesicHistoryCoverage

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.EvenHistoryWindows
open ILGTower.LineHistorySupport
open ILGTower.NestedCenterBlocks

universe u

local instance coverageVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance coverageAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Consecutive finite windows -/

/-- Vertices whose indices lie in the inclusive interval `[lo, hi]` of a
walk.  The definition is total; all uses in the construction carry the
relevant upper bound on the walk length. -/
private noncomputable def historyWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (lo hi : Nat) : Finset X :=
  (Finset.Icc lo hi).image p.getVert

@[simp]
private theorem mem_historyWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (lo hi : Nat) :
    v ∈ historyWindow p lo hi ↔
      ∃ i, lo ≤ i ∧ i ≤ hi ∧ p.getVert i = v := by
  simp [historyWindow, and_assoc]

/-- Two overlapping consecutive windows cover the next longer window. -/
private theorem historyWindow_union_succ
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (i d : Nat) :
    historyWindow p i (i + d) ∪
        historyWindow p (i + 1) (i + 1 + d) =
      historyWindow p i (i + (d + 1)) := by
  ext v
  simp only [Finset.mem_union, mem_historyWindow]
  constructor
  · rintro (⟨j, hij, hjd, hjv⟩ | ⟨j, hij, hjd, hjv⟩)
    · exact ⟨j, hij, by omega, hjv⟩
    · exact ⟨j, by omega, by omega, hjv⟩
  · rintro ⟨j, hij, hjd, hjv⟩
    by_cases hleft : j ≤ i + d
    · exact Or.inl ⟨j, hij, hleft, hjv⟩
    · exact Or.inr ⟨j, by omega, by omega, hjv⟩

/-- The full index interval of a walk is its finite vertex support. -/
private theorem historyWindow_zero_length
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) :
    historyWindow p 0 p.length = p.support.toFinset := by
  ext v
  constructor
  · intro hv
    rw [mem_historyWindow] at hv
    obtain ⟨i, _hi0, _hi, rfl⟩ := hv
    exact List.mem_toFinset.mpr (p.getVert_mem_support i)
  · intro hv
    have hvList : v ∈ p.support := List.mem_toFinset.mp hv
    let i := p.support.idxOf v
    have hiLt : i < p.support.length :=
      List.idxOf_lt_length_of_mem hvList
    have hi : i ≤ p.length := by
      rw [SimpleGraph.Walk.length_support] at hiLt
      omega
    rw [mem_historyWindow]
    exact ⟨i, Nat.zero_le _, hi, p.getVert_support_idxOf hvList⟩

/-! ## A simultaneous triangular history construction -/

/-- A coherent depth-`d` family over one root walk.  It contains a genuine
depth-`d` line history for every bounded consecutive window, together with
the exact root-support semantics and adjacency of consecutive histories. -/
private structure PathHistorySystem
    (G : FiniteSimpleGraph.{u}) {x y : G.Vertex}
    (p : G.graph.Walk x y) (d : Nat) where
  history :
    (i : Nat) → i + d ≤ p.length → LevelVertex G d
  support_eq :
    ∀ (i : Nat) (hi : i + d ≤ p.length),
      rootSupport G d (history i hi) = historyWindow p i (i + d)
  adjacent :
    ∀ (i : Nat) (hi : i + d + 1 ≤ p.length),
      (levelGraph G d).Adj
        (history i (by omega))
        (history (i + 1) (by omega))

/-- Every depth admits a simultaneous history system over a simple walk.
Only bounded windows are populated, so this remains meaningful when the
requested depth exceeds the walk length. -/
private theorem exists_pathHistorySystem
    (G : FiniteSimpleGraph.{u}) {x y : G.Vertex}
    (p : G.graph.Walk x y) (hp : p.IsPath) :
    ∀ d : Nat, Nonempty (PathHistorySystem G p d) := by
  intro d
  induction d with
  | zero =>
      refine ⟨{
        history := fun i _hi ↦ p.getVert i
        support_eq := ?_
        adjacent := ?_ }⟩
      · intro i hi
        ext v
        rw [mem_rootSupport_zero_iff, mem_historyWindow]
        constructor
        · intro hv
          exact ⟨i, le_rfl, by omega, hv.symm⟩
        · rintro ⟨j, hij, hji, hjv⟩
          have hjiEq : j = i := Nat.le_antisymm hji hij
          subst j
          exact hjv.symm
      · intro i hi
        change G.graph.Adj (p.getVert i) (p.getVert (i + 1))
        exact p.adj_getVert_succ (show i < p.length by omega)
  | succ d ih =>
      let S : PathHistorySystem G p d := Classical.choice ih
      let nextHistory :
          (i : Nat) → i + (d + 1) ≤ p.length →
            LevelVertex G (d + 1) :=
        fun i hi ↦
          ⟨s(S.history i (by omega),
              S.history (i + 1) (by omega)),
            (levelGraph G d).mem_edgeSet.mpr
              (S.adjacent i (by omega))⟩
      have nextSupport
          (i : Nat) (hi : i + (d + 1) ≤ p.length) :
          rootSupport G (d + 1) (nextHistory i hi) =
            historyWindow p i (i + (d + 1)) := by
        calc
          rootSupport G (d + 1) (nextHistory i hi) =
              rootSupport G d (S.history i (by omega)) ∪
                rootSupport G d (S.history (i + 1) (by omega)) := by
            apply rootSupport_succ_of_eq_mk
            rfl
          _ = historyWindow p i (i + d) ∪
                historyWindow p (i + 1) (i + 1 + d) := by
            rw [S.support_eq, S.support_eq]
          _ = historyWindow p i (i + (d + 1)) :=
            historyWindow_union_succ p i d
      refine ⟨{
        history := nextHistory
        support_eq := nextSupport
        adjacent := ?_ }⟩
      intro i hi
      have hleft : i + (d + 1) ≤ p.length := by omega
      have hright : (i + 1) + (d + 1) ≤ p.length := by omega
      have hne :
          nextHistory i hleft ≠ nextHistory (i + 1) hright := by
        intro heq
        have hSupportEq :=
          congrArg (rootSupport G (d + 1)) heq
        rw [nextSupport i hleft,
          nextSupport (i + 1) hright] at hSupportEq
        have hmemLeft :
            p.getVert i ∈ historyWindow p i (i + (d + 1)) := by
          rw [mem_historyWindow]
          exact ⟨i, le_rfl, by omega, rfl⟩
        have hmemRight := hmemLeft
        rw [hSupportEq] at hmemRight
        rw [mem_historyWindow] at hmemRight
        obtain ⟨j, hij, hjBound, hjv⟩ := hmemRight
        have hiBound : i ≤ p.length := by omega
        have hjLength : j ≤ p.length := by omega
        have hji : j = i :=
          hp.getVert_injOn
            (by simpa only [Set.mem_setOf_eq] using hjLength)
            (by simpa only [Set.mem_setOf_eq] using hiBound)
            hjv
        omega
      change (levelGraph G d).lineGraph.Adj
        (nextHistory i hleft) (nextHistory (i + 1) hright)
      apply SimpleGraph.lineGraph_adj_iff_exists.mpr
      refine ⟨hne, S.history (i + 1) (by omega), ?_, ?_⟩
      · simp only [nextHistory]
        exact Sym2.mem_mk_right _ _
      · simp only [nextHistory]
        exact Sym2.mem_mk_left _ _

/-! ## Coverage theorems -/

/-- **Simple-path history coverage.**  Every simple root walk of length `r`
is the exact root support of a vertex on the genuine dependent carrier
`L^r(G)`. -/
theorem exists_levelHistory_rootSupport_eq_walkSupport
    (G : FiniteSimpleGraph.{u}) (r : Nat) {x y : G.Vertex}
    (p : G.graph.Walk x y) (hp : p.IsPath)
    (hpLength : p.length = r) :
    ∃ h : LevelVertex G r,
      rootSupport G r h = p.support.toFinset := by
  let S : PathHistorySystem G p r :=
    Classical.choice (exists_pathHistorySystem G p hp r)
  have hBound : 0 + r ≤ p.length := by omega
  refine ⟨S.history 0 hBound, ?_⟩
  rw [S.support_eq]
  simpa only [Nat.zero_add, hpLength] using
    historyWindow_zero_length p

/-- Even-carrier form of simple-path coverage.  A length-`2m` path produces
an actual recursive even history, and `evenHistoryEquiv` sends that witness
back to the literal depth-`2m` history without changing its support. -/
theorem exists_evenHistory_evenRootSupport_eq_walkSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat) {x y : G.Vertex}
    (p : G.graph.Walk x y) (hp : p.IsPath)
    (hpLength : p.length = 2 * m) :
    ∃ h : EvenVertex G m,
      evenRootSupport G m h = p.support.toFinset := by
  obtain ⟨h, hh⟩ :=
    exists_levelHistory_rootSupport_eq_walkSupport
      G (2 * m) p hp hpLength
  refine ⟨(evenHistoryEquiv G m).symm h, ?_⟩
  unfold evenRootSupport
  simpa using hh

end ILGTower.GeodesicHistoryCoverage
