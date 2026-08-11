import ILGTower.Graph.SaturatedWindowAlignment
import ILGTower.WL.OddShortestPathSelector

/-!
# The two even-depth windows below a saturated odd history

An odd history at literal line depth `2m+1` is an unordered pair of two
literal depth-`2m` histories.  This file exposes a canonical orientation of
that pair and proves that its two root supports cover the odd root support.

When the odd history is saturated, the two parent supports are exactly the
two consecutive `2m+1`-vertex windows of a shortest root path of length
`2m+1`, up to swapping the canonical orientation of the unordered pair.
The statement includes `m = 0`: in that case the parents are the two root
vertices of an actual edge and the windows are the endpoint singletons.

No coherent-algebra, endpoint-row, or transport statement is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddHistoryWindows

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.LineHistorySupport
open ILGTower.OddShortestPathSelector
open ILGTower.SaturatedWindowAlignment

universe u

local instance oddWindowVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance oddWindowAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## The two literal parents -/

/-- The first parent selected by the canonical orientation of the unordered
literal depth-`2m+1` line vertex. -/
noncomputable def oddFirstParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    LevelVertex G (2 * m) :=
  (oddHistoryEquiv G m h).1.out.1

/-- The second parent selected by the canonical orientation of the unordered
literal depth-`2m+1` line vertex. -/
noncomputable def oddSecondParent
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    LevelVertex G (2 * m) :=
  (oddHistoryEquiv G m h).1.out.2

/-- Root support of the canonically first literal parent. -/
noncomputable def oddFirstParentSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    Finset G.Vertex :=
  rootSupport G (2 * m) (oddFirstParent G m h)

/-- Root support of the canonically second literal parent. -/
noncomputable def oddSecondParentSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    Finset G.Vertex :=
  rootSupport G (2 * m) (oddSecondParent G m h)

/-- The two displayed parents are the actual unordered parent pair of the
literal odd history. -/
theorem oddHistoryEquiv_eq_mk_parents
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    (oddHistoryEquiv G m h).1 =
      s(oddFirstParent G m h, oddSecondParent G m h) := by
  exact (oddHistoryEquiv G m h).1.out_eq.symm

/-- The two displayed parents are adjacent in the literal depth-`2m` graph.
In particular, they are distinct even when `m = 0`. -/
theorem oddParents_adj
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    (levelGraph G (2 * m)).Adj
      (oddFirstParent G m h) (oddSecondParent G m h) := by
  simpa only [oddFirstParent, oddSecondParent] using
    out_parents_adj G (2 * m) (oddHistoryEquiv G m h)

/-- The odd root support is the union of its two literal parent supports. -/
theorem oddRootSupport_eq_parentSupport_union
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m) :
    oddRootSupport G m h =
      oddFirstParentSupport G m h ∪ oddSecondParentSupport G m h := by
  simpa only [oddRootSupport, oddFirstParentSupport, oddSecondParentSupport,
    oddFirstParent, oddSecondParent] using
      rootSupport_succ_eq_union_out G (2 * m) (oddHistoryEquiv G m h)

/-! ## A one-gap shortest-path interval lemma -/

/-- A connected `r+1`-vertex subset of a shortest path of length `r+1` is
one of its two consecutive width-`r` windows.  This is the one-gap analogue
of `exists_pathWindow_of_connected_subset_of_card`. -/
private theorem exists_sidePathWindow_of_connected_subset_of_card
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 1)
    (T : Finset X)
    (hSubset : T ⊆ p.support.toFinset)
    (hCard : T.card = r + 1)
    (hConnected : (K.induce (T : Set X)).Connected) :
    ∃ start, start ≤ 1 ∧ T = pathWindow p start (start + r) := by
  let D : Finset Nat := T.image (K.dist x)
  have hTNonempty : T.Nonempty := Finset.card_pos.mp (by omega)
  have hDNonempty : D.Nonempty := hTNonempty.image _
  let first : Nat := D.min' hDNonempty
  let last : Nat := D.max' hDNonempty
  have hFirstMem : first ∈ D := D.min'_mem hDNonempty
  have hLastMem : last ∈ D := D.max'_mem hDNonempty
  have hFirstLeLast : first ≤ last :=
    D.min'_le last hLastMem
  have hDInterval : D = Finset.Icc first last := by
    ext k
    constructor
    · intro hk
      exact Finset.mem_Icc.mpr
        ⟨D.min'_le k hk, D.le_max' k hk⟩
    · intro hk
      obtain ⟨vFirst, hvFirstT, hvFirst⟩ :=
        Finset.mem_image.mp hFirstMem
      obtain ⟨vLast, hvLastT, hvLast⟩ :=
        Finset.mem_image.mp hLastMem
      have hkBounds := Finset.mem_Icc.mp hk
      obtain ⟨v, hvT, hdv⟩ :=
        exists_mem_dist_eq_of_connected_between x T hConnected
          hvFirstT hvLastT k
          (by simpa only [hvFirst] using hkBounds.1)
          (by simpa only [hvLast] using hkBounds.2)
      exact Finset.mem_image.mpr ⟨v, hvT, hdv⟩
  have hDistInj : Set.InjOn (K.dist x) (T : Set X) :=
    (dist_start_injOn_support_of_length_eq_dist p hpLength).mono
      (by
        intro v hv
        exact hSubset hv)
  have hDCard : D.card = T.card := by
    exact Finset.card_image_of_injOn hDistInj
  have hLastLeDepth : last ≤ r + 1 := by
    obtain ⟨v, hvT, hvLast⟩ := Finset.mem_image.mp hLastMem
    have hvSupport : v ∈ p.support.toFinset := hSubset hvT
    have hdistLe : K.dist x v ≤ p.length := by
      let i := p.support.idxOf v
      have hvList : v ∈ p.support := List.mem_toFinset.mp hvSupport
      have hiLt : i < p.support.length :=
        List.idxOf_lt_length_of_mem hvList
      have hi : i ≤ p.length := by
        rw [SimpleGraph.Walk.length_support] at hiLt
        omega
      have hdi : K.dist x v = i := by
        rw [← p.getVert_support_idxOf hvList]
        exact dist_start_getVert_of_length_eq_dist p hpLength hi
      omega
    omega
  have hIntervalCard : (Finset.Icc first last).card = r + 1 := by
    rw [← hDInterval, hDCard, hCard]
  have hFirstLeOne : first ≤ 1 := by
    rw [Nat.card_Icc] at hIntervalCard
    omega
  have hLast : last = first + r := by
    rw [Nat.card_Icc] at hIntervalCard
    omega
  refine ⟨first, hFirstLeOne, Finset.Subset.antisymm ?_ ?_⟩
  · intro v hvT
    have hvSupport : v ∈ p.support.toFinset := hSubset hvT
    have hvD : K.dist x v ∈ D :=
      Finset.mem_image.mpr ⟨v, hvT, rfl⟩
    have hvBounds : first ≤ K.dist x v ∧ K.dist x v ≤ last := by
      rw [hDInterval] at hvD
      exact Finset.mem_Icc.mp hvD
    rw [mem_pathWindow]
    exact ⟨K.dist x v, hvBounds.1,
      by simpa only [hLast] using hvBounds.2,
      getVert_dist_eq_of_mem_support_of_length_eq_dist
        p hpLength hvSupport⟩
  · intro v hvWindow
    rw [mem_pathWindow] at hvWindow
    obtain ⟨i, hiFirst, hiLast, rfl⟩ := hvWindow
    have hiDepth : i ≤ p.length := by
      rw [hpDepth]
      omega
    have hiD : i ∈ D := by
      rw [hDInterval, Finset.mem_Icc, hLast]
      exact ⟨hiFirst, hiLast⟩
    obtain ⟨w, hwT, hdw⟩ := Finset.mem_image.mp hiD
    have hwSupport : w ∈ p.support.toFinset := hSubset hwT
    have hgetSupport : p.getVert i ∈ p.support.toFinset :=
      List.mem_toFinset.mpr (p.getVert_mem_support i)
    have heq : p.getVert i = w :=
      (dist_start_injOn_support_of_length_eq_dist p hpLength)
        hgetSupport hwSupport (by
          rw [dist_start_getVert_of_length_eq_dist p hpLength hiDepth,
            hdw])
    rw [heq]
    exact hwT

/-! ## Saturated odd histories have the two side windows -/

/-- **Saturated odd-window alignment.**  The literal parents of a saturated
odd history are the two consecutive depth-`2m` root-support windows of one
shortest path, up to the canonical orientation of the unordered parent
pair.  The proof has no positivity hypothesis on `m`. -/
theorem exists_shortestPath_parent_window_alignment_of_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h : OddVertex G m)
    (hSat : IsOddSaturated G m h) :
    ∃ x y : G.Vertex, ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 * m + 1 ∧
        G.graph.dist x y = 2 * m + 1 ∧
          p.support.toFinset = oddRootSupport G m h ∧
          ((oddFirstParentSupport G m h = pathWindow p 0 (2 * m) ∧
              oddSecondParentSupport G m h =
                pathWindow p 1 (2 * m + 1)) ∨
            (oddFirstParentSupport G m h =
                pathWindow p 1 (2 * m + 1) ∧
              oddSecondParentSupport G m h = pathWindow p 0 (2 * m))) := by
  obtain ⟨x, y, p, hpPath, hpDepth, hDist, hpSupport⟩ := hSat
  let A : Finset G.Vertex := oddFirstParentSupport G m h
  let B : Finset G.Vertex := oddSecondParentSupport G m h
  have hpShortest : p.length = G.graph.dist x y :=
    hpDepth.trans hDist.symm
  have hUnion : p.support.toFinset = A ∪ B := by
    simpa only [A, B] using
      hpSupport.trans (oddRootSupport_eq_parentSupport_union G m h)
  have hUnionCard : (A ∪ B).card = 2 * m + 2 := by
    rw [← hUnion, List.toFinset_card_of_nodup hpPath.support_nodup,
      SimpleGraph.Walk.length_support, hpDepth]
  have hACardBound : A.card ≤ 2 * m + 1 := by
    simpa only [A, oddFirstParentSupport] using
      card_rootSupport_le_succ G (2 * m) (oddFirstParent G m h)
  have hBCardBound : B.card ≤ 2 * m + 1 := by
    simpa only [B, oddSecondParentSupport] using
      card_rootSupport_le_succ G (2 * m) (oddSecondParent G m h)
  have hABDiff : (A \ B).card ≤ 1 := by
    simpa only [A, B, oddFirstParentSupport, oddSecondParentSupport] using
      card_rootSupport_sdiff_le_one_of_adj G (2 * m)
        (oddFirstParent G m h) (oddSecondParent G m h)
        (oddParents_adj G m h)
  have hBADiff : (B \ A).card ≤ 1 := by
    simpa only [A, B, oddFirstParentSupport, oddSecondParentSupport] using
      card_rootSupport_sdiff_le_one_of_adj G (2 * m)
        (oddSecondParent G m h) (oddFirstParent G m h)
        (oddParents_adj G m h).symm
  have hUnionCardA : (A ∪ B).card = (A \ B).card + B.card :=
    (Finset.card_sdiff_add_card A B).symm
  have hUnionCardB : (A ∪ B).card = (B \ A).card + A.card := by
    rw [Finset.union_comm]
    exact (Finset.card_sdiff_add_card B A).symm
  have hCards : A.card = 2 * m + 1 ∧ B.card = 2 * m + 1 := by
    constructor <;> omega
  have hASubset : A ⊆ p.support.toFinset := by
    intro v hv
    rw [hUnion]
    exact Finset.mem_union_left _ hv
  have hBSubset : B ⊆ p.support.toFinset := by
    intro v hv
    rw [hUnion]
    exact Finset.mem_union_right _ hv
  have hAConnected :
      (G.graph.induce (A : Set G.Vertex)).Connected := by
    simpa only [A, oddFirstParentSupport] using
      rootSupport_induce_connected G (2 * m) (oddFirstParent G m h)
  have hBConnected :
      (G.graph.induce (B : Set G.Vertex)).Connected := by
    simpa only [B, oddSecondParentSupport] using
      rootSupport_induce_connected G (2 * m) (oddSecondParent G m h)
  obtain ⟨a, haOne, hAWindow⟩ :=
    exists_sidePathWindow_of_connected_subset_of_card (2 * m) p
      hpShortest hpDepth A hASubset hCards.1 hAConnected
  obtain ⟨b, hbOne, hBWindow⟩ :=
    exists_sidePathWindow_of_connected_subset_of_card (2 * m) p
      hpShortest hpDepth B hBSubset hCards.2 hBConnected
  have hab : a ≠ b := by
    intro hab
    have hAB : A = B := by
      rw [hAWindow, hBWindow, hab]
    have hCollapsed : (A ∪ B).card = A.card := by
      rw [hAB, Finset.union_self]
    omega
  have hOrder : (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 0) := by
    omega
  refine ⟨x, y, p, hpPath, hpDepth, hDist, hpSupport, ?_⟩
  rcases hOrder with hOrder | hOrder
  · left
    constructor
    · simpa only [A, hOrder.1, Nat.zero_add] using hAWindow
    · simpa only [B, hOrder.2, Nat.add_comm] using hBWindow
  · right
    constructor
    · simpa only [A, hOrder.1, Nat.add_comm] using hAWindow
    · simpa only [B, hOrder.2, Nat.zero_add] using hBWindow

/-- The genuine root-edge boundary case of odd-window alignment.  No
saturation premise is needed because every actual root edge is saturated. -/
theorem exists_shortestPath_parent_window_alignment_zero
    (G : FiniteSimpleGraph.{u}) (h : OddVertex G 0) :
    ∃ x y : G.Vertex, ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 1 ∧ G.graph.dist x y = 1 ∧
        p.support.toFinset = oddRootSupport G 0 h ∧
        ((oddFirstParentSupport G 0 h = pathWindow p 0 0 ∧
            oddSecondParentSupport G 0 h = pathWindow p 1 1) ∨
          (oddFirstParentSupport G 0 h = pathWindow p 1 1 ∧
            oddSecondParentSupport G 0 h = pathWindow p 0 0)) := by
  simpa only [Nat.mul_zero, Nat.zero_add] using
    exists_shortestPath_parent_window_alignment_of_isOddSaturated
      G 0 h (isOddSaturated_zero G h)

end ILGTower.OddHistoryWindows
