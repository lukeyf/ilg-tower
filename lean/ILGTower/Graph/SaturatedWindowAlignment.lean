import Mathlib.Order.Interval.Finset.Nat
import ILGTower.Graph.EvenHistoryWindows

/-!
# Saturated even histories have consecutive path windows

This file is graph-theoretic.  A shortest depth-`2m+2` history has the
maximum possible root support.  Its source, centre, and target depth-`2m`
histories are therefore forced to be the three consecutive length-`2m`
windows of that shortest path: the centre is the middle window, while the
two outer histories are the side windows up to the harmless source/target
swap caused by the canonical orientation of an unordered line vertex.

No coherent-algebra or Weisfeiler--Leman statement is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.SaturatedWindowAlignment

open ILGTower.Algebra.IteratedForwardIncidence
open ILGTower.CenterArmGeometry
open ILGTower.EvenHistoryWindows
open ILGTower.LineHistorySupport
open ILGTower.LineTwoCenter
open ILGTower.NestedCenterBlocks

universe u

local instance saturatedWindowVertexDecidableEq
    (K : FiniteSimpleGraph.{u}) : DecidableEq K.Vertex :=
  Classical.decEq _

local instance saturatedWindowAdjDecidable
    (K : FiniteSimpleGraph.{u}) : DecidableRel K.graph.Adj :=
  Classical.decRel _

/-! ## Finite windows of an ordered path -/

/-- Vertices of `p` whose path indices lie in the inclusive interval
`[lo, hi]`.  Later the bounds are kept below `p.length`; the definition is
total because `Walk.getVert` itself is total. -/
noncomputable def pathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (lo hi : Nat) : Finset X :=
  (Finset.Icc lo hi).image p.getVert

@[simp]
theorem mem_pathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (lo hi : Nat) :
    v ∈ pathWindow p lo hi ↔
      ∃ i, lo ≤ i ∧ i ≤ hi ∧ p.getVert i = v := by
  simp [pathWindow, and_assoc]

/-- Every finite path window lies in the walk support. -/
theorem pathWindow_subset_support
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (lo hi : Nat) :
    pathWindow p lo hi ⊆ p.support.toFinset := by
  intro v hv
  rw [mem_pathWindow] at hv
  obtain ⟨i, _hlo, _hhi, rfl⟩ := hv
  exact List.mem_toFinset.mpr (p.getVert_mem_support i)

/-- Increasing the index interval increases the path window. -/
theorem pathWindow_mono
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) {lo hi lo' hi' : Nat}
    (hlo : lo' ≤ lo) (hhi : hi ≤ hi') :
    pathWindow p lo hi ⊆ pathWindow p lo' hi' := by
  intro v hv
  rw [mem_pathWindow] at hv ⊢
  obtain ⟨i, hil, hih, hvi⟩ := hv
  exact ⟨i, hlo.trans hil, hih.trans hhi, hvi⟩

/-- A shortest walk reaches its `i`th vertex at root distance exactly `i`. -/
theorem dist_start_getVert_of_length_eq_dist
    {X : Type*} {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {i : Nat} (hi : i ≤ p.length) :
    K.dist x (p.getVert i) = i := by
  have hprefix := SimpleGraph.length_eq_dist_of_subwalk hpLength
    (p.isSubwalk_take i)
  simpa [p.take_length, Nat.min_eq_left hi] using hprefix.symm

/-- Along a shortest walk, the root-distance coordinate is injective on the
walk support. -/
theorem dist_start_injOn_support_of_length_eq_dist
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y) :
    Set.InjOn (K.dist x) (p.support.toFinset : Set X) := by
  intro a ha b hb hab
  have haList : a ∈ p.support := List.mem_toFinset.mp ha
  have hbList : b ∈ p.support := List.mem_toFinset.mp hb
  let ia := p.support.idxOf a
  let ib := p.support.idxOf b
  have hiaLt : ia < p.support.length :=
    List.idxOf_lt_length_of_mem haList
  have hibLt : ib < p.support.length :=
    List.idxOf_lt_length_of_mem hbList
  have hia : ia ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hiaLt
    omega
  have hib : ib ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hibLt
    omega
  have hda : K.dist x a = ia := by
    rw [← p.getVert_support_idxOf haList]
    exact dist_start_getVert_of_length_eq_dist p hpLength hia
  have hdb : K.dist x b = ib := by
    rw [← p.getVert_support_idxOf hbList]
    exact dist_start_getVert_of_length_eq_dist p hpLength hib
  have hi : ia = ib := by omega
  rw [← p.getVert_support_idxOf haList,
    ← p.getVert_support_idxOf hbList]
  simpa only [ia, ib] using congrArg p.getVert hi

/-- A bounded window of a shortest path has the expected number of
vertices. -/
theorem card_pathWindow_of_length_eq_dist
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {lo hi : Nat} (hhi : hi ≤ p.length) :
    (pathWindow p lo hi).card = hi + 1 - lo := by
  have hget : Set.InjOn p.getVert (Finset.Icc lo hi : Set Nat) := by
    intro i hiMem j hjMem hij
    have hiBound : i ≤ p.length :=
      (Finset.mem_Icc.mp hiMem).2.trans hhi
    have hjBound : j ≤ p.length :=
      (Finset.mem_Icc.mp hjMem).2.trans hhi
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiBound
    have hdj := dist_start_getVert_of_length_eq_dist p hpLength hjBound
    rw [hij] at hdi
    omega
  rw [pathWindow, Finset.card_image_of_injOn hget, Nat.card_Icc]

/-- The full index window is exactly the finite walk support. -/
theorem pathWindow_zero_length
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) :
    pathWindow p 0 p.length = p.support.toFinset := by
  ext v
  constructor
  · intro hv
    exact pathWindow_subset_support p 0 p.length hv
  · intro hv
    have hvList : v ∈ p.support := List.mem_toFinset.mp hv
    let i := p.support.idxOf v
    have hiLt : i < p.support.length :=
      List.idxOf_lt_length_of_mem hvList
    have hi : i ≤ p.length := by
      rw [SimpleGraph.Walk.length_support] at hiLt
      omega
    rw [mem_pathWindow]
    exact ⟨i, Nat.zero_le _, hi, p.getVert_support_idxOf hvList⟩

/-! ## Connected subsets of a shortest path are index intervals -/

/-- A walk whose endpoint distance values straddle `k` visits a vertex at
distance exactly `k`.  This is the discrete intermediate-value lemma used
to turn graph connectedness into order-convexity of path indices. -/
theorem exists_mem_support_dist_eq_of_between
    {X : Type*} {K : SimpleGraph X} (root : X)
    {a b : X} (q : K.Walk a b) (k : Nat)
    (ha : K.dist root a ≤ k) (hb : k ≤ K.dist root b) :
    ∃ v ∈ q.support, K.dist root v = k := by
  induction q with
  | nil =>
      refine ⟨_, by simp, Nat.le_antisymm ha hb⟩
  | @cons a c b hac q ih =>
      by_cases hak : K.dist root a = k
      · exact ⟨a, by simp, hak⟩
      · have hakLt : K.dist root a < k := lt_of_le_of_ne ha hak
        have hck : K.dist root c ≤ k := by
          rcases SimpleGraph.Adj.diff_dist_adj (u := root) hac with
            h | h | h <;> omega
        obtain ⟨v, hv, hdv⟩ := ih hck hb
        exact ⟨v, by simp [hv], hdv⟩

/-- In a connected induced finite set, every distance value between the
values of two members is attained by another member. -/
theorem exists_mem_dist_eq_of_connected_between
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} (root : X)
    (T : Finset X)
    (hConnected : (K.induce (T : Set X)).Connected)
    {a b : X} (haT : a ∈ T) (hbT : b ∈ T) (k : Nat)
    (ha : K.dist root a ≤ k) (hb : k ≤ K.dist root b) :
    ∃ v ∈ T, K.dist root v = k := by
  let aT : (T : Set X) := ⟨a, haT⟩
  let bT : (T : Set X) := ⟨b, hbT⟩
  obtain ⟨q, _hqPath⟩ := (hConnected aT bT).exists_isPath
  let inclusion : K.induce (T : Set X) →g K :=
    (SimpleGraph.Embedding.induce (T : Set X)).toHom
  let p : K.Walk a b := q.map inclusion
  obtain ⟨v, hvSupport, hdv⟩ :=
    exists_mem_support_dist_eq_of_between root p k ha hb
  have hpSupport : p.support = q.support.map inclusion := by
    change (q.map inclusion).support = q.support.map inclusion
    exact SimpleGraph.Walk.support_map inclusion q
  rw [hpSupport, List.mem_map] at hvSupport
  obtain ⟨vT, _hvT, hvEq⟩ := hvSupport
  have hvCoe : (vT : X) = v := hvEq
  refine ⟨v, ?_, hdv⟩
  rw [← hvCoe]
  exact vT.property

/-- A support vertex of a shortest walk is recovered by indexing the walk
at its distance from the start. -/
theorem getVert_dist_eq_of_mem_support_of_length_eq_dist
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    (hv : v ∈ p.support.toFinset) :
    p.getVert (K.dist x v) = v := by
  have hInj := dist_start_injOn_support_of_length_eq_dist p hpLength
  have hvList : v ∈ p.support := List.mem_toFinset.mp hv
  let i := p.support.idxOf v
  have hiLt : i < p.support.length :=
    List.idxOf_lt_length_of_mem hvList
  have hi : i ≤ p.length := by
    rw [SimpleGraph.Walk.length_support] at hiLt
    omega
  have hdi : K.dist x v = i := by
    rw [← p.getVert_support_idxOf hvList]
    exact dist_start_getVert_of_length_eq_dist p hpLength hi
  rw [hdi]
  exact p.getVert_support_idxOf hvList

/-- **Shortest-path interval rigidity.**  A connected subset containing
`r+1` vertices of a shortest path of length `r+2` is one of its three
consecutive length-`r` windows. -/
theorem exists_pathWindow_of_connected_subset_of_card
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2)
    (T : Finset X)
    (hSubset : T ⊆ p.support.toFinset)
    (hCard : T.card = r + 1)
    (hConnected : (K.induce (T : Set X)).Connected) :
    ∃ start, start ≤ 2 ∧ T = pathWindow p start (start + r) := by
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
  have hLastLeDepth : last ≤ r + 2 := by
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
  have hFirstLeTwo : first ≤ 2 := by
    rw [Nat.card_Icc] at hIntervalCard
    omega
  have hLast : last = first + r := by
    rw [Nat.card_Icc] at hIntervalCard
    omega
  refine ⟨first, hFirstLeTwo, Finset.Subset.antisymm ?_ ?_⟩
  · intro v hvT
    have hvSupport : v ∈ p.support.toFinset := hSubset hvT
    have hvD : K.dist x v ∈ D :=
      Finset.mem_image.mpr ⟨v, hvT, rfl⟩
    have hvBounds : first ≤ K.dist x v ∧ K.dist x v ≤ last := by
      rw [hDInterval] at hvD
      exact Finset.mem_Icc.mp hvD
    rw [mem_pathWindow]
    exact ⟨K.dist x v, hvBounds.1, by simpa only [hLast] using hvBounds.2,
      getVert_dist_eq_of_mem_support_of_length_eq_dist p hpLength hvSupport⟩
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

/-- If the first vertex belongs to one of the three candidate windows, that
window starts at index zero. -/
theorem eq_zero_of_getVert_zero_mem_pathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2)
    {start : Nat} (hstart : start ≤ 2)
    (hmem : p.getVert 0 ∈ pathWindow p start (start + r)) :
    start = 0 := by
  rw [mem_pathWindow] at hmem
  obtain ⟨i, hsi, hir, hget⟩ := hmem
  have hiDepth : i ≤ p.length := by rw [hpDepth]; omega
  have hdistI :=
    dist_start_getVert_of_length_eq_dist p hpLength hiDepth
  have hdistZero :=
    dist_start_getVert_of_length_eq_dist p hpLength
      (show 0 ≤ p.length from Nat.zero_le _)
  rw [hget] at hdistI
  omega

/-- If the last vertex belongs to one of the three candidate windows, that
window starts at index two. -/
theorem eq_two_of_getVert_end_mem_pathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2)
    {start : Nat} (hstart : start ≤ 2)
    (hmem : p.getVert (r + 2) ∈
      pathWindow p start (start + r)) :
    start = 2 := by
  rw [mem_pathWindow] at hmem
  obtain ⟨i, hsi, hir, hget⟩ := hmem
  have hiDepth : i ≤ p.length := by rw [hpDepth]; omega
  have hendDepth : r + 2 ≤ p.length := by omega
  have hdistI :=
    dist_start_getVert_of_length_eq_dist p hpLength hiDepth
  have hdistEnd :=
    dist_start_getVert_of_length_eq_dist p hpLength hendDepth
  rw [hget] at hdistI
  omega

/-- For a positive window length, the right side window has at least two
vertices outside the left side window. -/
theorem two_le_card_rightWindow_sdiff_leftWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2) (hr : 1 ≤ r) :
    2 ≤ (pathWindow p 2 (r + 2) \ pathWindow p 0 r).card := by
  let u := p.getVert (r + 1)
  let v := p.getVert (r + 2)
  have huDepth : r + 1 ≤ p.length := by omega
  have hvDepth : r + 2 ≤ p.length := by omega
  have huv : u ≠ v := by
    intro huv
    have huv' : p.getVert (r + 1) = p.getVert (r + 2) := by
      simpa only [u, v] using huv
    have hdu := dist_start_getVert_of_length_eq_dist p hpLength huDepth
    have hdv := dist_start_getVert_of_length_eq_dist p hpLength hvDepth
    rw [huv'] at hdu
    omega
  have huRight : u ∈ pathWindow p 2 (r + 2) := by
    rw [mem_pathWindow]
    exact ⟨r + 1, by omega, by omega, rfl⟩
  have hvRight : v ∈ pathWindow p 2 (r + 2) := by
    rw [mem_pathWindow]
    exact ⟨r + 2, by omega, le_rfl, rfl⟩
  have huNotLeft : u ∉ pathWindow p 0 r := by
    intro hu
    rw [mem_pathWindow] at hu
    obtain ⟨i, _hi0, hir, hiu⟩ := hu
    have hiu' : p.getVert i = p.getVert (r + 1) := by
      simpa only [u] using hiu
    have hiDepth : i ≤ p.length := hir.trans (by omega)
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiDepth
    have hdu := dist_start_getVert_of_length_eq_dist p hpLength huDepth
    rw [hiu'] at hdi
    omega
  have hvNotLeft : v ∉ pathWindow p 0 r := by
    intro hv
    rw [mem_pathWindow] at hv
    obtain ⟨i, _hi0, hir, hiv⟩ := hv
    have hiv' : p.getVert i = p.getVert (r + 2) := by
      simpa only [v] using hiv
    have hiDepth : i ≤ p.length := hir.trans (by omega)
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiDepth
    have hdv := dist_start_getVert_of_length_eq_dist p hpLength hvDepth
    rw [hiv'] at hdi
    omega
  have hpair : ({u, v} : Finset X) ⊆
      pathWindow p 2 (r + 2) \ pathWindow p 0 r := by
    intro w hw
    rw [Finset.mem_insert, Finset.mem_singleton] at hw
    rcases hw with rfl | rfl
    · exact Finset.mem_sdiff.mpr ⟨huRight, huNotLeft⟩
    · exact Finset.mem_sdiff.mpr ⟨hvRight, hvNotLeft⟩
  have hpairCard : ({u, v} : Finset X).card = 2 := by simp [huv]
  calc
    2 = ({u, v} : Finset X).card := hpairCard.symm
    _ ≤ _ := Finset.card_le_card hpair

/-- Symmetric left-minus-right form of the preceding separation bound. -/
theorem two_le_card_leftWindow_sdiff_rightWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2) (hr : 1 ≤ r) :
    2 ≤ (pathWindow p 0 r \ pathWindow p 2 (r + 2)).card := by
  let u := p.getVert 0
  let v := p.getVert 1
  have huDepth : 0 ≤ p.length := Nat.zero_le _
  have hvDepth : 1 ≤ p.length := by omega
  have huv : u ≠ v := by
    intro huv
    have huv' : p.getVert 0 = p.getVert 1 := by
      simpa only [u, v] using huv
    have hdu := dist_start_getVert_of_length_eq_dist p hpLength huDepth
    have hdv := dist_start_getVert_of_length_eq_dist p hpLength hvDepth
    rw [huv'] at hdu
    omega
  have huLeft : u ∈ pathWindow p 0 r := by
    rw [mem_pathWindow]
    exact ⟨0, le_rfl, Nat.zero_le _, rfl⟩
  have hvLeft : v ∈ pathWindow p 0 r := by
    rw [mem_pathWindow]
    exact ⟨1, Nat.zero_le _, hr, rfl⟩
  have huNotRight : u ∉ pathWindow p 2 (r + 2) := by
    intro hu
    rw [mem_pathWindow] at hu
    obtain ⟨i, hi2, hir, hiu⟩ := hu
    have hiu' : p.getVert i = p.getVert 0 := by
      simpa only [u] using hiu
    have hiDepth : i ≤ p.length := by omega
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiDepth
    have hdu := dist_start_getVert_of_length_eq_dist p hpLength huDepth
    rw [hiu'] at hdi
    omega
  have hvNotRight : v ∉ pathWindow p 2 (r + 2) := by
    intro hv
    rw [mem_pathWindow] at hv
    obtain ⟨i, hi2, hir, hiv⟩ := hv
    have hiv' : p.getVert i = p.getVert 1 := by
      simpa only [v] using hiv
    have hiDepth : i ≤ p.length := by omega
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiDepth
    have hdv := dist_start_getVert_of_length_eq_dist p hpLength hvDepth
    rw [hiv'] at hdi
    omega
  have hpair : ({u, v} : Finset X) ⊆
      pathWindow p 0 r \ pathWindow p 2 (r + 2) := by
    intro w hw
    rw [Finset.mem_insert, Finset.mem_singleton] at hw
    rcases hw with rfl | rfl
    · exact Finset.mem_sdiff.mpr ⟨huLeft, huNotRight⟩
    · exact Finset.mem_sdiff.mpr ⟨hvLeft, hvNotRight⟩
  have hpairCard : ({u, v} : Finset X).card = 2 := by simp [huv]
  calc
    2 = ({u, v} : Finset X).card := hpairCard.symm
    _ ≤ _ := Finset.card_le_card hpair

/-! ## The three actual even child supports -/

/-- Root support of the source outer even history in a two-step window. -/
noncomputable def sourceSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) : Finset G.Vertex :=
  evenRootSupport G m (sourceOuterEndpoint (evenGraph G m) h)

/-- Root support of the centre even history in a two-step window. -/
noncomputable def centerSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) : Finset G.Vertex :=
  evenRootSupport G m (evenCenterStep G m h)

/-- Root support of the target outer even history in a two-step window. -/
noncomputable def targetSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) : Finset G.Vertex :=
  evenRootSupport G m (targetOuterEndpoint (evenGraph G m) h)

/-- The transported support-window theorem in compact notation. -/
theorem evenRootSupport_succ_eq_threeSupports
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    evenRootSupport G (m + 1) h =
      sourceSupport G m h ∪ centerSupport G m h ∪
        targetSupport G m h := by
  exact evenRootSupport_succ_window G m h

/-- Source and centre supports differ in the source direction by at most one
root vertex. -/
theorem card_sourceSupport_sdiff_centerSupport_le_one
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (sourceSupport G m h \ centerSupport G m h).card ≤ 1 := by
  let hL := evenHistoryEquiv G (m + 1) h
  have hdiff := card_rootSupport_sdiff_le_one_of_adj G (2 * m)
    (levelWindowSource G m hL) (levelWindowCenter G m hL)
    (center_adj_sourceOuterEndpoint (levelGraph G (2 * m)) hL).symm
  simpa [sourceSupport, centerSupport, evenRootSupport, hL] using hdiff

/-- Source and centre supports also differ by at most one in the reverse
direction. -/
theorem card_centerSupport_sdiff_sourceSupport_le_one
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (centerSupport G m h \ sourceSupport G m h).card ≤ 1 := by
  let hL := evenHistoryEquiv G (m + 1) h
  have hdiff := card_rootSupport_sdiff_le_one_of_adj G (2 * m)
    (levelWindowCenter G m hL) (levelWindowSource G m hL)
    (center_adj_sourceOuterEndpoint (levelGraph G (2 * m)) hL)
  simpa [sourceSupport, centerSupport, evenRootSupport, hL] using hdiff

/-- Target and centre supports differ in the target direction by at most one
root vertex. -/
theorem card_targetSupport_sdiff_centerSupport_le_one
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (targetSupport G m h \ centerSupport G m h).card ≤ 1 := by
  let hL := evenHistoryEquiv G (m + 1) h
  have hdiff := card_rootSupport_sdiff_le_one_of_adj G (2 * m)
    (levelWindowTarget G m hL) (levelWindowCenter G m hL)
    (center_adj_targetOuterEndpoint (levelGraph G (2 * m)) hL).symm
  simpa [targetSupport, centerSupport, evenRootSupport, hL] using hdiff

/-- Target and centre supports also differ by at most one in the reverse
direction. -/
theorem card_centerSupport_sdiff_targetSupport_le_one
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (centerSupport G m h \ targetSupport G m h).card ≤ 1 := by
  let hL := evenHistoryEquiv G (m + 1) h
  have hdiff := card_rootSupport_sdiff_le_one_of_adj G (2 * m)
    (levelWindowCenter G m hL) (levelWindowTarget G m hL)
    (center_adj_targetOuterEndpoint (levelGraph G (2 * m)) hL)
  simpa [targetSupport, centerSupport, evenRootSupport, hL] using hdiff

/-- Each child support obeys the depth-`2m` compact bound. -/
theorem child_support_card_bounds
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (sourceSupport G m h).card ≤ 2 * m + 1 ∧
      (centerSupport G m h).card ≤ 2 * m + 1 ∧
        (targetSupport G m h).card ≤ 2 * m + 1 := by
  constructor
  · exact card_rootSupport_le_succ G (2 * m)
      (evenHistoryEquiv G m
        (sourceOuterEndpoint (evenGraph G m) h))
  constructor
  · exact card_rootSupport_le_succ G (2 * m)
      (evenHistoryEquiv G m (evenCenterStep G m h))
  · exact card_rootSupport_le_succ G (2 * m)
      (evenHistoryEquiv G m
        (targetOuterEndpoint (evenGraph G m) h))

/-! ## Cardinal rigidity under saturation -/

/-- Pure finite-set core: if three compact sets cover the sharp `r+3`
bound and each outer set differs from the middle one by at most one in both
directions, then all three sets saturate their `r+1` bounds. -/
theorem three_support_card_rigidity
    {X : Type*} [DecidableEq X]
    (r : Nat) (A B C : Finset X)
    (hcover : (A ∪ B ∪ C).card = r + 3)
    (hA : A.card ≤ r + 1)
    (hB : B.card ≤ r + 1)
    (hC : C.card ≤ r + 1)
    (hAB : (A \ B).card ≤ 1)
    (hBA : (B \ A).card ≤ 1)
    (hCB : (C \ B).card ≤ 1)
    (hBC : (B \ C).card ≤ 1) :
    A.card = r + 1 ∧ B.card = r + 1 ∧ C.card = r + 1 := by
  have hCsub : C \ (A ∪ B) ⊆ C \ B := by
    intro x hx
    rw [Finset.mem_sdiff] at hx ⊢
    exact ⟨hx.1, fun hxb ↦ hx.2 (Finset.mem_union_right A hxb)⟩
  have hCnew : (C \ (A ∪ B)).card ≤ 1 :=
    (Finset.card_le_card hCsub).trans hCB
  have hABcard : (A ∪ B).card = (A \ B).card + B.card :=
    (Finset.card_sdiff_add_card A B).symm
  have hABcard' : (A ∪ B).card = (B \ A).card + A.card := by
    rw [Finset.union_comm]
    exact (Finset.card_sdiff_add_card B A).symm
  have hcoverCard : (A ∪ B ∪ C).card =
      (C \ (A ∪ B)).card + (A ∪ B).card := by
    rw [Finset.union_comm]
    exact (Finset.card_sdiff_add_card C (A ∪ B)).symm
  have hCBcard : (B ∪ C).card = (C \ B).card + B.card := by
    rw [Finset.union_comm]
    exact (Finset.card_sdiff_add_card C B).symm
  have hCBcard' : (B ∪ C).card = (B \ C).card + C.card :=
    (Finset.card_sdiff_add_card B C).symm
  have hCnewLe : (C \ (A ∪ B)).card ≤ (C \ B).card :=
    Finset.card_le_card hCsub
  constructor
  · omega
  constructor <;> omega

/-- Saturation of the top even history forces all three depth-`2m` child
histories to saturate their own compact bounds. -/
theorem child_support_cards_of_top_dist_eq_depth
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G (m + 1) h)
    (hy : y ∈ evenRootSupport G (m + 1) h)
    (hDist : G.graph.dist x y = 2 * (m + 1)) :
    (sourceSupport G m h).card = 2 * m + 1 ∧
      (centerSupport G m h).card = 2 * m + 1 ∧
        (targetSupport G m h).card = 2 * m + 1 := by
  have hTopCard : (evenRootSupport G (m + 1) h).card =
      2 * (m + 1) + 1 := by
    simpa only [evenRootSupport] using
      card_rootSupport_eq_succ_of_dist_eq_depth G (2 * (m + 1))
        (evenHistoryEquiv G (m + 1) h) hx hy hDist
  have hcover :
      (sourceSupport G m h ∪ centerSupport G m h ∪
        targetSupport G m h).card = 2 * m + 3 := by
    rw [← evenRootSupport_succ_eq_threeSupports]
    rw [hTopCard]
    omega
  exact three_support_card_rigidity (2 * m)
    (sourceSupport G m h) (centerSupport G m h)
    (targetSupport G m h) hcover
    (child_support_card_bounds G m h).1
    (child_support_card_bounds G m h).2.1
    (child_support_card_bounds G m h).2.2
    (card_sourceSupport_sdiff_centerSupport_le_one G m h)
    (card_centerSupport_sdiff_sourceSupport_le_one G m h)
    (card_targetSupport_sdiff_centerSupport_le_one G m h)
    (card_centerSupport_sdiff_targetSupport_le_one G m h)

/-- Shortest-path saturation transported directly to the recursive even
carrier. -/
theorem exists_shortestPath_support_eq_evenRootSupport
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 * m ∧
        p.support.toFinset = evenRootSupport G m h := by
  simpa only [evenRootSupport] using
    exists_shortestPath_support_eq_rootSupport G (2 * m)
      (evenHistoryEquiv G m h) hx hy hDist

/-! ## Consecutive-window alignment -/

theorem sourceSupport_induce_connected
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (G.graph.induce (sourceSupport G m h : Set G.Vertex)).Connected := by
  unfold sourceSupport evenRootSupport
  exact rootSupport_induce_connected G (2 * m)
    (evenHistoryEquiv G m
      (sourceOuterEndpoint (evenGraph G m) h))

theorem centerSupport_induce_connected
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (G.graph.induce (centerSupport G m h : Set G.Vertex)).Connected := by
  unfold centerSupport evenRootSupport
  exact rootSupport_induce_connected G (2 * m)
    (evenHistoryEquiv G m (evenCenterStep G m h))

theorem targetSupport_induce_connected
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) :
    (G.graph.induce (targetSupport G m h : Set G.Vertex)).Connected := by
  unfold targetSupport evenRootSupport
  exact rootSupport_induce_connected G (2 * m)
    (evenHistoryEquiv G m
      (targetOuterEndpoint (evenGraph G m) h))

/-- At positive child depth, saturation aligns the centre with the middle
path window and the two outer histories with the side windows, up to source
and target swap.  The depth-zero child case is deliberately excluded here:
its singleton supports require the actual root-edge geometry, handled below. -/
theorem exists_shortestPath_window_alignment_of_pos
    (G : FiniteSimpleGraph.{u}) (m : Nat) (hm : 0 < m)
    (h : EvenVertex G (m + 1)) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G (m + 1) h)
    (hy : y ∈ evenRootSupport G (m + 1) h)
    (hDist : G.graph.dist x y = 2 * (m + 1)) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 * m + 2 ∧
        p.support.toFinset = evenRootSupport G (m + 1) h ∧
        centerSupport G m h = pathWindow p 1 (2 * m + 1) ∧
        ((sourceSupport G m h = pathWindow p 0 (2 * m) ∧
            targetSupport G m h = pathWindow p 2 (2 * m + 2)) ∨
          (sourceSupport G m h = pathWindow p 2 (2 * m + 2) ∧
            targetSupport G m h = pathWindow p 0 (2 * m))) := by
  obtain ⟨p, hpPath, hpLengthRaw, hpSupport⟩ :=
    exists_shortestPath_support_eq_evenRootSupport G (m + 1) h hx hy hDist
  have hpDepth : p.length = 2 * m + 2 := by omega
  have hpShortest : p.length = G.graph.dist x y := by omega
  have hCards := child_support_cards_of_top_dist_eq_depth
    G m h hx hy hDist
  have hCover : p.support.toFinset =
      sourceSupport G m h ∪ centerSupport G m h ∪
        targetSupport G m h := by
    rw [hpSupport, evenRootSupport_succ_eq_threeSupports]
  have hSourceSubset : sourceSupport G m h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_left _ (Finset.mem_union_left _ hv)
  have hCenterSubset : centerSupport G m h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_left _ (Finset.mem_union_right _ hv)
  have hTargetSubset : targetSupport G m h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_right _ hv
  obtain ⟨a, haTwo, hSourceWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card (2 * m) p
      hpShortest hpDepth (sourceSupport G m h) hSourceSubset hCards.1
      (sourceSupport_induce_connected G m h)
  obtain ⟨b, hbTwo, hCenterWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card (2 * m) p
      hpShortest hpDepth (centerSupport G m h) hCenterSubset hCards.2.1
      (centerSupport_induce_connected G m h)
  obtain ⟨c, hcTwo, hTargetWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card (2 * m) p
      hpShortest hpDepth (targetSupport G m h) hTargetSubset hCards.2.2
      (targetSupport_induce_connected G m h)
  have hFirstMem : p.getVert 0 ∈ p.support.toFinset :=
    List.mem_toFinset.mpr (p.getVert_mem_support 0)
  have hLastMem : p.getVert (2 * m + 2) ∈ p.support.toFinset :=
    List.mem_toFinset.mpr (p.getVert_mem_support (2 * m + 2))
  rw [hCover, hSourceWindow, hCenterWindow, hTargetWindow,
    Finset.mem_union, Finset.mem_union] at hFirstMem hLastMem
  have hZeroStart : a = 0 ∨ b = 0 ∨ c = 0 := by
    rcases hFirstMem with (ha | hb) | hc
    · exact Or.inl (eq_zero_of_getVert_zero_mem_pathWindow
        (2 * m) p hpShortest hpDepth haTwo ha)
    · exact Or.inr (Or.inl (eq_zero_of_getVert_zero_mem_pathWindow
        (2 * m) p hpShortest hpDepth hbTwo hb))
    · exact Or.inr (Or.inr (eq_zero_of_getVert_zero_mem_pathWindow
        (2 * m) p hpShortest hpDepth hcTwo hc))
  have hTwoStart : a = 2 ∨ b = 2 ∨ c = 2 := by
    rcases hLastMem with (ha | hb) | hc
    · exact Or.inl (eq_two_of_getVert_end_mem_pathWindow
        (2 * m) p hpShortest hpDepth haTwo ha)
    · exact Or.inr (Or.inl (eq_two_of_getVert_end_mem_pathWindow
        (2 * m) p hpShortest hpDepth hbTwo hb))
    · exact Or.inr (Or.inr (eq_two_of_getVert_end_mem_pathWindow
        (2 * m) p hpShortest hpDepth hcTwo hc))
  have hrPos : 1 ≤ 2 * m := by omega
  have hbOne : b = 1 := by
    rcases (show b = 0 ∨ b = 1 ∨ b = 2 by omega) with hb | hb | hb
    · have hOuterTwo : a = 2 ∨ c = 2 := by aesop
      rcases hOuterTwo with ha | hc
      · have hlower := two_le_card_rightWindow_sdiff_leftWindow
          (2 * m) p hpShortest hpDepth hrPos
        have hupper := card_sourceSupport_sdiff_centerSupport_le_one G m h
        rw [hSourceWindow, hCenterWindow, ha, hb] at hupper
        have hupper' :
            (pathWindow p 2 (2 * m + 2) \ pathWindow p 0 (2 * m)).card ≤ 1 := by
          simpa only [Nat.zero_add, Nat.add_comm] using hupper
        omega
      · have hlower := two_le_card_rightWindow_sdiff_leftWindow
          (2 * m) p hpShortest hpDepth hrPos
        have hupper := card_targetSupport_sdiff_centerSupport_le_one G m h
        rw [hTargetWindow, hCenterWindow, hc, hb] at hupper
        have hupper' :
            (pathWindow p 2 (2 * m + 2) \ pathWindow p 0 (2 * m)).card ≤ 1 := by
          simpa only [Nat.zero_add, Nat.add_comm] using hupper
        omega
    · exact hb
    · have hOuterZero : a = 0 ∨ c = 0 := by aesop
      rcases hOuterZero with ha | hc
      · have hlower := two_le_card_leftWindow_sdiff_rightWindow
          (2 * m) p hpShortest hpDepth hrPos
        have hupper := card_sourceSupport_sdiff_centerSupport_le_one G m h
        rw [hSourceWindow, hCenterWindow, ha, hb] at hupper
        have hupper' :
            (pathWindow p 0 (2 * m) \ pathWindow p 2 (2 * m + 2)).card ≤ 1 := by
          simpa only [Nat.zero_add, Nat.add_comm] using hupper
        omega
      · have hlower := two_le_card_leftWindow_sdiff_rightWindow
          (2 * m) p hpShortest hpDepth hrPos
        have hupper := card_targetSupport_sdiff_centerSupport_le_one G m h
        rw [hTargetWindow, hCenterWindow, hc, hb] at hupper
        have hupper' :
            (pathWindow p 0 (2 * m) \ pathWindow p 2 (2 * m + 2)).card ≤ 1 := by
          simpa only [Nat.zero_add, Nat.add_comm] using hupper
        omega
  have hOuterZero : a = 0 ∨ c = 0 := by aesop
  have hOuterTwo : a = 2 ∨ c = 2 := by aesop
  have hOuterOrder : (a = 0 ∧ c = 2) ∨ (a = 2 ∧ c = 0) := by
    rcases hOuterZero with ha | hc <;>
      rcases hOuterTwo with ha' | hc' <;> omega
  refine ⟨p, hpPath, hpDepth, hpSupport, ?_, ?_⟩
  · simpa only [hbOne, Nat.one_add, Nat.add_comm] using hCenterWindow
  · rcases hOuterOrder with h | h
    · left
      constructor
      · simpa only [h.1, Nat.zero_add] using hSourceWindow
      · rw [h.2] at hTargetWindow
        simpa only [Nat.add_comm] using hTargetWindow
    · right
      constructor
      · rw [h.1] at hSourceWindow
        simpa only [Nat.add_comm] using hSourceWindow
      · simpa only [h.2, Nat.zero_add] using hTargetWindow

/-! ### The genuine depth-zero geometry -/

@[simp]
theorem mem_evenRootSupport_zero_iff
    (G : FiniteSimpleGraph.{u}) (h : EvenVertex G 0) (v : G.Vertex) :
    v ∈ evenRootSupport G 0 h ↔ v = h := by
  unfold evenRootSupport
  rw [mem_rootSupport_zero_iff, evenHistoryEquiv_zero_apply]

/-- At even depth zero, equality of a singleton history support with a
singleton path window identifies the actual root vertex. -/
theorem evenVertex_zero_eq_getVert_of_support_eq_pathWindow
    (G : FiniteSimpleGraph.{u}) {x y : G.Vertex}
    (p : G.graph.Walk x y) (q : EvenVertex G 0) (i : Nat)
    (hSupport : evenRootSupport G 0 q = pathWindow p i i) :
    q = p.getVert i := by
  have hq : (show G.Vertex from q) ∈ pathWindow p i i := by
    rw [← hSupport]
    exact (mem_evenRootSupport_zero_iff G q q).2 rfl
  rw [mem_pathWindow] at hq
  obtain ⟨j, hij, hji, hjq⟩ := hq
  have hjiEq : j = i := Nat.le_antisymm hji hij
  subst j
  exact hjq.symm

/-- The endpoints two steps apart on a shortest length-two walk cannot be
adjacent. -/
theorem not_adj_getVert_zero_getVert_two_of_shortest_two
    {X : Type*} {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (hpDepth : p.length = 2) :
    ¬ K.Adj (p.getVert 0) (p.getVert 2) := by
  intro hadj
  have hd0 := dist_start_getVert_of_length_eq_dist p hpShortest
    (show 0 ≤ p.length from Nat.zero_le _)
  have hd2 := dist_start_getVert_of_length_eq_dist p hpShortest
    (show 2 ≤ p.length by omega)
  rcases SimpleGraph.Adj.diff_dist_adj (u := x) hadj with
    h | h | h <;> omega

/-- The singleton-child boundary case.  Abstract set cardinalities cannot
distinguish a permutation of three singleton supports; the actual centre--
outer root adjacencies do, because the two endpoints of the saturated
length-two path are nonadjacent. -/
theorem exists_shortestPath_window_alignment_zero
    (G : FiniteSimpleGraph.{u})
    (h : EvenVertex G 1) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G 1 h)
    (hy : y ∈ evenRootSupport G 1 h)
    (hDist : G.graph.dist x y = 2) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 ∧
        p.support.toFinset = evenRootSupport G 1 h ∧
        centerSupport G 0 h = pathWindow p 1 1 ∧
        ((sourceSupport G 0 h = pathWindow p 0 0 ∧
            targetSupport G 0 h = pathWindow p 2 2) ∨
          (sourceSupport G 0 h = pathWindow p 2 2 ∧
            targetSupport G 0 h = pathWindow p 0 0)) := by
  obtain ⟨p, hpPath, hpLength, hpSupport⟩ :=
    exists_shortestPath_support_eq_evenRootSupport G 1 h hx hy (by
      simpa only [Nat.mul_one] using hDist)
  have hpDepth : p.length = 2 := by omega
  have hpShortest : p.length = G.graph.dist x y := by omega
  have hCards := child_support_cards_of_top_dist_eq_depth
    G 0 h hx hy (by simpa only [Nat.add_one, Nat.mul_one] using hDist)
  have hCover : p.support.toFinset =
      sourceSupport G 0 h ∪ centerSupport G 0 h ∪
        targetSupport G 0 h := by
    rw [hpSupport, evenRootSupport_succ_eq_threeSupports]
  have hSourceSubset : sourceSupport G 0 h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_left _ (Finset.mem_union_left _ hv)
  have hCenterSubset : centerSupport G 0 h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_left _ (Finset.mem_union_right _ hv)
  have hTargetSubset : targetSupport G 0 h ⊆ p.support.toFinset := by
    intro v hv
    rw [hCover]
    exact Finset.mem_union_right _ hv
  obtain ⟨a, haTwo, hSourceWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card 0 p hpShortest hpDepth
      (sourceSupport G 0 h) hSourceSubset (by simpa using hCards.1)
      (sourceSupport_induce_connected G 0 h)
  obtain ⟨b, hbTwo, hCenterWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card 0 p hpShortest hpDepth
      (centerSupport G 0 h) hCenterSubset (by simpa using hCards.2.1)
      (centerSupport_induce_connected G 0 h)
  obtain ⟨c, hcTwo, hTargetWindow⟩ :=
    exists_pathWindow_of_connected_subset_of_card 0 p hpShortest hpDepth
      (targetSupport G 0 h) hTargetSubset (by simpa using hCards.2.2)
      (targetSupport_induce_connected G 0 h)
  have hFirstMem : p.getVert 0 ∈ p.support.toFinset :=
    List.mem_toFinset.mpr (p.getVert_mem_support 0)
  have hLastMem : p.getVert 2 ∈ p.support.toFinset :=
    List.mem_toFinset.mpr (p.getVert_mem_support 2)
  rw [hCover, hSourceWindow, hCenterWindow, hTargetWindow,
    Finset.mem_union, Finset.mem_union] at hFirstMem hLastMem
  have hZeroStart : a = 0 ∨ b = 0 ∨ c = 0 := by
    rcases hFirstMem with (ha | hb) | hc
    · exact Or.inl (eq_zero_of_getVert_zero_mem_pathWindow
        0 p hpShortest hpDepth haTwo ha)
    · exact Or.inr (Or.inl (eq_zero_of_getVert_zero_mem_pathWindow
        0 p hpShortest hpDepth hbTwo hb))
    · exact Or.inr (Or.inr (eq_zero_of_getVert_zero_mem_pathWindow
        0 p hpShortest hpDepth hcTwo hc))
  have hTwoStart : a = 2 ∨ b = 2 ∨ c = 2 := by
    rcases hLastMem with (ha | hb) | hc
    · exact Or.inl (eq_two_of_getVert_end_mem_pathWindow
        0 p hpShortest hpDepth haTwo ha)
    · exact Or.inr (Or.inl (eq_two_of_getVert_end_mem_pathWindow
        0 p hpShortest hpDepth hbTwo hb))
    · exact Or.inr (Or.inr (eq_two_of_getVert_end_mem_pathWindow
        0 p hpShortest hpDepth hcTwo hc))
  have hbOne : b = 1 := by
    rcases (show b = 0 ∨ b = 1 ∨ b = 2 by omega) with hb | hb | hb
    · have hOuterTwo : a = 2 ∨ c = 2 := by aesop
      rcases hOuterTwo with ha | hc
      · have hCenterVertex : evenCenterStep G 0 h = p.getVert 0 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (evenCenterStep G 0 h) 0 (by
              simpa only [centerSupport, hb, Nat.zero_add] using hCenterWindow)
        have hSourceVertex :
            sourceOuterEndpoint (evenGraph G 0) h = p.getVert 2 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (sourceOuterEndpoint (evenGraph G 0) h) 2 (by
              simpa only [sourceSupport, ha, Nat.add_zero] using hSourceWindow)
        have hadj := center_adj_sourceOuterEndpoint (evenGraph G 0) h
        rw [hSourceVertex] at hadj
        change G.graph.Adj (evenCenterStep G 0 h)
          (p.getVert 2) at hadj
        rw [hCenterVertex] at hadj
        exact False.elim
          ((not_adj_getVert_zero_getVert_two_of_shortest_two
            p hpShortest hpDepth) hadj)
      · have hCenterVertex : evenCenterStep G 0 h = p.getVert 0 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (evenCenterStep G 0 h) 0 (by
              simpa only [centerSupport, hb, Nat.zero_add] using hCenterWindow)
        have hTargetVertex :
            targetOuterEndpoint (evenGraph G 0) h = p.getVert 2 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (targetOuterEndpoint (evenGraph G 0) h) 2 (by
              simpa only [targetSupport, hc, Nat.add_zero] using hTargetWindow)
        have hadj := center_adj_targetOuterEndpoint (evenGraph G 0) h
        rw [hTargetVertex] at hadj
        change G.graph.Adj (evenCenterStep G 0 h)
          (p.getVert 2) at hadj
        rw [hCenterVertex] at hadj
        exact False.elim
          ((not_adj_getVert_zero_getVert_two_of_shortest_two
            p hpShortest hpDepth) hadj)
    · exact hb
    · have hOuterZero : a = 0 ∨ c = 0 := by aesop
      rcases hOuterZero with ha | hc
      · have hCenterVertex : evenCenterStep G 0 h = p.getVert 2 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (evenCenterStep G 0 h) 2 (by
              simpa only [centerSupport, hb, Nat.add_zero] using hCenterWindow)
        have hSourceVertex :
            sourceOuterEndpoint (evenGraph G 0) h = p.getVert 0 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (sourceOuterEndpoint (evenGraph G 0) h) 0 (by
              simpa only [sourceSupport, ha, Nat.zero_add] using hSourceWindow)
        have hadj := center_adj_sourceOuterEndpoint (evenGraph G 0) h
        rw [hSourceVertex] at hadj
        change G.graph.Adj (evenCenterStep G 0 h)
          (p.getVert 0) at hadj
        rw [hCenterVertex] at hadj
        exact False.elim
          ((not_adj_getVert_zero_getVert_two_of_shortest_two
            p hpShortest hpDepth) hadj.symm)
      · have hCenterVertex : evenCenterStep G 0 h = p.getVert 2 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (evenCenterStep G 0 h) 2 (by
              simpa only [centerSupport, hb, Nat.add_zero] using hCenterWindow)
        have hTargetVertex :
            targetOuterEndpoint (evenGraph G 0) h = p.getVert 0 :=
          evenVertex_zero_eq_getVert_of_support_eq_pathWindow G p
            (targetOuterEndpoint (evenGraph G 0) h) 0 (by
              simpa only [targetSupport, hc, Nat.zero_add] using hTargetWindow)
        have hadj := center_adj_targetOuterEndpoint (evenGraph G 0) h
        rw [hTargetVertex] at hadj
        change G.graph.Adj (evenCenterStep G 0 h)
          (p.getVert 0) at hadj
        rw [hCenterVertex] at hadj
        exact False.elim
          ((not_adj_getVert_zero_getVert_two_of_shortest_two
            p hpShortest hpDepth) hadj.symm)
  have hOuterZero : a = 0 ∨ c = 0 := by aesop
  have hOuterTwo : a = 2 ∨ c = 2 := by aesop
  have hOuterOrder : (a = 0 ∧ c = 2) ∨ (a = 2 ∧ c = 0) := by
    rcases hOuterZero with ha | hc <;>
      rcases hOuterTwo with ha' | hc' <;> omega
  refine ⟨p, hpPath, hpDepth, hpSupport, ?_, ?_⟩
  · simpa only [hbOne, Nat.add_zero] using hCenterWindow
  · rcases hOuterOrder with h | h
    · left
      constructor
      · simpa only [h.1, Nat.add_zero] using hSourceWindow
      · simpa only [h.2, Nat.add_zero] using hTargetWindow
    · right
      constructor
      · simpa only [h.1, Nat.add_zero] using hSourceWindow
      · simpa only [h.2, Nat.add_zero] using hTargetWindow

/-- **Saturated even-window alignment.**  A top history whose support
contains vertices at the full depth distance has exactly the three
consecutive child windows of a shortest root path.  The outer windows are
unordered; the centre window is canonical. -/
theorem exists_shortestPath_window_alignment
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (h : EvenVertex G (m + 1)) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G (m + 1) h)
    (hy : y ∈ evenRootSupport G (m + 1) h)
    (hDist : G.graph.dist x y = 2 * (m + 1)) :
    ∃ p : G.graph.Walk x y,
      p.IsPath ∧ p.length = 2 * m + 2 ∧
        p.support.toFinset = evenRootSupport G (m + 1) h ∧
        centerSupport G m h = pathWindow p 1 (2 * m + 1) ∧
        ((sourceSupport G m h = pathWindow p 0 (2 * m) ∧
            targetSupport G m h = pathWindow p 2 (2 * m + 2)) ∨
          (sourceSupport G m h = pathWindow p 2 (2 * m + 2) ∧
            targetSupport G m h = pathWindow p 0 (2 * m))) := by
  cases m with
  | zero =>
      simpa only [Nat.zero_add, Nat.mul_zero, Nat.add_zero, Nat.mul_one] using
        exists_shortestPath_window_alignment_zero G h hx hy hDist
  | succ m =>
      exact exists_shortestPath_window_alignment_of_pos G (m + 1)
        (by omega) h hx hy hDist

end ILGTower.SaturatedWindowAlignment
