import Mathlib.Combinatorics.SimpleGraph.Metric
import Mathlib.Order.Interval.Finset.Nat

/-!
# Finite index intervals on a shortest path

This file isolates the coordinate API used by the saturated-history
argument.  A shortest walk gives its support a canonical coordinate: the
distance from its start.  That coordinate is injective on the support and
takes the value `i` at `p.getVert i`.  We prove that it transports bounded
path windows, their cardinalities, and their set differences exactly to
finite intervals of natural numbers.

The result is completely independent of line graphs and coherent algebras.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

noncomputable section

namespace ILGTower.ShortestPathInterval

/-! ## Path windows and their shortest-path coordinate -/

/-- The vertices of a walk whose indices lie in the inclusive interval
`[lo, hi]`.  The definition is total because `Walk.getVert` is total; useful
theorems below impose `hi ≤ p.length`. -/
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

/-- Every path window is contained in the finite support of the walk. -/
theorem pathWindow_subset_support
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (lo hi : Nat) :
    pathWindow p lo hi ⊆ p.support.toFinset := by
  intro v hv
  rw [mem_pathWindow] at hv
  obtain ⟨i, _hlo, _hhi, rfl⟩ := hv
  exact List.mem_toFinset.mpr (p.getVert_mem_support i)

/-- A shortest walk reaches its vertex of index `i` at distance exactly
`i` from its start. -/
theorem dist_start_getVert_of_length_eq_dist
    {X : Type*} {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {i : Nat} (hi : i ≤ p.length) :
    K.dist x (p.getVert i) = i := by
  have hprefix := SimpleGraph.length_eq_dist_of_subwalk hpLength
    (p.isSubwalk_take i)
  simpa [p.take_length, Nat.min_eq_left hi] using hprefix.symm

/-- The start-distance coordinate is injective on the support of a shortest
walk. -/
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

/-- On a shortest walk, membership of a bounded path window is exactly
membership of the corresponding index interval. -/
theorem getVert_mem_pathWindow_iff
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {i lo hi : Nat} (hiBound : hi ≤ p.length)
    (hiIndex : i ≤ p.length) :
    p.getVert i ∈ pathWindow p lo hi ↔ lo ≤ i ∧ i ≤ hi := by
  constructor
  · intro hv
    rw [mem_pathWindow] at hv
    obtain ⟨j, hjLo, hjHi, hji⟩ := hv
    have hjBound : j ≤ p.length := hjHi.trans hiBound
    have hdi := dist_start_getVert_of_length_eq_dist p hpLength hiIndex
    have hdj := dist_start_getVert_of_length_eq_dist p hpLength hjBound
    have hij : i = j := by
      rw [hji] at hdj
      omega
    simpa only [hij] using And.intro hjLo hjHi
  · rintro ⟨hlo, hhi⟩
    rw [mem_pathWindow]
    exact ⟨i, hlo, hhi, rfl⟩

/-- A bounded window of a shortest path has the expected cardinality. -/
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

/-- The full index interval is exactly the walk support. -/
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

/-! ## Transport to finite index intervals -/

/-- The start-distance image of a bounded window is the literal interval of
its indices.  This is the main bridge from graph-valued finsets to arithmetic
finsets. -/
theorem image_dist_pathWindow_eq_Icc
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {lo hi : Nat} (hhi : hi ≤ p.length) :
    (pathWindow p lo hi).image (K.dist x) = Finset.Icc lo hi := by
  ext k
  constructor
  · intro hk
    obtain ⟨v, hvWindow, hvk⟩ := Finset.mem_image.mp hk
    obtain ⟨i, hiLo, hiHi, hiv⟩ := (mem_pathWindow p lo hi).mp hvWindow
    have hiLength : i ≤ p.length := hiHi.trans hhi
    have hdist := dist_start_getVert_of_length_eq_dist p hpLength hiLength
    have hki : k = i := by
      rw [hiv, hvk] at hdist
      exact hdist
    rw [Finset.mem_Icc, hki]
    exact ⟨hiLo, hiHi⟩
  · intro hk
    have hkBounds := Finset.mem_Icc.mp hk
    have hkLength : k ≤ p.length := hkBounds.2.trans hhi
    refine Finset.mem_image.mpr ⟨p.getVert k, ?_, ?_⟩
    · exact (mem_pathWindow p lo hi).mpr
        ⟨k, hkBounds.1, hkBounds.2, rfl⟩
    · exact dist_start_getVert_of_length_eq_dist p hpLength hkLength

/-- Applying the start-distance coordinate preserves the cardinality of any
finite subset of a shortest-walk support. -/
theorem card_image_dist_eq_card_of_subset_support
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    (T : Finset X) (hSubset : T ⊆ p.support.toFinset) :
    (T.image (K.dist x)).card = T.card := by
  exact Finset.card_image_of_injOn
    ((dist_start_injOn_support_of_length_eq_dist p hpLength).mono
      (by
        intro v hv
        exact hSubset hv))

/-- On subsets of a shortest-walk support, the injective distance coordinate
commutes with finite set difference. -/
theorem image_dist_sdiff_eq
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    (A B : Finset X)
    (hA : A ⊆ p.support.toFinset)
    (hB : B ⊆ p.support.toFinset) :
    (A \ B).image (K.dist x) =
      A.image (K.dist x) \ B.image (K.dist x) := by
  ext k
  constructor
  · intro hk
    obtain ⟨a, haDiff, hak⟩ := Finset.mem_image.mp hk
    have ha := (Finset.mem_sdiff.mp haDiff).1
    have haNot := (Finset.mem_sdiff.mp haDiff).2
    rw [Finset.mem_sdiff]
    refine ⟨Finset.mem_image.mpr ⟨a, ha, hak⟩, ?_⟩
    intro hkB
    obtain ⟨b, hb, hbk⟩ := Finset.mem_image.mp hkB
    have hab : a = b :=
      (dist_start_injOn_support_of_length_eq_dist p hpLength)
        (hA ha) (hB hb) (hak.trans hbk.symm)
    exact haNot (hab ▸ hb)
  · intro hk
    have hkA := (Finset.mem_sdiff.mp hk).1
    have hkNotB := (Finset.mem_sdiff.mp hk).2
    obtain ⟨a, ha, hak⟩ := Finset.mem_image.mp hkA
    refine Finset.mem_image.mpr ⟨a, Finset.mem_sdiff.mpr ⟨ha, ?_⟩, hak⟩
    intro haB
    exact hkNotB (Finset.mem_image.mpr ⟨a, haB, hak⟩)

/-- Set difference of two bounded path windows has exactly the cardinality
of the corresponding difference of index intervals. -/
theorem card_pathWindow_sdiff_eq_card_Icc_sdiff
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpLength : p.length = K.dist x y)
    {lo hi lo' hi' : Nat}
    (hhi : hi ≤ p.length) (hhi' : hi' ≤ p.length) :
    (pathWindow p lo hi \ pathWindow p lo' hi').card =
      (Finset.Icc lo hi \ Finset.Icc lo' hi').card := by
  let A := pathWindow p lo hi
  let B := pathWindow p lo' hi'
  have hA : A ⊆ p.support.toFinset :=
    pathWindow_subset_support p lo hi
  have hB : B ⊆ p.support.toFinset :=
    pathWindow_subset_support p lo' hi'
  have hDiffSubset : A \ B ⊆ p.support.toFinset := by
    intro v hv
    exact hA (Finset.mem_sdiff.mp hv).1
  calc
    (A \ B).card = ((A \ B).image (K.dist x)).card := by
      symm
      exact card_image_dist_eq_card_of_subset_support
        p hpLength (A \ B) hDiffSubset
    _ = (A.image (K.dist x) \ B.image (K.dist x)).card := by
      rw [image_dist_sdiff_eq p hpLength A B hA hB]
    _ = (Finset.Icc lo hi \ Finset.Icc lo' hi').card := by
      rw [image_dist_pathWindow_eq_Icc p hpLength hhi,
        image_dist_pathWindow_eq_Icc p hpLength hhi']

/-! ## The two extreme deficiency-two windows -/

/-- For positive `r`, the left length-`r` index window loses exactly its
first two indices when compared with the right length-`r` window. -/
theorem Icc_zero_sdiff_two_eq_pair
    (r : Nat) (hr : 0 < r) :
    Finset.Icc 0 r \ Finset.Icc 2 (r + 2) = {0, 1} := by
  ext k
  simp only [Finset.mem_sdiff, Finset.mem_Icc, Finset.mem_insert,
    Finset.mem_singleton]
  omega

/-- Conversely, the right extreme window loses exactly its last two indices
when compared with the left extreme window. -/
theorem Icc_two_sdiff_zero_eq_last_pair
    (r : Nat) (hr : 0 < r) :
    Finset.Icc 2 (r + 2) \ Finset.Icc 0 r =
      Finset.Icc (r + 1) (r + 2) := by
  ext k
  simp only [Finset.mem_sdiff, Finset.mem_Icc]
  omega

/-- The left and right extreme `r+1`-vertex windows inside a shortest path
of length `r+2` differ by two vertices in the left-to-right direction. -/
theorem card_pathWindow_zero_sdiff_two_eq_two
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (hr : 0 < r) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2) :
    (pathWindow p 0 r \ pathWindow p 2 (r + 2)).card = 2 := by
  rw [card_pathWindow_sdiff_eq_card_Icc_sdiff p hpLength
      (by omega) (by omega),
    Icc_zero_sdiff_two_eq_pair r hr]
  simp

/-- The same two-vertex difference in the right-to-left direction. -/
theorem card_pathWindow_two_sdiff_zero_eq_two
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r : Nat) (hr : 0 < r) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + 2) :
    (pathWindow p 2 (r + 2) \ pathWindow p 0 r).card = 2 := by
  rw [card_pathWindow_sdiff_eq_card_Icc_sdiff p hpLength
      (by omega) (by omega),
    Icc_two_sdiff_zero_eq_last_pair r hr, Nat.card_Icc]
  omega

/-- Within a fixed bounded width, the starting index uniquely determines a
path window of a shortest walk. -/
theorem pathWindow_start_injective
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (r d : Nat) (p : K.Walk x y)
    (hpLength : p.length = K.dist x y)
    (hpDepth : p.length = r + d)
    {a b : Nat} (ha : a ≤ d) (hb : b ≤ d)
    (hEq : pathWindow p a (a + r) =
      pathWindow p b (b + r)) :
    a = b := by
  have haLength : a + r ≤ p.length := by
    rw [hpDepth]
    omega
  have hbLength : b + r ≤ p.length := by
    rw [hpDepth]
    omega
  have hImage := congrArg (Finset.image (K.dist x)) hEq
  rw [image_dist_pathWindow_eq_Icc p hpLength haLength,
    image_dist_pathWindow_eq_Icc p hpLength hbLength] at hImage
  have haMem : a ∈ Finset.Icc a (a + r) := by simp
  have hbLeA : b ≤ a := by
    have : a ∈ Finset.Icc b (b + r) := by
      rw [← hImage]
      exact haMem
    exact (Finset.mem_Icc.mp this).1
  have hbMem : b ∈ Finset.Icc b (b + r) := by simp
  have haLeB : a ≤ b := by
    have : b ∈ Finset.Icc a (a + r) := by
      rw [hImage]
      exact hbMem
    exact (Finset.mem_Icc.mp this).1
  exact Nat.le_antisymm haLeB hbLeA

end ILGTower.ShortestPathInterval
