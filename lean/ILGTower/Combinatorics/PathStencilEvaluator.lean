import Mathlib.Data.Fin.Rev
import ILGTower.Combinatorics.EndpointStencil
import ILGTower.Graph.ShortestPathInterval
import ILGTower.Graph.SaturatedWindowAlignment

/-!
# Evaluating finite stencils on shortest-path windows

This file is the graph/combinatorics semantics of the polynomial recurrence
in `EndpointStencil`.  A bounded window evaluator places coefficient `i` of
a stencil on the root vertex at local path position `i`.  It contains no
coherent algebra, matrix, or Weisfeiler--Leman construction.

The evaluator is integer-valued because endpoint stencils have integral
coefficients.  A pointwise real-valued wrapper is supplied for the later
matrix-row induction.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false

noncomputable section

namespace ILGTower.PathStencilEvaluator

open scoped BigOperators
open Polynomial
open ILGTower.EndpointStencil
open ILGTower.ShortestPathInterval

/-- The two independently developed path-window definitions are literally
the same finite image.  This bridge keeps this evaluator compatible with
the window returned by `SaturatedWindowAlignment` while the lightweight
coordinate lemmas remain available from `ShortestPathInterval`. -/
theorem pathWindow_eq_alignmentPathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (lo hi : Nat) :
    ILGTower.ShortestPathInterval.pathWindow p lo hi =
      ILGTower.SaturatedWindowAlignment.pathWindow p lo hi :=
  rfl

/-! ## The bounded graph row -/

/-- Place coefficient `i` of `q` at the vertex in local position `i` of the
path window beginning at `start`.  Exactly `width + 1` coefficients are
used. -/
noncomputable def windowRowEvaluator
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (start width : Nat) (q : Stencil) : X → ℤ :=
  fun v ↦
    ∑ i : Fin (width + 1),
      if p.getVert (start + i.1) = v then q.coeff i.1 else 0

/-- Pointwise real cast of `windowRowEvaluator`, ready to compare with the
real-valued matrix rows in the WL layer. -/
noncomputable def realWindowRowEvaluator
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (start width : Nat) (q : Stencil) : X → ℝ :=
  fun v ↦ (windowRowEvaluator p start width q v : ℝ)

@[simp]
theorem windowRowEvaluator_zero
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (start width : Nat) :
    windowRowEvaluator p start width 0 = 0 := by
  funext v
  simp [windowRowEvaluator]

theorem windowRowEvaluator_add
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (start width : Nat) (q r : Stencil) :
    windowRowEvaluator p start width (q + r) =
      windowRowEvaluator p start width q +
        windowRowEvaluator p start width r := by
  funext v
  simp only [windowRowEvaluator, Pi.add_apply, Polynomial.coeff_add]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _hi
  by_cases hiv : p.getVert (start + i.1) = v <;> simp [hiv]

/-! ## Exact evaluation at a path coordinate -/

/-- On a shortest walk, a bounded evaluator really sends coefficient `i`
to the unique vertex at local position `i`. -/
theorem windowRowEvaluator_getVert
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start width : Nat) (q : Stencil)
    (hBound : start + width ≤ p.length)
    {i : Nat} (hi : i ≤ width) :
    windowRowEvaluator p start width q
        (p.getVert (start + i)) = q.coeff i := by
  classical
  let iFin : Fin (width + 1) := ⟨i, by omega⟩
  unfold windowRowEvaluator
  rw [Finset.sum_eq_single iFin]
  · simp [iFin]
  · intro j _hj hji
    have hjLe : j.1 ≤ width := by omega
    have hStartJ : start + j.1 ≤ p.length := by omega
    have hStartI : start + i ≤ p.length := by omega
    have hne : p.getVert (start + j.1) ≠
        p.getVert (start + i) := by
      intro hget
      have hdj := dist_start_getVert_of_length_eq_dist
        p hpShortest hStartJ
      have hdi := dist_start_getVert_of_length_eq_dist
        p hpShortest hStartI
      rw [hget] at hdj
      have hval : j.1 = i := by omega
      exact hji (Fin.ext hval)
    simp [hne]
  · simp

/-- The evaluator vanishes away from its finite path window. -/
theorem windowRowEvaluator_eq_zero_of_not_mem_pathWindow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (start width : Nat) (q : Stencil)
    (hv : v ∉ ILGTower.SaturatedWindowAlignment.pathWindow
      p start (start + width)) :
    windowRowEvaluator p start width q v = 0 := by
  classical
  unfold windowRowEvaluator
  apply Finset.sum_eq_zero
  intro i _hi
  have hne : p.getVert (start + i.1) ≠ v := by
    intro hget
    apply hv
    rw [ILGTower.SaturatedWindowAlignment.mem_pathWindow]
    exact ⟨start + i.1, by omega, by omega, hget⟩
  simp [hne]

/-- Coordinate form allowing an arbitrary global position. -/
theorem windowRowEvaluator_getVert_eq_ite
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start width : Nat) (q : Stencil)
    (hBound : start + width ≤ p.length)
    {j : Nat} (hj : j ≤ p.length) :
    windowRowEvaluator p start width q (p.getVert j) =
      if start ≤ j ∧ j ≤ start + width
      then q.coeff (j - start) else 0 := by
  by_cases hWindow : start ≤ j ∧ j ≤ start + width
  · rw [if_pos hWindow]
    have hLocal : j - start ≤ width := by omega
    have hIndex : start + (j - start) = j := by omega
    simpa only [hIndex] using
      windowRowEvaluator_getVert p hpShortest start width q
        hBound hLocal
  · rw [if_neg hWindow]
    classical
    unfold windowRowEvaluator
    apply Finset.sum_eq_zero
    intro i _hi
    have hiLe : i.1 ≤ width := by omega
    have hStartI : start + i.1 ≤ p.length := by omega
    have hne : p.getVert (start + i.1) ≠ p.getVert j := by
      intro hget
      have hdi := dist_start_getVert_of_length_eq_dist
        p hpShortest hStartI
      have hdj := dist_start_getVert_of_length_eq_dist
        p hpShortest hj
      rw [hget] at hdi
      apply hWindow
      constructor <;> omega
    simp [hne]

/-! ## Endpoint and alternating graph semantics -/

/-- A monomial places one unit at its selected local path position. -/
theorem windowRowEvaluator_X_pow
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (start width k : Nat) (hk : k ≤ width) :
    windowRowEvaluator p start width (z ^ k) v =
      if p.getVert (start + k) = v then 1 else 0 := by
  classical
  let kFin : Fin (width + 1) := ⟨k, by omega⟩
  unfold windowRowEvaluator
  rw [Finset.sum_eq_single kFin]
  · simp [kFin]
  · intro i _hi hik
    have hval : i.1 ≠ k := by
      intro h
      exact hik (Fin.ext h)
    simp [Polynomial.coeff_X_pow, hval]
  · simp

/-- Evaluating `1 + z^width` gives exactly the two endpoint indicators of
the path window (twice the same indicator when `width = 0`). -/
theorem windowRow_endpointPolynomial
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (start width : Nat) :
    windowRowEvaluator p start width (1 + z ^ width) v =
      (if p.getVert start = v then 1 else 0) +
        (if p.getVert (start + width) = v then 1 else 0) := by
  have hOne := windowRowEvaluator_X_pow
    (v := v) p start width 0 (Nat.zero_le _)
  have hEnd := windowRowEvaluator_X_pow
    (v := v) p start width width le_rfl
  have hOne' :
      windowRowEvaluator p start width 1 v =
        if p.getVert start = v then 1 else 0 := by
    simpa only [pow_zero, Nat.add_zero] using hOne
  calc
    windowRowEvaluator p start width (1 + z ^ width) v =
        windowRowEvaluator p start width 1 v +
          windowRowEvaluator p start width (z ^ width) v := by
      simpa only [Pi.add_apply] using congrFun
        (windowRowEvaluator_add p start width 1 (z ^ width)) v
    _ = _ := by
      rw [hOne', hEnd]

/-- A subwindow of a shortest walk is itself shortest.  In particular, the
distance from the start of a window to its local position `i` is `i`. -/
theorem dist_getVert_add_of_length_eq_dist
    {X : Type*} {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    {start i : Nat} (hBound : start + i ≤ p.length) :
    K.dist (p.getVert start) (p.getVert (start + i)) = i := by
  have hDropShortest : (p.drop start).length =
      K.dist (p.getVert start) y :=
    SimpleGraph.length_eq_dist_of_subwalk hpShortest
      (p.isSubwalk_drop start)
  have hiDrop : i ≤ (p.drop start).length := by
    rw [SimpleGraph.Walk.drop_length]
    omega
  have hdist := dist_start_getVert_of_length_eq_dist
    (p.drop start) hDropShortest hiDrop
  simpa only [SimpleGraph.Walk.drop_getVert] using hdist

/-- At local position `i`, the alternating stencil has value `(-1)^i`. -/
theorem windowRow_alternating_getVert
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start width : Nat) (hBound : start + width ≤ p.length)
    {i : Nat} (hi : i ≤ width) :
    windowRowEvaluator p start width (alternatingStencil width)
        (p.getVert (start + i)) = (-1 : ℤ) ^ i := by
  rw [windowRowEvaluator_getVert p hpShortest start width
    (alternatingStencil width) hBound hi,
    coeff_alternatingStencil, if_pos hi]

/-- **Alternating path-window semantics.**  On the window, the evaluator is
the sign determined by distance from its first vertex; off the window it is
zero. -/
theorem windowRow_alternatingStencil
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start width : Nat) (hBound : start + width ≤ p.length) :
    windowRowEvaluator p start width (alternatingStencil width) v =
      if v ∈ ILGTower.SaturatedWindowAlignment.pathWindow
        p start (start + width)
      then (-1 : ℤ) ^ K.dist (p.getVert start) v else 0 := by
  by_cases hv : v ∈ ILGTower.SaturatedWindowAlignment.pathWindow
      p start (start + width)
  · rw [if_pos hv]
    obtain ⟨j, hjStart, hjEnd, hget⟩ :=
      (ILGTower.SaturatedWindowAlignment.mem_pathWindow
        p start (start + width)).mp hv
    let i := j - start
    have hi : i ≤ width := by omega
    have hji : start + i = j := by omega
    have hlocal : p.getVert (start + i) = v := by
      rw [hji]
      exact hget
    have hdist : K.dist (p.getVert start) v = i := by
      rw [← hlocal]
      exact dist_getVert_add_of_length_eq_dist p hpShortest (by omega)
    calc
      windowRowEvaluator p start width (alternatingStencil width) v =
          windowRowEvaluator p start width (alternatingStencil width)
            (p.getVert (start + i)) := congrArg _ hlocal.symm
      _ = (-1 : ℤ) ^ i :=
        windowRow_alternating_getVert p hpShortest start width hBound hi
      _ = (-1 : ℤ) ^ K.dist (p.getVert start) v := by rw [hdist]
  · rw [if_neg hv]
    exact windowRowEvaluator_eq_zero_of_not_mem_pathWindow
      p start width (alternatingStencil width) hv

/-! ## Coefficient form of the two-state recurrence -/

private theorem coeff_endpointPolynomial (n k : Nat) :
    (1 + z ^ n : Stencil).coeff k =
      (if k = 0 then 1 else 0) + (if k = n then 1 else 0) := by
  simp [Polynomial.coeff_add, Polynomial.coeff_one,
    Polynomial.coeff_X_pow]

private theorem coeff_endpointPolynomial_eq_zero_of_lt
    {n k : Nat} (h : n < k) :
    (1 + z ^ n : Stencil).coeff k = 0 := by
  rw [coeff_endpointPolynomial]
  have hk0 : k ≠ 0 := by omega
  have hkn : k ≠ n := by omega
  simp [hk0, hkn]

private theorem coeff_alternatingStencil_eq_zero_of_lt
    {n k : Nat} (h : n < k) :
    (alternatingStencil n).coeff k = 0 := by
  rw [coeff_alternatingStencil, if_neg (by omega)]

/-- Coefficientwise `1,2,1` form of the endpoint transition, including the
finite-window cutoffs. -/
theorem coeff_endpointStep_oneTwoOne (m k : Nat)
    (hk : k ≤ 2 * m + 2) :
    (if k ≤ 2 * m then (alternatingStencil (2 * m)).coeff k else 0) +
        2 *
          (if 1 ≤ k ∧ k ≤ 2 * m + 1
            then (alternatingStencil (2 * m)).coeff (k - 1) else 0) +
        (if 2 ≤ k
            then (alternatingStencil (2 * m)).coeff (k - 2) else 0) -
        (if 1 ≤ k ∧ k ≤ 2 * m + 1
            then (1 + z ^ (2 * m) : Stencil).coeff (k - 1) else 0) =
      (1 + z ^ (2 * m + 2) : Stencil).coeff k := by
  let V := alternatingStencil (2 * m)
  let U : Stencil := 1 + z ^ (2 * m)
  have hV0 : (if k ≤ 2 * m then V.coeff k else 0) = V.coeff k := by
    by_cases hkn : k ≤ 2 * m
    · rw [if_pos hkn]
    · rw [if_neg hkn]
      exact (coeff_alternatingStencil_eq_zero_of_lt
        (n := 2 * m) (k := k) (by omega)).symm
  have hV1 :
      (if 1 ≤ k ∧ k ≤ 2 * m + 1 then V.coeff (k - 1) else 0) =
        if 1 ≤ k then V.coeff (k - 1) else 0 := by
    by_cases hk1 : 1 ≤ k
    · rw [if_pos hk1]
      by_cases hku : k ≤ 2 * m + 1
      · rw [if_pos ⟨hk1, hku⟩]
      · rw [if_neg (fun h ↦ hku h.2)]
        exact (coeff_alternatingStencil_eq_zero_of_lt
          (n := 2 * m) (k := k - 1) (by omega)).symm
    · rw [if_neg hk1, if_neg (fun h ↦ hk1 h.1)]
  have hU1 :
      (if 1 ≤ k ∧ k ≤ 2 * m + 1 then U.coeff (k - 1) else 0) =
        if 1 ≤ k then U.coeff (k - 1) else 0 := by
    by_cases hk1 : 1 ≤ k
    · rw [if_pos hk1]
      by_cases hku : k ≤ 2 * m + 1
      · rw [if_pos ⟨hk1, hku⟩]
      · rw [if_neg (fun h ↦ hku h.2)]
        exact (coeff_endpointPolynomial_eq_zero_of_lt
          (n := 2 * m) (k := k - 1) (by omega)).symm
    · rw [if_neg hk1, if_neg (fun h ↦ hk1 h.1)]
  have hOneTwoOne :
      ((1 + z) ^ 2 * V).coeff k =
        V.coeff k + 2 * (z * V).coeff k + (z ^ 2 * V).coeff k := by
    have hpoly : (1 + z) ^ 2 * V = V + 2 * (z * V) + z ^ 2 * V := by
      ring
    rw [hpoly]
    simp only [Polynomial.coeff_add, Polynomial.coeff_ofNat_mul]
  have hShiftOneV :
      (z * V).coeff k = if 1 ≤ k then V.coeff (k - 1) else 0 := by
    simpa only [pow_one] using Polynomial.coeff_X_pow_mul' V 1 k
  have hShiftTwoV :
      (z ^ 2 * V).coeff k = if 2 ≤ k then V.coeff (k - 2) else 0 := by
    exact Polynomial.coeff_X_pow_mul' V 2 k
  have hShiftOneU :
      (z * U).coeff k = if 1 ≤ k then U.coeff (k - 1) else 0 := by
    simpa only [pow_one] using Polynomial.coeff_X_pow_mul' U 1 k
  have hstep := congrArg (fun q : Stencil ↦ q.coeff k)
    (even_endpoint_step_identity m)
  rw [Polynomial.coeff_sub, hOneTwoOne, hShiftOneV,
    hShiftTwoV, hShiftOneU] at hstep
  simpa only [V, U, hV0, hV1, hU1] using hstep

/-- Coefficientwise form of the alternating transition, again with the
middle child interpreted as a bounded shifted window. -/
theorem coeff_alternatingStep (m k : Nat)
    (hk : k ≤ 2 * m + 2) :
    (1 + z ^ (2 * m + 2) : Stencil).coeff k -
        (if 1 ≤ k ∧ k ≤ 2 * m + 1
          then (alternatingStencil (2 * m)).coeff (k - 1) else 0) =
      (alternatingStencil (2 * m + 2)).coeff k := by
  let V := alternatingStencil (2 * m)
  have hV1 :
      (if 1 ≤ k ∧ k ≤ 2 * m + 1 then V.coeff (k - 1) else 0) =
        if 1 ≤ k then V.coeff (k - 1) else 0 := by
    by_cases hk1 : 1 ≤ k
    · rw [if_pos hk1]
      by_cases hku : k ≤ 2 * m + 1
      · rw [if_pos ⟨hk1, hku⟩]
      · rw [if_neg (fun h ↦ hku h.2)]
        exact (coeff_alternatingStencil_eq_zero_of_lt
          (n := 2 * m) (k := k - 1) (by omega)).symm
    · rw [if_neg hk1, if_neg (fun h ↦ hk1 h.1)]
  have hShiftOneV :
      (z * V).coeff k = if 1 ≤ k then V.coeff (k - 1) else 0 := by
    simpa only [pow_one] using Polynomial.coeff_X_pow_mul' V 1 k
  have hstep := congrArg (fun q : Stencil ↦ q.coeff k)
    (alternating_step_identity m)
  rw [Polynomial.coeff_sub, hShiftOneV] at hstep
  simpa only [V, hV1] using hstep

/-! ## Exact overlapping-window transitions -/

/-- **Graph-level `1,2,1` endpoint transition.**  Three consecutive
width-`2m` alternating windows, with weights `1,2,1`, minus the endpoint
row on the middle window, give the endpoint row on their width-`2m+2`
union. -/
theorem windowRow_endpointStep_oneTwoOne
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start m : Nat) (hBound : start + (2 * m + 2) ≤ p.length) :
    windowRowEvaluator p start (2 * m) (alternatingStencil (2 * m)) v +
        2 * windowRowEvaluator p (start + 1) (2 * m)
          (alternatingStencil (2 * m)) v +
        windowRowEvaluator p (start + 2) (2 * m)
          (alternatingStencil (2 * m)) v -
        windowRowEvaluator p (start + 1) (2 * m)
          (1 + z ^ (2 * m)) v =
      windowRowEvaluator p start (2 * m + 2)
        (1 + z ^ (2 * m + 2)) v := by
  let n := 2 * m
  by_cases hv : v ∈ ILGTower.SaturatedWindowAlignment.pathWindow
      p start (start + (n + 2))
  · obtain ⟨j, hjStart, hjEnd, hget⟩ :=
      (ILGTower.SaturatedWindowAlignment.mem_pathWindow
        p start (start + (n + 2))).mp hv
    have hjLength : j ≤ p.length := by omega
    let k := j - start
    have hk : k ≤ n + 2 := by omega
    have hSourceBound : start + n ≤ p.length := by omega
    have hCenterBound : start + 1 + n ≤ p.length := by omega
    have hTargetBound : start + 2 + n ≤ p.length := by omega
    rw [← hget]
    rw [windowRowEvaluator_getVert_eq_ite p hpShortest start n
        (alternatingStencil n) hSourceBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest (start + 1) n
        (alternatingStencil n) hCenterBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest (start + 2) n
        (alternatingStencil n) hTargetBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest (start + 1) n
        (1 + z ^ n) hCenterBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest start (n + 2)
        (1 + z ^ (n + 2)) hBound hjLength]
    have hSource :
        (start ≤ j ∧ j ≤ start + n) ↔ k ≤ n := by
      dsimp only [k]
      omega
    have hCenter :
        (start + 1 ≤ j ∧ j ≤ start + 1 + n) ↔
          1 ≤ k ∧ k ≤ n + 1 := by
      dsimp only [k]
      omega
    have hTarget :
        (start + 2 ≤ j ∧ j ≤ start + 2 + n) ↔ 2 ≤ k := by
      dsimp only [k, n]
      omega
    have hParent : start ≤ j ∧ j ≤ start + (n + 2) :=
      ⟨hjStart, hjEnd⟩
    have hSub0 : j - start = k := rfl
    have hSub1 : j - (start + 1) = k - 1 := by
      dsimp only [k]
      omega
    have hSub2 : j - (start + 2) = k - 2 := by
      dsimp only [k]
      omega
    rw [if_pos hParent]
    simp only [hSource, hCenter, hTarget, hSub0, hSub1, hSub2]
    simpa only [n] using coeff_endpointStep_oneTwoOne m k (by simpa [n] using hk)
  · have hSourceNot :
        v ∉ ILGTower.SaturatedWindowAlignment.pathWindow
          p start (start + n) := by
      intro h
      apply hv
      rw [ILGTower.SaturatedWindowAlignment.mem_pathWindow] at h ⊢
      obtain ⟨j, hjs, hje, hget⟩ := h
      exact ⟨j, hjs, by omega, hget⟩
    have hCenterNot :
        v ∉ ILGTower.SaturatedWindowAlignment.pathWindow
          p (start + 1) (start + 1 + n) := by
      intro h
      apply hv
      rw [ILGTower.SaturatedWindowAlignment.mem_pathWindow] at h ⊢
      obtain ⟨j, hjs, hje, hget⟩ := h
      exact ⟨j, by omega, by omega, hget⟩
    have hTargetNot :
        v ∉ ILGTower.SaturatedWindowAlignment.pathWindow
          p (start + 2) (start + 2 + n) := by
      intro h
      apply hv
      rw [ILGTower.SaturatedWindowAlignment.mem_pathWindow] at h ⊢
      obtain ⟨j, hjs, hje, hget⟩ := h
      exact ⟨j, by omega, by omega, hget⟩
    rw [windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p start n (alternatingStencil n) hSourceNot,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p (start + 1) n (alternatingStencil n) hCenterNot,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p (start + 2) n (alternatingStencil n) hTargetNot,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p (start + 1) n (1 + z ^ n) hCenterNot,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p start (n + 2) (1 + z ^ (n + 2)) hv]
    ring

/-- **Graph-level alternating transition.**  Subtracting the old
alternating row on the middle window from the new endpoint row gives the
alternating row on the union window. -/
theorem windowRow_alternatingStep
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start m : Nat) (hBound : start + (2 * m + 2) ≤ p.length) :
    windowRowEvaluator p start (2 * m + 2)
          (1 + z ^ (2 * m + 2)) v -
        windowRowEvaluator p (start + 1) (2 * m)
          (alternatingStencil (2 * m)) v =
      windowRowEvaluator p start (2 * m + 2)
        (alternatingStencil (2 * m + 2)) v := by
  let n := 2 * m
  by_cases hv : v ∈ ILGTower.SaturatedWindowAlignment.pathWindow
      p start (start + (n + 2))
  · obtain ⟨j, hjStart, hjEnd, hget⟩ :=
      (ILGTower.SaturatedWindowAlignment.mem_pathWindow
        p start (start + (n + 2))).mp hv
    have hjLength : j ≤ p.length := by omega
    let k := j - start
    have hk : k ≤ n + 2 := by omega
    have hCenterBound : start + 1 + n ≤ p.length := by omega
    rw [← hget]
    rw [windowRowEvaluator_getVert_eq_ite p hpShortest start (n + 2)
        (1 + z ^ (n + 2)) hBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest (start + 1) n
        (alternatingStencil n) hCenterBound hjLength,
      windowRowEvaluator_getVert_eq_ite p hpShortest start (n + 2)
        (alternatingStencil (n + 2)) hBound hjLength]
    have hCenter :
        (start + 1 ≤ j ∧ j ≤ start + 1 + n) ↔
          1 ≤ k ∧ k ≤ n + 1 := by
      dsimp only [k]
      omega
    have hParent : start ≤ j ∧ j ≤ start + (n + 2) :=
      ⟨hjStart, hjEnd⟩
    have hSub0 : j - start = k := rfl
    have hSub1 : j - (start + 1) = k - 1 := by
      dsimp only [k]
      omega
    simp only [if_pos hParent]
    simp only [hCenter, hSub0, hSub1]
    simpa only [n] using coeff_alternatingStep m k (by simpa [n] using hk)
  · have hCenterNot :
        v ∉ ILGTower.SaturatedWindowAlignment.pathWindow
          p (start + 1) (start + 1 + n) := by
      intro h
      apply hv
      rw [ILGTower.SaturatedWindowAlignment.mem_pathWindow] at h ⊢
      obtain ⟨j, hjs, hje, hget⟩ := h
      exact ⟨j, by omega, by omega, hget⟩
    rw [windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p start (n + 2) (1 + z ^ (n + 2)) hv,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p (start + 1) n (alternatingStencil n) hCenterNot,
      windowRowEvaluator_eq_zero_of_not_mem_pathWindow
        p start (n + 2) (alternatingStencil (n + 2)) hv]
    ring

/-! ## Even-length reversal invariance -/

/-- Reversing an even alternating coefficient list does not change it. -/
theorem coeff_alternatingStencil_reverse_even
    (width i : Nat) (hEven : Even width) (hi : i ≤ width) :
    (alternatingStencil width).coeff (width - i) =
      (alternatingStencil width).coeff i := by
  rw [coeff_alternatingStencil, if_pos (Nat.sub_le _ _)]
  rw [coeff_alternatingStencil, if_pos hi]
  by_cases hiEven : Even i
  · have hSubEven : Even (width - i) :=
      (Nat.even_sub hi).2 (by simp [hEven, hiEven])
    rw [hSubEven.neg_one_pow, hiEven.neg_one_pow]
  · have hiOdd : Odd i := Nat.not_even_iff_odd.mp hiEven
    have hSubNotEven : ¬Even (width - i) := by
      intro hSubEven
      have hParity := (Nat.even_sub hi).1 hSubEven
      exact hiEven (hParity.mp hEven)
    have hSubOdd : Odd (width - i) :=
      Nat.not_even_iff_odd.mp hSubNotEven
    rw [hSubOdd.neg_one_pow, hiOdd.neg_one_pow]

/-- **Bounded reversal invariance.**  Reversing the ambient path sends an
even alternating window to the same graph row, with the reflected starting
index.  No shortestness assumption is needed for this reindexing identity. -/
theorem windowRow_alternatingStencil_reverse_even
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (start width : Nat)
    (hBound : start + width ≤ p.length) (hEven : Even width) :
    windowRowEvaluator p start width (alternatingStencil width) =
      windowRowEvaluator p.reverse (p.length - (start + width)) width
        (alternatingStencil width) := by
  funext v
  unfold windowRowEvaluator
  let reverseSummand : Fin (width + 1) → ℤ := fun i ↦
    if p.reverse.getVert
        (p.length - (start + width) + i.1) = v
    then (alternatingStencil width).coeff i.1 else 0
  calc
    (∑ i : Fin (width + 1),
        if p.getVert (start + i.1) = v
        then (alternatingStencil width).coeff i.1 else 0) =
        ∑ i : Fin (width + 1), reverseSummand i.rev := by
      apply Finset.sum_congr rfl
      intro i _hi
      have hiLe : i.1 ≤ width := by omega
      have hRevSum : i.1 + i.rev.1 = width := Fin.add_rev_cast i
      have hRevVal : i.rev.1 = width - i.1 := by omega
      have hIndex :
          p.length -
              (p.length - (start + width) + i.rev.1) =
            start + i.1 := by
        omega
      have hGet :
          p.reverse.getVert
              (p.length - (start + width) + i.rev.1) =
            p.getVert (start + i.1) := by
        rw [SimpleGraph.Walk.getVert_reverse, hIndex]
      have hCoeff :
          (alternatingStencil width).coeff i.rev.1 =
            (alternatingStencil width).coeff i.1 := by
        rw [hRevVal]
        exact coeff_alternatingStencil_reverse_even width i.1 hEven hiLe
      simp only [reverseSummand, hGet, hCoeff]
    _ = ∑ i : Fin (width + 1), reverseSummand i :=
      Equiv.sum_comp Fin.revPerm reverseSummand

/-- Full-path specialization of even reversal invariance. -/
theorem windowRow_alternatingStencil_reverse_even_full
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hEven : Even p.length) :
    windowRowEvaluator p 0 p.length (alternatingStencil p.length) =
    windowRowEvaluator p.reverse 0 p.length
        (alternatingStencil p.length) := by
  simpa only [Nat.zero_add, Nat.sub_self] using
    windowRow_alternatingStencil_reverse_even
      p 0 p.length (by omega) hEven

/-! ## Real-valued graph bridges -/

theorem real_windowRow_endpointPolynomial
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (start width : Nat) :
    realWindowRowEvaluator p start width (1 + z ^ width) v =
      (if p.getVert start = v then 1 else 0) +
        (if p.getVert (start + width) = v then 1 else 0) := by
  unfold realWindowRowEvaluator
  rw [windowRow_endpointPolynomial]
  simp

theorem real_windowRow_alternatingStencil
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start width : Nat) (hBound : start + width ≤ p.length) :
    realWindowRowEvaluator p start width (alternatingStencil width) v =
      if v ∈ ILGTower.SaturatedWindowAlignment.pathWindow
        p start (start + width)
      then (-1 : ℝ) ^ K.dist (p.getVert start) v else 0 := by
  unfold realWindowRowEvaluator
  rw [windowRow_alternatingStencil p hpShortest start width hBound]
  split_ifs <;> simp

/-- Real-valued `1,2,1` endpoint transition. -/
theorem real_windowRow_endpointStep_oneTwoOne
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start m : Nat) (hBound : start + (2 * m + 2) ≤ p.length) :
    realWindowRowEvaluator p start (2 * m)
          (alternatingStencil (2 * m)) v +
        2 * realWindowRowEvaluator p (start + 1) (2 * m)
          (alternatingStencil (2 * m)) v +
        realWindowRowEvaluator p (start + 2) (2 * m)
          (alternatingStencil (2 * m)) v -
        realWindowRowEvaluator p (start + 1) (2 * m)
          (1 + z ^ (2 * m)) v =
      realWindowRowEvaluator p start (2 * m + 2)
        (1 + z ^ (2 * m + 2)) v := by
  unfold realWindowRowEvaluator
  exact_mod_cast windowRow_endpointStep_oneTwoOne
    p hpShortest start m hBound (v := v)

/-- Real-valued alternating transition. -/
theorem real_windowRow_alternatingStep
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y v : X}
    (p : K.Walk x y) (hpShortest : p.length = K.dist x y)
    (start m : Nat) (hBound : start + (2 * m + 2) ≤ p.length) :
    realWindowRowEvaluator p start (2 * m + 2)
          (1 + z ^ (2 * m + 2)) v -
        realWindowRowEvaluator p (start + 1) (2 * m)
          (alternatingStencil (2 * m)) v =
      realWindowRowEvaluator p start (2 * m + 2)
        (alternatingStencil (2 * m + 2)) v := by
  unfold realWindowRowEvaluator
  exact_mod_cast windowRow_alternatingStep
    p hpShortest start m hBound (v := v)

/-- Real-valued full-path reversal invariance. -/
theorem real_windowRow_alternatingStencil_reverse_even_full
    {X : Type*} [DecidableEq X] {K : SimpleGraph X} {x y : X}
    (p : K.Walk x y) (hEven : Even p.length) :
    realWindowRowEvaluator p 0 p.length (alternatingStencil p.length) =
      realWindowRowEvaluator p.reverse 0 p.length
        (alternatingStencil p.length) := by
  funext v
  unfold realWindowRowEvaluator
  rw [congrFun
    (windowRow_alternatingStencil_reverse_even_full p hEven) v]

end ILGTower.PathStencilEvaluator
