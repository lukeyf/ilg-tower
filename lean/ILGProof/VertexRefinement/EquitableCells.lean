import ILGProof.VertexRefinement.Exact

/-!
# Matched equitable cells

A common equitable cell system is a compact certificate that two colored
graphs have identical ordinary `1`-WL histograms at every round.  This file
proves that certificate once, so finite witnesses need only verify cell sizes,
neighbor-cell profiles, and the initial colors.
-/

set_option autoImplicit false

namespace ILGProof.VertexRefinement

universe u v q r

variable {X : Type u} {Y : Type q} {K : Type r} {C : Type v}

/-- Two colorings agree whenever their vertices carry the same cell label. -/
def MatchedByCells (cellG : X -> K) (cellH : Y -> K)
    (colorG : X -> C) (colorH : Y -> C) : Prop :=
  forall x y, cellG x = cellH y -> colorG x = colorH y

/-- Matched colors are constant on every left-hand cell when all right-hand
cells are realized. -/
theorem MatchedByCells.left_const
    {cellG : X -> K} {cellH : Y -> K}
    {colorG : X -> C} {colorH : Y -> C}
    (hmatch : MatchedByCells cellG cellH colorG colorH)
    (hsurjH : Function.Surjective cellH)
    {x x' : X} (hcell : cellG x = cellG x') :
    colorG x = colorG x' := by
  obtain ⟨y, hy⟩ := hsurjH (cellG x)
  calc
    colorG x = colorH y := hmatch x y hy.symm
    _ = colorG x' := (hmatch x' y (hcell ▸ hy.symm)).symm

/-- Matched colors are constant on every right-hand cell when all left-hand
cells are realized. -/
theorem MatchedByCells.right_const
    {cellG : X -> K} {cellH : Y -> K}
    {colorG : X -> C} {colorH : Y -> C}
    (hmatch : MatchedByCells cellG cellH colorG colorH)
    (hsurjG : Function.Surjective cellG)
    {y y' : Y} (hcell : cellH y = cellH y') :
    colorH y = colorH y' := by
  obtain ⟨x, hx⟩ := hsurjG (cellH y)
  calc
    colorH y = colorG x := (hmatch x y hx).symm
    _ = colorH y' := hmatch x y' (hx.trans hcell)

/-- Equal cell histograms turn cellwise matched colors into equal color
histograms. -/
theorem sameColorHistogram_of_matchedByCells
    [Fintype X] [Fintype Y]
    (cellG : X -> K) (cellH : Y -> K)
    (hsurjG : Function.Surjective cellG)
    (hsurjH : Function.Surjective cellH)
    (hcellHistogram : SameColorHistogram cellG cellH)
    (colorG : X -> C) (colorH : Y -> C)
    (hmatch : MatchedByCells cellG cellH colorG colorH) :
    SameColorHistogram colorG colorH := by
  classical
  let repG : K -> X := fun k => Classical.choose (hsurjG k)
  have hrepG (k : K) : cellG (repG k) = k :=
    Classical.choose_spec (hsurjG k)
  let signature : K -> C := fun k => colorG (repG k)
  have hfactorG (x : X) : colorG x = signature (cellG x) := by
    apply hmatch.left_const hsurjH
    exact (hrepG (cellG x)).symm
  have hfactorH (y : Y) : colorH y = signature (cellH y) := by
    exact (hmatch (repG (cellH y)) y (hrepG (cellH y))).symm
  calc
    colorHistogram colorG =
        colorHistogram (fun x => signature (cellG x)) := by
      congr 1
      funext x
      exact hfactorG x
    _ = (colorHistogram cellG).map signature := by
      simp [colorHistogram, Multiset.map_map]
    _ = (colorHistogram cellH).map signature := by
      rw [hcellHistogram]
    _ = colorHistogram (fun y => signature (cellH y)) := by
      simp [colorHistogram, Multiset.map_map]
    _ = colorHistogram colorH := by
      congr 1
      funext y
      exact (hfactorH y).symm

/-- A matched equitable cell system remains matched after one exact
refinement round. -/
theorem matchedByCells_exactVertexRefinement
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (cellG : X -> K) (cellH : Y -> K)
    (hsurjG : Function.Surjective cellG)
    (hsurjH : Function.Surjective cellH)
    (hneighbors : forall x y, cellG x = cellH y ->
      neighborColorMultiset G cellG x = neighborColorMultiset H cellH y)
    (colorG : X -> C) (colorH : Y -> C)
    (hmatch : MatchedByCells cellG cellH colorG colorH) :
    MatchedByCells cellG cellH
      (exactVertexRefinement G colorG) (exactVertexRefinement H colorH) := by
  classical
  let repG : K -> X := fun k => Classical.choose (hsurjG k)
  have hrepG (k : K) : cellG (repG k) = k :=
    Classical.choose_spec (hsurjG k)
  let signature : K -> C := fun k => colorG (repG k)
  have hfactorG (x : X) : colorG x = signature (cellG x) := by
    apply hmatch.left_const hsurjH
    exact (hrepG (cellG x)).symm
  have hfactorH (y : Y) : colorH y = signature (cellH y) := by
    exact (hmatch (repG (cellH y)) y (hrepG (cellH y))).symm
  intro x y hcell
  apply Prod.ext
  · exact hmatch x y hcell
  · calc
      neighborColorMultiset G colorG x =
          (neighborColorMultiset G cellG x).map signature := by
        unfold neighborColorMultiset
        rw [Multiset.map_map]
        apply Multiset.map_congr
        · rfl
        · intro z hz
          exact hfactorG z
      _ = (neighborColorMultiset H cellH y).map signature := by
        rw [hneighbors x y hcell]
      _ = neighborColorMultiset H colorH y := by
        unfold neighborColorMultiset
        rw [Multiset.map_map]
        symm
        apply Multiset.map_congr
        · rfl
        · intro z hz
          exact hfactorH z

/-- A matched equitable cell certificate proves exact colored `1`-WL
equivalence at every round. -/
theorem oneWLEquivalent_of_matched_equitable_cells
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (cellG : X -> K) (cellH : Y -> K)
    (hsurjG : Function.Surjective cellG)
    (hsurjH : Function.Surjective cellH)
    (hcellHistogram : SameColorHistogram cellG cellH)
    (hneighbors : forall x y, cellG x = cellH y ->
      neighborColorMultiset G cellG x = neighborColorMultiset H cellH y)
    (initialG : X -> C) (initialH : Y -> C)
    (hinitial : MatchedByCells cellG cellH initialG initialH) :
    OneWLEquivalent G initialG H initialH := by
  have hmatch : forall t,
      MatchedByCells cellG cellH
        (iteratedExactRefinement G initialG t)
        (iteratedExactRefinement H initialH t) := by
    intro t
    induction t with
    | zero => exact hinitial
    | succ t ih =>
        exact matchedByCells_exactVertexRefinement G H cellG cellH
          hsurjG hsurjH hneighbors
          (iteratedExactRefinement G initialG t)
          (iteratedExactRefinement H initialH t) ih
  intro t
  exact sameColorHistogram_of_matchedByCells cellG cellH
    hsurjG hsurjH hcellHistogram
    (iteratedExactRefinement G initialG t)
    (iteratedExactRefinement H initialH t) (hmatch t)

end ILGProof.VertexRefinement
