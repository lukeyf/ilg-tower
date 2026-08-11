import ILGProof.VertexRefinement.EquitableCells

/-!
# Equitable cells without globally realized labels

Stable exact color types and endpoint-pair color types contain many labels
that need not occur in a particular graph.  Equal cell histograms nevertheless
guarantee that every *realized* label on one side is realized on the other.
This module removes the global-surjectivity hypothesis from the matched-cell
certificate by working only on that common support.
-/

set_option autoImplicit false

namespace ILGProof.VertexRefinement

universe u v q r

variable {X : Type u} {Y : Type q} {K : Type r} {C : Type v}

/-- Iterated exact colors are inhabited when the initial color type is. -/
instance iteratedVertexColorInhabited [Inhabited C] (t : Nat) :
    Inhabited (IteratedVertexColor C t) := by
  induction t with
  | zero => simpa [IteratedVertexColor] using (inferInstance : Inhabited C)
  | succ t ih =>
      exact ⟨(default, 0)⟩

/-- A cell realized on the left is realized on the right when cell
histograms agree. -/
theorem exists_right_cell_of_sameColorHistogram
    [Fintype X] [Fintype Y]
    (cellG : X -> K) (cellH : Y -> K)
    (hhist : SameColorHistogram cellG cellH) (x : X) :
    exists y, cellH y = cellG x := by
  have hmemG : cellG x ∈ colorHistogram cellG := by
    unfold colorHistogram
    exact Multiset.mem_map.mpr ⟨x, by simp, rfl⟩
  have hmemH : cellG x ∈ colorHistogram cellH := by
    rw [← hhist]
    exact hmemG
  unfold colorHistogram at hmemH
  obtain ⟨y, hy, hcolor⟩ := Multiset.mem_map.mp hmemH
  exact ⟨y, hcolor⟩

/-- Symmetrically, a right-hand realized cell occurs on the left. -/
theorem exists_left_cell_of_sameColorHistogram
    [Fintype X] [Fintype Y]
    (cellG : X -> K) (cellH : Y -> K)
    (hhist : SameColorHistogram cellG cellH) (y : Y) :
    exists x, cellG x = cellH y :=
  exists_right_cell_of_sameColorHistogram cellH cellG hhist.symm y

/-- Cellwise matched colors are constant on each realized left cell. -/
theorem MatchedByCells.left_const_of_histogram
    [Fintype X] [Fintype Y]
    {cellG : X -> K} {cellH : Y -> K}
    {colorG : X -> C} {colorH : Y -> C}
    (hmatch : MatchedByCells cellG cellH colorG colorH)
    (hhist : SameColorHistogram cellG cellH)
    {x x' : X} (hcell : cellG x = cellG x') :
    colorG x = colorG x' := by
  obtain ⟨y, hy⟩ := exists_right_cell_of_sameColorHistogram
    cellG cellH hhist x
  calc
    colorG x = colorH y := hmatch x y hy.symm
    _ = colorG x' := (hmatch x' y (hcell ▸ hy.symm)).symm

/-- Cellwise matched colors are constant on each realized right cell. -/
theorem MatchedByCells.right_const_of_histogram
    [Fintype X] [Fintype Y]
    {cellG : X -> K} {cellH : Y -> K}
    {colorG : X -> C} {colorH : Y -> C}
    (hmatch : MatchedByCells cellG cellH colorG colorH)
    (hhist : SameColorHistogram cellG cellH)
    {y y' : Y} (hcell : cellH y = cellH y') :
    colorH y = colorH y' := by
  obtain ⟨x, hx⟩ := exists_left_cell_of_sameColorHistogram
    cellG cellH hhist y
  calc
    colorH y = colorG x := (hmatch x y hx).symm
    _ = colorH y' := hmatch x y' (hx.trans hcell)

/-- Equal cell histograms turn matched colors into equal color histograms,
without requiring every element of the ambient cell type to occur. -/
theorem sameColorHistogram_of_matchedByCells_on_support
    [Fintype X] [Fintype Y] [Inhabited C]
    (cellG : X -> K) (cellH : Y -> K)
    (hcellHistogram : SameColorHistogram cellG cellH)
    (colorG : X -> C) (colorH : Y -> C)
    (hmatch : MatchedByCells cellG cellH colorG colorH) :
    SameColorHistogram colorG colorH := by
  classical
  let signature : K -> C := fun k =>
    if h : exists x, cellG x = k then
      colorG (Classical.choose h)
    else default
  have hfactorG (x : X) : colorG x = signature (cellG x) := by
    rw [show signature (cellG x) =
        colorG (Classical.choose (show exists z, cellG z = cellG x from
          ⟨x, rfl⟩)) by
      simp [signature]]
    apply hmatch.left_const_of_histogram hcellHistogram
    exact (Classical.choose_spec
      (show exists z, cellG z = cellG x from ⟨x, rfl⟩)).symm
  have hfactorH (y : Y) : colorH y = signature (cellH y) := by
    obtain ⟨x, hx⟩ := exists_left_cell_of_sameColorHistogram
      cellG cellH hcellHistogram y
    calc
      colorH y = colorG x := (hmatch x y hx).symm
      _ = signature (cellG x) := hfactorG x
      _ = signature (cellH y) := congrArg signature hx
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

/-- A matched equitable cell system remains matched after refinement even
when its ambient cell type contains unrealized labels. -/
theorem matchedByCells_exactVertexRefinement_on_support
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    [Inhabited C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (cellG : X -> K) (cellH : Y -> K)
    (hcellHistogram : SameColorHistogram cellG cellH)
    (hneighbors : forall x y, cellG x = cellH y ->
      neighborColorMultiset G cellG x = neighborColorMultiset H cellH y)
    (colorG : X -> C) (colorH : Y -> C)
    (hmatch : MatchedByCells cellG cellH colorG colorH) :
    MatchedByCells cellG cellH
      (exactVertexRefinement G colorG) (exactVertexRefinement H colorH) := by
  classical
  let signature : K -> C := fun k =>
    if h : exists x, cellG x = k then
      colorG (Classical.choose h)
    else default
  have hfactorG (x : X) : colorG x = signature (cellG x) := by
    rw [show signature (cellG x) =
        colorG (Classical.choose (show exists z, cellG z = cellG x from
          ⟨x, rfl⟩)) by
      simp [signature]]
    apply hmatch.left_const_of_histogram hcellHistogram
    exact (Classical.choose_spec
      (show exists z, cellG z = cellG x from ⟨x, rfl⟩)).symm
  have hfactorH (y : Y) : colorH y = signature (cellH y) := by
    obtain ⟨x, hx⟩ := exists_left_cell_of_sameColorHistogram
      cellG cellH hcellHistogram y
    calc
      colorH y = colorG x := (hmatch x y hx).symm
      _ = signature (cellG x) := hfactorG x
      _ = signature (cellH y) := congrArg signature hx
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

/-- A matched equitable cell certificate on the common realized support proves
exact colored `1`-WL equivalence at every round. -/
theorem oneWLEquivalent_of_matched_equitable_cells_on_support
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    [DecidableEq C] [Inhabited C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (cellG : X -> K) (cellH : Y -> K)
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
        exact matchedByCells_exactVertexRefinement_on_support
          G H cellG cellH hcellHistogram hneighbors
          (iteratedExactRefinement G initialG t)
          (iteratedExactRefinement H initialH t) ih
  intro t
  exact sameColorHistogram_of_matchedByCells_on_support
    cellG cellH hcellHistogram
    (iteratedExactRefinement G initialG t)
    (iteratedExactRefinement H initialH t) (hmatch t)

end ILGProof.VertexRefinement
