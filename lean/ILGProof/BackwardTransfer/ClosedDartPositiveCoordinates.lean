import ILGProof.BackwardTransfer.ClosedDartMismatchCore

/-!
# Positivity in the closed source-dart contradiction

The (A.12) coordinate `x_rho` cannot vanish.  A zero would make `R_rho`
functional, with the closing edge as unique successor in the left
realization and a third spoke as unique successor in the right realization.
The transported coherent carrier and its cubic `K_4` residue rule this out.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- A third spoke at a wedge center certifies degree at least three. -/
theorem RootWedge.three_le_center_degree_of_thirdSpoke
    (w : RootWedge G) {z : X} (hz : G.Adj w.center z)
    (hzSource : z ≠ w.sourceOuter) (hzTarget : z ≠ w.targetOuter) :
    3 ≤ G.degree w.center := by
  classical
  let neighbors : Finset X := {w.sourceOuter, w.targetOuter, z}
  have hcard : neighbors.card = 3 := by
    simp [neighbors, w.sourceOuter_ne_targetOuter,
      hzSource.symm, hzTarget.symm]
  have hsubset : neighbors ⊆ G.neighborFinset w.center := by
    intro vertex hvertex
    simp only [neighbors, Finset.mem_insert, Finset.mem_singleton] at hvertex
    rcases hvertex with rfl | rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_sourceOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_targetOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2 hz
  rw [← G.card_neighborFinset_eq_degree, ← hcard]
  exact Finset.card_le_card hsubset

namespace CrossClosedSourceDartMismatch

variable {G H} {wG : RootWedge G} {wH : RootWedge H}
variable {Ctxt : ResidualContext G H}

/-- The first (A.12) base coordinate is positive. -/
theorem x_rho_pos
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    0 < M.x M.rho := by
  classical
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  by_contra hnot
  have hxzero : M.x M.rho = 0 := Nat.eq_zero_of_not_pos hnot
  have hyone : M.y M.rho = 1 := by
    rw [M.y_rho_eq_x_rho_add_one, hxzero]
  have houterOne :
      dartProfile G PG wG.sourceOuter wG.source M.rho = 1 := by
    rw [M.oppositeDarts.1, hyone]
  have hrhoAdjacent : IsAdjacentLineColor G PG M.rho := by
    unfold IsAdjacentLineColor
    apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mp
      (wG.source_adj_closingEdge M.closedG)
    exact (PG.color_representative M.rho).symm
  have hsourceG : PG.sourceFiberColor B.equalityCompatibleP M.rho =
      PG.diagonalFiberColor B.equalityCompatibleP wG.source :=
    PG.sourceFiberColor_color B.equalityCompatibleP
      wG.source (wG.closingEdge M.closedG)
  have houtG : PG.outValency M.rho = 1 :=
    wG.outValency_eq_one_of_centerDart_zero_outerDart_one G PG
      B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
      M.rho hsourceG hrhoAdjacent hxzero houterOne
  have huniqueG : IsUniqueRelationSuccessor G PG M.rho wG.source
      (wG.closingEdge M.closedG) :=
    wG.closingEdge_isUniqueRelationSuccessor G PG B.equalityCompatibleP
      B.swapCompatibleP M.closedG M.rho hsourceG houtG rfl
  have hrhoGamma : M.rho ≠ M.gamma :=
    wG.closingLegColor_ne_pairColor_of_unique G PG M.closedG M.rho huniqueG
  have houtH : PH.outValency (e M.rho) = 1 := by
    rw [B.map_outValency M.rho, houtG]
  have hyraw :
      dartProfile H PH wH.center wH.source (e M.rho) = 1 := hyone
  have hypos : 0 < dartProfile H PH wH.center wH.source (e M.rho) := by
    omega
  unfold dartProfile at hypos
  obtain ⟨thirdEdge, hthirdMem⟩ := Finset.card_pos.mp hypos
  have hthirdData : thirdEdge ≠ wH.source ∧
      wH.center ∈ thirdEdge.1 ∧
      PH.color wH.source thirdEdge = e M.rho := by
    simpa only [Finset.mem_filter, Finset.mem_univ, true_and] using hthirdMem
  have hsourceColorH :
      PH.color wH.source wH.source = PH.sourceColor (e M.rho) := by
    calc
      PH.color wH.source wH.source =
          PH.sourceColor (PH.color wH.source thirdEdge) :=
        (PH.sourceColor_color B.equalityCompatibleQ
          wH.source thirdEdge).symm
      _ = PH.sourceColor (e M.rho) := congrArg PH.sourceColor hthirdData.2.2
  have huniqueThirdEdge : IsUniqueRelationSuccessor H PH (e M.rho)
      wH.source thirdEdge :=
    isUniqueRelationSuccessor_of_outValency_eq_one H PH B.swapCompatibleQ
      (e M.rho) wH.source thirdEdge hsourceColorH houtH hthirdData.2.2
  have hthirdNeTarget : thirdEdge ≠ wH.target := by
    intro heq
    apply hrhoGamma
    apply e.injective
    calc
      e M.rho = PH.color wH.source thirdEdge := hthirdData.2.2.symm
      _ = PH.color wH.source wH.target := congrArg _ heq
      _ = e M.gamma := M.color
  let z := Sym2.Mem.other hthirdData.2.1
  have hz : H.Adj wH.center z := by
    rw [← H.mem_edgeSet, Sym2.other_spec hthirdData.2.1]
    exact thirdEdge.2
  have hthirdEdgeValue : thirdEdge.1 = s(wH.center, z) :=
    (Sym2.other_spec hthirdData.2.1).symm
  have hthirdEdgeEq : thirdEdge =
      (⟨s(wH.center, z), hz⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hthirdEdgeValue
  have hzSource : z ≠ wH.sourceOuter := by
    intro heq
    apply hthirdData.1
    apply Subtype.ext
    calc
      thirdEdge.1 = s(wH.center, z) := hthirdEdgeValue
      _ = s(wH.center, wH.sourceOuter) := congrArg _ heq
      _ = wH.source.1 := wH.source_eq.symm
  have hzTarget : z ≠ wH.targetOuter := by
    intro heq
    apply hthirdNeTarget
    apply Subtype.ext
    calc
      thirdEdge.1 = s(wH.center, z) := hthirdEdgeValue
      _ = s(wH.center, wH.targetOuter) := congrArg _ heq
      _ = wH.target.1 := wH.target_eq.symm
  have huniqueH : IsUniqueRelationSuccessor H PH (e M.rho) wH.source
      (⟨s(wH.center, z), hz⟩ : H.edgeSet) := by
    rw [← hthirdEdgeEq]
    exact huniqueThirdEdge
  have hdartsNe :
      dartProfile H PH wH.center wH.source ≠
        dartProfile H PH wH.sourceOuter wH.source := by
    intro hdarts
    apply M.profiles_ne
    calc
      M.x = (fun delta => dartProfile H PH wH.sourceOuter wH.source
          (e delta)) := M.oppositeDarts.2.symm
      _ = (fun delta => dartProfile H PH wH.center wH.source
          (e delta)) := by
        funext delta
        exact congrFun hdarts (e delta) |>.symm
      _ = M.y := rfl
  let F : CrossFunctionalDartZeroCase G H Ctxt wG wH :=
    { closedG := M.closedG
      closedH := M.closedH
      color := M.color
      rho := M.rho
      uniqueClosing := huniqueG
      thirdVertex := z
      center_third := hz
      third_ne_sourceOuter := hzSource
      third_ne_targetOuter := hzTarget
      uniqueThird := huniqueH
      sourceEndpointDartsNe := hdartsNe }
  exact F.false_of_three_le_centerDegree
    (wH.three_le_center_degree_of_thirdSpoke H hz hzSource hzTarget)

/-- The right closing label is the original pair color.  This follows by
building a `rho`-wedge at the `x` endpoint and comparing it with the
`rho`-wedge furnished by the original closing edge at the `y` endpoint. -/
theorem sigma_eq_gamma
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.sigma = M.gamma := by
  classical
  let PG := LinePartitionG G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hxpos := M.x_rho_pos
  obtain ⟨rhoEdge, hrhoMem⟩ := Finset.card_pos.mp hxpos
  have hrhoData : rhoEdge ≠ wG.source ∧ wG.center ∈ rhoEdge.1 ∧
      PG.color wG.source rhoEdge = M.rho := by
    simpa only [Finset.mem_filter, Finset.mem_univ, true_and] using hrhoMem
  let z := Sym2.Mem.other hrhoData.2.1
  have hz : G.Adj wG.center z := by
    rw [← G.mem_edgeSet, Sym2.other_spec hrhoData.2.1]
    exact rhoEdge.2
  have hrhoEdgeValue : rhoEdge.1 = s(wG.center, z) :=
    (Sym2.other_spec hrhoData.2.1).symm
  have hzSource : z ≠ wG.sourceOuter := by
    intro heq
    apply hrhoData.1
    apply Subtype.ext
    calc
      rhoEdge.1 = s(wG.center, z) := hrhoEdgeValue
      _ = s(wG.center, wG.sourceOuter) := congrArg _ heq
      _ = wG.source.1 := wG.source_eq.symm
  let wX : RootWedge G :=
    RootWedge.ofAdjacentEdges wG.center_adj_sourceOuter hz hzSource.symm
  let wY : RootWedge G := RootWedge.ofAdjacentEdges
    wG.center_adj_sourceOuter.symm M.closedG wG.center_ne_targetOuter
  have wX_center : wX.center = wG.center := by
    simp only [wX, RootWedge.ofAdjacentEdges_center]
  have wX_source : wX.source = wG.source := by
    apply Subtype.ext
    simpa only [wX, RootWedge.ofAdjacentEdges_source] using wG.source_eq.symm
  have wX_target : wX.target = rhoEdge := by
    apply Subtype.ext
    simpa only [wX, RootWedge.ofAdjacentEdges_target] using hrhoEdgeValue.symm
  have wY_center : wY.center = wG.sourceOuter := by
    simp only [wY, RootWedge.ofAdjacentEdges_center]
  have wY_source : wY.source = wG.source := by
    apply Subtype.ext
    simp only [wY, RootWedge.ofAdjacentEdges_source]
    exact Sym2.eq_swap.trans wG.source_eq.symm
  have wY_target : wY.target = wG.closingEdge M.closedG := by
    apply Subtype.ext
    rfl
  have wY_closed : wY.IsClosed := by
    change G.Adj wY.sourceOuter wY.targetOuter
    simpa only [wY, RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter] using wG.center_adj_targetOuter
  have hpairColor : PG.color wX.source wX.target =
      PG.color wY.source wY.target := by
    rw [wX_source, wX_target, wY_source, wY_target, hrhoData.2.2]
  have wX_closed : wX.IsClosed := by
    by_contra hopenX
    have hopenY := (Ctxt.wedgeOpennessCompatibleG G H wX wY hpairColor).mp
      (show wX.IsOpen from hopenX)
    exact hopenY wY_closed
  have hnew := wX.closedWedgeDartDifference_of_color_eq G PG
    B.adjacencyCompatibleP wY wX_closed wY_closed hpairColor
  have hxDart : dartProfile G PG wX.center wX.source = M.x := by
    rw [wX_center, wX_source]
  have hyDart : dartProfile G PG wY.center wY.source = M.y := by
    rw [wY_center, wY_source, M.oppositeDarts.1]
  rw [hxDart, hyDart] at hnew
  have hlabels := hnew.labels_eq_of_same_profiles M.difference M.profiles_ne
  have wY_closing : wY.closingEdge wY_closed = wG.target := by
    apply Subtype.ext
    simp only [RootWedge.closingEdge_val, wY,
      RootWedge.ofAdjacentEdges_sourceOuter,
      RootWedge.ofAdjacentEdges_targetOuter, wG.target_eq]
  have hrightLabel :
      PG.color wY.source (wY.closingEdge wY_closed) = M.gamma := by
    rw [wY_source, wY_closing]
  exact hlabels.2.symm.trans hrightLabel

/-- The second (A.12) base coordinate is positive.  Once
`sigma = gamma`, the original right target edge itself is counted in that
dart coordinate. -/
theorem y_sigma_pos
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    0 < M.y M.sigma := by
  classical
  let PH := LinePartitionH G H
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  have htargetPos :
      0 < dartProfile H PH wH.center wH.source (e M.gamma) := by
    unfold dartProfile
    rw [Finset.card_pos]
    refine ⟨wH.target, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
    exact ⟨wH.adjacent.ne.symm, wH.center_mem_target, M.color⟩
  change 0 < dartProfile H PH wH.center wH.source (e M.sigma)
  rw [M.sigma_eq_gamma]
  exact htargetPos

end CrossClosedSourceDartMismatch

end ILGProof.BackwardTransfer
