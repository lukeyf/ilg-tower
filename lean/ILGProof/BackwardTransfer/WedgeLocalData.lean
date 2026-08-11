import ILGProof.BackwardTransfer.LineLocalData
import ILGProof.BackwardTransfer.RootWedge
import ILGProof.BackwardTransfer.LineBridge
import ILGProof.PairRefinement.StableLocalData

/-!
# Local data of an adjacent root-edge pair

For a root wedge, the number of common neighbors of its two line-graph
vertices is the number of other edges at the center, plus the closing edge
exactly when the wedge is closed.  This is equation (A.4).  Stable relation
colors make the number constant on a relation and transport it across the
line-graph bridge.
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

namespace RootWedge

/-- The source leg joins the wedge center to the source outer endpoint. -/
theorem center_adj_sourceOuter (w : RootWedge G) :
    G.Adj w.center w.sourceOuter := by
  have hedge := w.source.property
  change G.Adj w.center w.sourceOuter
  rw [← SimpleGraph.mem_edgeSet]
  rw [← w.source_eq]
  exact hedge

/-- The target leg joins the wedge center to the target outer endpoint. -/
theorem center_adj_targetOuter (w : RootWedge G) :
    G.Adj w.center w.targetOuter := by
  have hedge := w.target.property
  change G.Adj w.center w.targetOuter
  rw [← SimpleGraph.mem_edgeSet]
  rw [← w.target_eq]
  exact hedge

/-- **Equation (A.4).**  The common line-neighbor count of a root wedge is
`d(center)-2`, with one additional closing edge precisely for a closed
wedge. -/
theorem lineCommonNeighborCount_eq_centerDegree
    (w : RootWedge G) :
    lineCommonNeighborCount G w.source w.target =
      G.degree w.center - 2 + if w.IsClosed then 1 else 0 := by
  have hraw := rawLineCommonNeighborCount_wing G
    w.center_adj_sourceOuter w.center_adj_targetOuter
      w.sourceOuter_ne_targetOuter.symm
  calc
    lineCommonNeighborCount G w.source w.target =
        rawLineCommonNeighborCount G w.source.1 w.target.1 :=
      (rawLineCommonNeighborCount_eq G w.source w.target).symm
    _ = rawLineCommonNeighborCount G
          s(w.center, w.sourceOuter) s(w.center, w.targetOuter) := by
      rw [← w.source_eq, ← w.target_eq]
    _ = G.degree w.center - 2 +
          if G.Adj w.sourceOuter w.targetOuter then 1 else 0 := hraw
    _ = G.degree w.center - 2 + if w.IsClosed then 1 else 0 := by
      by_cases hclosed : G.Adj w.sourceOuter w.targetOuter <;>
        simp [RootWedge.IsClosed, hclosed]

/-- The two distinct wedge legs certify that the center has degree at least
two. -/
theorem two_le_center_degree (w : RootWedge G) :
    2 ≤ G.degree w.center := by
  classical
  let pair : Finset X := {w.sourceOuter, w.targetOuter}
  have hcard : pair.card = 2 := by
    simp [pair, w.sourceOuter_ne_targetOuter]
  have hsubset : pair ⊆ G.neighborFinset w.center := by
    intro z hz
    simp only [pair, Finset.mem_insert, Finset.mem_singleton] at hz
    rcases hz with rfl | rfl
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_sourceOuter
    · exact (SimpleGraph.mem_neighborFinset G _ _).2
        w.center_adj_targetOuter
  rw [← G.card_neighborFinset_eq_degree, ← hcard]
  exact Finset.card_le_card hsubset

/-- If two wedge A.4 values agree and their open/closed statuses agree,
then their center degrees agree. -/
theorem centerDegree_eq_of_value_eq_of_closed_iff
    (w w' : RootWedge G)
    (hvalue :
      G.degree w.center - 2 + (if w.IsClosed then 1 else 0) =
        G.degree w'.center - 2 + (if w'.IsClosed then 1 else 0))
    (hclosed : w.IsClosed ↔ w'.IsClosed) :
    G.degree w.center = G.degree w'.center := by
  have hw := w.two_le_center_degree
  have hw' := w'.two_le_center_degree
  by_cases hc : w.IsClosed
  · have hc' := hclosed.mp hc
    simp [hc, hc'] at hvalue
    omega
  · have hc' : ¬w'.IsClosed := fun h => hc (hclosed.mpr h)
    simp [hc, hc'] at hvalue
    omega

/-- With equal A.4 values, an open wedge has center degree one larger than
a closed wedge. -/
theorem open_centerDegree_eq_closed_add_one
    (closed openWedge : RootWedge G)
    (hvalue :
      G.degree closed.center - 2 +
          (if closed.IsClosed then 1 else 0) =
        G.degree openWedge.center - 2 +
          (if openWedge.IsClosed then 1 else 0))
    (hclosed : closed.IsClosed) (hopen : openWedge.IsOpen) :
    G.degree openWedge.center = G.degree closed.center + 1 := by
  have hc := closed.two_le_center_degree
  have ho := openWedge.two_le_center_degree
  have hnopen : ¬openWedge.IsClosed := hopen
  simp [hclosed, hnopen] at hvalue
  omega

end RootWedge

/-- The abstract stable common-neighbor count is the concrete line-local
count on every pair carrying the relation color. -/
theorem lineCommonNeighborCount_eq_relationCount
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (rho : C)
    (hcolor : P.color w.source w.target = rho) :
    lineCommonNeighborCount G w.source w.target =
      P.relationCommonNeighborCount G.lineGraph.Adj rho := by
  have hconcrete :
      pairCommonNeighborCount G.lineGraph.Adj w.source w.target =
        lineCommonNeighborCount G w.source w.target := by
    unfold pairCommonNeighborCount lineCommonNeighborCount
    congr 1
    ext z
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_inter, SimpleGraph.mem_neighborFinset]
    exact and_congr_right fun _ => G.lineGraph.adj_comm z w.target
  have hstable := P.commonNeighborCount_eq_relationCommonNeighborCount
    G.lineGraph.Adj hAdj rho hcolor
  rw [← hconcrete]
  exact hstable

/-- Two wedges in the same stable line relation have the same A.4 value. -/
theorem wedgeCenterValue_eq_of_same_color
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w w' : RootWedge G)
    (hcolor : P.color w.source w.target =
      P.color w'.source w'.target) :
    G.degree w.center - 2 + (if w.IsClosed then 1 else 0) =
      G.degree w'.center - 2 + (if w'.IsClosed then 1 else 0) := by
  rw [← w.lineCommonNeighborCount_eq_centerDegree,
    ← w'.lineCommonNeighborCount_eq_centerDegree]
  let rho := P.color w.source w.target
  calc
    lineCommonNeighborCount G w.source w.target =
        P.relationCommonNeighborCount G.lineGraph.Adj rho :=
      lineCommonNeighborCount_eq_relationCount G P hAdj w rho rfl
    _ = lineCommonNeighborCount G w'.source w'.target := by
      symm
      apply lineCommonNeighborCount_eq_relationCount G P hAdj w' rho
      exact hcolor.symm

/-- A stable relation that is uniformly open or uniformly closed also fixes
the central root degree. -/
theorem wedgeCenterDegree_eq_of_same_color_of_closed_iff
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w w' : RootWedge G)
    (hcolor : P.color w.source w.target =
      P.color w'.source w'.target)
    (hclosed : w.IsClosed ↔ w'.IsClosed) :
    G.degree w.center = G.degree w'.center :=
  RootWedge.centerDegree_eq_of_value_eq_of_closed_iff G w w'
    (wedgeCenterValue_eq_of_same_color G P hAdj w w' hcolor) hclosed

/-- If one representative of a stable relation is closed and another is
open, the open center has degree one larger. -/
theorem open_centerDegree_eq_closed_add_one_of_same_color
    {C : Type*} [Fintype C] [DecidableEq C]
    (P : StablePairPartition G.edgeSet C)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (closed openWedge : RootWedge G)
    (hcolor : P.color closed.source closed.target =
      P.color openWedge.source openWedge.target)
    (hclosed : closed.IsClosed) (hopen : openWedge.IsOpen) :
    G.degree openWedge.center = G.degree closed.center + 1 :=
  RootWedge.open_centerDegree_eq_closed_add_one G closed openWedge
    (wedgeCenterValue_eq_of_same_color G P hAdj closed openWedge hcolor)
    hclosed hopen

/-- Corresponding stable line relations transport the A.4 wedge value. -/
theorem wedgeCenterValue_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (wG : RootWedge G) (wH : RootWedge H)
    (rho : LineColorG G H)
    (hcolorG : (LinePartitionG G H).color wG.source wG.target = rho)
    (hcolorH : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H hLine rho) :
    G.degree wG.center - 2 + (if wG.IsClosed then 1 else 0) =
      H.degree wH.center - 2 + (if wH.IsClosed then 1 else 0) := by
  let B := lineBasisBridge G H hLine
  rw [← wG.lineCommonNeighborCount_eq_centerDegree,
    ← wH.lineCommonNeighborCount_eq_centerDegree]
  calc
    lineCommonNeighborCount G wG.source wG.target =
        (LinePartitionG G H).relationCommonNeighborCount
          G.lineGraph.Adj rho :=
      lineCommonNeighborCount_eq_relationCount G (LinePartitionG G H)
        B.adjacencyCompatibleP wG rho hcolorG
    _ = (LinePartitionH G H).relationCommonNeighborCount
          H.lineGraph.Adj (lineColorEquiv G H hLine rho) :=
      (B.map_relationCommonNeighborCount rho).symm
    _ = lineCommonNeighborCount H wH.source wH.target := by
      symm
      exact lineCommonNeighborCount_eq_relationCount H (LinePartitionH G H)
        B.adjacencyCompatibleQ wH _ hcolorH

/-- If corresponding transported wedges have the same open/closed status,
their center degrees agree. -/
theorem wedgeCenterDegree_transport_of_closed_iff
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (wG : RootWedge G) (wH : RootWedge H)
    (rho : LineColorG G H)
    (hcolorG : (LinePartitionG G H).color wG.source wG.target = rho)
    (hcolorH : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H hLine rho)
    (hclosed : wG.IsClosed ↔ wH.IsClosed) :
    G.degree wG.center = H.degree wH.center := by
  have hvalue := wedgeCenterValue_transport G H hLine wG wH rho
    hcolorG hcolorH
  have hGtwo := wG.two_le_center_degree
  have hHtwo := wH.two_le_center_degree
  by_cases hc : wG.IsClosed
  · have hcH := hclosed.mp hc
    simp [hc, hcH] at hvalue
    omega
  · have hcH : ¬wH.IsClosed := fun h => hc (hclosed.mpr h)
    simp [hc, hcH] at hvalue
    omega

/-- Mixed transported representatives satisfy the precise degree shift from
the paper: the open center has degree one larger than the closed center. -/
theorem open_centerDegree_eq_closed_add_one_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (closedG : RootWedge G) (openH : RootWedge H)
    (rho : LineColorG G H)
    (hcolorG : (LinePartitionG G H).color
      closedG.source closedG.target = rho)
    (hcolorH : (LinePartitionH G H).color openH.source openH.target =
      lineColorEquiv G H hLine rho)
    (hclosed : closedG.IsClosed) (hopen : openH.IsOpen) :
    H.degree openH.center = G.degree closedG.center + 1 := by
  have hvalue := wedgeCenterValue_transport G H hLine closedG openH rho
    hcolorG hcolorH
  have hGtwo := closedG.two_le_center_degree
  have hHtwo := openH.two_le_center_degree
  have hnopen : ¬openH.IsClosed := hopen
  simp [hclosed, hnopen] at hvalue
  omega

end ILGProof.BackwardTransfer
