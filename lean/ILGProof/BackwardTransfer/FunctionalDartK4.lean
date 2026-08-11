import ILGProof.BackwardTransfer.ClosedDartProfileRecovery
import ILGProof.BackwardTransfer.DartProfileAutomorphism
import ILGProof.BackwardTransfer.MixedWedgePatterns

/-!
# The cubic exceptional branch of the functional dart argument

This file formalizes the cubic exceptional branch of the closed-dart
coherent-carrier argument.
The left representative has its unique distinguished-relation successor on
the closing edge; the corresponding right representative has that successor
as a third spoke at the center.  Intersection-number transport identifies the
second witness-leg color.  Wedge visibility supplies the two missing edges,
endpoint-degree transport makes all four displayed vertices cubic, and the
resulting exhausted `K₄` swaps the two darts of the source edge.

The input structure records only the local consequences that the preceding
`a=0` argument must provide.  No mixed-dart conclusion is assumed.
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

/-! ## Transporting the second color through a functional witness -/

/-- If corresponding relation rows have prescribed unique `rho`-successors,
then the color of the second leg through those successors transports.  This
is the intersection-number-one step used to define `theta` in the cubic
paragraph; positivity suffices because functionality supplies uniqueness. -/
theorem ResidualContext.uniqueSuccessor_secondColor_transport
    (Ctxt : ResidualContext G H)
    {edgeG otherG targetG : G.edgeSet}
    {edgeH otherH targetH : H.edgeSet}
    (rho : LineColorG G H)
    (hpair : (LinePartitionH G H).color edgeH otherH =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edgeG otherG))
    (huniqueG : IsUniqueRelationSuccessor G (LinePartitionG G H)
      rho edgeG targetG)
    (huniqueH : IsUniqueRelationSuccessor H (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent rho) edgeH targetH) :
    (LinePartitionH G H).color targetH otherH =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color targetG otherG) := by
  classical
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let gamma := PG.color edgeG otherG
  let theta := PG.color targetG otherG
  have hpositiveG : 0 < PG.intersectionNumber rho theta gamma := by
    rw [PG.intersectionNumber_eq_count rho theta gamma rfl]
    apply Finset.card_pos.mpr
    refine ⟨targetG, Finset.mem_filter.mpr ?_⟩
    exact ⟨Finset.mem_univ _, huniqueG.1, rfl⟩
  have hpositiveH :
      0 < PH.intersectionNumber (e rho) (e theta) (e gamma) := by
    rw [B.intersectionNumber_eq rho theta gamma]
    exact hpositiveG
  have hpair' : PH.color edgeH otherH = e gamma := hpair
  rw [PH.intersectionNumber_eq_count (e rho) (e theta) (e gamma) hpair']
    at hpositiveH
  obtain ⟨middle, hmiddle⟩ := Finset.card_pos.mp hpositiveH
  have hdata := (Finset.mem_filter.mp hmiddle).2
  have hmiddleEq : middle = targetH := huniqueH.2 middle hdata.1
  simpa only [theta, hmiddleEq] using hdata.2

/-! ## The exact functional zero configuration -/

/-- Local data produced by the `a=0` branch of (A.12), oriented so the left
representative is the closing realization and the right representative is
the star realization. -/
structure CrossFunctionalDartZeroCase
    (Ctxt : ResidualContext G H) (wG : RootWedge G)
    (wH : RootWedge H) where
  closedG : wG.IsClosed
  closedH : wH.IsClosed
  color : (LinePartitionH G H).color wH.source wH.target =
    lineColorEquiv G H Ctxt.lineEquivalent
      ((LinePartitionG G H).color wG.source wG.target)
  rho : LineColorG G H
  uniqueClosing : IsUniqueRelationSuccessor G (LinePartitionG G H) rho
    wG.source (wG.closingEdge closedG)
  thirdVertex : Y
  center_third : H.Adj wH.center thirdVertex
  third_ne_sourceOuter : thirdVertex ≠ wH.sourceOuter
  third_ne_targetOuter : thirdVertex ≠ wH.targetOuter
  uniqueThird : IsUniqueRelationSuccessor H (LinePartitionH G H)
    (lineColorEquiv G H Ctxt.lineEquivalent rho) wH.source
    (⟨s(wH.center, thirdVertex), center_third⟩ : H.edgeSet)
  sourceEndpointDartsNe :
    dartProfile H (LinePartitionH G H) wH.center wH.source ≠
      dartProfile H (LinePartitionH G H) wH.sourceOuter wH.source

namespace CrossFunctionalDartZeroCase

variable {G H} {wG : RootWedge G} {wH : RootWedge H}
variable {Ctxt : ResidualContext G H}

/-- The distinguished third spoke on the right. -/
def thirdEdge (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    H.edgeSet :=
  ⟨s(wH.center, F.thirdVertex), F.center_third⟩

/-- The second left witness-leg color `theta`. -/
def theta (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    LineColorG G H :=
  (LinePartitionG G H).color (wG.closingEdge F.closedG) wG.target

/-- Intersection-number transport forces the second right witness leg to
have color `e(theta)`. -/
theorem thirdEdge_target_color
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    (LinePartitionH G H).color F.thirdEdge wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent F.theta := by
  exact Ctxt.uniqueSuccessor_secondColor_transport G H F.rho F.color
    F.uniqueClosing F.uniqueThird

/-! ## The two transported closed wedges -/

/-- The `rho`-wedge in the closing realization, centered at the source
outer endpoint. -/
def leftRhoWedge
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) : RootWedge G :=
  RootWedge.ofAdjacentEdges wG.center_adj_sourceOuter.symm F.closedG
    wG.center_ne_targetOuter

/-- The `rho`-wedge in the star realization, centered at the original
center and using the third spoke. -/
def rightRhoWedge
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) : RootWedge H :=
  RootWedge.ofAdjacentEdges wH.center_adj_sourceOuter F.center_third
    F.third_ne_sourceOuter.symm

/-- The `theta`-wedge in the closing realization, centered at the target
outer endpoint. -/
def leftThetaWedge
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) : RootWedge G :=
  RootWedge.ofAdjacentEdges F.closedG.symm
    wG.center_adj_targetOuter.symm wG.sourceOuter_ne_center

/-- The `theta`-wedge in the star realization. -/
def rightThetaWedge
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) : RootWedge H :=
  RootWedge.ofAdjacentEdges F.center_third wH.center_adj_targetOuter
    F.third_ne_targetOuter

theorem leftRhoWedge_source
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftRhoWedge.source = wG.source := by
  apply Subtype.ext
  simp only [leftRhoWedge, RootWedge.ofAdjacentEdges_source, wG.source_eq,
    Sym2.eq_swap]

theorem leftRhoWedge_target
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftRhoWedge.target = wG.closingEdge F.closedG := by
  apply Subtype.ext
  rfl

theorem rightRhoWedge_source
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.rightRhoWedge.source = wH.source := by
  apply Subtype.ext
  simpa only [rightRhoWedge, RootWedge.ofAdjacentEdges_source] using
    wH.source_eq.symm

theorem rightRhoWedge_target
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.rightRhoWedge.target = F.thirdEdge := by
  apply Subtype.ext
  simp only [rightRhoWedge, RootWedge.ofAdjacentEdges_target, thirdEdge]

theorem leftThetaWedge_source
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftThetaWedge.source = wG.closingEdge F.closedG := by
  apply Subtype.ext
  simp only [leftThetaWedge, RootWedge.ofAdjacentEdges_source,
    RootWedge.closingEdge_val, Sym2.eq_swap]

theorem leftThetaWedge_target
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftThetaWedge.target = wG.target := by
  apply Subtype.ext
  simp only [leftThetaWedge, RootWedge.ofAdjacentEdges_target, wG.target_eq,
    Sym2.eq_swap]

theorem rightThetaWedge_source
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.rightThetaWedge.source = F.thirdEdge := by
  apply Subtype.ext
  simp only [rightThetaWedge, RootWedge.ofAdjacentEdges_source, thirdEdge]

theorem rightThetaWedge_target
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.rightThetaWedge.target = wH.target := by
  apply Subtype.ext
  simpa only [rightThetaWedge, RootWedge.ofAdjacentEdges_target] using
    wH.target_eq.symm

/-- The two `rho` wedges have corresponding stable colors. -/
theorem rhoWedge_color
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    (LinePartitionH G H).color F.rightRhoWedge.source
        F.rightRhoWedge.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color F.leftRhoWedge.source
          F.leftRhoWedge.target) := by
  rw [F.leftRhoWedge_source, F.leftRhoWedge_target,
    F.rightRhoWedge_source, F.rightRhoWedge_target]
  exact F.uniqueThird.1.trans
    (congrArg (lineColorEquiv G H Ctxt.lineEquivalent)
      F.uniqueClosing.1).symm

/-- The two `theta` wedges have corresponding stable colors. -/
theorem thetaWedge_color
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    (LinePartitionH G H).color F.rightThetaWedge.source
        F.rightThetaWedge.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color F.leftThetaWedge.source
          F.leftThetaWedge.target) := by
  rw [F.leftThetaWedge_source, F.leftThetaWedge_target,
    F.rightThetaWedge_source, F.rightThetaWedge_target]
  exact F.thirdEdge_target_color

/-- The closing realization's `rho` wedge is closed. -/
theorem leftRhoWedge_closed
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftRhoWedge.IsClosed := by
  change G.Adj F.leftRhoWedge.sourceOuter F.leftRhoWedge.targetOuter
  simpa only [leftRhoWedge, RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter] using
      wG.center_adj_targetOuter

/-- The closing realization's `theta` wedge is closed. -/
theorem leftThetaWedge_closed
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    F.leftThetaWedge.IsClosed := by
  change G.Adj F.leftThetaWedge.sourceOuter F.leftThetaWedge.targetOuter
  simpa only [leftThetaWedge, RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter] using
      wG.center_adj_sourceOuter.symm

/-- Wedge visibility supplies the edge from the source outer endpoint to
the third-spoke endpoint. -/
theorem sourceOuter_third
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    H.Adj wH.sourceOuter F.thirdVertex := by
  have hclosed : F.rightRhoWedge.IsClosed := by
    by_contra hopen
    have hopenLeft := (Ctxt.crossWedgeOpennessCompatible G H
      F.leftRhoWedge F.rightRhoWedge F.rhoWedge_color).mpr hopen
    exact hopenLeft F.leftRhoWedge_closed
  change H.Adj F.rightRhoWedge.sourceOuter F.rightRhoWedge.targetOuter
    at hclosed
  simpa only [rightRhoWedge, RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter] using hclosed

/-- Wedge visibility supplies the edge from the target outer endpoint to
the third-spoke endpoint. -/
theorem targetOuter_third
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH) :
    H.Adj wH.targetOuter F.thirdVertex := by
  have hclosed : F.rightThetaWedge.IsClosed := by
    by_contra hopen
    have hopenLeft := (Ctxt.crossWedgeOpennessCompatible G H
      F.leftThetaWedge F.rightThetaWedge F.thetaWedge_color).mpr hopen
    exact hopenLeft F.leftThetaWedge_closed
  change H.Adj F.rightThetaWedge.sourceOuter
    F.rightThetaWedge.targetOuter at hclosed
  simpa only [rightThetaWedge, RootWedge.ofAdjacentEdges_sourceOuter,
    RootWedge.ofAdjacentEdges_targetOuter] using hclosed.symm

/-! ## Cubic degree transport and exhaustion -/

/-- If the star center is cubic, then the three centers of the closing
realization's `gamma`, `rho`, and `theta` wedges are cubic. -/
theorem left_three_center_degrees
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hdegree : H.degree wH.center = 3) :
    G.degree wG.center = 3 ∧
      G.degree wG.sourceOuter = 3 ∧
      G.degree wG.targetOuter = 3 := by
  have hgamma := Ctxt.wedgeCenterDegree_transport G H wG wH F.color
  have hrho := Ctxt.wedgeCenterDegree_transport G H
    F.leftRhoWedge F.rightRhoWedge F.rhoWedge_color
  have htheta := Ctxt.wedgeCenterDegree_transport G H
    F.leftThetaWedge F.rightThetaWedge F.thetaWedge_color
  refine ⟨hgamma.trans hdegree, ?_, ?_⟩
  · have hleftCenter : F.leftRhoWedge.center = wG.sourceOuter := by
      unfold leftRhoWedge
      exact RootWedge.ofAdjacentEdges_center _ _ _
    have hrightCenter : F.rightRhoWedge.center = wH.center := by
      unfold rightRhoWedge
      exact RootWedge.ofAdjacentEdges_center _ _ _
    rw [hleftCenter] at hrho
    rw [hrightCenter] at hrho
    exact hrho.trans hdegree
  · have hleftCenter : F.leftThetaWedge.center = wG.targetOuter := by
      unfold leftThetaWedge
      exact RootWedge.ofAdjacentEdges_center _ _ _
    have hrightCenter : F.rightThetaWedge.center = wH.center := by
      unfold rightThetaWedge
      exact RootWedge.ofAdjacentEdges_center _ _ _
    rw [hleftCenter] at htheta
    rw [hrightCenter] at htheta
    exact htheta.trans hdegree

/-- The third-spoke endpoint is cubic by endpoint-degree transport from the
left closing edge. -/
theorem thirdVertex_degree_eq_three
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hdegree : H.degree wH.center = 3) :
    H.degree F.thirdVertex = 3 := by
  let data := Ctxt.endpointDegreeBridgeData G H
  have hpairColor := Ctxt.targetVertexColor_transport_of_pairColor G H
    F.rhoWedge_color
  have hdegrees := data.edgeEndpointDegrees_transport_of_vertexColor
    G H Ctxt hpairColor
  rw [F.leftRhoWedge_target, F.rightRhoWedge_target] at hdegrees
  have hleft := F.left_three_center_degrees hdegree
  unfold edgeEndpointDegrees at hdegrees
  rw [RootWedge.closingEdge_val, Sym2.map_mk] at hdegrees
  unfold thirdEdge at hdegrees
  rw [
    Sym2.map_mk, hleft.2.1, hleft.2.2, hdegree] at hdegrees
  rw [Sym2.eq_iff] at hdegrees
  rcases hdegrees with h | h <;> omega

/-- The target outer endpoint of the star realization is cubic by transport
from the closing realization's target leg. -/
theorem targetOuter_degree_eq_three
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hdegree : H.degree wH.center = 3) :
    H.degree wH.targetOuter = 3 := by
  let data := Ctxt.endpointDegreeBridgeData G H
  have hpairColor := Ctxt.targetVertexColor_transport_of_pairColor G H
    F.thetaWedge_color
  have hdegrees := data.edgeEndpointDegrees_transport_of_vertexColor
    G H Ctxt hpairColor
  rw [F.leftThetaWedge_target, F.rightThetaWedge_target] at hdegrees
  have hleft := F.left_three_center_degrees hdegree
  unfold edgeEndpointDegrees at hdegrees
  rw [wG.target_eq, Sym2.map_mk, wH.target_eq, Sym2.map_mk,
    hleft.1, hleft.2.2, hdegree] at hdegrees
  rw [Sym2.eq_iff] at hdegrees
  rcases hdegrees with h | h <;> omega

/-- Transport of the source-edge endpoint-degree pair makes its other
endpoint cubic whenever the center is cubic. -/
theorem sourceOuter_degree_eq_three
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hdegree : H.degree wH.center = 3) :
    H.degree wH.sourceOuter = 3 := by
  let data := Ctxt.endpointDegreeBridgeData G H
  have hpairColor := Ctxt.sourceVertexColor_transport_of_pairColor G H F.color
  have hdegrees := data.edgeEndpointDegrees_transport_of_vertexColor
    G H Ctxt hpairColor
  have hleft := F.left_three_center_degrees hdegree
  unfold edgeEndpointDegrees at hdegrees
  rw [wG.source_eq, Sym2.map_mk, wH.source_eq, Sym2.map_mk,
    hleft.1, hleft.2.1, hdegree] at hdegrees
  rw [Sym2.eq_iff] at hdegrees
  rcases hdegrees with h | h <;> omega

/-- **Cubic exceptional contradiction for the coherent carrier.** -/
theorem false_of_centerDegree_eq_three
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hdegree : H.degree wH.center = 3) : False := by
  let K4 : ExhaustedK4Configuration H wH.center wH.sourceOuter
      wH.targetOuter F.thirdVertex :=
    { ab := wH.center_adj_sourceOuter
      ac := wH.center_adj_targetOuter
      ad := F.center_third
      bc := F.closedH
      bd := F.sourceOuter_third
      cd := F.targetOuter_third
      degree_a := hdegree
      degree_b := F.sourceOuter_degree_eq_three hdegree
      degree_c := F.targetOuter_degree_eq_three hdegree
      degree_d := F.thirdVertex_degree_eq_three hdegree }
  have hdarts := K4.dartProfile_linePartitionH_a_eq_b_on_ab
    G Ctxt.connectedH
  have hsource :
      (⟨s(wH.center, wH.sourceOuter), wH.center_adj_sourceOuter⟩ :
        H.edgeSet) = wH.source := by
    apply Subtype.ext
    exact wH.source_eq.symm
  rw [hsource] at hdarts
  exact F.sourceEndpointDartsNe hdarts

/-- Combining the cubic branch with the transported coherent carrier excludes
the functional zero configuration at every center degree at least three. -/
theorem false_of_three_le_centerDegree
    (F : CrossFunctionalDartZeroCase G H Ctxt wG wH)
    (hthree : 3 ≤ H.degree wH.center) : False := by
  by_cases hdegree : H.degree wH.center = 3
  · exact F.false_of_centerDegree_eq_three hdegree
  · have hfour : 4 ≤ H.degree wH.center := by omega
    exact Ctxt.not_functional_closing_vs_thirdSpoke_of_four_le_degree
      G H wG wH F.closedG F.color F.rho F.uniqueClosing
      F.center_third F.third_ne_sourceOuter F.third_ne_targetOuter
      F.uniqueThird hfour

end CrossFunctionalDartZeroCase

end ILGProof.BackwardTransfer
