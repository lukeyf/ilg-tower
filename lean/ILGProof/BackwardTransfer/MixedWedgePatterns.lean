import ILGProof.BackwardTransfer.WedgeGeometryCounts

/-!
# Degree patterns forced by a mixed transported wedge relation

Equation (A.4) says that, when corresponding wedges have different
open/closed type, the open center has degree one larger than the closed
center.  Endpoint-degree transport then forces the exchanged degree matching
on both legs.  This file packages that short bridge from the coherent data to
the two pure geometric patterns used by the high--high counting argument.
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

variable (Ctxt : ResidualContext G H)

/-- Correspondence of a pair color induces correspondence of its source
diagonal line colors. -/
theorem ResidualContext.sourceVertexColor_transport_of_pairColor
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge' := by
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hsourceG := P.sourceFiberColor_color
    B.equalityCompatibleP edge other
  have hsourceH := Q.sourceFiberColor_color
    B.equalityCompatibleQ edge' other'
  have hfiber : B.fiberColorEquiv
        (P.diagonalFiberColor B.equalityCompatibleP edge) =
      Q.diagonalFiberColor B.equalityCompatibleQ edge' := by
    rw [← hsourceG, B.fiberColorEquiv_source, ← hcolor, hsourceH]
  exact congrArg Subtype.val hfiber

/-- Correspondence of a pair color induces correspondence of its target
diagonal line colors. -/
theorem ResidualContext.targetVertexColor_transport_of_pairColor
    {edge other : G.edgeSet} {edge' other' : H.edgeSet}
    (hcolor : (LinePartitionH G H).color edge' other' =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color edge other)) :
    lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor other) =
      (LinePartitionH G H).vertexColor other' := by
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have htargetG := P.targetFiberColor_color
    B.equalityCompatibleP edge other
  have htargetH := Q.targetFiberColor_color
    B.equalityCompatibleQ edge' other'
  have hfiber : B.fiberColorEquiv
        (P.diagonalFiberColor B.equalityCompatibleP other) =
      Q.diagonalFiberColor B.equalityCompatibleQ other' := by
    rw [← htargetG, B.fiberColorEquiv_target, ← hcolor, htargetH]
  exact congrArg Subtype.val hfiber

/-- A closed left wedge corresponding to an open right wedge has the exact
low--high / high--low endpoint-degree pattern used by the wedge-type lemma in
Appendix A.2. -/
theorem ResidualContext.closedG_openH_degreePatterns
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hclosed : wG.IsClosed) (hopen : wH.IsOpen) :
    ClosedLowHighPattern G wG (G.degree wG.center) ∧
      OpenHighLowPattern H wH (G.degree wG.center) := by
  let data := Ctxt.endpointDegreeBridgeData G H
  have hcenter : H.degree wH.center = G.degree wG.center + 1 := by
    apply open_centerDegree_eq_closed_add_one_transport G H
      Ctxt.lineEquivalent wG wH
      ((LinePartitionG G H).color wG.source wG.target)
      rfl hcolor hclosed hopen
  have hsourceDegrees :=
    data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
      (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor)
  have htargetDegrees :=
    data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
      (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor)
  have hsourcePairs :
      s(G.degree wG.center, G.degree wG.sourceOuter) =
        s(H.degree wH.center, H.degree wH.sourceOuter) := by
    simpa only [edgeEndpointDegrees, wG.source_eq, wH.source_eq,
      Sym2.map_mk] using hsourceDegrees
  have htargetPairs :
      s(G.degree wG.center, G.degree wG.targetOuter) =
        s(H.degree wH.center, H.degree wH.targetOuter) := by
    simpa only [edgeEndpointDegrees, wG.target_eq, wH.target_eq,
      Sym2.map_mk] using htargetDegrees
  rw [hcenter] at hsourcePairs htargetPairs
  have hsource := sym2_eq_successor_exchange hsourcePairs
  have htarget := sym2_eq_successor_exchange htargetPairs
  exact
    ⟨{ isClosed := hclosed
       centerDegree := rfl
       sourceOuterDegree := hsource.1
       targetOuterDegree := htarget.1 },
     { isOpen := hopen
       centerDegree := hcenter
       sourceOuterDegree := hsource.2
       targetOuterDegree := htarget.2 }⟩

/-- The symmetric mixed case: an open left wedge and a closed right wedge
have the same two patterns with the right center degree as the low value. -/
theorem ResidualContext.openG_closedH_degreePatterns
    (wG : RootWedge G) (wH : RootWedge H)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target))
    (hopen : wG.IsOpen) (hclosed : wH.IsClosed) :
    OpenHighLowPattern G wG (H.degree wH.center) ∧
      ClosedLowHighPattern H wH (H.degree wH.center) := by
  let data := Ctxt.endpointDegreeBridgeData G H
  have hvalue := wedgeCenterValue_transport G H Ctxt.lineEquivalent
    wG wH ((LinePartitionG G H).color wG.source wG.target) rfl hcolor
  have hcenter : G.degree wG.center = H.degree wH.center + 1 := by
    have hGtwo := wG.two_le_center_degree
    have hHtwo := wH.two_le_center_degree
    have hnopen : ¬wG.IsClosed := hopen
    simp [hnopen, hclosed] at hvalue
    omega
  have hsourceDegrees :=
    data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
      (Ctxt.sourceVertexColor_transport_of_pairColor G H hcolor)
  have htargetDegrees :=
    data.edgeEndpointDegrees_transport_of_vertexColor G H Ctxt
      (Ctxt.targetVertexColor_transport_of_pairColor G H hcolor)
  have hsourcePairs :
      s(H.degree wH.center, H.degree wH.sourceOuter) =
        s(G.degree wG.center, G.degree wG.sourceOuter) := by
    symm
    simpa only [edgeEndpointDegrees, wG.source_eq, wH.source_eq,
      Sym2.map_mk] using hsourceDegrees
  have htargetPairs :
      s(H.degree wH.center, H.degree wH.targetOuter) =
        s(G.degree wG.center, G.degree wG.targetOuter) := by
    symm
    simpa only [edgeEndpointDegrees, wG.target_eq, wH.target_eq,
      Sym2.map_mk] using htargetDegrees
  rw [hcenter] at hsourcePairs htargetPairs
  have hsource := sym2_eq_successor_exchange hsourcePairs
  have htarget := sym2_eq_successor_exchange htargetPairs
  exact
    ⟨{ isOpen := hopen
       centerDegree := hcenter
       sourceOuterDegree := hsource.2
       targetOuterDegree := htarget.2 },
     { isClosed := hclosed
       centerDegree := rfl
       sourceOuterDegree := hsource.1
       targetOuterDegree := htarget.1 }⟩

end ILGProof.BackwardTransfer
