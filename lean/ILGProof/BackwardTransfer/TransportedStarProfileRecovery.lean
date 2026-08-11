import ILGProof.BackwardTransfer.StarProfileRecovery
import ILGProof.BackwardTransfer.TransportedProfiles
import ILGProof.BackwardTransfer.ResidualContext

/-!
# Transported recovery of root star profiles

This module compares the root star profiles recovered on the two sides of a
line-graph stable-pair bridge.  Profiles on the right are pulled back along
the transported diagonal-fiber equivalence.  Open wedges are compared using
equation (A.6), transport of `h^*`, and equation (A.5).  The all-closed branch
uses the proved twin-swap automorphism on each side.

The final packaging theorem keeps the remaining wedge-type prerequisites
explicit: it assumes stable-color compatibility of wedge openness on each
root and transport of open outgoing relations across the bridge.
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

variable {X : Type u} {Y : Type v} {C D : Type*}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable [Fintype C] [Fintype D] [DecidableEq C] [DecidableEq D]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]
variable (P : StablePairPartition G.edgeSet C)
variable (Q : StablePairPartition H.edgeSet D)
variable {e : C ≃ D}

/-- A right-root star profile with its diagonal-fiber coordinates pulled
back along a general basis-algebra bridge. -/
def transportedStarProfileQ
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (y : Y) : StarProfile G P :=
  fun alpha => starProfile H Q y (B.fiberColorEquiv alpha)

/-- The unordered endpoint star-profile pair of a right root edge, with
coordinates pulled back to the left diagonal-fiber labels. -/
def transportedEndpointStarProfilesQ
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (edge : H.edgeSet) : Sym2 (StarProfile G P) :=
  edge.1.map (transportedStarProfileQ G H P Q B)

/-- Intrinsic center/outer presentation of a transported right wedge. -/
theorem transportedEndpointStarProfilesQ_wedgeSource
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (w : RootWedge H) :
    transportedEndpointStarProfilesQ G H P Q B w.source =
      s(transportedStarProfileQ G H P Q B w.center,
        transportedStarProfileQ G H P Q B w.sourceOuter) := by
  unfold transportedEndpointStarProfilesQ
  rw [w.source_eq, Sym2.map_mk]

/-- Corresponding open stable-relation wedges have identical center star
profiles after the right profile coordinates are pulled back. -/
theorem openWedge_centerStarProfile_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (gamma : C) (wG : RootWedge G) (wH : RootWedge H)
    (hOpenG : wG.IsOpen) (hOpenH : wH.IsOpen)
    (hcolorG : P.color wG.source wG.target = gamma)
    (hcolorH : Q.color wH.source wH.target = e gamma) :
    starProfile G P wG.center =
      transportedStarProfileQ G H P Q B wH.center := by
  let alpha := P.sourceFiberColor B.equalityCompatibleP gamma
  let beta := P.targetFiberColor B.equalityCompatibleP gamma
  have hsourceG :
      P.diagonalFiberColor B.equalityCompatibleP wG.source = alpha := by
    have h := P.sourceFiberColor_color B.equalityCompatibleP
      wG.source wG.target
    rw [hcolorG] at h
    exact h.symm
  have htargetG :
      P.diagonalFiberColor B.equalityCompatibleP wG.target = beta := by
    have h := P.targetFiberColor_color B.equalityCompatibleP
      wG.source wG.target
    rw [hcolorG] at h
    exact h.symm
  have hsourceH :
      Q.diagonalFiberColor B.equalityCompatibleQ wH.source =
        B.fiberColorEquiv alpha := by
    have h := Q.sourceFiberColor_color B.equalityCompatibleQ
      wH.source wH.target
    rw [hcolorH, ← B.fiberColorEquiv_source] at h
    exact h.symm
  have htargetH :
      Q.diagonalFiberColor B.equalityCompatibleQ wH.target =
        B.fiberColorEquiv beta := by
    have h := Q.targetFiberColor_color B.equalityCompatibleQ
      wH.source wH.target
    rw [hcolorH, ← B.fiberColorEquiv_target] at h
    exact h.symm
  funext delta
  change starProfile G P wG.center delta =
    starProfile H Q wH.center (B.fiberColorEquiv delta)
  rw [starProfile_openWedge G P B.equalityCompatibleP
      B.adjacencyCompatibleP wG hOpenG alpha beta delta
      hsourceG htargetG,
    starProfile_openWedge H Q B.equalityCompatibleQ
      B.adjacencyCompatibleQ wH hOpenH
      (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta)
      (B.fiberColorEquiv delta) hsourceH htargetH,
    hcolorG, hcolorH,
    relationFiberCommonNeighborVector_transport G P H Q B gamma delta]
  simp

/-- Corresponding open wedges carry the same unordered endpoint profile
pair after coordinate transport.  Center profiles come from (A.6); the
outer profiles follow by cancellation in the transported (A.5). -/
theorem endpointStarProfiles_openWedge_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (gamma : C) (wG : RootWedge G) (wH : RootWedge H)
    (hOpenG : wG.IsOpen) (hOpenH : wH.IsOpen)
    (hcolorG : P.color wG.source wG.target = gamma)
    (hcolorH : Q.color wH.source wH.target = e gamma) :
    endpointStarProfiles G P wG.source =
      transportedEndpointStarProfilesQ G H P Q B wH.source := by
  let alpha := P.sourceFiberColor B.equalityCompatibleP gamma
  have hsourceG :
      P.diagonalFiberColor B.equalityCompatibleP wG.source = alpha := by
    have h := P.sourceFiberColor_color B.equalityCompatibleP
      wG.source wG.target
    rw [hcolorG] at h
    exact h.symm
  have hsourceH :
      Q.diagonalFiberColor B.equalityCompatibleQ wH.source =
        B.fiberColorEquiv alpha := by
    have h := Q.sourceFiberColor_color B.equalityCompatibleQ
      wH.source wH.target
    rw [hcolorH, ← B.fiberColorEquiv_source] at h
    exact h.symm
  have hcenter := openWedge_centerStarProfile_transport G H P Q B
    gamma wG wH hOpenG hOpenH hcolorG hcolorH
  have houter : starProfile G P wG.sourceOuter =
      transportedStarProfileQ G H P Q B wH.sourceOuter := by
    funext delta
    have hsumG :=
      RootWedge.starProfile_center_add_sourceOuter_eq_edgeStarSum
        G P B.equalityCompatibleP B.adjacencyCompatibleP
          B.swapCompatibleP wG alpha delta hsourceG
    have hsumH :=
      RootWedge.starProfile_center_add_sourceOuter_eq_edgeStarSum
        H Q B.equalityCompatibleQ B.adjacencyCompatibleQ
          B.swapCompatibleQ wH (B.fiberColorEquiv alpha)
            (B.fiberColorEquiv delta) hsourceH
    rw [edgeStarSum_transport G P H Q B alpha delta] at hsumH
    change transportedStarProfileQ G H P Q B wH.center delta +
        transportedStarProfileQ G H P Q B wH.sourceOuter delta =
      edgeStarSum G P B.equalityCompatibleP alpha delta at hsumH
    have hsums := hsumG.trans hsumH.symm
    rw [congrFun hcenter delta] at hsums
    exact Nat.add_left_cancel hsums
  rw [endpointStarProfiles_wedgeSource G P wG,
    transportedEndpointStarProfilesQ_wedgeSource G H P Q B wH,
    hcenter, houter]

/-! ## Consequences of the upstream wedge-openness transport interface -/

/-- Cross-root wedge visibility implies that openness is constant on each
left stable adjacent relation. -/
theorem wedgeOpennessCompatible_left_of_cross
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := P) (Q := Q) e) :
    WedgeOpennessCompatible G P := by
  intro w₁ w₂ hcolor
  let gamma := P.color w₁.source w₁.target
  have hGammaAdjG : IsAdjacentLineColor G P gamma := by
    apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mp w₁.adjacent
    exact (P.color_representative gamma).symm
  have hGammaAdjH : IsAdjacentLineColor H Q (e gamma) :=
    (B.adjacencyRepresentative_iff gamma).mp hGammaAdjG
  let wH := coloredRootWedge H Q B.adjacencyCompatibleQ
    (e gamma) hGammaAdjH
      (Q.representative (e gamma)).1 (Q.representative (e gamma)).2
      (Q.color_representative (e gamma))
  have hwHcolor : Q.color wH.source wH.target = e gamma :=
    Q.color_representative (e gamma)
  have h₁ : Q.color wH.source wH.target =
      e (P.color w₁.source w₁.target) := by
    exact hwHcolor
  have h₂ : Q.color wH.source wH.target =
      e (P.color w₂.source w₂.target) := by
    exact hwHcolor.trans (congrArg e hcolor)
  exact (hCross w₁ wH h₁).trans (hCross w₂ wH h₂).symm

/-- Cross-root wedge visibility also implies that openness is constant on
each right stable adjacent relation. -/
theorem wedgeOpennessCompatible_right_of_cross
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := P) (Q := Q) e) :
    WedgeOpennessCompatible H Q := by
  intro w₁ w₂ hcolor
  let gamma := e.symm (Q.color w₁.source w₁.target)
  have hGammaAdjH : IsAdjacentLineColor H Q (e gamma) := by
    change H.lineGraph.Adj (Q.representative (e gamma)).1
      (Q.representative (e gamma)).2
    simpa [gamma] using
      ((B.adjacencyCompatibleQ.iff_of_color_eq
        (Q.color_representative
          (Q.color w₁.source w₁.target)).symm).mp w₁.adjacent)
  have hGammaAdjG : IsAdjacentLineColor G P gamma :=
    (B.adjacencyRepresentative_iff gamma).mpr hGammaAdjH
  let wG := coloredRootWedge G P B.adjacencyCompatibleP gamma hGammaAdjG
    (P.representative gamma).1 (P.representative gamma).2
      (P.color_representative gamma)
  have hwGcolor : P.color wG.source wG.target = gamma :=
    P.color_representative gamma
  have h₁ : Q.color w₁.source w₁.target =
      e (P.color wG.source wG.target) := by
    rw [hwGcolor]
    simp [gamma]
  have h₂ : Q.color w₂.source w₂.target =
      e (P.color wG.source wG.target) := by
    rw [← hcolor]
    exact h₁
  exact (hCross wG w₁ h₁).symm.trans (hCross wG w₂ h₂)

/-- An open outgoing relation has a successor at every edge in its source
fiber. -/
theorem IsOpenOutgoingRelation.exists_successor
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (hSwap : SwapCompatible P)
    {alpha : FiberColor P} {gamma : C}
    (hOpen : IsOpenOutgoingRelation G P hEq hAdj alpha gamma)
    (edge : G.edgeSet)
    (hedge : P.diagonalFiberColor hEq edge = alpha) :
    ∃ other : G.edgeSet, P.color edge other = gamma := by
  have hsource : P.color edge edge = P.sourceColor gamma := by
    have hedgeVal := congrArg Subtype.val hedge
    have hsourceVal := congrArg Subtype.val hOpen.sourceFiber
    exact hedgeVal.trans hsourceVal.symm
  have hcard : 0 <
      (Finset.univ.filter fun other : G.edgeSet =>
        P.color edge other = gamma).card := by
    rw [← P.outValency_eq_card hSwap gamma edge hsource]
    exact P.outValency_pos hSwap gamma
  obtain ⟨other, hother⟩ := Finset.card_pos.mp hcard
  exact ⟨other, (Finset.mem_filter.mp hother).2⟩

/-- Open outgoing stable relations correspond under cross-root wedge
visibility. -/
theorem isOpenOutgoingRelation_transport_iff
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := P) (Q := Q) e)
    (alpha : FiberColor P) (gamma : C) :
    IsOpenOutgoingRelation H Q B.equalityCompatibleQ
        B.adjacencyCompatibleQ (B.fiberColorEquiv alpha) (e gamma) ↔
      IsOpenOutgoingRelation G P B.equalityCompatibleP
        B.adjacencyCompatibleP alpha gamma := by
  constructor
  · intro hH
    refine
      { sourceFiber := ?_
        adjacent := (B.adjacencyRepresentative_iff gamma).mpr hH.adjacent
        isOpen := ?_ }
    · apply B.fiberColorEquiv.injective
      rw [B.fiberColorEquiv_source]
      exact hH.sourceFiber
    · intro edge other hcolor
      let wG := coloredRootWedge G P B.adjacencyCompatibleP gamma
        ((B.adjacencyRepresentative_iff gamma).mpr hH.adjacent)
          edge other hcolor
      let wH := coloredRootWedge H Q B.adjacencyCompatibleQ (e gamma)
        hH.adjacent (Q.representative (e gamma)).1
          (Q.representative (e gamma)).2
          (Q.color_representative (e gamma))
      have hcorrespond : Q.color wH.source wH.target =
          e (P.color wG.source wG.target) := by
        exact (Q.color_representative (e gamma)).trans
          (congrArg e hcolor).symm
      exact (hCross wG wH hcorrespond).mpr
        (hH.isOpen _ _ (Q.color_representative (e gamma)))
  · intro hG
    refine
      { sourceFiber := ?_
        adjacent := (B.adjacencyRepresentative_iff gamma).mp hG.adjacent
        isOpen := ?_ }
    · rw [← B.fiberColorEquiv_source, hG.sourceFiber]
    · intro edge other hcolor
      let wG := coloredRootWedge G P B.adjacencyCompatibleP gamma
        hG.adjacent (P.representative gamma).1
          (P.representative gamma).2 (P.color_representative gamma)
      let wH := coloredRootWedge H Q B.adjacencyCompatibleQ (e gamma)
        ((B.adjacencyRepresentative_iff gamma).mp hG.adjacent)
          edge other hcolor
      have hcorrespond : Q.color wH.source wH.target =
          e (P.color wG.source wG.target) := by
        exact hcolor.trans
          (congrArg e (P.color_representative gamma).symm)
      exact (hCross wG wH hcorrespond).mp
        (hG.isOpen _ _ (P.color_representative gamma))

/-- Existence of an open outgoing relation from corresponding diagonal
fibers is transported. -/
theorem exists_openOutgoingRelation_transport_iff
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := P) (Q := Q) e)
    (alpha : FiberColor P) :
    (∃ gammaH : D,
      IsOpenOutgoingRelation H Q B.equalityCompatibleQ
        B.adjacencyCompatibleQ (B.fiberColorEquiv alpha) gammaH) ↔
      ∃ gammaG : C,
        IsOpenOutgoingRelation G P B.equalityCompatibleP
          B.adjacencyCompatibleP alpha gammaG := by
  constructor
  · rintro ⟨gammaH, hH⟩
    let gammaG := e.symm gammaH
    refine ⟨gammaG, ?_⟩
    apply (isOpenOutgoingRelation_transport_iff G H P Q B hCross
      alpha gammaG).mp
    simpa [gammaG] using hH
  · rintro ⟨gammaG, hG⟩
    exact ⟨e gammaG,
      (isOpenOutgoingRelation_transport_iff G H P Q B hCross
        alpha gammaG).mpr hG⟩

/-- The open-outgoing branch transports the unordered endpoint star-profile
pair for arbitrary edges in corresponding diagonal fibers. -/
theorem endpointStarProfiles_openOutgoing_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := P) (Q := Q) e)
    (alpha : FiberColor P) (gamma : C)
    (hOpenG : IsOpenOutgoingRelation G P B.equalityCompatibleP
      B.adjacencyCompatibleP alpha gamma)
    (edgeG : G.edgeSet) (edgeH : H.edgeSet)
    (hedgeG : P.diagonalFiberColor B.equalityCompatibleP edgeG = alpha)
    (hedgeH : Q.diagonalFiberColor B.equalityCompatibleQ edgeH =
      B.fiberColorEquiv alpha) :
    endpointStarProfiles G P edgeG =
      transportedEndpointStarProfilesQ G H P Q B edgeH := by
  have hOpenH := (isOpenOutgoingRelation_transport_iff G H P Q B hCross
    alpha gamma).mpr hOpenG
  obtain ⟨otherG, hcolorG⟩ :=
    IsOpenOutgoingRelation.exists_successor G P B.equalityCompatibleP
      B.adjacencyCompatibleP B.swapCompatibleP hOpenG edgeG hedgeG
  obtain ⟨otherH, hcolorH⟩ :=
    IsOpenOutgoingRelation.exists_successor H Q B.equalityCompatibleQ
      B.adjacencyCompatibleQ B.swapCompatibleQ hOpenH edgeH hedgeH
  let wG := coloredRootWedge G P B.adjacencyCompatibleP gamma
    hOpenG.adjacent edgeG otherG hcolorG
  let wH := coloredRootWedge H Q B.adjacencyCompatibleQ (e gamma)
    hOpenH.adjacent edgeH otherH hcolorH
  exact endpointStarProfiles_openWedge_transport G H P Q B gamma wG wH
    (hOpenG.isOpen edgeG otherG hcolorG)
    (hOpenH.isOpen edgeH otherH hcolorH) hcolorG hcolorH

/-! ## Canonical line-partition packaging -/

section Canonical

variable (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)

/-- Once wedge openness is visible on stable relations, endpoint star
profiles are constant on every left diagonal line fiber. -/
theorem endpointStarProfiles_linePartitionG_eq_of_wedgeOpenness
    (hWedge : WedgeOpennessCompatible G (LinePartitionG G H))
    (alpha : FiberColor (LinePartitionG G H))
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₁ = alpha)
    (hedge₂ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₂ = alpha) :
    endpointStarProfiles G (LinePartitionG G H) edge₁ =
      endpointStarProfiles G (LinePartitionG G H) edge₂ := by
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorG G H,
      IsOpenOutgoingRelation G (LinePartitionG G H)
        B.equalityCompatibleP B.adjacencyCompatibleP alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointStarProfiles_eq_of_openOutgoingRelation G
      (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        B.swapCompatibleP alpha gamma hGamma edge₁ edge₂ hedge₁ hedge₂
  · have hClosed := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      G (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        hWedge alpha hOpen
    exact endpointStarProfiles_linePartitionG_eq_of_allWedgesClosed
      G H hLine alpha hClosed edge₁ edge₂ hedge₁ hedge₂

/-- Right-root counterpart of endpoint-profile constancy on every diagonal
line fiber. -/
theorem endpointStarProfiles_linePartitionH_eq_of_wedgeOpenness
    (hWedge : WedgeOpennessCompatible H (LinePartitionH G H))
    (alpha : FiberColor (LinePartitionH G H))
    (edge₁ edge₂ : H.edgeSet)
    (hedge₁ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₁ = alpha)
    (hedge₂ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₂ = alpha) :
    endpointStarProfiles H (LinePartitionH G H) edge₁ =
      endpointStarProfiles H (LinePartitionH G H) edge₂ := by
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorH G H,
      IsOpenOutgoingRelation H (LinePartitionH G H)
        B.equalityCompatibleQ B.adjacencyCompatibleQ alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointStarProfiles_eq_of_openOutgoingRelation H
      (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        B.swapCompatibleQ alpha gamma hGamma edge₁ edge₂ hedge₁ hedge₂
  · have hClosed := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      H (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        hWedge alpha hOpen
    exact endpointStarProfiles_linePartitionH_eq_of_allWedgesClosed
      G H hLine alpha hClosed edge₁ edge₂ hedge₁ hedge₂

/-- In the all-closed branch, corresponding canonical diagonal fibers carry
the same transported unordered endpoint star-profile pair. -/
theorem endpointStarProfiles_linePartitions_mk_transport_of_allWedgesClosed
    (alpha : FiberColor (LinePartitionG G H))
    (hClosedG : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    (hClosedH : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha))
    {u v : X} {x y : Y} (huv : G.Adj u v) (hxy : H.Adj x y)
    (hedgeG : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
        ⟨s(u, v), huv⟩ = alpha)
    (hedgeH : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ⟨s(x, y), hxy⟩ =
          (lineBasisBridge G H hLine).fiberColorEquiv alpha) :
    endpointStarProfiles G (LinePartitionG G H) ⟨s(u, v), huv⟩ =
      transportedEndpointStarProfilesQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H hLine)
          ⟨s(x, y), hxy⟩ := by
  let B := lineBasisBridge G H hLine
  have hG := starProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
    G H hLine alpha hClosedG huv hedgeG
  have hH := starProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
    G H hLine (B.fiberColorEquiv alpha) hClosedH hxy hedgeH
  have htransportedH : transportedStarProfileQ G H (LinePartitionG G H)
      (LinePartitionH G H) B x =
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H) B y := by
    funext delta
    exact congrFun hH (B.fiberColorEquiv delta)
  have hux : starProfile G (LinePartitionG G H) u =
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) B x := by
    funext delta
    have hsumG := starProfile_add_eq_edgeStarSum G (LinePartitionG G H)
      B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
        huv alpha delta hedgeG
    have hsumH := starProfile_add_eq_edgeStarSum H (LinePartitionH G H)
      B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
        hxy (B.fiberColorEquiv alpha) (B.fiberColorEquiv delta) hedgeH
    rw [edgeStarSum_transport G (LinePartitionG G H) H
      (LinePartitionH G H) B alpha delta] at hsumH
    change transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H) B x delta +
        transportedStarProfileQ G H (LinePartitionG G H)
          (LinePartitionH G H) B y delta =
      edgeStarSum G (LinePartitionG G H) B.equalityCompatibleP
        alpha delta at hsumH
    rw [← congrFun hG delta] at hsumG
    rw [← congrFun htransportedH delta] at hsumH
    omega
  change
    s(starProfile G (LinePartitionG G H) u,
      starProfile G (LinePartitionG G H) v) =
    s(transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) B x,
      transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) B y)
  rw [← hG, ← htransportedH, hux]

/-- Arbitrary-edge all-closed transport between the canonical line
partitions. -/
theorem endpointStarProfiles_linePartitions_transport_of_allWedgesClosed
    (alpha : FiberColor (LinePartitionG G H))
    (hClosedG : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    (hClosedH : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha))
    (edgeG : G.edgeSet) (edgeH : H.edgeSet)
    (hedgeG : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edgeG = alpha)
    (hedgeH : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edgeH =
        (lineBasisBridge G H hLine).fiberColorEquiv alpha) :
    endpointStarProfiles G (LinePartitionG G H) edgeG =
      transportedEndpointStarProfilesQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H hLine) edgeH := by
  rcases edgeG with ⟨edgeG, hedgeSetG⟩
  induction edgeG using Sym2.inductionOn with
  | _ u v =>
      rcases edgeH with ⟨edgeH, hedgeSetH⟩
      induction edgeH using Sym2.inductionOn with
      | _ x y =>
          change G.Adj u v at hedgeSetG
          change H.Adj x y at hedgeSetH
          exact
            endpointStarProfiles_linePartitions_mk_transport_of_allWedgesClosed
              G H hLine alpha hClosedG hClosedH hedgeSetG hedgeSetH
                hedgeG hedgeH

/-- Full endpoint-profile transport for corresponding diagonal fibers,
split internally into the open-outgoing and all-closed branches. -/
theorem endpointStarProfiles_linePartitions_transport
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := LinePartitionG G H) (Q := LinePartitionH G H)
      (lineColorEquiv G H hLine))
    (alpha : FiberColor (LinePartitionG G H))
    (edgeG : G.edgeSet) (edgeH : H.edgeSet)
    (hedgeG : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edgeG = alpha)
    (hedgeH : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edgeH =
        (lineBasisBridge G H hLine).fiberColorEquiv alpha) :
    endpointStarProfiles G (LinePartitionG G H) edgeG =
      transportedEndpointStarProfilesQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H hLine) edgeH := by
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorG G H,
      IsOpenOutgoingRelation G (LinePartitionG G H)
        B.equalityCompatibleP B.adjacencyCompatibleP alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointStarProfiles_openOutgoing_transport G H
      (LinePartitionG G H) (LinePartitionH G H) B hCross
        alpha gamma hGamma edgeG edgeH hedgeG hedgeH
  · have hWedgeG := wedgeOpennessCompatible_left_of_cross G H
      (LinePartitionG G H) (LinePartitionH G H) B hCross
    have hWedgeH := wedgeOpennessCompatible_right_of_cross G H
      (LinePartitionG G H) (LinePartitionH G H) B hCross
    have hClosedG := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      G (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        hWedgeG alpha hOpen
    have hNoOpenH : ¬∃ gamma : LineColorH G H,
        IsOpenOutgoingRelation H (LinePartitionH G H)
          B.equalityCompatibleQ B.adjacencyCompatibleQ
            (B.fiberColorEquiv alpha) gamma := by
      exact fun h => hOpen
        ((exists_openOutgoingRelation_transport_iff G H
          (LinePartitionG G H) (LinePartitionH G H) B hCross alpha).mp h)
    have hClosedH := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      H (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        hWedgeH (B.fiberColorEquiv alpha) hNoOpenH
    exact endpointStarProfiles_linePartitions_transport_of_allWedgesClosed
      G H hLine alpha hClosedG hClosedH edgeG edgeH hedgeG hedgeH

end Canonical

/-! ## Residual bridge package -/

/-- The endpoint star-profile data needed by open-wedge dart recovery: profile
pairs are constant in each canonical diagonal fiber and transport across
corresponding fibers. -/
structure EndpointStarProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_const : ∀ {edge other : G.edgeSet},
    (LinePartitionG G H).vertexColor edge =
      (LinePartitionG G H).vertexColor other →
    endpointStarProfiles G (LinePartitionG G H) edge =
      endpointStarProfiles G (LinePartitionG G H) other
  right_const : ∀ {edge other : H.edgeSet},
    (LinePartitionH G H).vertexColor edge =
      (LinePartitionH G H).vertexColor other →
    endpointStarProfiles H (LinePartitionH G H) edge =
      endpointStarProfiles H (LinePartitionH G H) other
  transport : ∀ {edge : G.edgeSet} {other : H.edgeSet},
    lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor other →
    endpointStarProfiles G (LinePartitionG G H) edge =
      transportedEndpointStarProfilesQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent) other

/-- Cross-root wedge visibility supplies the complete endpoint star-profile
bridge package. -/
theorem ResidualContext.endpointStarProfileBridgeData
    (Ctxt : ResidualContext G H)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := LinePartitionG G H) (Q := LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent)) :
    EndpointStarProfileBridgeData G H Ctxt := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  have hWedgeG := wedgeOpennessCompatible_left_of_cross G H
    (LinePartitionG G H) (LinePartitionH G H) B hCross
  have hWedgeH := wedgeOpennessCompatible_right_of_cross G H
    (LinePartitionG G H) (LinePartitionH G H) B hCross
  refine
    { left_const := ?_
      right_const := ?_
      transport := ?_ }
  · intro edge other hcolor
    let alpha := (LinePartitionG G H).diagonalFiberColor
      B.equalityCompatibleP edge
    apply endpointStarProfiles_linePartitionG_eq_of_wedgeOpenness
      G H Ctxt.lineEquivalent hWedgeG alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm
  · intro edge other hcolor
    let alpha := (LinePartitionH G H).diagonalFiberColor
      B.equalityCompatibleQ edge
    apply endpointStarProfiles_linePartitionH_eq_of_wedgeOpenness
      G H Ctxt.lineEquivalent hWedgeH alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm
  · intro edge other hcolor
    let alpha := (LinePartitionG G H).diagonalFiberColor
      B.equalityCompatibleP edge
    apply endpointStarProfiles_linePartitions_transport G H
      Ctxt.lineEquivalent hCross alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm

end ILGProof.BackwardTransfer
