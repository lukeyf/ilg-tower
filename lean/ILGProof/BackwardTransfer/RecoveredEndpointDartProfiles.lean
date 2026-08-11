import ILGProof.BackwardTransfer.DartProfileAutomorphism
import ILGProof.BackwardTransfer.TransportedStarProfileRecovery

/-!
# Fiber-wide recovery of unordered endpoint dart profiles

This file completes the diagonal-fiber part of dart recovery.  If a
diagonal line-graph fiber has an open outgoing relation, (A.9)--(A.10)
already recover its unordered endpoint-dart pair.  If it has no such
relation, wedge visibility makes every wedge from the fiber closed.  The
endpoints of each edge are then true twins, so their dart profiles agree by
the twin-swap automorphism.  Equation (A.9) and cancellation consequently
recover the common profile, both within one root and across the transported
fiber in the other root.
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

/-! ## The all-closed branch inside each root -/

/-- The true-twin swap fixes the unordered edge joining the twins. -/
theorem twinSwapIso_mapEdgeSet_mk
    {Z : Type*} [Fintype Z] [DecidableEq Z]
    (K : SimpleGraph Z) [DecidableRel K.Adj]
    {a b : Z}
    (htwin : ∀ z, z ≠ a → z ≠ b → (K.Adj a z ↔ K.Adj b z))
    (hab : K.Adj a b) :
    (twinSwapIso K htwin).mapEdgeSet
        (⟨s(a, b), hab⟩ : K.edgeSet) =
      (⟨s(a, b), hab⟩ : K.edgeSet) := by
  apply Subtype.ext
  change s(twinSwapIso K htwin a, twinSwapIso K htwin b) = s(a, b)
  rw [twinSwapIso_apply_left, twinSwapIso_apply_right]
  exact Sym2.eq_swap

/-- In an all-closed left diagonal fiber, the two dart profiles on each
edge are equal. -/
theorem dartProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    {a b : X} (hab : G.Adj a b)
    (hedge : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
        ⟨s(a, b), hab⟩ = alpha) :
    dartProfile G (LinePartitionG G H) a
        (⟨s(a, b), hab⟩ : G.edgeSet) =
      dartProfile G (LinePartitionG G H) b
        (⟨s(a, b), hab⟩ : G.edgeSet) := by
  let B := lineBasisBridge G H hLine
  have htwin := endpoints_areTwins_of_allWedgesFromFiberClosed
    G (LinePartitionG G H) B.equalityCompatibleP alpha hClosed hab hedge
  have hinvariant := dartProfile_linePartitionG_automorphism G H
    (twinSwapIso G htwin) a (⟨s(a, b), hab⟩ : G.edgeSet)
  rw [twinSwapIso_apply_left,
    twinSwapIso_mapEdgeSet_mk G htwin hab] at hinvariant
  exact hinvariant.symm

/-- Right-root counterpart of equal endpoint darts in an all-closed fiber. -/
theorem dartProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    {a b : Y} (hab : H.Adj a b)
    (hedge : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ⟨s(a, b), hab⟩ = alpha) :
    dartProfile H (LinePartitionH G H) a
        (⟨s(a, b), hab⟩ : H.edgeSet) =
      dartProfile H (LinePartitionH G H) b
        (⟨s(a, b), hab⟩ : H.edgeSet) := by
  let B := lineBasisBridge G H hLine
  have htwin := endpoints_areTwins_of_allWedgesFromFiberClosed
    H (LinePartitionH G H) B.equalityCompatibleQ alpha hClosed hab hedge
  have hinvariant := dartProfile_linePartitionH_automorphism G H
    (twinSwapIso H htwin) a (⟨s(a, b), hab⟩ : H.edgeSet)
  rw [twinSwapIso_apply_left,
    twinSwapIso_mapEdgeSet_mk H htwin hab] at hinvariant
  exact hinvariant.symm

/-- All-closed left fibers have one fixed unordered endpoint-dart pair. -/
theorem endpointDartProfiles_linePartitionG_mk_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    {a b c d : X} (hab : G.Adj a b) (hcd : G.Adj c d)
    (hedgeAB : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
        ⟨s(a, b), hab⟩ = alpha)
    (hedgeCD : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
        ⟨s(c, d), hcd⟩ = alpha) :
    endpointDartProfiles G (LinePartitionG G H) ⟨s(a, b), hab⟩ =
      endpointDartProfiles G (LinePartitionG G H) ⟨s(c, d), hcd⟩ := by
  let P := LinePartitionG G H
  let B := lineBasisBridge G H hLine
  have habDarts :=
    dartProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hab hedgeAB
  have hcdDarts :=
    dartProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hcd hedgeCD
  have habDartsP :
      dartProfile G P a (⟨s(a, b), hab⟩ : G.edgeSet) =
        dartProfile G P b (⟨s(a, b), hab⟩ : G.edgeSet) := by
    simpa only [P] using habDarts
  have hcdDartsP :
      dartProfile G P c (⟨s(c, d), hcd⟩ : G.edgeSet) =
        dartProfile G P d (⟨s(c, d), hcd⟩ : G.edgeSet) := by
    simpa only [P] using hcdDarts
  have hacDarts :
      dartProfile G P a (⟨s(a, b), hab⟩ : G.edgeSet) =
        dartProfile G P c (⟨s(c, d), hcd⟩ : G.edgeSet) := by
    funext rho
    by_cases hrho : IsAdjacentLineColor G P rho
    · by_cases hsource : P.sourceFiberColor B.equalityCompatibleP rho = alpha
      · have hsumAB := dartProfile_add_eq_outValency G P
          B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
          hab rho (hsource.trans hedgeAB.symm) hrho
        have hsumCD := dartProfile_add_eq_outValency G P
          B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
          hcd rho (hsource.trans hedgeCD.symm) hrho
        rw [← congrFun habDartsP rho] at hsumAB
        rw [← congrFun hcdDartsP rho] at hsumCD
        omega
      · have hsourceAB : P.sourceFiberColor B.equalityCompatibleP rho ≠
            P.diagonalFiberColor B.equalityCompatibleP
              (⟨s(a, b), hab⟩ : G.edgeSet) := fun h =>
          hsource (h.trans hedgeAB)
        have hsourceCD : P.sourceFiberColor B.equalityCompatibleP rho ≠
            P.diagonalFiberColor B.equalityCompatibleP
              (⟨s(c, d), hcd⟩ : G.edgeSet) := fun h =>
          hsource (h.trans hedgeCD)
        rw [dartProfile_eq_zero_of_sourceFiberColor_ne G P
              B.equalityCompatibleP a ⟨s(a, b), hab⟩ rho hsourceAB,
          dartProfile_eq_zero_of_sourceFiberColor_ne G P
              B.equalityCompatibleP c ⟨s(c, d), hcd⟩ rho hsourceCD]
    · rw [dartProfile_eq_zero_of_not_adjacentLineColor G P
            B.adjacencyCompatibleP a ⟨s(a, b), hab⟩
              (Sym2.mem_mk_left a b) rho hrho,
          dartProfile_eq_zero_of_not_adjacentLineColor G P
            B.adjacencyCompatibleP c ⟨s(c, d), hcd⟩
              (Sym2.mem_mk_left c d) rho hrho]
  unfold endpointDartProfiles
  rw [Sym2.map_mk, Sym2.map_mk, ← habDarts, ← hcdDarts, hacDarts]

/-- Arbitrary-edge form of left all-closed endpoint-dart constancy. -/
theorem endpointDartProfiles_linePartitionG_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosed : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₁ = alpha)
    (hedge₂ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₂ = alpha) :
    endpointDartProfiles G (LinePartitionG G H) edge₁ =
      endpointDartProfiles G (LinePartitionG G H) edge₂ := by
  rcases edge₁ with ⟨value₁, hvalue₁⟩
  rcases edge₂ with ⟨value₂, hvalue₂⟩
  induction value₁ using Sym2.inductionOn with
  | _ a b =>
      induction value₂ using Sym2.inductionOn with
      | _ c d =>
          have hab : G.Adj a b := G.mem_edgeSet.mp hvalue₁
          have hcd : G.Adj c d := G.mem_edgeSet.mp hvalue₂
          exact endpointDartProfiles_linePartitionG_mk_eq_of_allWedgesClosed
            G H hLine alpha hClosed hab hcd hedge₁ hedge₂

/-- All-closed right fibers have one fixed unordered endpoint-dart pair. -/
theorem endpointDartProfiles_linePartitionH_mk_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    {a b c d : Y} (hab : H.Adj a b) (hcd : H.Adj c d)
    (hedgeAB : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ⟨s(a, b), hab⟩ = alpha)
    (hedgeCD : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ⟨s(c, d), hcd⟩ = alpha) :
    endpointDartProfiles H (LinePartitionH G H) ⟨s(a, b), hab⟩ =
      endpointDartProfiles H (LinePartitionH G H) ⟨s(c, d), hcd⟩ := by
  let P := LinePartitionH G H
  let B := lineBasisBridge G H hLine
  have habDarts :=
    dartProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hab hedgeAB
  have hcdDarts :=
    dartProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
      G H hLine alpha hClosed hcd hedgeCD
  have habDartsP :
      dartProfile H P a (⟨s(a, b), hab⟩ : H.edgeSet) =
        dartProfile H P b (⟨s(a, b), hab⟩ : H.edgeSet) := by
    simpa only [P] using habDarts
  have hcdDartsP :
      dartProfile H P c (⟨s(c, d), hcd⟩ : H.edgeSet) =
        dartProfile H P d (⟨s(c, d), hcd⟩ : H.edgeSet) := by
    simpa only [P] using hcdDarts
  have hacDarts :
      dartProfile H P a (⟨s(a, b), hab⟩ : H.edgeSet) =
        dartProfile H P c (⟨s(c, d), hcd⟩ : H.edgeSet) := by
    funext rho
    by_cases hrho : IsAdjacentLineColor H P rho
    · by_cases hsource : P.sourceFiberColor B.equalityCompatibleQ rho = alpha
      · have hsumAB := dartProfile_add_eq_outValency H P
          B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
          hab rho (hsource.trans hedgeAB.symm) hrho
        have hsumCD := dartProfile_add_eq_outValency H P
          B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
          hcd rho (hsource.trans hedgeCD.symm) hrho
        rw [← congrFun habDartsP rho] at hsumAB
        rw [← congrFun hcdDartsP rho] at hsumCD
        omega
      · have hsourceAB : P.sourceFiberColor B.equalityCompatibleQ rho ≠
            P.diagonalFiberColor B.equalityCompatibleQ
              (⟨s(a, b), hab⟩ : H.edgeSet) := fun h =>
          hsource (h.trans hedgeAB)
        have hsourceCD : P.sourceFiberColor B.equalityCompatibleQ rho ≠
            P.diagonalFiberColor B.equalityCompatibleQ
              (⟨s(c, d), hcd⟩ : H.edgeSet) := fun h =>
          hsource (h.trans hedgeCD)
        rw [dartProfile_eq_zero_of_sourceFiberColor_ne H P
              B.equalityCompatibleQ a ⟨s(a, b), hab⟩ rho hsourceAB,
          dartProfile_eq_zero_of_sourceFiberColor_ne H P
              B.equalityCompatibleQ c ⟨s(c, d), hcd⟩ rho hsourceCD]
    · rw [dartProfile_eq_zero_of_not_adjacentLineColor H P
            B.adjacencyCompatibleQ a ⟨s(a, b), hab⟩
              (Sym2.mem_mk_left a b) rho hrho,
          dartProfile_eq_zero_of_not_adjacentLineColor H P
            B.adjacencyCompatibleQ c ⟨s(c, d), hcd⟩
              (Sym2.mem_mk_left c d) rho hrho]
  unfold endpointDartProfiles
  rw [Sym2.map_mk, Sym2.map_mk, ← habDarts, ← hcdDarts, hacDarts]

/-- Arbitrary-edge form of right all-closed endpoint-dart constancy. -/
theorem endpointDartProfiles_linePartitionH_eq_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionH G H))
    (hClosed : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ alpha)
    (edge₁ edge₂ : H.edgeSet)
    (hedge₁ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₁ = alpha)
    (hedge₂ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₂ = alpha) :
    endpointDartProfiles H (LinePartitionH G H) edge₁ =
      endpointDartProfiles H (LinePartitionH G H) edge₂ := by
  rcases edge₁ with ⟨value₁, hvalue₁⟩
  rcases edge₂ with ⟨value₂, hvalue₂⟩
  induction value₁ using Sym2.inductionOn with
  | _ a b =>
      induction value₂ using Sym2.inductionOn with
      | _ c d =>
          have hab : H.Adj a b := H.mem_edgeSet.mp hvalue₁
          have hcd : H.Adj c d := H.mem_edgeSet.mp hvalue₂
          exact endpointDartProfiles_linePartitionH_mk_eq_of_allWedgesClosed
            G H hLine alpha hClosed hab hcd hedge₁ hedge₂

/-! ## Cross-root transport in the all-closed branch -/

/-- Corresponding all-closed diagonal fibers have the same transported
unordered endpoint-dart pair. -/
theorem endpointDartProfiles_linePartitions_mk_transport_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (alpha : FiberColor (LinePartitionG G H))
    (hClosedG : AllWedgesFromFiberClosed G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP alpha)
    (hClosedH : AllWedgesFromFiberClosed H (LinePartitionH G H)
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha))
    {a b : X} {c d : Y} (hab : G.Adj a b) (hcd : H.Adj c d)
    (hedgeG : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP
        ⟨s(a, b), hab⟩ = alpha)
    (hedgeH : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ
        ⟨s(c, d), hcd⟩ =
          (lineBasisBridge G H hLine).fiberColorEquiv alpha) :
    endpointDartProfiles G (LinePartitionG G H) ⟨s(a, b), hab⟩ =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H hLine) ⟨s(c, d), hcd⟩ := by
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H hLine
  let e := lineColorEquiv G H hLine
  have hG := dartProfile_linePartitionG_endpoints_eq_of_allWedgesClosed
    G H hLine alpha hClosedG hab hedgeG
  have hH := dartProfile_linePartitionH_endpoints_eq_of_allWedgesClosed
    G H hLine (B.fiberColorEquiv alpha) hClosedH hcd hedgeH
  have hGP :
      dartProfile G P a (⟨s(a, b), hab⟩ : G.edgeSet) =
        dartProfile G P b (⟨s(a, b), hab⟩ : G.edgeSet) := by
    simpa only [P] using hG
  have hHQ :
      dartProfile H Q c (⟨s(c, d), hcd⟩ : H.edgeSet) =
        dartProfile H Q d (⟨s(c, d), hcd⟩ : H.edgeSet) := by
    simpa only [Q] using hH
  have hnormalizedH :
      (fun rho => dartProfile H Q c (⟨s(c, d), hcd⟩ : H.edgeSet) (e rho)) =
        fun rho => dartProfile H Q d (⟨s(c, d), hcd⟩ : H.edgeSet) (e rho) := by
    funext rho
    exact congrFun hH (e rho)
  have hac :
      dartProfile G P a (⟨s(a, b), hab⟩ : G.edgeSet) =
        fun rho => dartProfile H Q c
          (⟨s(c, d), hcd⟩ : H.edgeSet) (e rho) := by
    funext rho
    by_cases hrho : IsAdjacentLineColor G P rho
    · have hrhoH : IsAdjacentLineColor H Q (e rho) :=
        (B.adjacencyRepresentative_iff rho).mp hrho
      by_cases hsource : P.sourceFiberColor B.equalityCompatibleP rho = alpha
      · have hsourceH : Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
            Q.diagonalFiberColor B.equalityCompatibleQ
              (⟨s(c, d), hcd⟩ : H.edgeSet) := by
          calc
            Q.sourceFiberColor B.equalityCompatibleQ (e rho) =
                B.fiberColorEquiv
                  (P.sourceFiberColor B.equalityCompatibleP rho) :=
              (B.fiberColorEquiv_source rho).symm
            _ = B.fiberColorEquiv alpha := congrArg _ hsource
            _ = Q.diagonalFiberColor B.equalityCompatibleQ
                  (⟨s(c, d), hcd⟩ : H.edgeSet) := hedgeH.symm
        have hsumG := dartProfile_add_eq_outValency G P
          B.equalityCompatibleP B.adjacencyCompatibleP B.swapCompatibleP
          hab rho (hsource.trans hedgeG.symm) hrho
        have hsumH := dartProfile_add_eq_outValency H Q
          B.equalityCompatibleQ B.adjacencyCompatibleQ B.swapCompatibleQ
          hcd (e rho) hsourceH hrhoH
        have hout : Q.outValency (e rho) = P.outValency rho := by
          simpa only [P, Q, e] using B.map_outValency rho
        rw [← congrFun hGP rho] at hsumG
        rw [← congrFun hHQ (e rho)] at hsumH
        omega
      · have hsourceG : P.sourceFiberColor B.equalityCompatibleP rho ≠
            P.diagonalFiberColor B.equalityCompatibleP
              (⟨s(a, b), hab⟩ : G.edgeSet) := fun h =>
          hsource (h.trans hedgeG)
        have hsourceH : Q.sourceFiberColor B.equalityCompatibleQ (e rho) ≠
            Q.diagonalFiberColor B.equalityCompatibleQ
              (⟨s(c, d), hcd⟩ : H.edgeSet) := by
          intro hs
          apply hsource
          apply B.fiberColorEquiv.injective
          calc
            B.fiberColorEquiv
                (P.sourceFiberColor B.equalityCompatibleP rho) =
                Q.sourceFiberColor B.equalityCompatibleQ (e rho) :=
              B.fiberColorEquiv_source rho
            _ = Q.diagonalFiberColor B.equalityCompatibleQ
                (⟨s(c, d), hcd⟩ : H.edgeSet) := hs
            _ = B.fiberColorEquiv alpha := hedgeH
        rw [dartProfile_eq_zero_of_sourceFiberColor_ne G P
              B.equalityCompatibleP a ⟨s(a, b), hab⟩ rho hsourceG,
          dartProfile_eq_zero_of_sourceFiberColor_ne H Q
              B.equalityCompatibleQ c ⟨s(c, d), hcd⟩ (e rho) hsourceH]
    · have hrhoH : ¬IsAdjacentLineColor H Q (e rho) := fun h =>
        hrho ((B.adjacencyRepresentative_iff rho).mpr h)
      rw [dartProfile_eq_zero_of_not_adjacentLineColor G P
            B.adjacencyCompatibleP a ⟨s(a, b), hab⟩
              (Sym2.mem_mk_left a b) rho hrho,
          dartProfile_eq_zero_of_not_adjacentLineColor H Q
            B.adjacencyCompatibleQ c ⟨s(c, d), hcd⟩
              (Sym2.mem_mk_left c d) (e rho) hrhoH]
  unfold endpointDartProfiles transportedEndpointDartProfiles
  rw [Sym2.map_mk, Sym2.map_mk, ← hG, ← hnormalizedH, hac]

/-- Arbitrary-edge form of all-closed cross-root endpoint-dart transport. -/
theorem endpointDartProfiles_linePartitions_transport_of_allWedgesClosed
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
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
    endpointDartProfiles G (LinePartitionG G H) edgeG =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H hLine) edgeH := by
  rcases edgeG with ⟨edgeG, hedgeSetG⟩
  induction edgeG using Sym2.inductionOn with
  | _ a b =>
      rcases edgeH with ⟨edgeH, hedgeSetH⟩
      induction edgeH using Sym2.inductionOn with
      | _ c d =>
          change G.Adj a b at hedgeSetG
          change H.Adj c d at hedgeSetH
          exact endpointDartProfiles_linePartitions_mk_transport_of_allWedgesClosed
            G H hLine alpha hClosedG hClosedH hedgeSetG hedgeSetH
              hedgeG hedgeH

/-! ## The open branch for arbitrary edges -/

/-- An open outgoing relation transports the endpoint-dart pair between
arbitrary edges in the corresponding diagonal fibers. -/
theorem endpointDartProfiles_openOutgoing_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hCross : CrossWedgeOpennessCompatible (G := G) (H := H)
      (P := LinePartitionG G H) (Q := LinePartitionH G H)
      (lineColorEquiv G H hLine))
    (alpha : FiberColor (LinePartitionG G H))
    (gamma : LineColorG G H)
    (hOpenG : IsOpenOutgoingRelation G (LinePartitionG G H)
      (lineBasisBridge G H hLine).equalityCompatibleP
      (lineBasisBridge G H hLine).adjacencyCompatibleP alpha gamma)
    (edgeG : G.edgeSet) (edgeH : H.edgeSet)
    (hedgeG : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edgeG = alpha)
    (hedgeH : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edgeH =
        (lineBasisBridge G H hLine).fiberColorEquiv alpha) :
    endpointDartProfiles G (LinePartitionG G H) edgeG =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H hLine) edgeH := by
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H hLine
  let e := lineColorEquiv G H hLine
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
  exact endpointDartProfiles_wedgeSource_transport B wG wH
    (hOpenG.isOpen edgeG otherG hcolorG)
    (hOpenH.isOpen edgeH otherH hcolorH)
    (hcolorH.trans (congrArg e hcolorG.symm))

/-! ## Full diagonal-fiber recovery -/

/-- Endpoint dart profiles are constant on every left diagonal fiber. -/
theorem endpointDartProfiles_linePartitionG_eq_of_wedgeOpenness
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hWedge : WedgeOpennessCompatible G (LinePartitionG G H))
    (alpha : FiberColor (LinePartitionG G H))
    (edge₁ edge₂ : G.edgeSet)
    (hedge₁ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₁ = alpha)
    (hedge₂ : (LinePartitionG G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleP edge₂ = alpha) :
    endpointDartProfiles G (LinePartitionG G H) edge₁ =
      endpointDartProfiles G (LinePartitionG G H) edge₂ := by
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorG G H,
      IsOpenOutgoingRelation G (LinePartitionG G H)
        B.equalityCompatibleP B.adjacencyCompatibleP alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointDartProfiles_eq_of_openOutgoingRelation G
      (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        B.swapCompatibleP alpha gamma hGamma edge₁ edge₂ hedge₁ hedge₂
  · have hClosed := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      G (LinePartitionG G H) B.equalityCompatibleP B.adjacencyCompatibleP
        hWedge alpha hOpen
    exact endpointDartProfiles_linePartitionG_eq_of_allWedgesClosed
      G H hLine alpha hClosed edge₁ edge₂ hedge₁ hedge₂

/-- Endpoint dart profiles are constant on every right diagonal fiber. -/
theorem endpointDartProfiles_linePartitionH_eq_of_wedgeOpenness
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (hWedge : WedgeOpennessCompatible H (LinePartitionH G H))
    (alpha : FiberColor (LinePartitionH G H))
    (edge₁ edge₂ : H.edgeSet)
    (hedge₁ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₁ = alpha)
    (hedge₂ : (LinePartitionH G H).diagonalFiberColor
      (lineBasisBridge G H hLine).equalityCompatibleQ edge₂ = alpha) :
    endpointDartProfiles H (LinePartitionH G H) edge₁ =
      endpointDartProfiles H (LinePartitionH G H) edge₂ := by
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorH G H,
      IsOpenOutgoingRelation H (LinePartitionH G H)
        B.equalityCompatibleQ B.adjacencyCompatibleQ alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointDartProfiles_eq_of_openOutgoingRelation H
      (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        B.swapCompatibleQ alpha gamma hGamma edge₁ edge₂ hedge₁ hedge₂
  · have hClosed := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      H (LinePartitionH G H) B.equalityCompatibleQ B.adjacencyCompatibleQ
        hWedge alpha hOpen
    exact endpointDartProfiles_linePartitionH_eq_of_allWedgesClosed
      G H hLine alpha hClosed edge₁ edge₂ hedge₁ hedge₂

/-- Endpoint dart profiles transport between every pair of corresponding
diagonal fibers. -/
theorem endpointDartProfiles_linePartitions_transport
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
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
    endpointDartProfiles G (LinePartitionG G H) edgeG =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H hLine) edgeH := by
  let P := LinePartitionG G H
  let Q := LinePartitionH G H
  let B := lineBasisBridge G H hLine
  by_cases hOpen : ∃ gamma : LineColorG G H,
      IsOpenOutgoingRelation G P B.equalityCompatibleP
        B.adjacencyCompatibleP alpha gamma
  · obtain ⟨gamma, hGamma⟩ := hOpen
    exact endpointDartProfiles_openOutgoing_transport G H hLine hCross
      alpha gamma hGamma edgeG edgeH hedgeG hedgeH
  · have hWedgeG := wedgeOpennessCompatible_left_of_cross G H P Q B hCross
    have hWedgeH := wedgeOpennessCompatible_right_of_cross G H P Q B hCross
    have hClosedG := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      G P B.equalityCompatibleP B.adjacencyCompatibleP
        hWedgeG alpha hOpen
    have hNoOpenH : ¬∃ gamma : LineColorH G H,
        IsOpenOutgoingRelation H Q B.equalityCompatibleQ
          B.adjacencyCompatibleQ (B.fiberColorEquiv alpha) gamma := by
      exact fun h => hOpen
        ((exists_openOutgoingRelation_transport_iff G H P Q B hCross alpha).mp h)
    have hClosedH := allWedgesFromFiberClosed_of_no_openOutgoingRelation
      H Q B.equalityCompatibleQ B.adjacencyCompatibleQ hWedgeH
        (B.fiberColorEquiv alpha) hNoOpenH
    exact endpointDartProfiles_linePartitions_transport_of_allWedgesClosed
      G H hLine alpha hClosedG hClosedH edgeG edgeH hedgeG hedgeH

/-! ## Residual bridge package -/

/-- Fiber-wide unordered endpoint-dart constancy and cross-root transport.
These are exactly the two diagonal-fiber facts consumed by synchronized dart
orientation. -/
structure EndpointDartProfileBridgeData
    (Ctxt : ResidualContext G H) : Prop where
  left_const : ∀ {edge other : G.edgeSet},
    (LinePartitionG G H).vertexColor edge =
      (LinePartitionG G H).vertexColor other →
    endpointDartProfiles G (LinePartitionG G H) edge =
      endpointDartProfiles G (LinePartitionG G H) other
  right_const : ∀ {edge other : H.edgeSet},
    (LinePartitionH G H).vertexColor edge =
      (LinePartitionH G H).vertexColor other →
    endpointDartProfiles H (LinePartitionH G H) edge =
      endpointDartProfiles H (LinePartitionH G H) other
  transport : ∀ {edge : G.edgeSet} {other : H.edgeSet},
    lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor other →
    endpointDartProfiles G (LinePartitionG G H) edge =
      transportedEndpointDartProfiles H (LinePartitionH G H)
        (lineColorEquiv G H Ctxt.lineEquivalent) other

/-- The residual context supplies the full endpoint-dart bridge. -/
theorem ResidualContext.endpointDartProfileBridgeData
    (Ctxt : ResidualContext G H) :
    EndpointDartProfileBridgeData G H Ctxt := by
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let hCross := Ctxt.crossWedgeOpennessCompatible G H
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
    apply endpointDartProfiles_linePartitionG_eq_of_wedgeOpenness
      G H Ctxt.lineEquivalent hWedgeG alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm
  · intro edge other hcolor
    let alpha := (LinePartitionH G H).diagonalFiberColor
      B.equalityCompatibleQ edge
    apply endpointDartProfiles_linePartitionH_eq_of_wedgeOpenness
      G H Ctxt.lineEquivalent hWedgeH alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm
  · intro edge other hcolor
    let alpha := (LinePartitionG G H).diagonalFiberColor
      B.equalityCompatibleP edge
    apply endpointDartProfiles_linePartitions_transport G H
      Ctxt.lineEquivalent hCross alpha edge other rfl
    apply Subtype.ext
    exact hcolor.symm

end ILGProof.BackwardTransfer
