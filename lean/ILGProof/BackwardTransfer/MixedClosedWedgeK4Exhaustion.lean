import ILGProof.BackwardTransfer.MixedClosedWedgeWitnessCounts
import ILGProof.BackwardTransfer.K4Exhaustion

/-!
# Exhausting the forced `K₄` in the mixed closed branch

Once the unique-intermediate argument supplies a matching partner adjacent
to both outer endpoints, the numerical conclusion `κ = 2` makes all four
displayed vertices cubic.  They therefore form an exhausted `K₄`; its
vertex-swap automorphism makes the two alleged center profiles equal.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace CrossMixedClosedWedgeProfiles

variable {G H} {wG : RootWedge G} {wH : RootWedge H}

/-- The forced matching partner and two extra closing edges contradict the
assumption that the corresponding closed wedges have different center
profiles. -/
theorem false_of_forcedK4Partner
    {Ctxt : ResidualContext G H}
    (M : CrossMixedClosedWedgeProfiles G H Ctxt wG wH)
    (partner : X)
    (hpartnerProfile :
      starProfile G (LinePartitionG G H) partner =
        starProfile G (LinePartitionG G H) wG.center)
    (hcenterPartner : G.Adj wG.center partner)
    (hsourcePartner : G.Adj wG.sourceOuter partner)
    (htargetPartner : G.Adj wG.targetOuter partner) : False := by
  have hkappa := M.residualValency_eq_two
  have degree_eq_three {u : X}
      (hu : starProfile G (LinePartitionG G H) u =
            starProfile G (LinePartitionG G H) wG.center ∨
          starProfile G (LinePartitionG G H) u =
            transportedStarProfileQ G H (LinePartitionG G H)
              (LinePartitionH G H)
              (lineBasisBridge G H Ctxt.lineEquivalent) wH.center) :
      G.degree u = 3 := by
    rw [M.left_degree_eq_residualValency_add_one hu, hkappa]
  let K4 : ExhaustedK4Configuration G wG.center wG.sourceOuter
      wG.targetOuter partner :=
    { ab := wG.center_adj_sourceOuter
      ac := wG.center_adj_targetOuter
      ad := hcenterPartner
      bc := M.closedG
      bd := hsourcePartner
      cd := htargetPartner
      degree_a := degree_eq_three (Or.inl rfl)
      degree_b := degree_eq_three (Or.inr M.sourceOuterProfiles.1)
      degree_c := degree_eq_three (Or.inr M.targetOuterProfiles.1)
      degree_d := degree_eq_three (Or.inl hpartnerProfile) }
  have hprofiles := K4.starProfile_linePartitionG_a_eq_b
    H Ctxt.connectedG
  apply M.centerProfiles_ne
  exact hprofiles.trans M.sourceOuterProfiles.1

end CrossMixedClosedWedgeProfiles

end ILGProof.BackwardTransfer
