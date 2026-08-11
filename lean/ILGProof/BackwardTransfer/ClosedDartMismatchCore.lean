import ILGProof.BackwardTransfer.FunctionalDartK4
import ILGProof.BackwardTransfer.RecoveredEndpointDartProfiles

/-!
# Core data for the closed source-dart contradiction

This file packages a hypothetical cross-root mismatch of source dart
profiles on one transported closed line relation.  It derives (A.11)--(A.12),
orients the recovered unordered endpoint-dart pair, and records the small
uniqueness fact for the two closing labels.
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

variable {X : Type u} {Y : Type v} {C : Type*}
variable [Fintype X] [Fintype Y] [Fintype C]
variable [DecidableEq X] [DecidableEq Y] [DecidableEq C]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- The ordered pair of exceptional labels in a nonzero (A.11) difference is
unique. -/
theorem ClosedWedgeDartDifference.labels_eq_of_same_profiles
    {x y : DartProfile (C := C)} {rho sigma rho' sigma' : C}
    (h : ClosedWedgeDartDifference x y rho sigma)
    (h' : ClosedWedgeDartDifference x y rho' sigma')
    (hxy : x ≠ y) : rho = rho' ∧ sigma = sigma' := by
  have hrs := h.labels_ne_of_profiles_ne hxy
  have hrs' := h'.labels_ne_of_profiles_ne hxy
  have hrho : rho = rho' := by
    by_contra hne
    by_cases hsigma' : sigma' = rho
    · have hfirst := h.second_rho_eq_first_rho_add_one hrs
      have hsecond := h'.first_sigma_eq_second_sigma_add_one hrs'
      rw [hsigma'] at hsecond
      omega
    · have heq := h'.coordinate_eq_of_ne (Ne.symm hne) hsigma'
      have hfirst := h.second_rho_eq_first_rho_add_one hrs
      omega
  subst rho'
  have hsigma : sigma = sigma' := by
    by_contra hne
    have heq := h'.coordinate_eq_of_ne hrs (Ne.symm hne)
    have hfirst := h.first_sigma_eq_second_sigma_add_one hrs
    omega
  exact ⟨rfl, hsigma⟩

/-- A hypothetical transported closed relation carrying two different
source-dart profiles. -/
structure CrossClosedSourceDartMismatch
    (Ctxt : ResidualContext G H) (wG : RootWedge G)
    (wH : RootWedge H) : Prop where
  closedG : wG.IsClosed
  closedH : wH.IsClosed
  color : (LinePartitionH G H).color wH.source wH.target =
    lineColorEquiv G H Ctxt.lineEquivalent
      ((LinePartitionG G H).color wG.source wG.target)
  profiles_ne :
    dartProfile G (LinePartitionG G H) wG.center wG.source ≠
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source

namespace CrossClosedSourceDartMismatch

variable {G H} {wG : RootWedge G} {wH : RootWedge H}
variable {Ctxt : ResidualContext G H}

/-- The left source dart. -/
abbrev x (_M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :=
  dartProfile G (LinePartitionG G H) wG.center wG.source

/-- The transported right source dart, in left relation coordinates. -/
abbrev y (_M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :=
  normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source

/-- The common transported color of the original wedge pair. -/
abbrev gamma (_M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :=
  (LinePartitionG G H).color wG.source wG.target

/-- The closing-leg label of the left realization. -/
abbrev rho (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :=
  (LinePartitionG G H).color wG.source (wG.closingEdge M.closedG)

/-- The pulled-back closing-leg label of the right realization. -/
abbrev sigma (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :=
  (lineColorEquiv G H Ctxt.lineEquivalent).symm
    ((LinePartitionH G H).color wH.source (wH.closingEdge M.closedH))

/-- Equation (A.11) for the mismatched pair. -/
theorem difference (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    ClosedWedgeDartDifference M.x M.y M.rho M.sigma :=
  closedWedgeDartDifference_transport G H Ctxt wG wH
    M.closedG M.closedH M.color

/-- The two closing labels in (A.11) are different. -/
theorem rho_ne_sigma
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.rho ≠ M.sigma :=
  M.difference.labels_ne_of_profiles_ne M.profiles_ne

/-- Equation (A.12) at the first exceptional coordinate. -/
theorem y_rho_eq_x_rho_add_one
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.y M.rho = M.x M.rho + 1 :=
  M.difference.second_rho_eq_first_rho_add_one M.rho_ne_sigma

/-- Equation (A.12) at the second exceptional coordinate. -/
theorem x_sigma_eq_y_sigma_add_one
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    M.x M.sigma = M.y M.sigma + 1 :=
  M.difference.first_sigma_eq_second_sigma_add_one M.rho_ne_sigma

/-- Endpoint-dart transport orients the remaining endpoints: the opposite
left dart is `y`, and the opposite transported right dart is `x`. -/
theorem oppositeDarts
    (M : CrossClosedSourceDartMismatch G H Ctxt wG wH) :
    dartProfile G (LinePartitionG G H) wG.sourceOuter wG.source = M.y ∧
      (fun delta => dartProfile H (LinePartitionH G H)
        wH.sourceOuter wH.source
          (lineColorEquiv G H Ctxt.lineEquivalent delta)) = M.x := by
  have hpair := Ctxt.endpointDartProfileBridgeData G H |>.transport
    (Ctxt.sourceVertexColor_transport_of_pairColor G H M.color)
  rw [endpointDartProfiles_wedgeSource G (LinePartitionG G H) wG,
    transportedEndpointDartProfiles_wedgeSource H (LinePartitionH G H)
      (lineColorEquiv G H Ctxt.lineEquivalent) wH] at hpair
  rcases Sym2.eq_iff.mp hpair with hsame | hswap
  · exact (M.profiles_ne hsame.1).elim
  · exact ⟨hswap.2, hswap.1.symm⟩

end CrossClosedSourceDartMismatch

end ILGProof.BackwardTransfer
