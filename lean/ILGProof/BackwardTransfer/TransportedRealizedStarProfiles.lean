import ILGProof.BackwardTransfer.RealizedStarProfileLabels
import ILGProof.BackwardTransfer.StarProfileClassTransport

/-!
# Transported finite star-profile labels

The realized star-profile values of `G` and `H` are naturally written in
different diagonal-fiber coordinate types.  This file constructs their
canonical equivalence by reindexing coordinates along the line-algebra
bridge.  It then identifies the corresponding vertex classes and their
projectors.  Thus the two concrete root frames can use one shared finite
profile-label type.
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

/-- The finite profile-label type chosen on the `G` side. -/
abbrev RealizedStarProfileLabelG :=
  RealizedStarProfileLabel G (LinePartitionG G H)

/-- The corresponding finite profile-label type in the native `H`
coordinates. -/
abbrev RealizedStarProfileLabelH :=
  RealizedStarProfileLabel H (LinePartitionH G H)

/-- Push a `G`-coordinate star profile to the native `H` fiber
coordinates. -/
def pushStarProfileToH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) :
    StarProfile H (LinePartitionH G H) :=
  fun beta => profile
    ((lineBasisBridge G H hLine).fiberColorEquiv.symm beta)

/-- Pull a native `H`-coordinate profile back to the `G` fiber
coordinates. -/
def pullStarProfileFromH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile H (LinePartitionH G H)) :
    StarProfile G (LinePartitionG G H) :=
  fun alpha => profile
    ((lineBasisBridge G H hLine).fiberColorEquiv alpha)

@[simp]
theorem pullStarProfileFromH_pushStarProfileToH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) :
    pullStarProfileFromH G H hLine
      (pushStarProfileToH G H hLine profile) = profile := by
  funext alpha
  simp [pullStarProfileFromH, pushStarProfileToH]

@[simp]
theorem pushStarProfileToH_pullStarProfileFromH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile H (LinePartitionH G H)) :
    pushStarProfileToH G H hLine
      (pullStarProfileFromH G H hLine profile) = profile := by
  funext beta
  simp [pullStarProfileFromH, pushStarProfileToH]

/-- Canonical equivalence between the realized profile labels on the two
roots. -/
noncomputable def realizedStarProfileLabelEquiv
    (Ctxt : ResidualContext G H) :
    RealizedStarProfileLabelG G H ≃ RealizedStarProfileLabelH G H where
  toFun profile := ⟨pushStarProfileToH G H Ctxt.lineEquivalent profile.1, by
    obtain ⟨u, hu⟩ := profile.2
    obtain ⟨y, hy⟩ :=
      Ctxt.exists_normalizedStarProfileH_eq_starProfileG G H u
    refine ⟨y, ?_⟩
    funext beta
    let B := lineBasisBridge G H Ctxt.lineEquivalent
    have hcoord := congrFun hy (B.fiberColorEquiv.symm beta)
    calc
      starProfile H (LinePartitionH G H) y beta =
          normalizedStarProfileH G H Ctxt.lineEquivalent y
            (B.fiberColorEquiv.symm beta) := by
        simp [normalizedStarProfileH]
      _ = starProfile G (LinePartitionG G H) u
          (B.fiberColorEquiv.symm beta) := hcoord
      _ = profile.1 (B.fiberColorEquiv.symm beta) :=
        congrFun hu (B.fiberColorEquiv.symm beta)
      _ = pushStarProfileToH G H Ctxt.lineEquivalent profile.1 beta := rfl⟩
  invFun profile := ⟨pullStarProfileFromH G H Ctxt.lineEquivalent profile.1, by
    obtain ⟨y, hy⟩ := profile.2
    obtain ⟨u, hu⟩ :=
      Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y
    refine ⟨u, ?_⟩
    funext alpha
    calc
      starProfile G (LinePartitionG G H) u alpha =
          normalizedStarProfileH G H Ctxt.lineEquivalent y alpha :=
        congrFun hu alpha
      _ = starProfile H (LinePartitionH G H) y
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv alpha) :=
        rfl
      _ = profile.1
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv alpha) :=
        congrFun hy
          ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv alpha)
      _ = pullStarProfileFromH G H Ctxt.lineEquivalent profile.1 alpha := rfl⟩
  left_inv profile := by
    apply Subtype.ext
    exact pullStarProfileFromH_pushStarProfileToH G H
      Ctxt.lineEquivalent profile.1
  right_inv profile := by
    apply Subtype.ext
    exact pushStarProfileToH_pullStarProfileFromH G H
      Ctxt.lineEquivalent profile.1

@[simp]
theorem realizedStarProfileLabelEquiv_val
    (Ctxt : ResidualContext G H)
    (profile : RealizedStarProfileLabelG G H) :
    (realizedStarProfileLabelEquiv G H Ctxt profile).1 =
      pushStarProfileToH G H Ctxt.lineEquivalent profile.1 :=
  rfl

/-- The reindexed `H` profile class is exactly the normalized class used
in the cross-root counting lemmas. -/
theorem transported_realizedStarProfile_vertexClass
    (Ctxt : ResidualContext G H)
    (profile : RealizedStarProfileLabelG G H) :
    RealizedStarProfileLabel.vertexClass H (LinePartitionH G H)
        (realizedStarProfileLabelEquiv G H Ctxt profile) =
      normalizedStarProfileClassH G H Ctxt.lineEquivalent profile.1 := by
  ext y
  rw [RealizedStarProfileLabel.mem_vertexClass_iff,
    mem_normalizedStarProfileClassH_iff]
  constructor
  · intro hy
    funext alpha
    have hcoord := congrFun hy
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv alpha)
    simpa [pushStarProfileToH, normalizedStarProfileH] using hcoord
  · intro hy
    funext beta
    have hcoord := congrFun hy
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.symm beta)
    simpa [pushStarProfileToH, normalizedStarProfileH] using hcoord

/-- Corresponding realized profile classes have the same cardinality. -/
theorem transported_realizedStarProfile_vertexClass_card
    (Ctxt : ResidualContext G H)
    (profile : RealizedStarProfileLabelG G H) :
    (RealizedStarProfileLabel.vertexClass H (LinePartitionH G H)
      (realizedStarProfileLabelEquiv G H Ctxt profile)).card =
    (RealizedStarProfileLabel.vertexClass G (LinePartitionG G H)
      profile).card := by
  rw [transported_realizedStarProfile_vertexClass G H Ctxt profile]
  exact (Ctxt.starProfileClass_card_eq_normalizedStarProfileClassH_card
    G H profile.1).symm

/-- The traces of corresponding finite profile projectors agree. -/
theorem transported_realizedStarProfile_projector_trace
    (Ctxt : ResidualContext G H)
    (profile : RealizedStarProfileLabelG G H) :
    Matrix.trace
        (RealizedStarProfileLabel.projector H (LinePartitionH G H)
          (realizedStarProfileLabelEquiv G H Ctxt profile)) =
      Matrix.trace
        (RealizedStarProfileLabel.projector G (LinePartitionG G H)
          profile) := by
  rw [RealizedStarProfileLabel.trace_projector,
    RealizedStarProfileLabel.trace_projector]
  norm_cast
  exact transported_realizedStarProfile_vertexClass_card G H Ctxt profile

end ILGProof.BackwardTransfer
