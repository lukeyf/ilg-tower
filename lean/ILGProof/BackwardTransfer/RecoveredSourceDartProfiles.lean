import ILGProof.BackwardTransfer.ClosedDartInjection

/-!
# Recovered source dart profiles

The closed-dart contradiction proves cross-root transport for source darts on
closed stable line relations.  Comparing each same-root pair with a closed
representative of the transported relation supplies constancy on both roots.
Together with the previously proved open branch, this is the complete source
dart-profile bridge.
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

/-- The single cross-root closed source-dart statement. -/
def CrossClosedSourceDartProfileTransport
    (Ctxt : ResidualContext G H) : Prop :=
  ∀ (wG : RootWedge G) (wH : RootWedge H),
    wG.IsClosed → wH.IsClosed →
    (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target) →
    dartProfile G (LinePartitionG G H) wG.center wG.source =
      normalizedDartProfileH G H Ctxt.lineEquivalent wH.center wH.source

/-- **Closed source-dart transport.** -/
theorem crossClosedSourceDartProfileTransport
    (Ctxt : ResidualContext G H) :
    CrossClosedSourceDartProfileTransport G H Ctxt := by
  intro wG wH hclosedG hclosedH hcolor
  by_contra hprofiles
  let M : CrossClosedSourceDartMismatch G H Ctxt wG wH :=
    { closedG := hclosedG
      closedH := hclosedH
      color := hcolor
      profiles_ne := hprofiles }
  exact M.false

/-- Cross-root closed transport implies closed-relation constancy on each
root by comparison with a representative of the corresponding relation. -/
theorem closedSourceDartProfileBridgeData_of_cross
    (Ctxt : ResidualContext G H)
    (hCross : CrossClosedSourceDartProfileTransport G H Ctxt) :
    ClosedSourceDartProfileBridgeData G H Ctxt := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  refine
    { left_closed_const := ?_
      right_closed_const := ?_
      transport_closed := hCross }
  · intro w₁ w₂ hclosed₁ hclosed₂ hcolor
    let gamma := PG.color w₁.source w₁.target
    have hGammaAdjG : IsAdjacentLineColor G PG gamma := by
      apply (B.adjacencyCompatibleP.iff_of_color_eq ?_).mp w₁.adjacent
      exact (PG.color_representative gamma).symm
    have hGammaAdjH : IsAdjacentLineColor H PH (e gamma) :=
      (B.adjacencyRepresentative_iff gamma).mp hGammaAdjG
    let wH := coloredRootWedge H PH B.adjacencyCompatibleQ
      (e gamma) hGammaAdjH
      (PH.representative (e gamma)).1 (PH.representative (e gamma)).2
      (PH.color_representative (e gamma))
    have hcolorH₁ : PH.color wH.source wH.target =
        e (PG.color w₁.source w₁.target) := by
      exact PH.color_representative (e gamma)
    have hcolorH₂ : PH.color wH.source wH.target =
        e (PG.color w₂.source w₂.target) := by
      calc
        PH.color wH.source wH.target =
            e (PG.color w₁.source w₁.target) := hcolorH₁
        _ = e (PG.color w₂.source w₂.target) := congrArg e hcolor
    have hclosedH : wH.IsClosed := by
      by_contra hnot
      have hopenH : wH.IsOpen := hnot
      have hopenG := (Ctxt.crossWedgeOpennessCompatible G H w₁ wH
        hcolorH₁).mpr hopenH
      exact hopenG hclosed₁
    have h₁ := hCross w₁ wH hclosed₁ hclosedH hcolorH₁
    have h₂ := hCross w₂ wH hclosed₂ hclosedH hcolorH₂
    exact h₁.trans h₂.symm
  · intro w₁ w₂ hclosed₁ hclosed₂ hcolor
    let gammaH := PH.color w₁.source w₁.target
    let gammaG := e.symm gammaH
    have hGammaAdjH : IsAdjacentLineColor H PH gammaH := by
      apply (B.adjacencyCompatibleQ.iff_of_color_eq ?_).mp w₁.adjacent
      exact (PH.color_representative gammaH).symm
    have hGammaAdjH' : IsAdjacentLineColor H PH (e gammaG) := by
      simpa only [gammaG, Equiv.apply_symm_apply] using hGammaAdjH
    have hGammaAdjG : IsAdjacentLineColor G PG gammaG :=
      (B.adjacencyRepresentative_iff gammaG).mpr hGammaAdjH'
    let wG := coloredRootWedge G PG B.adjacencyCompatibleP
      gammaG hGammaAdjG
      (PG.representative gammaG).1 (PG.representative gammaG).2
      (PG.color_representative gammaG)
    have hcolor₁ : PH.color w₁.source w₁.target =
        e (PG.color wG.source wG.target) := by
      calc
        PH.color w₁.source w₁.target = gammaH := rfl
        _ = e gammaG := by
          simp only [gammaG, Equiv.apply_symm_apply]
        _ = e (PG.color wG.source wG.target) := by
          apply congrArg e
          exact (PG.color_representative gammaG).symm
    have hcolor₂ : PH.color w₂.source w₂.target =
        e (PG.color wG.source wG.target) := by
      calc
        PH.color w₂.source w₂.target =
            PH.color w₁.source w₁.target := hcolor.symm
        _ = e (PG.color wG.source wG.target) := hcolor₁
    have hclosedG : wG.IsClosed := by
      by_contra hnot
      have hopenG : wG.IsOpen := hnot
      have hopenH := (Ctxt.crossWedgeOpennessCompatible G H wG w₁
        hcolor₁).mp hopenG
      exact hopenH hclosed₁
    have h₁ := hCross wG w₁ hclosedG hclosed₁ hcolor₁
    have h₂ := hCross wG w₂ hclosedG hclosed₂ hcolor₂
    have hnormalized :
        normalizedDartProfileH G H Ctxt.lineEquivalent
            w₁.center w₁.source =
          normalizedDartProfileH G H Ctxt.lineEquivalent
            w₂.center w₂.source :=
      h₁.symm.trans h₂
    funext deltaH
    have hcoordinate := congrFun hnormalized (e.symm deltaH)
    simpa only [normalizedDartProfileH, e, Equiv.apply_symm_apply] using
      hcoordinate

/-- The fully discharged closed source-dart bridge. -/
theorem recoveredClosedSourceDartProfiles
    (Ctxt : ResidualContext G H) :
    ClosedSourceDartProfileBridgeData G H Ctxt :=
  closedSourceDartProfileBridgeData_of_cross G H Ctxt
    (crossClosedSourceDartProfileTransport G H Ctxt)

/-- **Complete source-dart recovery.**  Every stable adjacent line relation
fixes and transports its source dart profile. -/
theorem recoveredSourceDartProfiles
    (Ctxt : ResidualContext G H) :
    SourceDartProfileBridgeData G H Ctxt :=
  ClosedSourceDartProfileBridgeData.toSourceDartProfileBridgeData
    G H Ctxt (recoveredClosedSourceDartProfiles G H Ctxt)

end ILGProof.BackwardTransfer
