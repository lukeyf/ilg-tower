import ILGProof.BackwardTransfer.RecoveredStarProfiles

/-!
# Additive star-profile balance for closed root wedges

The closed-wedge star-balance and difference identities in Appendix A.2 are
most safely expressed over
`Nat` without subtraction.  For a closed wedge, the common line-neighbors
of its two legs are the other edges through the center together with the
closing edge.  Consequently the common-neighbor vector plus the two leg
indicators equals the center star profile plus the closing-edge indicator.

This file proves that exact coordinate identity, packages it as
`ClosedWedgeStarBalance`, and derives both its same-root and transported
comparison forms.  The later matching and `K₄` arguments are deliberately
not part of this module.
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

variable {X : Type u} {C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- In a closed wedge, a common line-neighbor of the two legs is either an
additional edge through the center or the unique closing edge. -/
theorem RootWedge.isClosed_commonNeighbor_iff
    (w : RootWedge G) (hclosed : w.IsClosed) (middle : G.edgeSet) :
    (G.lineGraph.Adj w.source middle ∧
        G.lineGraph.Adj middle w.target) ↔
      ((w.center ∈ middle.1 ∧
          middle ≠ w.source ∧ middle ≠ w.target) ∨
        middle = w.closingEdge hclosed) := by
  constructor
  · rintro ⟨hsource, htarget⟩
    rcases w.commonNeighbor_center_or_outerPair G middle hsource htarget with
      hcenter | houter
    · left
      exact ⟨hcenter, hsource.symm.ne, htarget.ne⟩
    · right
      apply Subtype.ext
      simpa only [RootWedge.closingEdge_val] using houter
  · rintro (hcenter | rfl)
    · exact
        ⟨SimpleGraph.lineGraph_adj_iff_exists.mpr
            ⟨hcenter.2.1.symm,
              ⟨w.center, w.center_mem_source, hcenter.1⟩⟩,
          SimpleGraph.lineGraph_adj_iff_exists.mpr
            ⟨hcenter.2.2,
              ⟨w.center, hcenter.1, w.center_mem_target⟩⟩⟩
    · exact ⟨w.source_adj_closingEdge hclosed,
        w.closingEdge_adj_target hclosed⟩

/-- Coordinatewise additive form of the closed-wedge star-balance identity.

The source and target legs have fibers `alpha` and `beta`; `chi` is the
fiber of the closing edge.  All quantities are natural-number counts, so
the identity is stated without subtraction. -/
theorem RootWedge.closed_starProfile_balance
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hclosed : w.IsClosed)
    (alpha beta chi delta : FiberColor P)
    (hsource : P.diagonalFiberColor hEq w.source = alpha)
    (htarget : P.diagonalFiberColor hEq w.target = beta)
    (hclosing :
      P.diagonalFiberColor hEq (w.closingEdge hclosed) = chi) :
    relationFiberCommonNeighborVector G P hEq hAdj
          (P.color w.source w.target) delta +
        (if alpha = delta then 1 else 0) +
        (if beta = delta then 1 else 0) =
      starProfile G P w.center delta +
        (if chi = delta then 1 else 0) := by
  classical
  let incidentDelta : Finset G.edgeSet :=
    (edgeFiber G P delta).filter fun edge => w.center ∈ edge.1
  let withoutSource : Finset G.edgeSet := incidentDelta.erase w.source
  let rest : Finset G.edgeSet := withoutSource.erase w.target
  let commonDelta : Finset G.edgeSet :=
    Finset.univ.filter fun middle : G.edgeSet =>
      G.lineGraph.Adj w.source middle ∧
        G.lineGraph.Adj middle w.target ∧
        P.diagonalFiberColor hEq middle = delta
  let closing := w.closingEdge hclosed
  have hsourceMem : w.source ∈ incidentDelta ↔ alpha = delta := by
    simp only [incidentDelta, Finset.mem_filter]
    rw [mem_edgeFiber_iff_diagonalFiberColor G P hEq]
    simp [hsource, w.center_mem_source]
  have htargetMem : w.target ∈ incidentDelta ↔ beta = delta := by
    simp only [incidentDelta, Finset.mem_filter]
    rw [mem_edgeFiber_iff_diagonalFiberColor G P hEq]
    simp [htarget, w.center_mem_target]
  have hsourceCard :
      incidentDelta.card =
        (if alpha = delta then 1 else 0) + withoutSource.card := by
    by_cases h : alpha = delta
    · rw [if_pos h]
      have hmem := hsourceMem.mpr h
      have hcard := Finset.card_erase_add_one hmem
      calc
        incidentDelta.card = withoutSource.card + 1 := by
          simpa only [withoutSource] using hcard.symm
        _ = 1 + withoutSource.card := Nat.add_comm _ _
    · rw [if_neg h, Nat.zero_add]
      have hnot := fun hmem => h (hsourceMem.mp hmem)
      simp only [withoutSource, Finset.erase_eq_of_notMem hnot]
  have htargetWithout : w.target ∈ withoutSource ↔ beta = delta := by
    change w.target ∈ incidentDelta.erase w.source ↔ beta = delta
    rw [Finset.mem_erase]
    constructor
    · exact fun h => htargetMem.mp h.2
    · exact fun h => ⟨w.adjacent.ne.symm, htargetMem.mpr h⟩
  have htargetCard :
      withoutSource.card =
        (if beta = delta then 1 else 0) + rest.card := by
    by_cases h : beta = delta
    · rw [if_pos h]
      have hmem := htargetWithout.mpr h
      have hcard := Finset.card_erase_add_one hmem
      calc
        withoutSource.card = rest.card + 1 := by
          simpa only [rest] using hcard.symm
        _ = 1 + rest.card := Nat.add_comm _ _
    · rw [if_neg h, Nat.zero_add]
      have hnot := fun hmem => h (htargetWithout.mp hmem)
      simp only [rest, Finset.erase_eq_of_notMem hnot]
  have hclosingNotRest : closing ∉ rest := by
    intro hmem
    have hEraseTarget := Finset.mem_erase.mp hmem
    have hEraseSource := Finset.mem_erase.mp hEraseTarget.2
    have hIncident := Finset.mem_filter.mp hEraseSource.2
    exact w.center_not_mem_closingEdge hclosed hIncident.2
  have hcommonCard :
      commonDelta.card = rest.card + (if chi = delta then 1 else 0) := by
    by_cases hchi : chi = delta
    · have hcommonEq : commonDelta = insert closing rest := by
        ext middle
        constructor
        · intro hmiddle
          have hFilter := Finset.mem_filter.mp hmiddle
          have hcommon :
              G.lineGraph.Adj w.source middle ∧
                G.lineGraph.Adj middle w.target :=
            ⟨hFilter.2.1, hFilter.2.2.1⟩
          rcases (w.isClosed_commonNeighbor_iff G hclosed middle).mp hcommon
              with hcenter | hclose
          · apply Finset.mem_insert_of_mem
            apply Finset.mem_erase.mpr
            refine ⟨hcenter.2.2, Finset.mem_erase.mpr ⟨hcenter.2.1, ?_⟩⟩
            exact Finset.mem_filter.mpr
              ⟨(mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mpr
                  hFilter.2.2.2,
                hcenter.1⟩
          · exact Finset.mem_insert.mpr (Or.inl hclose)
        · intro hmiddle
          rcases Finset.mem_insert.mp hmiddle with hclose | hrest
          · subst middle
            apply Finset.mem_filter.mpr
            refine ⟨Finset.mem_univ _, w.source_adj_closingEdge hclosed,
              w.closingEdge_adj_target hclosed, ?_⟩
            exact hclosing.trans hchi
          · have hEraseTarget := Finset.mem_erase.mp hrest
            have hEraseSource := Finset.mem_erase.mp hEraseTarget.2
            have hIncident := Finset.mem_filter.mp hEraseSource.2
            have hcommon :=
              (w.isClosed_commonNeighbor_iff G hclosed middle).mpr
                (Or.inl
                  ⟨hIncident.2, hEraseSource.1, hEraseTarget.1⟩)
            have hdiag :=
              (mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mp
                hIncident.1
            exact Finset.mem_filter.mpr
              ⟨Finset.mem_univ _, hcommon.1, hcommon.2, hdiag⟩
      rw [hcommonEq, Finset.card_insert_of_notMem hclosingNotRest,
        if_pos hchi]
    · have hcommonEq : commonDelta = rest := by
        ext middle
        constructor
        · intro hmiddle
          have hFilter := Finset.mem_filter.mp hmiddle
          have hcommon :
              G.lineGraph.Adj w.source middle ∧
                G.lineGraph.Adj middle w.target :=
            ⟨hFilter.2.1, hFilter.2.2.1⟩
          rcases (w.isClosed_commonNeighbor_iff G hclosed middle).mp hcommon
              with hcenter | hclose
          · apply Finset.mem_erase.mpr
            refine ⟨hcenter.2.2, Finset.mem_erase.mpr ⟨hcenter.2.1, ?_⟩⟩
            exact Finset.mem_filter.mpr
              ⟨(mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mpr
                  hFilter.2.2.2,
                hcenter.1⟩
          · subst middle
            exact (hchi (hclosing.symm.trans hFilter.2.2.2)).elim
        · intro hmiddle
          have hEraseTarget := Finset.mem_erase.mp hmiddle
          have hEraseSource := Finset.mem_erase.mp hEraseTarget.2
          have hIncident := Finset.mem_filter.mp hEraseSource.2
          have hcommon :=
            (w.isClosed_commonNeighbor_iff G hclosed middle).mpr
              (Or.inl ⟨hIncident.2, hEraseSource.1, hEraseTarget.1⟩)
          have hdiag :=
            (mem_edgeFiber_iff_diagonalFiberColor G P hEq delta middle).mp
              hIncident.1
          exact Finset.mem_filter.mpr
            ⟨Finset.mem_univ _, hcommon.1, hcommon.2, hdiag⟩
      rw [hcommonEq, if_neg hchi, Nat.add_zero]
  have hcommonCount :
      commonDelta.card =
        relationFiberCommonNeighborVector G P hEq hAdj
          (P.color w.source w.target) delta := by
    change pairFiberCommonNeighborCount G P hEq delta w.source w.target = _
    exact pairFiberCommonNeighborCount_eq_relationVector G P hEq hAdj
      (P.color w.source w.target) rfl delta
  rw [← hcommonCount]
  change commonDelta.card + _ + _ = incidentDelta.card + _
  rw [hcommonCard, hsourceCard, htargetCard]
  omega

/-! ## Packaged balance and additive difference relation -/

/-- The unit vector at one diagonal edge-fiber coordinate. -/
def fiberUnitProfile (chi : FiberColor P) : StarProfile G P :=
  fun delta => if chi = delta then 1 else 0

/-- Add one diagonal-fiber unit vector to a star profile. -/
def starProfilePlusFiber
    (profile : StarProfile G P) (chi : FiberColor P) : StarProfile G P :=
  fun delta => profile delta + fiberUnitProfile G P chi delta

/-- Subtraction-free form of the closed-wedge star-balance formula.

For a stable adjacent color `gamma`, `profile` is a possible central star
profile and `chi` is the corresponding closing-edge fiber. -/
def ClosedWedgeStarBalance
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (gamma : C) (profile : StarProfile G P) (chi : FiberColor P) : Prop :=
  ∀ delta : FiberColor P,
    relationFiberCommonNeighborVector G P hEq hAdj gamma delta +
        fiberUnitProfile G P (P.sourceFiberColor hEq gamma) delta +
        fiberUnitProfile G P (P.targetFiberColor hEq gamma) delta =
      starProfilePlusFiber G P profile chi delta

/-- Additive, and hence `Nat`-safe, form of the star-profile difference identity.
It represents `y - x = e_chi - e_xi` as `x + e_chi = y + e_xi`. -/
def ClosedWedgeStarDifference
    (x y : StarProfile G P) (chi xi : FiberColor P) : Prop :=
  starProfilePlusFiber G P x chi = starProfilePlusFiber G P y xi

/-- Coordinate form of a packaged additive difference relation. -/
theorem ClosedWedgeStarDifference.coordinate
    {x y : StarProfile G P} {chi xi delta : FiberColor P}
    (h : ClosedWedgeStarDifference G P x y chi xi) :
    x delta + (if chi = delta then 1 else 0) =
      y delta + (if xi = delta then 1 else 0) := by
  exact congrFun h delta

/-- Away from the two closing-edge fibers, the difference identity says that the central
star-profile coordinates agree. -/
theorem ClosedWedgeStarDifference.coordinate_eq_of_ne
    {x y : StarProfile G P} {chi xi delta : FiberColor P}
    (h : ClosedWedgeStarDifference G P x y chi xi)
    (hchi : chi ≠ delta) (hxi : xi ≠ delta) :
    x delta = y delta := by
  simpa only [if_neg hchi, if_neg hxi, Nat.add_zero] using
    h.coordinate G P (delta := delta)

/-- If the closing-edge fibers agree, the additive relation forces the two
central star profiles themselves to agree. -/
theorem ClosedWedgeStarDifference.profiles_eq_of_closingFiber_eq
    {x y : StarProfile G P} {chi xi : FiberColor P}
    (h : ClosedWedgeStarDifference G P x y chi xi) (hchi : chi = xi) :
    x = y := by
  subst xi
  funext delta
  exact Nat.add_right_cancel (h.coordinate G P (delta := delta))

/-- Every closed root wedge realizes the packaged balance for its stable
leg-pair color and its actual closing-edge fiber. -/
theorem RootWedge.closedWedgeStarBalance
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w : RootWedge G) (hclosed : w.IsClosed) :
    ClosedWedgeStarBalance G P hEq hAdj
      (P.color w.source w.target) (starProfile G P w.center)
      (P.diagonalFiberColor hEq (w.closingEdge hclosed)) := by
  intro delta
  unfold fiberUnitProfile starProfilePlusFiber
  exact w.closed_starProfile_balance G P hEq hAdj hclosed
    (P.sourceFiberColor hEq (P.color w.source w.target))
    (P.targetFiberColor hEq (P.color w.source w.target))
    (P.diagonalFiberColor hEq (w.closingEdge hclosed)) delta
    (P.sourceFiberColor_color hEq w.source w.target).symm
    (P.targetFiberColor_color hEq w.source w.target).symm rfl

/-- Two balances for the same stable relation yield the additive difference
relation between their central profiles and closing-edge fibers. -/
theorem ClosedWedgeStarBalance.difference
    {hEq : EqualityCompatible P}
    {hAdj : AdjacencyCompatible P G.lineGraph.Adj}
    {gamma : C} {x y : StarProfile G P} {chi xi : FiberColor P}
    (hx : ClosedWedgeStarBalance G P hEq hAdj gamma x chi)
    (hy : ClosedWedgeStarBalance G P hEq hAdj gamma y xi) :
    ClosedWedgeStarDifference G P x y chi xi := by
  funext delta
  exact (hx delta).symm.trans (hy delta)

/-- Same-root form of the difference identity: closed wedges in the same stable relation
have equal center-plus-closing-fiber profiles. -/
theorem RootWedge.closedWedgeStarDifference_of_color_eq
    (hEq : EqualityCompatible P)
    (hAdj : AdjacencyCompatible P G.lineGraph.Adj)
    (w₁ w₂ : RootWedge G) (hclosed₁ : w₁.IsClosed)
    (hclosed₂ : w₂.IsClosed)
    (hcolor : P.color w₁.source w₁.target =
      P.color w₂.source w₂.target) :
    ClosedWedgeStarDifference G P
      (starProfile G P w₁.center) (starProfile G P w₂.center)
      (P.diagonalFiberColor hEq (w₁.closingEdge hclosed₁))
      (P.diagonalFiberColor hEq (w₂.closingEdge hclosed₂)) := by
  have h₁ := w₁.closedWedgeStarBalance G P hEq hAdj hclosed₁
  have h₂ := w₂.closedWedgeStarBalance G P hEq hAdj hclosed₂
  rw [hcolor] at h₁
  exact h₁.difference G P h₂

section Transport

variable {Y : Type v} {D : Type*}
variable [Fintype Y] [DecidableEq Y] [Fintype D] [DecidableEq D]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]
variable (Q : StablePairPartition H.edgeSet D)
variable {e : C ≃ D}

/-- Transported form of the difference identity for a general basis-algebra bridge.

The right closing-edge fiber is pulled back along `fiberColorEquiv`, just as
the coordinates of `transportedStarProfileQ` are pulled back. -/
theorem closedWedgeStarDifference_transport
    (B : BasisAlgebraBridge P Q G.lineGraph.Adj H.lineGraph.Adj e)
    (gamma : C) (wG : RootWedge G) (wH : RootWedge H)
    (hclosedG : wG.IsClosed) (hclosedH : wH.IsClosed)
    (hcolorG : P.color wG.source wG.target = gamma)
    (hcolorH : Q.color wH.source wH.target = e gamma) :
    ClosedWedgeStarDifference G P
      (starProfile G P wG.center)
      (transportedStarProfileQ G H P Q B wH.center)
      (P.diagonalFiberColor B.equalityCompatibleP
        (wG.closingEdge hclosedG))
      (B.fiberColorEquiv.symm
        (Q.diagonalFiberColor B.equalityCompatibleQ
          (wH.closingEdge hclosedH))) := by
  have hbalanceG : ClosedWedgeStarBalance G P B.equalityCompatibleP
      B.adjacencyCompatibleP gamma (starProfile G P wG.center)
      (P.diagonalFiberColor B.equalityCompatibleP
        (wG.closingEdge hclosedG)) := by
    simpa only [hcolorG] using
      wG.closedWedgeStarBalance G P B.equalityCompatibleP
        B.adjacencyCompatibleP hclosedG
  have hbalanceH : ClosedWedgeStarBalance H Q B.equalityCompatibleQ
      B.adjacencyCompatibleQ (e gamma) (starProfile H Q wH.center)
      (Q.diagonalFiberColor B.equalityCompatibleQ
        (wH.closingEdge hclosedH)) := by
    simpa only [hcolorH] using
      wH.closedWedgeStarBalance H Q B.equalityCompatibleQ
        B.adjacencyCompatibleQ hclosedH
  unfold ClosedWedgeStarDifference
  funext delta
  have hG := hbalanceG delta
  have hH := hbalanceH (B.fiberColorEquiv delta)
  rw [relationFiberCommonNeighborVector_transport G P H Q B gamma delta,
    ← B.fiberColorEquiv_source, ← B.fiberColorEquiv_target] at hH
  simp only [starProfilePlusFiber, fiberUnitProfile,
    ← Equiv.symm_apply_eq, Equiv.symm_apply_apply] at hG hH ⊢
  change
    starProfile G P wG.center delta +
        (if P.diagonalFiberColor B.equalityCompatibleP
              (wG.closingEdge hclosedG) = delta then 1 else 0) =
      starProfile H Q wH.center (B.fiberColorEquiv delta) +
        (if B.fiberColorEquiv.symm
              (Q.diagonalFiberColor B.equalityCompatibleQ
                (wH.closingEdge hclosedH)) = delta then 1 else 0)
  exact hG.symm.trans hH

end Transport

section CanonicalResidual

variable {Y : Type v}
variable [Fintype Y] [DecidableEq Y]
variable (H : SimpleGraph Y) [DecidableRel H.Adj]

/-- Canonical residual-bridge form of the transported closed-wedge
difference.  Both central profiles and closing-edge fibers use the left
line-partition coordinates in the conclusion. -/
theorem ResidualContext.closedWedgeStarDifference_transport
    (Ctxt : ResidualContext G H)
    (wG : RootWedge G) (wH : RootWedge H)
    (hclosedG : wG.IsClosed) (hclosedH : wH.IsClosed)
    (hcolor : (LinePartitionH G H).color wH.source wH.target =
      lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).color wG.source wG.target)) :
    ClosedWedgeStarDifference G (LinePartitionG G H)
      (starProfile G (LinePartitionG G H) wG.center)
      (transportedStarProfileQ G H (LinePartitionG G H)
        (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
        wH.center)
      ((LinePartitionG G H).diagonalFiberColor
        (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleP
        (wG.closingEdge hclosedG))
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv.symm
        ((LinePartitionH G H).diagonalFiberColor
          (lineBasisBridge G H Ctxt.lineEquivalent).equalityCompatibleQ
          (wH.closingEdge hclosedH))) := by
  exact ILGProof.BackwardTransfer.closedWedgeStarDifference_transport
    G (LinePartitionG G H)
    H (LinePartitionH G H) (lineBasisBridge G H Ctxt.lineEquivalent)
    ((LinePartitionG G H).color wG.source wG.target) wG wH
    hclosedG hclosedH rfl hcolor

end CanonicalResidual

end ILGProof.BackwardTransfer
