import ILGProof.BackwardTransfer.EdgeStarSum
import ILGProof.BackwardTransfer.ResidualContext
import ILGProof.BackwardTransfer.TransportedProfiles

/-!
# Transporting a star profile from one dart

Equation (A.1) reconstructs the star profile at an endpoint of an edge from
the edge's diagonal fiber and that endpoint's dart profile.  This file records
the cross-root form needed to align signed diagonal mixed-Gram entries.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- Corresponding incident darts with equal transported profiles have equal
transported star profiles. -/
theorem starProfile_transport_of_dartProfile_transport
    (Ctxt : ResidualContext G H)
    {edge : G.edgeSet} {edge' : H.edgeSet} {u : X} {y : Y}
    (hu : u ∈ edge.1) (hy : y ∈ edge'.1)
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge')
    (hdart : dartProfile G (LinePartitionG G H) u edge =
      normalizedDartProfileH G H Ctxt.lineEquivalent y edge') :
    starProfile G (LinePartitionG G H) u =
      normalizedStarProfileH G H Ctxt.lineEquivalent y := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  let alpha := PG.diagonalFiberColor B.equalityCompatibleP edge
  have hAlphaH : PH.diagonalFiberColor B.equalityCompatibleQ edge' =
      B.fiberColorEquiv alpha := by
    apply Subtype.ext
    exact hcolor.symm.trans (B.fiberColorEquiv_val alpha).symm
  funext beta
  have hG := starProfile_eq_indicator_add_dartProfile_sum G PG
    B.equalityCompatibleP B.adjacencyCompatibleP u edge hu alpha beta rfl
  have hH := starProfile_eq_indicator_add_dartProfile_sum H PH
    B.equalityCompatibleQ B.adjacencyCompatibleQ y edge' hy
      (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) hAlphaH
  have hsum :
      (∑ deltaH : LineColorH G H,
        if IsWingRelation H PH B.equalityCompatibleQ
            (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) deltaH then
          dartProfile H PH y edge' deltaH else 0) =
      ∑ delta : LineColorG G H,
        if IsWingRelation G PG B.equalityCompatibleP alpha beta delta then
          dartProfile G PG u edge delta else 0 := by
    symm
    apply Fintype.sum_equiv e
    intro delta
    have hwing := isWingRelation_transport_iff G PG H PH B alpha beta delta
    by_cases h : IsWingRelation G PG B.equalityCompatibleP alpha beta delta
    · have h' := hwing.mpr h
      rw [if_pos h, if_pos h']
      exact congrFun hdart delta
    · have h' : ¬IsWingRelation H PH B.equalityCompatibleQ
          (B.fiberColorEquiv alpha) (B.fiberColorEquiv beta) (e delta) :=
        fun hH => h (hwing.mp hH)
      rw [if_neg h, if_neg h']
  change starProfile G PG u beta =
    starProfile H PH y (B.fiberColorEquiv beta)
  rw [hG, hH, hsum]
  by_cases hab : alpha = beta
  · simp [hab]
  · have habH : B.fiberColorEquiv alpha ≠ B.fiberColorEquiv beta :=
      B.fiberColorEquiv.injective.ne hab
    simp [hab, habH]

end ILGProof.BackwardTransfer
