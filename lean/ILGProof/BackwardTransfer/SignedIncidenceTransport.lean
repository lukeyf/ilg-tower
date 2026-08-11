import ILGProof.BackwardTransfer.ProfileOrientedMixedGram

/-!
# Entry transport for synchronized signed incidence

This file reduces a signed-incidence entry to the selected endpoint dart
profile and proves that corresponding incident darts receive the same entry
for every member of a profile-incidence system.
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

namespace OrientedEdgeFiber

variable {G : SimpleGraph X} [DecidableRel G.Adj]

/-- On a selected incident edge, a Boolean-oriented signed incidence entry
is `+1` exactly when the endpoint label is `true`. -/
theorem signedIncidenceMatrix_apply_bool
    (F : OrientedEdgeFiber G (Label := Bool))
    {vertex : X} {edge : G.edgeSet} (hedge : edge ∈ F.edges)
    (hvertex : vertex ∈ edge.1) :
    F.signedIncidenceMatrix vertex edge =
      if F.endpointLabel edge vertex = true then 1 else -1 := by
  rw [F.signedIncidenceMatrix_apply, if_pos hedge, if_pos hvertex]
  by_cases hlabel : F.endpointLabel edge vertex = true
  · have hpositive : F.IsPositiveEndpoint vertex edge := by
      refine ⟨hvertex, ?_⟩
      intro other hother hotherVertex
      have hne := F.endpointLabel_ne edge hedge hvertex hother
        hotherVertex.symm
      cases hotherLabel : F.endpointLabel edge other <;> simp_all
    rw [if_pos hlabel, if_pos hpositive]
  · have hnegative : ¬F.IsPositiveEndpoint vertex edge := by
      intro hpositive
      let other := Sym2.Mem.other hvertex
      have hother : other ∈ edge.1 := Sym2.other_mem hvertex
      have hotherVertex : other ≠ vertex :=
        Sym2.other_ne (G.not_isDiag_of_mem_edgeSet edge.2) hvertex
      have hne := F.endpointLabel_ne edge hedge hvertex hother
        hotherVertex.symm
      have hotherTrue : F.endpointLabel edge other = true := by
        cases hotherLabel : F.endpointLabel edge other <;> simp_all
      have hlt := hpositive.2 other hother hotherVertex
      have hfalse : ¬(true < false) := by decide
      exact hfalse (by simpa [hlabel, hotherTrue] using hlt)
    rw [if_neg hlabel, if_neg hnegative]

end OrientedEdgeFiber

namespace TransportedDartFiberOrientation

variable {G H} {Ctxt : ResidualContext G H}

/-- Concrete left signed entry in terms of the selected dart profile. -/
theorem leftSignedIncidence_apply
    (O : TransportedDartFiberOrientation G H Ctxt)
    {vertex : X} {edge : G.edgeSet}
    (hedge : edge ∈ edgeFiber G (LinePartitionG G H) O.fiber)
    (hvertex : vertex ∈ edge.1) :
    O.leftSignedIncidence vertex edge =
      if dartProfile G (LinePartitionG G H) vertex edge =
          O.positiveProfile then 1 else -1 := by
  unfold leftSignedIncidence
  rw [O.leftOrientedEdgeFiber.signedIncidenceMatrix_apply_bool hedge hvertex]
  simp only [leftOrientedEdgeFiber, decide_eq_true_eq]

/-- Concrete right signed entry in terms of the normalized selected dart
profile. -/
theorem rightSignedIncidence_apply
    (O : TransportedDartFiberOrientation G H Ctxt)
    {vertex : Y} {edge : H.edgeSet}
    (hedge : edge ∈ edgeFiber H (LinePartitionH G H)
      ((lineBasisBridge G H Ctxt.lineEquivalent).fiberColorEquiv O.fiber))
    (hvertex : vertex ∈ edge.1) :
    O.rightSignedIncidence vertex edge =
      if normalizedDartProfileH G H Ctxt.lineEquivalent vertex edge =
          O.positiveProfile then 1 else -1 := by
  unfold rightSignedIncidence
  rw [O.rightOrientedEdgeFiber.signedIncidenceMatrix_apply_bool hedge hvertex]
  simp only [rightOrientedEdgeFiber, decide_eq_true_eq]

end TransportedDartFiberOrientation

namespace ProfileIncidenceSystem

variable {G H} {Ctxt : ResidualContext G H}

/-- Every synchronized incidence choice has the same entry on corresponding
incident darts with equal transported dart profiles. -/
theorem matrixEntry_transport
    (Sys : ProfileIncidenceSystem G H Ctxt) (choice : Sys.Choice)
    {edge : G.edgeSet} {edge' : H.edgeSet} {u : X} {y : Y}
    (hu : u ∈ edge.1) (hy : y ∈ edge'.1)
    (hcolor : lineColorEquiv G H Ctxt.lineEquivalent
        ((LinePartitionG G H).vertexColor edge) =
      (LinePartitionH G H).vertexColor edge')
    (hdart : dartProfile G (LinePartitionG G H) u edge =
      normalizedDartProfileH G H Ctxt.lineEquivalent y edge') :
    Sys.rightMatrix choice y edge' = Sys.leftMatrix choice u edge := by
  let PG := LinePartitionG G H
  let PH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let e := lineColorEquiv G H Ctxt.lineEquivalent
  cases choice with
  | none =>
      simp only [rightMatrix, leftMatrix, unsignedIncidenceMatrix_apply,
        if_pos hu, if_pos hy]
  | some index =>
      let O := Sys.orientation index
      have hmem : edge ∈ edgeFiber G PG O.fiber ↔
          edge' ∈ edgeFiber H PH (B.fiberColorEquiv O.fiber) := by
        rw [mem_edgeFiber_iff G PG O.fiber edge,
          mem_edgeFiber_iff H PH (B.fiberColorEquiv O.fiber) edge']
        constructor
        · intro hedge
          calc
            PH.vertexColor edge' = e (PG.vertexColor edge) := hcolor.symm
            _ = e O.fiber.1 := congrArg e hedge
            _ = (B.fiberColorEquiv O.fiber).1 :=
              (B.fiberColorEquiv_val O.fiber).symm
        · intro hedge'
          apply e.injective
          calc
            e (PG.vertexColor edge) = PH.vertexColor edge' := hcolor
            _ = (B.fiberColorEquiv O.fiber).1 := hedge'
            _ = e O.fiber.1 := B.fiberColorEquiv_val O.fiber
      by_cases hedge : edge ∈ edgeFiber G PG O.fiber
      · have hedge' := hmem.mp hedge
        change O.rightSignedIncidence y edge' = O.leftSignedIncidence u edge
        rw [O.rightSignedIncidence_apply hedge' hy,
          O.leftSignedIncidence_apply hedge hu, hdart]
      · have hedge' : edge' ∉ edgeFiber H PH (B.fiberColorEquiv O.fiber) :=
          fun h => hedge (hmem.mpr h)
        change O.rightSignedIncidence y edge' = O.leftSignedIncidence u edge
        unfold TransportedDartFiberOrientation.rightSignedIncidence
        unfold TransportedDartFiberOrientation.leftSignedIncidence
        rw [O.rightOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem
            hedge',
          O.leftOrientedEdgeFiber.signedIncidenceMatrix_apply_of_not_mem hedge]

end ProfileIncidenceSystem

end ILGProof.BackwardTransfer
