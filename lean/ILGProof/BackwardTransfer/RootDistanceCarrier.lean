import ILGProof.BackwardTransfer.TransportedRootDistanceElements
import ILGProof.BackwardTransfer.RootCarrierGeometry

/-!
# Distance-induction carrier relation

At stage `d ≥ 2`, the previously transported profile cells provide the
exact-`d - 2` and at-least-`d` root matrices.  Their incidence compressions
define a transported stable line relation selecting precisely the edge pairs
with one unique distance-`d` endpoint pair.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- Exact-`d - 2` root element used by the carrier selector. -/
def carrierNearDistanceElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    LeftRootAlgebra G H Ctxt :=
  transportedExactDistanceElementBelow G H Ctxt d hbelow (d - 2)

/-- Stable line relation selecting the left distance-`d` carriers. -/
def leftDistanceCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (leftFrame G H Ctxt).lineAlgebra :=
  leftCarrierSelector G H Ctxt
    (carrierNearDistanceElement G H Ctxt d hbelow)
    (transportedAtLeastDistanceElement G H Ctxt d hbelow)

/-- The synchronized stable carrier relation on the right root. -/
def rightDistanceCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    (rightFrame G H Ctxt).lineAlgebra :=
  rightCarrierSelector G H Ctxt
    (Omega G H Ctxt (carrierNearDistanceElement G H Ctxt d hbelow))
    (Omega G H Ctxt
      (transportedAtLeastDistanceElement G H Ctxt d hbelow))

/-- Exact transport of the distance carrier relation. -/
theorem lineEquiv_leftDistanceCarrierSelector
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d) :
    lineEquiv G H Ctxt (leftDistanceCarrierSelector G H Ctxt d hbelow) =
      rightDistanceCarrierSelector G H Ctxt d hbelow := by
  exact lineEquiv_leftCarrierSelector G H Ctxt
    (carrierNearDistanceElement G H Ctxt d hbelow)
    (transportedAtLeastDistanceElement G H Ctxt d hbelow)

/-- Exact endpoint-count formula for a left distance carrier. -/
theorem leftDistanceCarrierSelector_apply
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : G.edgeSet) :
    (leftDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      if endpointDistanceCount G edge other (d - 2) ≠ 0 ∧
          endpointDistanceAtLeastCount G edge other d = 1
      then 1 else 0 := by
  apply leftCarrierSelector_distance_apply G H Ctxt d
  · exact transportedExactDistanceElementBelow_coe G H Ctxt d hbelow
      (by omega)
  · exact transportedAtLeastDistanceElement_coe G H Ctxt d hbelow

/-- Exact endpoint-count formula for a right distance carrier. -/
theorem rightDistanceCarrierSelector_apply
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : H.edgeSet) :
    (rightDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      if endpointDistanceCount H edge other (d - 2) ≠ 0 ∧
          endpointDistanceAtLeastCount H edge other d = 1
      then 1 else 0 := by
  apply rightCarrierSelector_distance_apply G H Ctxt d
  · exact Omega_transportedExactDistanceElementBelow_coe
      G H Ctxt d hbelow (by omega)
  · exact Omega_transportedAtLeastDistanceElement_coe G H Ctxt d hbelow

theorem leftDistanceCarrierSelector_eq_one_iff
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : G.edgeSet) :
    (leftDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1 ↔
      0 < endpointDistanceCount G edge other (d - 2) ∧
        endpointDistanceAtLeastCount G edge other d = 1 := by
  rw [leftDistanceCarrierSelector_apply G H Ctxt d hd hbelow edge other]
  by_cases hnear : endpointDistanceCount G edge other (d - 2) = 0
  · simp [hnear]
  · have hpos : 0 < endpointDistanceCount G edge other (d - 2) :=
      Nat.pos_of_ne_zero hnear
    by_cases hfar : endpointDistanceAtLeastCount G edge other d = 1
    · rw [if_pos ⟨hnear, hfar⟩]
      simp only [hpos, hfar, and_self]
    · rw [if_neg (fun h => hfar h.2)]
      simp only [zero_ne_one, false_iff, not_and]
      intro _
      exact hfar

theorem rightDistanceCarrierSelector_eq_one_iff
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : H.edgeSet) :
    (rightDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1 ↔
      0 < endpointDistanceCount H edge other (d - 2) ∧
        endpointDistanceAtLeastCount H edge other d = 1 := by
  rw [rightDistanceCarrierSelector_apply G H Ctxt d hd hbelow edge other]
  by_cases hnear : endpointDistanceCount H edge other (d - 2) = 0
  · simp [hnear]
  · have hpos : 0 < endpointDistanceCount H edge other (d - 2) :=
      Nat.pos_of_ne_zero hnear
    by_cases hfar : endpointDistanceAtLeastCount H edge other d = 1
    · rw [if_pos ⟨hnear, hfar⟩]
      simp only [hpos, hfar, and_self]
    · rw [if_neg (fun h => hfar h.2)]
      simp only [zero_ne_one, false_iff, not_and]
      intro _
      exact hfar

/-- A selected left carrier has one unique distance-`d` far endpoint pair. -/
theorem existsUnique_far_endpoint_of_leftDistanceCarrier
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : G.edgeSet)
    (hselected :
      (leftDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1) :
    ∃! p : X × X,
      p ∈ edgeEndpointPairs G edge other ∧ G.dist p.1 p.2 = d := by
  have hcounts := (leftDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).mp hselected
  exact existsUnique_far_endpoint_of_counts G Ctxt.connectedG edge other d hd
    hcounts.1 hcounts.2

/-- A selected right carrier has one unique distance-`d` far endpoint pair. -/
theorem existsUnique_far_endpoint_of_rightDistanceCarrier
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (edge other : H.edgeSet)
    (hselected :
      (rightDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1) :
    ∃! p : Y × Y,
      p ∈ edgeEndpointPairs H edge other ∧ H.dist p.1 p.2 = d := by
  have hcounts := (rightDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).mp hselected
  exact existsUnique_far_endpoint_of_counts H Ctxt.connectedH edge other d hd
    hcounts.1 hcounts.2

/-- Every left root pair at distance `d` is the identified far pair of a
selected carrier. -/
theorem exists_leftDistanceCarrier_of_dist
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {u v : X} (huv : G.dist u v = d) :
    ∃ edge other : G.edgeSet,
      u ∈ edge.1 ∧ v ∈ other.1 ∧
      (leftDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1 ∧
      ∀ pair : X × X,
        (pair ∈ edgeEndpointPairs G edge other ∧
          G.dist pair.1 pair.2 = d) ↔ pair = (u, v) := by
  obtain ⟨edge, other, hu, hv, hnear, hfar, hunique⟩ :=
    exists_carrier_edges_of_dist G Ctxt.connectedG hd huv
  refine ⟨edge, other, hu, hv, ?_, hunique⟩
  exact (leftDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).2 ⟨hnear, hfar⟩

/-- Every right root pair at distance `d` is likewise the identified far pair
of a selected transported carrier. -/
theorem exists_rightDistanceCarrier_of_dist
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    {u v : Y} (huv : H.dist u v = d) :
    ∃ edge other : H.edgeSet,
      u ∈ edge.1 ∧ v ∈ other.1 ∧
      (rightDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1 ∧
      ∀ pair : Y × Y,
        (pair ∈ edgeEndpointPairs H edge other ∧
          H.dist pair.1 pair.2 = d) ↔ pair = (u, v) := by
  obtain ⟨edge, other, hu, hv, hnear, hfar, hunique⟩ :=
    exists_carrier_edges_of_dist H Ctxt.connectedH hd huv
  refine ⟨edge, other, hu, hv, ?_, hunique⟩
  exact (rightDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).2 ⟨hnear, hfar⟩

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
