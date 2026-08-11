import ILGProof.BackwardTransfer.RootProfileCarrierSelector

/-!
# Root profile-carrier count elements

Unsigned-incidence sandwiches turn the stable line relation selecting a
distance carrier with prescribed far-endpoint profile into an ordinary root
matrix.  Its `(u,v)` entry counts the selected carrier edge pairs incident
with `u` and `v`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open scoped BigOperators Matrix

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- The finite set of actual root edges incident with one root vertex. -/
def incidentRootEdges (G : SimpleGraph X) [DecidableRel G.Adj] (u : X) :
    Finset G.edgeSet :=
  Finset.univ.filter fun edge => u ∈ edge.1

@[simp]
theorem mem_incidentRootEdges_iff
    (G : SimpleGraph X) [DecidableRel G.Adj] (u : X) (edge : G.edgeSet) :
    edge ∈ incidentRootEdges G u ↔ u ∈ edge.1 := by
  simp [incidentRootEdges]

/-- An unsigned-incidence sandwich is the sum over the two incident-edge
sets. -/
theorem unsignedIncidence_sandwich_apply
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (M : Matrix G.edgeSet G.edgeSet Real) (u v : X) :
    (unsignedIncidenceMatrix G * M *
        Matrix.transpose (unsignedIncidenceMatrix G)) u v =
      ∑ edge ∈ incidentRootEdges G u,
        ∑ other ∈ incidentRootEdges G v, M edge other := by
  classical
  simp only [Matrix.mul_apply, Matrix.transpose_apply,
    unsignedIncidenceMatrix_apply]
  rw [Finset.sum_comm]
  simp only [incidentRootEdges, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro edge _
  by_cases hv : v ∈ edge.1
  · simp only [hv, if_true, mul_one]
    apply Finset.sum_congr rfl
    intro other _
    by_cases hu : u ∈ other.1 <;> simp [hu]
  · simp [hv]

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- The left root-algebra element counting prescribed-profile carriers. -/
def leftProfileCarrierCountElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    LeftRootAlgebra G H Ctxt :=
  leftSandwich G H Ctxt
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda)

/-- The synchronized right carrier-count element. -/
def rightProfileCarrierCountElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    RightRootAlgebra G H Ctxt :=
  rightSandwich G H Ctxt
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda)

/-- Exact transport of the profile-carrier count element. -/
theorem Omega_leftProfileCarrierCountElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) :
    Omega G H Ctxt
        (leftProfileCarrierCountElement G H Ctxt d hbelow lambda) =
      rightProfileCarrierCountElement G H Ctxt d hbelow lambda := by
  rw [leftProfileCarrierCountElement, Omega_leftSandwich,
    lineEquiv_leftProfileCarrierSelector,
    rightProfileCarrierCountElement]

/-- Exact left entry formula: count selected carrier edge pairs incident with
the displayed root vertices. -/
theorem leftProfileCarrierCountElement_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : X) :
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda :
        Matrix X X Real) u v =
      ∑ edge ∈ incidentRootEdges G u,
        ∑ other ∈ incidentRootEdges G v,
          (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
            Matrix G.edgeSet G.edgeSet Real) edge other := by
  rw [leftProfileCarrierCountElement, leftSandwich_coe]
  exact unsignedIncidence_sandwich_apply G _ u v

/-- Exact right entry formula. -/
theorem rightProfileCarrierCountElement_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : Y) :
    (rightProfileCarrierCountElement G H Ctxt d hbelow lambda :
        Matrix Y Y Real) u v =
      ∑ edge ∈ incidentRootEdges H u,
        ∑ other ∈ incidentRootEdges H v,
          (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
            Matrix H.edgeSet H.edgeSet Real) edge other := by
  rw [rightProfileCarrierCountElement, rightSandwich_coe]
  exact unsignedIncidence_sandwich_apply H _ u v

/-- Every left complete-profile carrier selector entry is nonnegative. -/
theorem leftProfileCarrierSelector_nonneg
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (edge other : G.edgeSet) :
    0 ≤
      (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other := by
  rw [leftProfileCarrierSelector_apply]
  split <;> norm_num

/-- Every right complete-profile carrier selector entry is nonnegative. -/
theorem rightProfileCarrierSelector_nonneg
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (edge other : H.edgeSet) :
    0 ≤
      (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other := by
  rw [rightProfileCarrierSelector_apply]
  split <;> norm_num

/-- Every pair of displayed endpoints of a selected left profile carrier is
at root distance at most `d`. -/
theorem dist_le_of_leftProfileCarrierSelector_eq_one
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) (u v : X)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hselected :
      (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1) :
    G.dist u v ≤ d := by
  have hcoordinates :=
    (leftProfileCarrierSelector_eq_one_iff_coordinates
      G H Ctxt d hbelow lambda edge other).mp hselected
  have hcarrier := hcoordinates none
  simp only [leftProfileCarrierCoordinate, profileCarrierTarget] at hcarrier
  have hnear :=
    ((leftDistanceCarrierSelector_eq_one_iff
      G H Ctxt d hd hbelow edge other).mp hcarrier).1
  obtain ⟨u', hu', v', hv', hnearDist⟩ :=
    (endpointDistanceCount_pos_iff G edge other (d - 2)).mp hnear
  calc
    G.dist u v ≤ G.dist u' v' + 2 :=
      dist_le_add_two_of_mem_edges G Ctxt.connectedG edge other
        hu hu' hv hv'
    _ = (d - 2) + 2 := by rw [hnearDist]
    _ = d := Nat.sub_add_cancel hd

/-- Right-root counterpart of
`dist_le_of_leftProfileCarrierSelector_eq_one`. -/
theorem dist_le_of_rightProfileCarrierSelector_eq_one
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) (u v : Y)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hselected :
      (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1) :
    H.dist u v ≤ d := by
  have hcoordinates :=
    (rightProfileCarrierSelector_eq_one_iff_coordinates
      G H Ctxt d hbelow lambda edge other).mp hselected
  have hcarrier := hcoordinates none
  simp only [rightProfileCarrierCoordinate, profileCarrierTarget] at hcarrier
  have hnear :=
    ((rightDistanceCarrierSelector_eq_one_iff
      G H Ctxt d hd hbelow edge other).mp hcarrier).1
  obtain ⟨u', hu', v', hv', hnearDist⟩ :=
    (endpointDistanceCount_pos_iff H edge other (d - 2)).mp hnear
  calc
    H.dist u v ≤ H.dist u' v' + 2 :=
      dist_le_add_two_of_mem_edges H Ctxt.connectedH edge other
        hu hu' hv hv'
    _ = (d - 2) + 2 := by rw [hnearDist]
    _ = d := Nat.sub_add_cancel hd

/-- A left profile carrier selector vanishes on incident edge pairs whose
displayed endpoint distance is greater than `d`. -/
theorem leftProfileCarrierSelector_eq_zero_of_dist_gt
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) (u v : X)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hdist : d < G.dist u v) :
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
      Matrix G.edgeSet G.edgeSet Real) edge other = 0 := by
  rw [leftProfileCarrierSelector_apply]
  by_cases hcoordinates : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (leftProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix G.edgeSet G.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos hcoordinates]
    have hselected :
        (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
          Matrix G.edgeSet G.edgeSet Real) edge other = 1 :=
      (leftProfileCarrierSelector_eq_one_iff_coordinates
        G H Ctxt d hbelow lambda edge other).2 hcoordinates
    have hle := dist_le_of_leftProfileCarrierSelector_eq_one
      G H Ctxt d hd hbelow lambda edge other u v hu hv hselected
    exact (Nat.not_le_of_lt hdist hle).elim
  · rw [if_neg hcoordinates]

/-- Right-root counterpart of
`leftProfileCarrierSelector_eq_zero_of_dist_gt`. -/
theorem rightProfileCarrierSelector_eq_zero_of_dist_gt
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) (u v : Y)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hdist : d < H.dist u v) :
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
      Matrix H.edgeSet H.edgeSet Real) edge other = 0 := by
  rw [rightProfileCarrierSelector_apply]
  by_cases hcoordinates : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (rightProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix H.edgeSet H.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos hcoordinates]
    have hselected :
        (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
          Matrix H.edgeSet H.edgeSet Real) edge other = 1 :=
      (rightProfileCarrierSelector_eq_one_iff_coordinates
        G H Ctxt d hbelow lambda edge other).2 hcoordinates
    have hle := dist_le_of_rightProfileCarrierSelector_eq_one
      G H Ctxt d hd hbelow lambda edge other u v hu hv hselected
    exact (Nat.not_le_of_lt hdist hle).elim
  · rw [if_neg hcoordinates]

/-- At distance exactly `d`, a left selector vanishes unless the displayed
ordered endpoint pair has the prescribed complete profile. -/
theorem leftProfileCarrierSelector_eq_zero_of_farProfile_ne
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : G.edgeSet) (u v : X)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hdist : G.dist u v = d)
    (hprofile : leftRootPairProfile G H Ctxt u v ≠ lambda) :
    (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
      Matrix G.edgeSet G.edgeSet Real) edge other = 0 := by
  rw [leftProfileCarrierSelector_apply]
  by_cases hcoordinates : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (leftProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix G.edgeSet G.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos hcoordinates]
    have hselected :
        (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
          Matrix G.edgeSet G.edgeSet Real) edge other = 1 :=
      (leftProfileCarrierSelector_eq_one_iff_coordinates
        G H Ctxt d hbelow lambda edge other).2 hcoordinates
    have hp :
        (u, v) ∈ edgeEndpointPairs G edge other ∧ G.dist u v = d :=
      ⟨(mem_edgeEndpointPairs_iff G edge other u v).2 ⟨hu, hv⟩,
        hdist⟩
    have hsemantics :=
      (leftProfileCarrierSelector_eq_one_iff_farProfile
        G H Ctxt d hd hbelow lambda edge other (u, v) hp).mp hselected
    exact (hprofile hsemantics.2).elim
  · rw [if_neg hcoordinates]

/-- Right-root counterpart of
`leftProfileCarrierSelector_eq_zero_of_farProfile_ne`. -/
theorem rightProfileCarrierSelector_eq_zero_of_farProfile_ne
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt)
    (edge other : H.edgeSet) (u v : Y)
    (hu : u ∈ edge.1) (hv : v ∈ other.1)
    (hdist : H.dist u v = d)
    (hprofile : rightRootPairProfile G H Ctxt u v ≠ lambda) :
    (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
      Matrix H.edgeSet H.edgeSet Real) edge other = 0 := by
  rw [rightProfileCarrierSelector_apply]
  by_cases hcoordinates : ∀ k : Option (ConcreteRootAtomIndex G H Ctxt),
      (rightProfileCarrierCoordinate G H Ctxt d hbelow k :
        Matrix H.edgeSet H.edgeSet Real) edge other =
        profileCarrierTarget G H Ctxt lambda k
  · rw [if_pos hcoordinates]
    have hselected :
        (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
          Matrix H.edgeSet H.edgeSet Real) edge other = 1 :=
      (rightProfileCarrierSelector_eq_one_iff_coordinates
        G H Ctxt d hbelow lambda edge other).2 hcoordinates
    have hp :
        (u, v) ∈ edgeEndpointPairs H edge other ∧ H.dist u v = d :=
      ⟨(mem_edgeEndpointPairs_iff H edge other u v).2 ⟨hu, hv⟩,
        hdist⟩
    have hsemantics :=
      (rightProfileCarrierSelector_eq_one_iff_farProfile
        G H Ctxt d hd hbelow lambda edge other (u, v) hp).mp hselected
    exact (hprofile hsemantics.2).elim
  · rw [if_neg hcoordinates]

/-- The left carrier-count element is supported only at root distances at
most `d`. -/
theorem leftProfileCarrierCountElement_eq_zero_of_dist_gt
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : X)
    (hdist : d < G.dist u v) :
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda :
      Matrix X X Real) u v = 0 := by
  rw [leftProfileCarrierCountElement_apply]
  apply Finset.sum_eq_zero
  intro edge hedge
  apply Finset.sum_eq_zero
  intro other hother
  exact leftProfileCarrierSelector_eq_zero_of_dist_gt
    G H Ctxt d hd hbelow lambda edge other u v
      ((mem_incidentRootEdges_iff G u edge).mp hedge)
      ((mem_incidentRootEdges_iff G v other).mp hother) hdist

/-- The right carrier-count element is supported only at root distances at
most `d`. -/
theorem rightProfileCarrierCountElement_eq_zero_of_dist_gt
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : Y)
    (hdist : d < H.dist u v) :
    (rightProfileCarrierCountElement G H Ctxt d hbelow lambda :
      Matrix Y Y Real) u v = 0 := by
  rw [rightProfileCarrierCountElement_apply]
  apply Finset.sum_eq_zero
  intro edge hedge
  apply Finset.sum_eq_zero
  intro other hother
  exact rightProfileCarrierSelector_eq_zero_of_dist_gt
    G H Ctxt d hd hbelow lambda edge other u v
      ((mem_incidentRootEdges_iff H u edge).mp hedge)
      ((mem_incidentRootEdges_iff H v other).mp hother) hdist

/-- At distance `d`, the left count element vanishes outside its prescribed
profile cell. -/
theorem leftProfileCarrierCountElement_eq_zero_of_profile_ne
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : X)
    (hdist : G.dist u v = d)
    (hprofile : leftRootPairProfile G H Ctxt u v ≠ lambda) :
    (leftProfileCarrierCountElement G H Ctxt d hbelow lambda :
      Matrix X X Real) u v = 0 := by
  rw [leftProfileCarrierCountElement_apply]
  apply Finset.sum_eq_zero
  intro edge hedge
  apply Finset.sum_eq_zero
  intro other hother
  exact leftProfileCarrierSelector_eq_zero_of_farProfile_ne
    G H Ctxt d hd hbelow lambda edge other u v
      ((mem_incidentRootEdges_iff G u edge).mp hedge)
      ((mem_incidentRootEdges_iff G v other).mp hother) hdist hprofile

/-- At distance `d`, the right count element vanishes outside its prescribed
profile cell. -/
theorem rightProfileCarrierCountElement_eq_zero_of_profile_ne
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : Y)
    (hdist : H.dist u v = d)
    (hprofile : rightRootPairProfile G H Ctxt u v ≠ lambda) :
    (rightProfileCarrierCountElement G H Ctxt d hbelow lambda :
      Matrix Y Y Real) u v = 0 := by
  rw [rightProfileCarrierCountElement_apply]
  apply Finset.sum_eq_zero
  intro edge hedge
  apply Finset.sum_eq_zero
  intro other hother
  exact rightProfileCarrierSelector_eq_zero_of_farProfile_ne
    G H Ctxt d hd hbelow lambda edge other u v
      ((mem_incidentRootEdges_iff H u edge).mp hedge)
      ((mem_incidentRootEdges_iff H v other).mp hother) hdist hprofile

/-- A realized left distance-`d` pair of profile `lambda` receives a strictly
positive carrier count. -/
theorem leftProfileCarrierCountElement_pos_of_dist_and_profile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : X)
    (hdist : G.dist u v = d)
    (hprofile : leftRootPairProfile G H Ctxt u v = lambda) :
    0 <
      (leftProfileCarrierCountElement G H Ctxt d hbelow lambda :
        Matrix X X Real) u v := by
  obtain ⟨edge, other, hu, hv, hcarrier, _⟩ :=
    exists_leftDistanceCarrier_of_dist G H Ctxt d hd hbelow hdist
  have hp :
      (u, v) ∈ edgeEndpointPairs G edge other ∧ G.dist u v = d :=
    ⟨(mem_edgeEndpointPairs_iff G edge other u v).2 ⟨hu, hv⟩, hdist⟩
  have hselected :
      (leftProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1 :=
    (leftProfileCarrierSelector_eq_one_iff_farProfile
      G H Ctxt d hd hbelow lambda edge other (u, v) hp).2
        ⟨hcarrier, hprofile⟩
  rw [leftProfileCarrierCountElement_apply]
  apply Finset.sum_pos'
  · intro candidate _
    exact Finset.sum_nonneg fun candidate' _ =>
      leftProfileCarrierSelector_nonneg
        G H Ctxt d hbelow lambda candidate candidate'
  · refine ⟨edge, (mem_incidentRootEdges_iff G u edge).2 hu, ?_⟩
    apply Finset.sum_pos'
    · intro candidate _
      exact leftProfileCarrierSelector_nonneg
        G H Ctxt d hbelow lambda edge candidate
    · refine ⟨other, (mem_incidentRootEdges_iff G v other).2 hv, ?_⟩
      rw [hselected]
      norm_num

/-- A realized right distance-`d` pair of profile `lambda` likewise receives
a strictly positive carrier count. -/
theorem rightProfileCarrierCountElement_pos_of_dist_and_profile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : Y)
    (hdist : H.dist u v = d)
    (hprofile : rightRootPairProfile G H Ctxt u v = lambda) :
    0 <
      (rightProfileCarrierCountElement G H Ctxt d hbelow lambda :
        Matrix Y Y Real) u v := by
  obtain ⟨edge, other, hu, hv, hcarrier, _⟩ :=
    exists_rightDistanceCarrier_of_dist G H Ctxt d hd hbelow hdist
  have hp :
      (u, v) ∈ edgeEndpointPairs H edge other ∧ H.dist u v = d :=
    ⟨(mem_edgeEndpointPairs_iff H edge other u v).2 ⟨hu, hv⟩, hdist⟩
  have hselected :
      (rightProfileCarrierSelector G H Ctxt d hbelow lambda :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1 :=
    (rightProfileCarrierSelector_eq_one_iff_farProfile
      G H Ctxt d hd hbelow lambda edge other (u, v) hp).2
        ⟨hcarrier, hprofile⟩
  rw [rightProfileCarrierCountElement_apply]
  apply Finset.sum_pos'
  · intro candidate _
    exact Finset.sum_nonneg fun candidate' _ =>
      rightProfileCarrierSelector_nonneg
        G H Ctxt d hbelow lambda candidate candidate'
  · refine ⟨edge, (mem_incidentRootEdges_iff H u edge).2 hu, ?_⟩
    apply Finset.sum_pos'
    · intro candidate _
      exact rightProfileCarrierSelector_nonneg
        G H Ctxt d hbelow lambda edge candidate
    · refine ⟨other, (mem_incidentRootEdges_iff H v other).2 hv, ?_⟩
      rw [hselected]
      norm_num

/-- In particular, a realized left profile cell gives a nonzero count
element. -/
theorem leftProfileCarrierCountElement_ne_zero_of_dist_and_profile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : X)
    (hdist : G.dist u v = d)
    (hprofile : leftRootPairProfile G H Ctxt u v = lambda) :
    leftProfileCarrierCountElement G H Ctxt d hbelow lambda ≠ 0 := by
  intro hzero
  have hpos := leftProfileCarrierCountElement_pos_of_dist_and_profile
    G H Ctxt d hd hbelow lambda u v hdist hprofile
  rw [hzero] at hpos
  exact (lt_irrefl 0 hpos)

/-- Right-root nonzero counterpart. -/
theorem rightProfileCarrierCountElement_ne_zero_of_dist_and_profile
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (lambda : ConcreteRootProfile G H Ctxt) (u v : Y)
    (hdist : H.dist u v = d)
    (hprofile : rightRootPairProfile G H Ctxt u v = lambda) :
    rightProfileCarrierCountElement G H Ctxt d hbelow lambda ≠ 0 := by
  intro hzero
  have hpos := rightProfileCarrierCountElement_pos_of_dist_and_profile
    G H Ctxt d hd hbelow lambda u v hdist hprofile
  rw [hzero] at hpos
  exact (lt_irrefl 0 hpos)

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
