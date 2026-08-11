import ILGProof.BackwardTransfer.RootDistanceCarrier

/-!
# Residual profile readout on distance carriers

Previously transported profile cells let us remove every root-pair entry at
distance below `d` from each canonical root atom.  Unsigned incidence
compression of the residual then reads the unique far endpoint profile of a
selected carrier.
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

namespace RecoveredConcreteRootTransport

variable (Ctxt : ResidualContext G H)

/-- One canonical atom restricted entrywise to one exact left distance. -/
def leftAtomDistanceLayerMatrix
    (i : ConcreteRootAtomIndex G H Ctxt) (s : Nat) : Matrix X X Real :=
  fun u v => if G.dist u v = s then leftFiniteRootAtom G H Ctxt i u v else 0

/-- Matching right atom restricted to one exact distance. -/
def rightAtomDistanceLayerMatrix
    (i : ConcreteRootAtomIndex G H Ctxt) (s : Nat) : Matrix Y Y Real :=
  fun u v => if H.dist u v = s then rightFiniteRootAtom G H Ctxt i u v else 0

/-- Profile-value weighting of all complete left cells at one distance is
exactly the corresponding distance restriction of the atom. -/
theorem sum_weighted_leftRootProfileCells_common
    (i : ConcreteRootAtomIndex G H Ctxt) (s : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • leftRootProfileCellMatrix G H Ctxt s lambda) =
      leftAtomDistanceLayerMatrix G H Ctxt i s := by
  classical
  ext u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hs : G.dist u v = s
  · let lambda₀ := leftRootPairProfile G H Ctxt u v
    have hleft : lambda₀ ∈
        leftRootProfileValuesAtDistance G H Ctxt s :=
      (mem_leftRootProfileValuesAtDistance_iff G H Ctxt s lambda₀).2
        ⟨u, v, hs, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt s :=
      Finset.mem_union_left _ hleft
    rw [Finset.sum_eq_single lambda₀]
    · simp [leftRootProfileCellMatrix, leftAtomDistanceLayerMatrix, hs,
        lambda₀, leftRootPairProfile]
    · intro lambda hlambda hne
      rw [leftRootProfileCellMatrix_apply, if_neg, mul_zero]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [leftAtomDistanceLayerMatrix, hs]
    · intro lambda hlambda
      simp [leftRootProfileCellMatrix, hs]

/-- Right analogue of exact-layer profile-value weighting. -/
theorem sum_weighted_rightRootProfileCells_common
    (i : ConcreteRootAtomIndex G H Ctxt) (s : Nat) :
    (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • rightRootProfileCellMatrix G H Ctxt s lambda) =
      rightAtomDistanceLayerMatrix G H Ctxt i s := by
  classical
  ext u v
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hs : H.dist u v = s
  · let lambda₀ := rightRootPairProfile G H Ctxt u v
    have hright : lambda₀ ∈
        rightRootProfileValuesAtDistance G H Ctxt s :=
      (mem_rightRootProfileValuesAtDistance_iff G H Ctxt s lambda₀).2
        ⟨u, v, hs, rfl⟩
    have hmem : lambda₀ ∈
        commonRootProfileValuesAtDistance G H Ctxt s :=
      Finset.mem_union_right _ hright
    rw [Finset.sum_eq_single lambda₀]
    · simp [rightRootProfileCellMatrix, rightAtomDistanceLayerMatrix, hs,
        lambda₀, rightRootPairProfile]
    · intro lambda hlambda hne
      rw [rightRootProfileCellMatrix_apply, if_neg, mul_zero]
      intro hcell
      exact hne hcell.2.symm
    · intro hnot
      exact (hnot hmem).elim
  · rw [Finset.sum_eq_zero]
    · simp [rightAtomDistanceLayerMatrix, hs]
    · intro lambda hlambda
      simp [rightRootProfileCellMatrix, hs]

/-- Bundled left exact-distance atom restriction supplied by the induction
hypothesis; it is zero outside the known range. -/
def transportedAtomDistanceLayerElementBelow
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) (s : Nat) :
    LeftRootAlgebra G H Ctxt :=
  if hs : s < d then
    ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
      (lambda i) •
        transportedProfileCellElement G H Ctxt (hbelow s hs lambda)
  else 0

theorem transportedAtomDistanceLayerElementBelow_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) {s : Nat} (hs : s < d) :
    (transportedAtomDistanceLayerElementBelow G H Ctxt d hbelow i s :
        Matrix X X Real) = leftAtomDistanceLayerMatrix G H Ctxt i s := by
  rw [transportedAtomDistanceLayerElementBelow, dif_pos hs]
  calc
    (↑(∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) •
          transportedProfileCellElement G H Ctxt (hbelow s hs lambda)) :
        Matrix X X Real) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) •
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda) : Matrix X X Real) := by simp
    _ = ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • leftRootProfileCellMatrix G H Ctxt s lambda := by
      apply Finset.sum_congr rfl
      intro lambda _
      rw [transportedProfileCellElement_coe]
    _ = leftAtomDistanceLayerMatrix G H Ctxt i s :=
      sum_weighted_leftRootProfileCells_common G H Ctxt i s

theorem Omega_transportedAtomDistanceLayerElementBelow_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) {s : Nat} (hs : s < d) :
    (Omega G H Ctxt
        (transportedAtomDistanceLayerElementBelow G H Ctxt d hbelow i s) :
      Matrix Y Y Real) = rightAtomDistanceLayerMatrix G H Ctxt i s := by
  rw [transportedAtomDistanceLayerElementBelow, dif_pos hs]
  rw [show Omega G H Ctxt
      (∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) •
          transportedProfileCellElement G H Ctxt (hbelow s hs lambda)) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda)) by simp]
  calc
    (↑(∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • Omega G H Ctxt
          (transportedProfileCellElement G H Ctxt
            (hbelow s hs lambda))) : Matrix Y Y Real) =
      ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) •
          (Omega G H Ctxt
            (transportedProfileCellElement G H Ctxt
              (hbelow s hs lambda)) : Matrix Y Y Real) := by simp
    _ = ∑ lambda ∈ commonRootProfileValuesAtDistance G H Ctxt s,
        (lambda i) • rightRootProfileCellMatrix G H Ctxt s lambda := by
      apply Finset.sum_congr rfl
      intro lambda _
      rw [Omega_transportedProfileCellElement_coe]
    _ = rightAtomDistanceLayerMatrix G H Ctxt i s :=
      sum_weighted_rightRootProfileCells_common G H Ctxt i s

/-- Sum of one atom over every already known distance layer. -/
def transportedLowerAtomElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  ∑ s ∈ Finset.range d,
    transportedAtomDistanceLayerElementBelow G H Ctxt d hbelow i s

theorem transportedLowerAtomElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (transportedLowerAtomElement G H Ctxt d hbelow i :
        Matrix X X Real) =
      ∑ s ∈ Finset.range d, leftAtomDistanceLayerMatrix G H Ctxt i s := by
  calc
    (transportedLowerAtomElement G H Ctxt d hbelow i :
        Matrix X X Real) =
      ∑ s ∈ Finset.range d,
        (transportedAtomDistanceLayerElementBelow
          G H Ctxt d hbelow i s : Matrix X X Real) := by
      simp [transportedLowerAtomElement]
    _ = ∑ s ∈ Finset.range d,
        leftAtomDistanceLayerMatrix G H Ctxt i s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [transportedAtomDistanceLayerElementBelow_coe
        G H Ctxt d hbelow i (Finset.mem_range.mp hs)]

theorem Omega_transportedLowerAtomElement_coe
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (Omega G H Ctxt (transportedLowerAtomElement G H Ctxt d hbelow i) :
        Matrix Y Y Real) =
      ∑ s ∈ Finset.range d, rightAtomDistanceLayerMatrix G H Ctxt i s := by
  rw [show Omega G H Ctxt
      (transportedLowerAtomElement G H Ctxt d hbelow i) =
      ∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedAtomDistanceLayerElementBelow
            G H Ctxt d hbelow i s) by
    simp [transportedLowerAtomElement]]
  calc
    (↑(∑ s ∈ Finset.range d,
        Omega G H Ctxt
          (transportedAtomDistanceLayerElementBelow
            G H Ctxt d hbelow i s)) : Matrix Y Y Real) =
      ∑ s ∈ Finset.range d,
        (Omega G H Ctxt
          (transportedAtomDistanceLayerElementBelow
            G H Ctxt d hbelow i s) : Matrix Y Y Real) := by simp
    _ = ∑ s ∈ Finset.range d,
        rightAtomDistanceLayerMatrix G H Ctxt i s := by
      apply Finset.sum_congr rfl
      intro s hs
      rw [Omega_transportedAtomDistanceLayerElementBelow_coe
        G H Ctxt d hbelow i (Finset.mem_range.mp hs)]

theorem sum_leftAtomDistanceLayerMatrix_apply
    (d : Nat) (i : ConcreteRootAtomIndex G H Ctxt) (u v : X) :
    (∑ s ∈ Finset.range d,
        leftAtomDistanceLayerMatrix G H Ctxt i s) u v =
      if G.dist u v < d then leftFiniteRootAtom G H Ctxt i u v else 0 := by
  simp only [Matrix.sum_apply]
  by_cases hdist : G.dist u v < d
  · rw [Finset.sum_eq_single (G.dist u v)]
    · rw [leftAtomDistanceLayerMatrix, if_pos rfl, if_pos hdist]
    · intro s hs hne
      rw [leftAtomDistanceLayerMatrix, if_neg]
      exact Ne.symm hne
    · intro hnot
      exact (hnot (Finset.mem_range.mpr hdist)).elim
  · rw [Finset.sum_eq_zero]
    · rw [if_neg hdist]
    · intro s hs
      rw [leftAtomDistanceLayerMatrix, if_neg]
      intro heq
      apply hdist
      rw [heq]
      exact Finset.mem_range.mp hs

theorem sum_rightAtomDistanceLayerMatrix_apply
    (d : Nat) (i : ConcreteRootAtomIndex G H Ctxt) (u v : Y) :
    (∑ s ∈ Finset.range d,
        rightAtomDistanceLayerMatrix G H Ctxt i s) u v =
      if H.dist u v < d then rightFiniteRootAtom G H Ctxt i u v else 0 := by
  simp only [Matrix.sum_apply]
  by_cases hdist : H.dist u v < d
  · rw [Finset.sum_eq_single (H.dist u v)]
    · rw [rightAtomDistanceLayerMatrix, if_pos rfl, if_pos hdist]
    · intro s hs hne
      rw [rightAtomDistanceLayerMatrix, if_neg]
      exact Ne.symm hne
    · intro hnot
      exact (hnot (Finset.mem_range.mpr hdist)).elim
  · rw [Finset.sum_eq_zero]
    · rw [if_neg hdist]
    · intro s hs
      rw [rightAtomDistanceLayerMatrix, if_neg]
      intro heq
      apply hdist
      rw [heq]
      exact Finset.mem_range.mp hs

/-- The canonical atom with every entry below distance `d` removed. -/
def transportedResidualAtomElement
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) : LeftRootAlgebra G H Ctxt :=
  leftFiniteRootAtomElement G H Ctxt i -
    transportedLowerAtomElement G H Ctxt d hbelow i

/-- Raw left residual: retain an atom entry exactly at distances at least
`d`. -/
theorem transportedResidualAtomElement_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) (u v : X) :
    (transportedResidualAtomElement G H Ctxt d hbelow i :
        Matrix X X Real) u v =
      if d ≤ G.dist u v then leftFiniteRootAtom G H Ctxt i u v else 0 := by
  rw [show (transportedResidualAtomElement G H Ctxt d hbelow i :
      Matrix X X Real) u v =
      leftFiniteRootAtom G H Ctxt i u v -
        (transportedLowerAtomElement G H Ctxt d hbelow i :
          Matrix X X Real) u v by rfl]
  rw [transportedLowerAtomElement_coe,
    sum_leftAtomDistanceLayerMatrix_apply]
  by_cases hdist : G.dist u v < d
  · rw [if_pos hdist, if_neg (by omega)]
    ring
  · rw [if_neg hdist, if_pos (by omega)]
    ring

/-- Raw right residual after applying `Omega`. -/
theorem Omega_transportedResidualAtomElement_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) (u v : Y) :
    (Omega G H Ctxt
        (transportedResidualAtomElement G H Ctxt d hbelow i) :
      Matrix Y Y Real) u v =
      if d ≤ H.dist u v then rightFiniteRootAtom G H Ctxt i u v else 0 := by
  rw [show Omega G H Ctxt
      (transportedResidualAtomElement G H Ctxt d hbelow i) =
      rightFiniteRootAtomElement G H Ctxt i -
        Omega G H Ctxt
          (transportedLowerAtomElement G H Ctxt d hbelow i) by
    simp [transportedResidualAtomElement, Omega_leftFiniteRootAtomElement]]
  rw [show ((rightFiniteRootAtomElement G H Ctxt i -
      Omega G H Ctxt
        (transportedLowerAtomElement G H Ctxt d hbelow i) :
      RightRootAlgebra G H Ctxt) : Matrix Y Y Real) u v =
      rightFiniteRootAtom G H Ctxt i u v -
        (Omega G H Ctxt
          (transportedLowerAtomElement G H Ctxt d hbelow i) :
            Matrix Y Y Real) u v by rfl]
  rw [Omega_transportedLowerAtomElement_coe,
    sum_rightAtomDistanceLayerMatrix_apply]
  by_cases hdist : H.dist u v < d
  · rw [if_pos hdist, if_neg (by omega)]
    ring
  · rw [if_neg hdist, if_pos (by omega)]
    ring

/-- Line compression that reads the residual left atom over endpoint pairs. -/
def leftResidualAtomCompression
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (leftFrame G H Ctxt).lineAlgebra :=
  leftCompression G H Ctxt none none
    (transportedResidualAtomElement G H Ctxt d hbelow i)

/-- Matching transported right residual compression. -/
def rightResidualAtomCompression
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    (rightFrame G H Ctxt).lineAlgebra :=
  rightCompression G H Ctxt none none
    (Omega G H Ctxt
      (transportedResidualAtomElement G H Ctxt d hbelow i))

theorem lineEquiv_leftResidualAtomCompression
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) :
    lineEquiv G H Ctxt (leftResidualAtomCompression G H Ctxt d hbelow i) =
      rightResidualAtomCompression G H Ctxt d hbelow i := by
  exact lineEquiv_leftCompression G H Ctxt none none
    (transportedResidualAtomElement G H Ctxt d hbelow i)

theorem leftResidualAtomCompression_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) (edge other : G.edgeSet) :
    (leftResidualAtomCompression G H Ctxt d hbelow i :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      ∑ p ∈ edgeEndpointPairs G edge other,
        if d ≤ G.dist p.1 p.2
        then leftFiniteRootAtom G H Ctxt i p.1 p.2 else 0 := by
  change (Matrix.transpose (unsignedIncidenceMatrix G) *
      (transportedResidualAtomElement G H Ctxt d hbelow i :
        Matrix X X Real) * unsignedIncidenceMatrix G) edge other = _
  rw [unsignedIncidence_compression_apply]
  apply Finset.sum_congr rfl
  intro p hp
  rw [transportedResidualAtomElement_apply]

theorem rightResidualAtomCompression_apply
    (d : Nat) (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt) (edge other : H.edgeSet) :
    (rightResidualAtomCompression G H Ctxt d hbelow i :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      ∑ p ∈ edgeEndpointPairs H edge other,
        if d ≤ H.dist p.1 p.2
        then rightFiniteRootAtom G H Ctxt i p.1 p.2 else 0 := by
  change (Matrix.transpose (unsignedIncidenceMatrix H) *
      (Omega G H Ctxt
        (transportedResidualAtomElement G H Ctxt d hbelow i) :
          Matrix Y Y Real) * unsignedIncidenceMatrix H) edge other = _
  rw [unsignedIncidence_compression_apply]
  apply Finset.sum_congr rfl
  intro p hp
  rw [Omega_transportedResidualAtomElement_apply]

/-- On a selected left carrier, residual compression reads the chosen far
endpoint's canonical atom coordinate. -/
theorem leftResidualAtomCompression_eq_far
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt)
    (edge other : G.edgeSet) (p : X × X)
    (hselected :
      (leftDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix G.edgeSet G.edgeSet Real) edge other = 1)
    (hp : p ∈ edgeEndpointPairs G edge other ∧ G.dist p.1 p.2 = d) :
    (leftResidualAtomCompression G H Ctxt d hbelow i :
        Matrix G.edgeSet G.edgeSet Real) edge other =
      leftFiniteRootAtom G H Ctxt i p.1 p.2 := by
  classical
  have hcounts := (leftDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).mp hselected
  have hcard :
      ((edgeEndpointPairs G edge other).filter fun q =>
        d ≤ G.dist q.1 q.2).card = 1 := by
    exact hcounts.2
  obtain ⟨q, hfilter⟩ := Finset.card_eq_one.mp hcard
  have hpFilter :
      p ∈ (edgeEndpointPairs G edge other).filter fun q =>
        d ≤ G.dist q.1 q.2 :=
    Finset.mem_filter.mpr ⟨hp.1, hp.2.ge⟩
  have hpq : p = q := by
    rw [hfilter, Finset.mem_singleton] at hpFilter
    exact hpFilter
  subst q
  rw [leftResidualAtomCompression_apply]
  calc
    (∑ q ∈ edgeEndpointPairs G edge other,
        if d ≤ G.dist q.1 q.2
        then leftFiniteRootAtom G H Ctxt i q.1 q.2 else 0) =
      ∑ q ∈ (edgeEndpointPairs G edge other).filter
          (fun q => d ≤ G.dist q.1 q.2),
        leftFiniteRootAtom G H Ctxt i q.1 q.2 := by
      symm
      rw [Finset.sum_filter]
    _ = leftFiniteRootAtom G H Ctxt i p.1 p.2 := by
      rw [hfilter]
      simp

/-- Right analogue of residual far-profile readout. -/
theorem rightResidualAtomCompression_eq_far
    (d : Nat) (hd : 2 ≤ d)
    (hbelow : RootProfileCellsTransportedBelow G H Ctxt d)
    (i : ConcreteRootAtomIndex G H Ctxt)
    (edge other : H.edgeSet) (p : Y × Y)
    (hselected :
      (rightDistanceCarrierSelector G H Ctxt d hbelow :
        Matrix H.edgeSet H.edgeSet Real) edge other = 1)
    (hp : p ∈ edgeEndpointPairs H edge other ∧ H.dist p.1 p.2 = d) :
    (rightResidualAtomCompression G H Ctxt d hbelow i :
        Matrix H.edgeSet H.edgeSet Real) edge other =
      rightFiniteRootAtom G H Ctxt i p.1 p.2 := by
  classical
  have hcounts := (rightDistanceCarrierSelector_eq_one_iff
    G H Ctxt d hd hbelow edge other).mp hselected
  have hcard :
      ((edgeEndpointPairs H edge other).filter fun q =>
        d ≤ H.dist q.1 q.2).card = 1 := by
    exact hcounts.2
  obtain ⟨q, hfilter⟩ := Finset.card_eq_one.mp hcard
  have hpFilter :
      p ∈ (edgeEndpointPairs H edge other).filter fun q =>
        d ≤ H.dist q.1 q.2 :=
    Finset.mem_filter.mpr ⟨hp.1, hp.2.ge⟩
  have hpq : p = q := by
    rw [hfilter, Finset.mem_singleton] at hpFilter
    exact hpFilter
  subst q
  rw [rightResidualAtomCompression_apply]
  calc
    (∑ q ∈ edgeEndpointPairs H edge other,
        if d ≤ H.dist q.1 q.2
        then rightFiniteRootAtom G H Ctxt i q.1 q.2 else 0) =
      ∑ q ∈ (edgeEndpointPairs H edge other).filter
          (fun q => d ≤ H.dist q.1 q.2),
        rightFiniteRootAtom G H Ctxt i q.1 q.2 := by
      symm
      rw [Finset.sum_filter]
    _ = rightFiniteRootAtom G H Ctxt i p.1 p.2 := by
      rw [hfilter]
      simp

end RecoveredConcreteRootTransport
end ILGProof.BackwardTransfer
