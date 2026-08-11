import ILGProof.BackwardTransfer.ProfileClassGeometry
import ILGProof.BackwardTransfer.RecoveredStarProfiles
import ILGProof.BackwardTransfer.TransportedProfiles

/-!
# Transport of root star-profile classes

This file formalizes the final incidence-counting paragraph of Appendix
the closed-wedge recovery stage.  Star profiles on `H` are always pulled
back to the diagonal
fiber coordinates of `L(G)`.  Thus the two profile classes below have the
same profile type, and their cardinalities can be compared directly.

The proof has two independent ingredients.

* Endpoint-profile transport shows that the same normalized profiles are
  realized on the two roots.
* For a realized profile, choose a positive incident fiber coordinate.  If
  that fiber joins two distinct profile classes, each fiber edge contributes
  one incidence to the chosen class.  If it is internal to the class, each
  fiber edge contributes two.  Corresponding fiber sizes agree, so
  cancellation at the positive coordinate gives equality of class sizes.

No subtraction of profile coordinates and no conclusion from the unfinished
central-profile contradiction is used here.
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

/-! ## Normalized right profile classes and incidences -/

/-- The vertices of `H` having one prescribed star profile after the
diagonal-fiber coordinates of `L(H)` are pulled back to those of `L(G)`. -/
def normalizedStarProfileClassH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) : Finset Y :=
  Finset.univ.filter fun y =>
    normalizedStarProfileH G H hLine y = profile

@[simp]
theorem mem_normalizedStarProfileClassH_iff
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H)) (y : Y) :
    y ∈ normalizedStarProfileClassH G H hLine profile ↔
      normalizedStarProfileH G H hLine y = profile := by
  simp [normalizedStarProfileClassH]

/-- The normalized `H`-profile-class/fiber incidence count, counted from
the root-vertex side. -/
def normalizedStarProfileClassFiberIncidenceCountH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H))
    (alpha : FiberColor (LinePartitionG G H)) : Nat :=
  ∑ y ∈ normalizedStarProfileClassH G H hLine profile,
    normalizedStarProfileH G H hLine y alpha

/-- The number of endpoints of an `H` edge in one normalized star-profile
class. -/
def normalizedEdgeStarProfileMultiplicityH
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H))
    (edge : H.edgeSet) : Nat :=
  ((normalizedStarProfileClassH G H hLine profile).filter fun y =>
    y ∈ edge.1).card

/-- Counting normalized incidences from the profile-class side gives class
size times the fixed normalized coordinate. -/
theorem normalizedStarProfileClassFiberIncidenceCountH_eq_card_mul_coordinate
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H))
    (alpha : FiberColor (LinePartitionG G H)) :
    normalizedStarProfileClassFiberIncidenceCountH G H hLine profile alpha =
      (normalizedStarProfileClassH G H hLine profile).card * profile alpha := by
  apply Finset.sum_const_nat
  intro y hy
  exact congrFun
    ((mem_normalizedStarProfileClassH_iff G H hLine profile y).mp hy) alpha

/-- The same normalized incidence count, counted from the transported
diagonal edge fiber. -/
theorem normalizedStarProfileClassFiberIncidenceCountH_eq_sum_edgeMultiplicities
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    (profile : StarProfile G (LinePartitionG G H))
    (alpha : FiberColor (LinePartitionG G H)) :
    normalizedStarProfileClassFiberIncidenceCountH G H hLine profile alpha =
      ∑ edge ∈ edgeFiber H (LinePartitionH G H)
          ((lineBasisBridge G H hLine).fiberColorEquiv alpha),
        normalizedEdgeStarProfileMultiplicityH G H hLine profile edge := by
  classical
  unfold normalizedStarProfileClassFiberIncidenceCountH
    normalizedEdgeStarProfileMultiplicityH normalizedStarProfileH starProfile
  simp only [Finset.card_eq_sum_ones, Finset.sum_filter]
  rw [Finset.sum_comm]

/-- An `H` edge whose normalized unordered endpoint profile pair is
`{profile,other}`, with distinct entries, has exactly one endpoint in the
normalized `profile` class. -/
theorem normalizedEdgeStarProfileMultiplicityH_eq_one_of_endpoint_pair
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {profile other : StarProfile G (LinePartitionG G H)}
    (hne : profile ≠ other) {edge : H.edgeSet}
    (hpair : transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H hLine) edge = s(profile, other)) :
    normalizedEdgeStarProfileMultiplicityH G H hLine profile edge = 1 := by
  obtain ⟨x, y, hvalue⟩ : ∃ x y : Y, edge.1 = s(x, y) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have hxy : H.Adj x y := by
    rw [← H.mem_edgeSet, ← hvalue]
    exact edge.2
  have hedge : edge = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  have hpair' :
      s(normalizedStarProfileH G H hLine x,
          normalizedStarProfileH G H hLine y) = s(profile, other) := by
    rw [hedge] at hpair
    change s(normalizedStarProfileH G H hLine x,
      normalizedStarProfileH G H hLine y) = s(profile, other) at hpair
    exact hpair
  rw [hedge]
  rcases Sym2.eq_iff.mp hpair' with hp | hp
  · apply Finset.card_eq_one.mpr
    refine ⟨x, ?_⟩
    ext z
    simp only [normalizedStarProfileClassH, Finset.mem_filter, Finset.mem_univ,
      true_and, Sym2.mem_iff, Finset.mem_singleton]
    constructor
    · rintro ⟨hz, rfl | rfl⟩
      · rfl
      · exact (hne (hz.symm.trans hp.2)).elim
    · rintro rfl
      exact ⟨hp.1, Or.inl rfl⟩
  · apply Finset.card_eq_one.mpr
    refine ⟨y, ?_⟩
    ext z
    simp only [normalizedStarProfileClassH, Finset.mem_filter, Finset.mem_univ,
      true_and, Sym2.mem_iff, Finset.mem_singleton]
    constructor
    · rintro ⟨hz, rfl | rfl⟩
      · exact (hne (hz.symm.trans hp.1)).elim
      · rfl
    · rintro rfl
      exact ⟨hp.2, Or.inr rfl⟩

/-- An `H` edge whose two normalized endpoint profiles are both `profile`
contributes two incidences to the normalized profile class. -/
theorem normalizedEdgeStarProfileMultiplicityH_eq_two_of_endpoint_pair
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {profile : StarProfile G (LinePartitionG G H)} {edge : H.edgeSet}
    (hpair : transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H hLine) edge = s(profile, profile)) :
    normalizedEdgeStarProfileMultiplicityH G H hLine profile edge = 2 := by
  obtain ⟨x, y, hvalue⟩ : ∃ x y : Y, edge.1 = s(x, y) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have hxy : H.Adj x y := by
    rw [← H.mem_edgeSet, ← hvalue]
    exact edge.2
  have hedge : edge = (⟨s(x, y), hxy⟩ : H.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  have hpair' :
      s(normalizedStarProfileH G H hLine x,
          normalizedStarProfileH G H hLine y) = s(profile, profile) := by
    rw [hedge] at hpair
    change s(normalizedStarProfileH G H hLine x,
      normalizedStarProfileH G H hLine y) = s(profile, profile) at hpair
    exact hpair
  rw [hedge]
  rcases Sym2.eq_iff.mp hpair' with hp | hp
  · have hfilter :
        ((normalizedStarProfileClassH G H hLine profile).filter fun z =>
          z ∈ s(x, y)) = {x, y} := by
      ext z
      simp only [normalizedStarProfileClassH, Finset.mem_filter,
        Finset.mem_univ, true_and, Sym2.mem_iff, Finset.mem_insert,
        Finset.mem_singleton]
      constructor
      · exact fun h => h.2
      · rintro (rfl | rfl)
        · exact ⟨hp.1, Or.inl rfl⟩
        · exact ⟨hp.2, Or.inr rfl⟩
    rw [normalizedEdgeStarProfileMultiplicityH, hfilter]
    simp [hxy.ne]
  · have hfilter :
        ((normalizedStarProfileClassH G H hLine profile).filter fun z =>
          z ∈ s(x, y)) = {x, y} := by
      ext z
      simp only [normalizedStarProfileClassH, Finset.mem_filter,
        Finset.mem_univ, true_and, Sym2.mem_iff, Finset.mem_insert,
        Finset.mem_singleton]
      constructor
      · exact fun h => h.2
      · rintro (rfl | rfl)
        · exact ⟨hp.1, Or.inl rfl⟩
        · exact ⟨hp.2, Or.inr rfl⟩
    rw [normalizedEdgeStarProfileMultiplicityH, hfilter]
    simp [hxy.ne]

/-- Normalized class-size identity for a transported fiber joining two
distinct profile classes. -/
theorem normalizedStarProfileClassH_card_mul_coordinate_eq_edgeFiber_card_of_cross
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {profile other : StarProfile G (LinePartitionG G H)}
    (hne : profile ≠ other)
    {alpha : FiberColor (LinePartitionG G H)}
    (hpair : ∀ {edge : H.edgeSet},
      edge ∈ edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha) →
      transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H hLine) edge = s(profile, other)) :
    (normalizedStarProfileClassH G H hLine profile).card * profile alpha =
      (edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha)).card := by
  rw [← normalizedStarProfileClassFiberIncidenceCountH_eq_card_mul_coordinate
      G H hLine,
    normalizedStarProfileClassFiberIncidenceCountH_eq_sum_edgeMultiplicities
      G H hLine]
  apply (Finset.sum_const_nat fun edge hedge =>
    normalizedEdgeStarProfileMultiplicityH_eq_one_of_endpoint_pair
      G H hLine hne (hpair hedge)).trans
  simp

/-- Normalized class-size identity for a transported fiber internal to one
profile class. -/
theorem normalizedStarProfileClassH_card_mul_coordinate_eq_two_mul_edgeFiber_card_of_internal
    (hLine : ExactGraphPairRefinementEquivalent G.lineGraph H.lineGraph)
    {profile : StarProfile G (LinePartitionG G H)}
    {alpha : FiberColor (LinePartitionG G H)}
    (hpair : ∀ {edge : H.edgeSet},
      edge ∈ edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha) →
      transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H hLine) edge = s(profile, profile)) :
    (normalizedStarProfileClassH G H hLine profile).card * profile alpha =
      2 * (edgeFiber H (LinePartitionH G H)
        ((lineBasisBridge G H hLine).fiberColorEquiv alpha)).card := by
  rw [← normalizedStarProfileClassFiberIncidenceCountH_eq_card_mul_coordinate
      G H hLine,
    normalizedStarProfileClassFiberIncidenceCountH_eq_sum_edgeMultiplicities
      G H hLine]
  rw [Finset.sum_const_nat fun edge hedge =>
    normalizedEdgeStarProfileMultiplicityH_eq_two_of_endpoint_pair
      G H hLine (hpair hedge)]
  omega

/-! ## Realized profiles transport in both directions -/

/-- Every star profile realized by a vertex of `G` is realized, in normalized
coordinates, by a vertex of `H`. -/
theorem ResidualContext.exists_normalizedStarProfileH_eq_starProfileG
    (Ctxt : ResidualContext G H) (u : X) :
    ∃ y : Y, normalizedStarProfileH G H Ctxt.lineEquivalent y =
      starProfile G (LinePartitionG G H) u := by
  obtain ⟨edgeG, hu⟩ := Ctxt.exists_incident_edge_G u
  obtain ⟨x, y, hxy, hcolor⟩ :=
    Ctxt.exists_right_edge_in_transported_fiber G H edgeG
  let edgeH : H.edgeSet := ⟨s(x, y), hxy⟩
  have hpair := (Ctxt.recoveredEndpointStarProfiles G H).transport
    (edge := edgeG) (other := edgeH) hcolor
  have hmem : starProfile G (LinePartitionG G H) u ∈
      transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent) edgeH := by
    rw [← hpair]
    exact starProfile_mem_endpointStarProfiles
      G (LinePartitionG G H) edgeG hu
  change starProfile G (LinePartitionG G H) u ∈
    edgeH.1.map (normalizedStarProfileH G H Ctxt.lineEquivalent) at hmem
  obtain ⟨z, _, hz⟩ := Sym2.mem_map.mp hmem
  exact ⟨z, hz⟩

/-- Conversely, every normalized star profile realized by a vertex of `H`
is realized by a vertex of `G`. -/
theorem ResidualContext.exists_starProfileG_eq_normalizedStarProfileH
    (Ctxt : ResidualContext G H) (y : Y) :
    ∃ u : X, starProfile G (LinePartitionG G H) u =
      normalizedStarProfileH G H Ctxt.lineEquivalent y := by
  obtain ⟨edgeH, hy⟩ := Ctxt.exists_incident_edge_H y
  obtain ⟨u, v, huv, hcolor⟩ :=
    Ctxt.exists_left_edge_in_preimage_fiber G H edgeH
  let edgeG : G.edgeSet := ⟨s(u, v), huv⟩
  have hpair := (Ctxt.recoveredEndpointStarProfiles G H).transport
    (edge := edgeG) (other := edgeH) hcolor
  have hmem : normalizedStarProfileH G H Ctxt.lineEquivalent y ∈
      transportedEndpointStarProfilesQ G H
        (LinePartitionG G H) (LinePartitionH G H)
        (lineBasisBridge G H Ctxt.lineEquivalent) edgeH := by
    change normalizedStarProfileH G H Ctxt.lineEquivalent y ∈
      edgeH.1.map (normalizedStarProfileH G H Ctxt.lineEquivalent)
    exact Sym2.mem_map.mpr ⟨y, hy, rfl⟩
  rw [← hpair] at hmem
  unfold endpointStarProfiles at hmem
  obtain ⟨z, _, hz⟩ := Sym2.mem_map.mp hmem
  exact ⟨z, hz⟩

/-! ## Equality of corresponding profile-class sizes -/

/-- Class sizes agree for every profile realized on `G`.  The proof handles
the cross-class and internal-fiber alternatives separately and cancels only
at the positive coordinate furnished by an incident edge. -/
private theorem
    ResidualContext.starProfileClass_card_eq_normalizedStarProfileClassH_card_of_realized
    (Ctxt : ResidualContext G H)
    (profile : StarProfile G (LinePartitionG G H))
    (hrealized : ∃ u : X,
      starProfile G (LinePartitionG G H) u = profile) :
    (starProfileClass G (LinePartitionG G H) profile).card =
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card := by
  let PG := LinePartitionG G H
  let QH := LinePartitionH G H
  let B := lineBasisBridge G H Ctxt.lineEquivalent
  let S := Ctxt.recoveredEndpointStarProfiles G H
  obtain ⟨u, hu⟩ := hrealized
  obtain ⟨v, huv⟩ := Ctxt.exists_adj_G u
  let edgeG : G.edgeSet := ⟨s(u, v), huv⟩
  let otherProfile : StarProfile G PG := starProfile G PG v
  let alpha : FiberColor PG :=
    PG.diagonalFiberColor B.equalityCompatibleP edgeG
  obtain ⟨x, y, hxy, hcolor⟩ :=
    Ctxt.exists_right_edge_in_transported_fiber G H edgeG
  let edgeH : H.edgeSet := ⟨s(x, y), hxy⟩
  have hedgeGFiber : edgeG ∈ edgeFiber G PG alpha := by
    apply (mem_edgeFiber_iff_diagonalFiberColor
      G PG B.equalityCompatibleP alpha edgeG).mpr
    rfl
  have hedgeHFiber : edgeH ∈ edgeFiber H QH (B.fiberColorEquiv alpha) := by
    apply (mem_edgeFiber_iff H QH (B.fiberColorEquiv alpha) edgeH).mpr
    change QH.vertexColor edgeH =
      lineColorEquiv G H Ctxt.lineEquivalent alpha.1
    rw [← hcolor]
    rfl
  have hpairG : endpointStarProfiles G PG edgeG =
      s(profile, otherProfile) := by
    rw [endpointStarProfiles_mk G PG huv, hu]
  have hpairTransport : endpointStarProfiles G PG edgeG =
      transportedEndpointStarProfilesQ G H PG QH B edgeH :=
    S.transport hcolor
  have hpairH : transportedEndpointStarProfilesQ G H PG QH B edgeH =
      s(profile, otherProfile) :=
    hpairTransport.symm.trans hpairG
  have hpositive : 0 < profile alpha := by
    have hcard : 0 < starProfile G PG u alpha := by
      rw [starProfile_coordinate_eq_incidentFiber_card]
      exact Finset.card_pos.mpr
        ⟨edgeG, Finset.mem_filter.mpr
          ⟨hedgeGFiber, Sym2.mem_mk_left u v⟩⟩
    rw [hu] at hcard
    exact hcard
  have hleftPair : ∀ {edge : G.edgeSet},
      edge ∈ edgeFiber G PG alpha →
      endpointStarProfiles G PG edge = s(profile, otherProfile) := by
    intro edge hedge
    have hedgeColor := (mem_edgeFiber_iff G PG alpha edge).mp hedge
    have hedgeGColor :=
      (mem_edgeFiber_iff G PG alpha edgeG).mp hedgeGFiber
    exact (S.left_const (hedgeColor.trans hedgeGColor.symm)).trans hpairG
  have hrightPair : ∀ {edge : H.edgeSet},
      edge ∈ edgeFiber H QH (B.fiberColorEquiv alpha) →
      transportedEndpointStarProfilesQ G H PG QH B edge =
        s(profile, otherProfile) := by
    intro edge hedge
    have hedgeColor :=
      (mem_edgeFiber_iff H QH (B.fiberColorEquiv alpha) edge).mp hedge
    have hedgeHColor :=
      (mem_edgeFiber_iff H QH (B.fiberColorEquiv alpha) edgeH).mp
        hedgeHFiber
    have htransportColor : lineColorEquiv G H Ctxt.lineEquivalent
        (PG.vertexColor edgeG) = QH.vertexColor edge := by
      exact hcolor.trans (hedgeHColor.trans hedgeColor.symm)
    exact (S.transport htransportColor).symm.trans hpairG
  have hfiberCard :
      (edgeFiber H QH (B.fiberColorEquiv alpha)).card =
        (edgeFiber G PG alpha).card :=
    edgeFiber_card_transport G H Ctxt.lineEquivalent alpha
  by_cases hsame : profile = otherProfile
  · have hleftInternal : ∀ {edge : G.edgeSet},
        edge ∈ edgeFiber G PG alpha →
        endpointStarProfiles G PG edge = s(profile, profile) := by
      intro edge hedge
      simpa only [← hsame] using hleftPair hedge
    have hrightInternal : ∀ {edge : H.edgeSet},
        edge ∈ edgeFiber H QH (B.fiberColorEquiv alpha) →
        transportedEndpointStarProfilesQ G H PG QH B edge =
          s(profile, profile) := by
      intro edge hedge
      simpa only [← hsame] using hrightPair hedge
    have hleftCount :=
      starProfileClass_card_mul_coordinate_eq_two_mul_edgeFiber_card_of_internal
        G PG hleftInternal
    have hrightCount :=
      normalizedStarProfileClassH_card_mul_coordinate_eq_two_mul_edgeFiber_card_of_internal
        G H Ctxt.lineEquivalent hrightInternal
    have hproducts :
        (starProfileClass G PG profile).card * profile alpha =
          (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card *
            profile alpha := by
      calc
        (starProfileClass G PG profile).card * profile alpha =
            2 * (edgeFiber G PG alpha).card := hleftCount
        _ = 2 * (edgeFiber H QH (B.fiberColorEquiv alpha)).card := by
          rw [hfiberCard]
        _ = (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card *
            profile alpha := hrightCount.symm
    exact Nat.mul_right_cancel hpositive hproducts
  · have hleftCount :=
      starProfileClass_card_mul_coordinate_eq_edgeFiber_card_of_cross
        G PG hsame hleftPair
    have hrightCount :=
      normalizedStarProfileClassH_card_mul_coordinate_eq_edgeFiber_card_of_cross
        G H Ctxt.lineEquivalent hsame hrightPair
    have hproducts :
        (starProfileClass G PG profile).card * profile alpha =
          (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card *
            profile alpha := by
      calc
        (starProfileClass G PG profile).card * profile alpha =
            (edgeFiber G PG alpha).card := hleftCount
        _ = (edgeFiber H QH (B.fiberColorEquiv alpha)).card := hfiberCard.symm
        _ = (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card *
            profile alpha := hrightCount.symm
    exact Nat.mul_right_cancel hpositive hproducts

/-- Corresponding normalized star-profile classes have equal cardinality,
including profiles not realized on either root. -/
theorem ResidualContext.starProfileClass_card_eq_normalizedStarProfileClassH_card
    (Ctxt : ResidualContext G H)
    (profile : StarProfile G (LinePartitionG G H)) :
    (starProfileClass G (LinePartitionG G H) profile).card =
      (normalizedStarProfileClassH G H Ctxt.lineEquivalent profile).card := by
  by_cases hrealized : ∃ u : X,
      starProfile G (LinePartitionG G H) u = profile
  · exact Ctxt.starProfileClass_card_eq_normalizedStarProfileClassH_card_of_realized
      G H profile hrealized
  · have hleftEmpty :
        starProfileClass G (LinePartitionG G H) profile = ∅ := by
      apply Finset.eq_empty_of_forall_notMem
      intro u hu
      exact hrealized ⟨u,
        (mem_starProfileClass_iff G (LinePartitionG G H) profile u).mp hu⟩
    have hrightEmpty :
        normalizedStarProfileClassH G H Ctxt.lineEquivalent profile = ∅ := by
      apply Finset.eq_empty_of_forall_notMem
      intro y hy
      have hyProfile :=
        (mem_normalizedStarProfileClassH_iff G H Ctxt.lineEquivalent
          profile y).mp hy
      obtain ⟨u, hu⟩ :=
        Ctxt.exists_starProfileG_eq_normalizedStarProfileH G H y
      exact hrealized ⟨u, hu.trans hyProfile⟩
    simp [hleftEmpty, hrightEmpty]

end ILGProof.BackwardTransfer
