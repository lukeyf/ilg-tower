import ILGProof.BackwardTransfer.StarProfileRecovery

/-!
# Geometry of root star-profile classes

This file isolates the elementary graph-theoretic part of the star-profile
recovery stage in Appendix A.2.
It does not recover star profiles from the line graph; instead it records what
follows once endpoint profile pairs are constant on diagonal edge fibers.

The main points are:

* an endpoint-profile equality says exactly which two star-profile classes an
  edge joins;
* a fiber coordinate equal to zero excludes incident fiber edges, while a
  coordinate equal to one gives a unique incident fiber edge;
* if all edges in that fiber have endpoint pair `{x,x}`, the fiber is a
  perfect matching on the `x` star-profile class;
* the two-profile fiber pattern used in the mixed-profile contradiction prevents an edge from
  leaving the union of the two profile classes.

All counting statements are over `Nat`; no subtraction of profile coordinates
is used.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

variable {X C : Type*}
variable [Fintype X] [DecidableEq X] [Fintype C] [DecidableEq C]
variable (G : SimpleGraph X) [DecidableRel G.Adj]
variable (P : StablePairPartition G.edgeSet C)

/-- The vertices having one prescribed root star profile. -/
def starProfileClass (profile : StarProfile G P) : Finset X :=
  Finset.univ.filter fun u => starProfile G P u = profile

@[simp]
theorem mem_starProfileClass_iff
    (profile : StarProfile G P) (u : X) :
    u ∈ starProfileClass G P profile ↔ starProfile G P u = profile := by
  simp [starProfileClass]

/-- The explicit endpoint-profile form of a root edge. -/
theorem endpointStarProfiles_mk {u v : X} (huv : G.Adj u v) :
    endpointStarProfiles G P (⟨s(u, v), huv⟩ : G.edgeSet) =
      s(starProfile G P u, starProfile G P v) := by
  simp [endpointStarProfiles]

/-- An endpoint belongs, through its profile, to the unordered endpoint
profile pair of its edge. -/
theorem starProfile_mem_endpointStarProfiles
    (edge : G.edgeSet) {u : X} (hu : u ∈ edge.1) :
    starProfile G P u ∈ endpointStarProfiles G P edge := by
  unfold endpointStarProfiles
  exact Sym2.mem_map.mpr ⟨u, hu, rfl⟩

/-- Knowing the unordered endpoint-profile pair of an explicit edge is
equivalent to the two possible orientations of its endpoint classes. -/
theorem endpointStarProfiles_mk_eq_iff
    {u v : X} (huv : G.Adj u v) (x y : StarProfile G P) :
    endpointStarProfiles G P (⟨s(u, v), huv⟩ : G.edgeSet) = s(x, y) ↔
      (starProfile G P u = x ∧ starProfile G P v = y) ∨
      (starProfile G P u = y ∧ starProfile G P v = x) := by
  rw [endpointStarProfiles_mk G P huv, Sym2.eq_iff]

/-- Two vertices are joined by an edge in the diagonal edge fiber `alpha`.
The adjacency proof is kept existential so the predicate is proof
independent. -/
def EdgeInFiberBetween
    (alpha : FiberColor P) (u v : X) : Prop :=
  ∃ huv : G.Adj u v,
    (⟨s(u, v), huv⟩ : G.edgeSet) ∈ edgeFiber G P alpha

/-- Endpoint star-profile pairs are constant on one diagonal edge fiber. -/
def EndpointProfilesConstantOnFiber (alpha : FiberColor P) : Prop :=
  ∀ {edge other : G.edgeSet},
    edge ∈ edgeFiber G P alpha →
    other ∈ edgeFiber G P alpha →
    endpointStarProfiles G P edge = endpointStarProfiles G P other

/-- The vertex-color formulation supplied by the endpoint-profile bridge
implies constancy on each packaged diagonal edge fiber. -/
theorem endpointProfilesConstantOnFiber_of_vertexColor_const
    (hconst : ∀ {edge other : G.edgeSet},
      P.vertexColor edge = P.vertexColor other →
      endpointStarProfiles G P edge = endpointStarProfiles G P other)
    (alpha : FiberColor P) :
    EndpointProfilesConstantOnFiber G P alpha := by
  intro edge other hedge hother
  apply hconst
  exact (mem_edgeFiber_iff G P alpha edge).mp hedge |>.trans
    ((mem_edgeFiber_iff G P alpha other).mp hother).symm

/-- A diagonal edge fiber is a perfect matching on one star-profile class:
every vertex of the class has exactly one partner in the class through that
fiber.  This is the class-restricted formulation needed by the mixed-profile
contradiction;
vertices outside the class are deliberately irrelevant. -/
def IsFiberPerfectMatchingOnStarClass
    (alpha : FiberColor P) (profile : StarProfile G P) : Prop :=
  ∀ u : X, starProfile G P u = profile →
    ∃! v : X,
      starProfile G P v = profile ∧ EdgeInFiberBetween G P alpha u v

/-- A star-profile coordinate is literally the number of incident edges in
that diagonal edge fiber. -/
theorem starProfile_coordinate_eq_incidentFiber_card
    (u : X) (alpha : FiberColor P) :
    starProfile G P u alpha =
      ((edgeFiber G P alpha).filter fun edge => u ∈ edge.1).card := by
  rfl

/-- A zero coordinate excludes every edge of that fiber at the vertex. -/
theorem not_mem_edgeFiber_of_starProfile_coordinate_eq_zero
    {u : X} {alpha : FiberColor P}
    (hzero : starProfile G P u alpha = 0)
    {edge : G.edgeSet} (hu : u ∈ edge.1) :
    edge ∉ edgeFiber G P alpha := by
  intro hedge
  have hmem : edge ∈
      (edgeFiber G P alpha).filter fun other => u ∈ other.1 := by
    exact Finset.mem_filter.mpr ⟨hedge, hu⟩
  have hcardPos : 0 <
      ((edgeFiber G P alpha).filter fun other => u ∈ other.1).card :=
    Finset.card_pos.mpr ⟨edge, hmem⟩
  rw [← starProfile_coordinate_eq_incidentFiber_card G P u alpha,
    hzero] at hcardPos
  omega

/-- Coordinate one is the exact unique-incidence statement for a diagonal
edge fiber. -/
theorem existsUnique_incident_edgeFiber_of_starProfile_coordinate_eq_one
    {u : X} {alpha : FiberColor P}
    (hone : starProfile G P u alpha = 1) :
    ∃! edge : G.edgeSet,
      edge ∈ edgeFiber G P alpha ∧ u ∈ edge.1 := by
  have hcard :
      ((edgeFiber G P alpha).filter fun edge => u ∈ edge.1).card = 1 := by
    simpa only [starProfile_coordinate_eq_incidentFiber_card] using hone
  obtain ⟨edge, hsingleton⟩ := Finset.card_eq_one.mp hcard
  have hedgeMem : edge ∈
      (edgeFiber G P alpha).filter fun other => u ∈ other.1 := by
    rw [hsingleton]
    simp
  refine ⟨edge, Finset.mem_filter.mp hedgeMem, ?_⟩
  intro other hother
  have hotherMem : other ∈
      (edgeFiber G P alpha).filter fun candidate => u ∈ candidate.1 :=
    Finset.mem_filter.mpr hother
  rw [hsingleton] at hotherMem
  simpa using hotherMem

/-- Positive coordinates in two realized, distinct profile classes force the
fixed endpoint pair of the fiber to be exactly the two profiles. -/
theorem endpointStarProfiles_eq_pair_of_positive_coordinates
    {alpha : FiberColor P}
    {x y : StarProfile G P}
    (hxy : x ≠ y)
    (hconst : EndpointProfilesConstantOnFiber G P alpha)
    {ux uy : X}
    (hux : starProfile G P ux = x)
    (huy : starProfile G P uy = y)
    (hxpos : 0 < x alpha)
    (hypos : 0 < y alpha)
    {edge : G.edgeSet} (hedge : edge ∈ edgeFiber G P alpha) :
    endpointStarProfiles G P edge = s(x, y) := by
  have huxPos : 0 < starProfile G P ux alpha := by
    simpa only [hux] using hxpos
  have huyPos : 0 < starProfile G P uy alpha := by
    simpa only [huy] using hypos
  obtain ⟨edgeX, hedgeX⟩ := Finset.card_pos.mp huxPos
  obtain ⟨edgeY, hedgeY⟩ := Finset.card_pos.mp huyPos
  have hedgeXData := Finset.mem_filter.mp hedgeX
  have hedgeYData := Finset.mem_filter.mp hedgeY
  have hxmem : x ∈ endpointStarProfiles G P edgeX := by
    rw [← hux]
    exact starProfile_mem_endpointStarProfiles G P edgeX hedgeXData.2
  have hymemX : y ∈ endpointStarProfiles G P edgeX := by
    have hymem : y ∈ endpointStarProfiles G P edgeY := by
      rw [← huy]
      exact starProfile_mem_endpointStarProfiles G P edgeY hedgeYData.2
    rw [hconst hedgeXData.1 hedgeYData.1]
    exact hymem
  have hpair : endpointStarProfiles G P edgeX = s(x, y) :=
    (Sym2.mem_and_mem_iff hxy).mp ⟨hxmem, hymemX⟩
  exact (hconst hedge hedgeXData.1).trans hpair

/-- If every edge of a fiber has endpoint pair `{profile,profile}` and the
corresponding profile coordinate is one, then that fiber is a perfect
matching on the profile class. -/
theorem edgeFiber_isPerfectMatchingOnStarClass_of_coordinate_eq_one
    {alpha : FiberColor P} {profile : StarProfile G P}
    (hone : profile alpha = 1)
    (hpair : ∀ {edge : G.edgeSet}, edge ∈ edgeFiber G P alpha →
      endpointStarProfiles G P edge = s(profile, profile)) :
    IsFiberPerfectMatchingOnStarClass G P alpha profile := by
  intro u hu
  have huone : starProfile G P u alpha = 1 := by
    rw [hu, hone]
  obtain ⟨edge, hedge, hedgeUnique⟩ :=
    existsUnique_incident_edgeFiber_of_starProfile_coordinate_eq_one
      G P huone
  let v : X := Sym2.Mem.other hedge.2
  have hedgeValue : s(u, v) = edge.1 := Sym2.other_spec hedge.2
  have huv : G.Adj u v := by
    rw [← G.mem_edgeSet, hedgeValue]
    exact edge.2
  have hvMem : v ∈ edge.1 := by
    rw [← hedgeValue]
    exact Sym2.mem_mk_right u v
  have hvProfile : starProfile G P v = profile := by
    have hmem := starProfile_mem_endpointStarProfiles G P edge hvMem
    rw [hpair hedge.1] at hmem
    simpa using hmem
  have hedgeExplicit :
      (⟨s(u, v), huv⟩ : G.edgeSet) = edge := by
    apply Subtype.ext
    exact hedgeValue
  refine ⟨v, ⟨hvProfile, ⟨huv, ?_⟩⟩, ?_⟩
  · rw [hedgeExplicit]
    exact hedge.1
  · intro w hw
    obtain ⟨huw, huwFiber⟩ := hw.2
    have huwIncidence :
        (⟨s(u, w), huw⟩ : G.edgeSet) ∈ edgeFiber G P alpha ∧
          u ∈ (s(u, w) : Sym2 X) :=
      ⟨huwFiber, Sym2.mem_mk_left u w⟩
    have hedgeEq : (⟨s(u, w), huw⟩ : G.edgeSet) = edge :=
      hedgeUnique _ huwIncidence
    apply Sym2.congr_right.mp
    calc
      s(u, w) = edge.1 := congrArg Subtype.val hedgeEq
      _ = s(u, v) := hedgeValue.symm

/-- A single internal endpoint-pair witness plus fiber constancy suffices for
the perfect-matching conclusion. -/
theorem edgeFiber_isPerfectMatchingOnStarClass_of_witness
    {alpha : FiberColor P} {profile : StarProfile G P}
    (hone : profile alpha = 1)
    (hconst : EndpointProfilesConstantOnFiber G P alpha)
    {witness : G.edgeSet} (hwitness : witness ∈ edgeFiber G P alpha)
    (hpair : endpointStarProfiles G P witness = s(profile, profile)) :
    IsFiberPerfectMatchingOnStarClass G P alpha profile := by
  apply edgeFiber_isPerfectMatchingOnStarClass_of_coordinate_eq_one G P hone
  intro edge hedge
  exact (hconst hedge hwitness).trans hpair

/-! ## Profile-class incidence counts -/

/-- The total number of incidences between one star-profile class and one
diagonal edge fiber, counted from the vertex side. -/
def starProfileClassFiberIncidenceCount
    (profile : StarProfile G P) (alpha : FiberColor P) : Nat :=
  ∑ u ∈ starProfileClass G P profile, starProfile G P u alpha

/-- The same incidence count, localized at one root edge. -/
def edgeStarProfileMultiplicity
    (profile : StarProfile G P) (edge : G.edgeSet) : Nat :=
  ((starProfileClass G P profile).filter fun u => u ∈ edge.1).card

/-- Counting from the profile-class side gives class size times the fixed
profile coordinate.  This is the left-hand side of the class-size formulas
at the end of the star-profile recovery argument. -/
theorem starProfileClassFiberIncidenceCount_eq_card_mul_coordinate
    (profile : StarProfile G P) (alpha : FiberColor P) :
    starProfileClassFiberIncidenceCount G P profile alpha =
      (starProfileClass G P profile).card * profile alpha := by
  apply Finset.sum_const_nat
  intro u hu
  exact congrFun (mem_starProfileClass_iff G P profile u |>.mp hu) alpha

/-- Double-counting profile-class/fiber incidences, once by vertices and once
by edges. -/
theorem starProfileClassFiberIncidenceCount_eq_sum_edgeMultiplicities
    (profile : StarProfile G P) (alpha : FiberColor P) :
    starProfileClassFiberIncidenceCount G P profile alpha =
      ∑ edge ∈ edgeFiber G P alpha,
        edgeStarProfileMultiplicity G P profile edge := by
  classical
  unfold starProfileClassFiberIncidenceCount edgeStarProfileMultiplicity
    starProfile
  simp only [Finset.card_eq_sum_ones, Finset.sum_filter]
  rw [Finset.sum_comm]

/-- An edge whose unordered endpoint profile pair is `{profile,other}` with
distinct entries has exactly one endpoint in the `profile` class. -/
theorem edgeStarProfileMultiplicity_eq_one_of_endpoint_pair
    {profile other : StarProfile G P} (hne : profile ≠ other)
    {edge : G.edgeSet}
    (hpair : endpointStarProfiles G P edge = s(profile, other)) :
    edgeStarProfileMultiplicity G P profile edge = 1 := by
  obtain ⟨u, v, hvalue⟩ : ∃ u v : X, edge.1 = s(u, v) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have huv : G.Adj u v := by
    rw [← G.mem_edgeSet, ← hvalue]
    exact edge.2
  have hedge : edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  rw [hedge] at hpair ⊢
  rcases (endpointStarProfiles_mk_eq_iff G P huv profile other).mp hpair with
    hp | hp
  · apply Finset.card_eq_one.mpr
    refine ⟨u, ?_⟩
    ext z
    simp only [starProfileClass,
      Finset.mem_filter, Finset.mem_univ, true_and, Sym2.mem_iff,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hz, rfl | rfl⟩
      · rfl
      · exact (hne (hz.symm.trans hp.2)).elim
    · rintro rfl
      exact ⟨hp.1, Or.inl rfl⟩
  · apply Finset.card_eq_one.mpr
    refine ⟨v, ?_⟩
    ext z
    simp only [starProfileClass,
      Finset.mem_filter, Finset.mem_univ, true_and, Sym2.mem_iff,
      Finset.mem_singleton]
    constructor
    · rintro ⟨hz, rfl | rfl⟩
      · exact (hne (hz.symm.trans hp.1)).elim
      · rfl
    · rintro rfl
      exact ⟨hp.2, Or.inr rfl⟩

/-- An edge whose two endpoint profiles are both `profile` contributes two
incidences to that profile class. -/
theorem edgeStarProfileMultiplicity_eq_two_of_endpoint_pair
    {profile : StarProfile G P} {edge : G.edgeSet}
    (hpair : endpointStarProfiles G P edge = s(profile, profile)) :
    edgeStarProfileMultiplicity G P profile edge = 2 := by
  obtain ⟨u, v, hvalue⟩ : ∃ u v : X, edge.1 = s(u, v) := by
    rw [← Sym2.exists]
    exact ⟨edge.1, rfl⟩
  have huv : G.Adj u v := by
    rw [← G.mem_edgeSet, ← hvalue]
    exact edge.2
  have hedge : edge = (⟨s(u, v), huv⟩ : G.edgeSet) := by
    apply Subtype.ext
    exact hvalue
  rw [hedge] at hpair ⊢
  rcases (endpointStarProfiles_mk_eq_iff G P huv profile profile).mp hpair with
    hp | hp
  · have hfilter :
        ((starProfileClass G P profile).filter fun z => z ∈ s(u, v)) =
          {u, v} := by
      ext z
      simp only [starProfileClass, Finset.mem_filter, Finset.mem_univ,
        true_and, Sym2.mem_iff, Finset.mem_insert, Finset.mem_singleton]
      constructor
      · exact fun h => h.2
      · rintro (rfl | rfl)
        · exact ⟨hp.1, Or.inl rfl⟩
        · exact ⟨hp.2, Or.inr rfl⟩
    rw [edgeStarProfileMultiplicity, hfilter]
    simp [huv.ne]
  · have hfilter :
        ((starProfileClass G P profile).filter fun z => z ∈ s(u, v)) =
          {u, v} := by
      ext z
      simp only [starProfileClass, Finset.mem_filter, Finset.mem_univ,
        true_and, Sym2.mem_iff, Finset.mem_insert, Finset.mem_singleton]
      constructor
      · exact fun h => h.2
      · rintro (rfl | rfl)
        · exact ⟨hp.1, Or.inl rfl⟩
        · exact ⟨hp.2, Or.inr rfl⟩
    rw [edgeStarProfileMultiplicity, hfilter]
    simp [huv.ne]

/-- Class-size incidence identity for a fiber joining `profile` to one
distinct profile: `|C_profile| profile_alpha = |E_alpha|`. -/
theorem starProfileClass_card_mul_coordinate_eq_edgeFiber_card_of_cross
    {profile other : StarProfile G P} (hne : profile ≠ other)
    {alpha : FiberColor P}
    (hpair : ∀ {edge : G.edgeSet}, edge ∈ edgeFiber G P alpha →
      endpointStarProfiles G P edge = s(profile, other)) :
    (starProfileClass G P profile).card * profile alpha =
      (edgeFiber G P alpha).card := by
  rw [← starProfileClassFiberIncidenceCount_eq_card_mul_coordinate G P,
    starProfileClassFiberIncidenceCount_eq_sum_edgeMultiplicities G P]
  apply (Finset.sum_const_nat fun edge hedge =>
    edgeStarProfileMultiplicity_eq_one_of_endpoint_pair
      G P hne (hpair hedge)).trans
  simp

/-- Class-size incidence identity for a fiber internal to `profile`:
`|C_profile| profile_alpha = 2 |E_alpha|`. -/
theorem starProfileClass_card_mul_coordinate_eq_two_mul_edgeFiber_card_of_internal
    {profile : StarProfile G P} {alpha : FiberColor P}
    (hpair : ∀ {edge : G.edgeSet}, edge ∈ edgeFiber G P alpha →
      endpointStarProfiles G P edge = s(profile, profile)) :
    (starProfileClass G P profile).card * profile alpha =
      2 * (edgeFiber G P alpha).card := by
  rw [← starProfileClassFiberIncidenceCount_eq_card_mul_coordinate G P,
    starProfileClassFiberIncidenceCount_eq_sum_edgeMultiplicities G P]
  rw [Finset.sum_const_nat fun edge hedge =>
    edgeStarProfileMultiplicity_eq_two_of_endpoint_pair G P (hpair hedge)]
  omega

/-- The fiber alternatives used in the mixed-profile contradiction: equal coordinates give a
cross-class fiber, while the only unequal alternatives are the two internal
unit-coordinate matching fibers. -/
def TwoStarProfileFiberPattern
    (alpha : FiberColor P) (x y : StarProfile G P) : Prop :=
  x alpha = y alpha ∨
    (x alpha = 1 ∧ y alpha = 0 ∧
      ∀ {edge : G.edgeSet}, edge ∈ edgeFiber G P alpha →
        endpointStarProfiles G P edge = s(x, x)) ∨
    (x alpha = 0 ∧ y alpha = 1 ∧
      ∀ {edge : G.edgeSet}, edge ∈ edgeFiber G P alpha →
        endpointStarProfiles G P edge = s(y, y))

/-- Under the mixed-profile fiber pattern, the union of the two realized
star-profile classes is closed under root adjacency.  In particular, no edge
from either class reaches a third profile class. -/
theorem no_edge_from_two_starClasses_to_third
    (hEq : EqualityCompatible P)
    {x y : StarProfile G P}
    (hxy : x ≠ y)
    {ux uy : X}
    (hux : starProfile G P ux = x)
    (huy : starProfile G P uy = y)
    (hconst : ∀ alpha : FiberColor P,
      EndpointProfilesConstantOnFiber G P alpha)
    (hpattern : ∀ alpha : FiberColor P,
      TwoStarProfileFiberPattern G P alpha x y)
    {u v : X} (huv : G.Adj u v)
    (hu : starProfile G P u = x ∨ starProfile G P u = y) :
    starProfile G P v = x ∨ starProfile G P v = y := by
  let edge : G.edgeSet := ⟨s(u, v), huv⟩
  let alpha : FiberColor P := P.diagonalFiberColor hEq edge
  have hedgeFiber : edge ∈ edgeFiber G P alpha := by
    apply (mem_edgeFiber_iff_diagonalFiberColor G P hEq alpha edge).mpr
    rfl
  have huMem : u ∈ edge.1 := Sym2.mem_mk_left u v
  have huPositive : 0 < starProfile G P u alpha := by
    rw [starProfile_coordinate_eq_incidentFiber_card]
    exact Finset.card_pos.mpr
      ⟨edge, Finset.mem_filter.mpr ⟨hedgeFiber, huMem⟩⟩
  rcases hpattern alpha with hequal | hinternalX | hinternalY
  · have hxpos : 0 < x alpha := by
      rcases hu with hprofile | hprofile
      · simpa only [hprofile] using huPositive
      · have hypos : 0 < y alpha := by
          simpa only [hprofile] using huPositive
        simpa only [hequal] using hypos
    have hypos : 0 < y alpha := by
      simpa only [← hequal] using hxpos
    have hpair := endpointStarProfiles_eq_pair_of_positive_coordinates
      G P hxy (hconst alpha) hux huy hxpos hypos hedgeFiber
    exact (endpointStarProfiles_mk_eq_iff G P huv x y).mp hpair |>.elim
      (fun h => Or.inr h.2)
      (fun h => Or.inl h.2)
  · rcases hinternalX with ⟨hxone, hyzero, hpair⟩
    rcases hu with hprofile | hprofile
    · have hp := (endpointStarProfiles_mk_eq_iff G P huv x x).mp
          (hpair hedgeFiber)
      rcases hp with hp | hp
      · exact Or.inl hp.2
      · exact Or.inl hp.2
    · have : starProfile G P u alpha = 0 := by
        rw [hprofile, hyzero]
      omega
  · rcases hinternalY with ⟨hxzero, hyone, hpair⟩
    rcases hu with hprofile | hprofile
    · have : starProfile G P u alpha = 0 := by
        rw [hprofile, hxzero]
      omega
    · have hp := (endpointStarProfiles_mk_eq_iff G P huv y y).mp
          (hpair hedgeFiber)
      rcases hp with hp | hp
      · exact Or.inr hp.2
      · exact Or.inr hp.2

end ILGProof.BackwardTransfer
