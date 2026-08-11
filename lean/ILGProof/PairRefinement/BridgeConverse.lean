import ILGProof.PairRefinement.BridgeForward
import ILGProof.PairRefinement.GraphInitial
import ILGProof.PairRefinement.Trace

/-!
# The non-circular converse for the stable-pair bridge

This file proves the round-by-round direction used in Appendix A.1.  Stable
relations are first labelled by each finite exact-refinement round.  The
replacement-token count at a stable relation is then recovered by summing the
stable intersection numbers over the fibres of those round labels.  This is
the step that prevents the converse from assuming refinement equivalence in
disguise.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

open scoped BigOperators

universe u v w q r

variable {X : Type u} {Y : Type v} {C : Type w} {D : Type q} {K : Type r}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- The number of ordered pairs receiving exact color `gamma` at round `s`.
This is the graph-level color histogram compared by pair refinement.
-/
def exactRoundHistogram {Z L : Type*} [Fintype Z] [DecidableEq L]
    (initial : Z -> Z -> L) (s : Nat) (gamma : IteratedExactColor L s) : Nat :=
  ((Finset.univ : Finset (Z × Z)).filter fun xy =>
    iteratedExactRefinement initial s xy.1 xy.2 = gamma).card

/-- The local histogram notation is definitionally the canonical round color
multiplicity used by `PairFWLEquivalent` in the forward bridge.
-/
theorem exactRoundHistogram_eq_roundColorMultiplicity
    {Z L : Type*} [Fintype Z] [DecidableEq L]
    (initial : Z -> Z -> L) (s : Nat)
    (gamma : IteratedExactColor L s) :
    exactRoundHistogram initial s gamma =
      roundColorMultiplicity initial s gamma := rfl

omit [Fintype X] in
/-- Transitivity of equality of induced pair partitions, including when all
three color codomains are different.
-/
theorem SamePairPartition.trans {A B E : Type*}
    {a : X -> X -> A} {b : X -> X -> B} {c : X -> X -> E}
    (hab : SamePairPartition a b) (hbc : SamePairPartition b c) :
    SamePairPartition a c := by
  intro x y x' y'
  exact Iff.trans hab hbc

/-- Equality at a later exact-refinement round implies equality at every
earlier round, because each successor color retains its predecessor.
-/
theorem iteratedExactRefinement_eq_of_le [DecidableEq K]
    (initial : X -> X -> K) {s t : Nat} (hst : s ≤ t)
    {x y x' y' : X}
    (ht : iteratedExactRefinement initial t x y =
      iteratedExactRefinement initial t x' y') :
    iteratedExactRefinement initial s x y =
      iteratedExactRefinement initial s x' y' := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hst
  clear hst
  induction k with
  | zero => simpa using ht
  | succ k ih =>
      apply ih
      simpa [Nat.add_succ, iteratedExactRefinement] using
        congrArg Prod.fst ht

/-- Once round `t` is stable, its pair partition is identical to that of
every round `t+k`.
-/
theorem samePairPartition_stable_add [DecidableEq K]
    (initial : X -> X -> K) (t : Nat)
    (hstable : ExactRefinementStabilizesAt initial t) (k : Nat) :
    SamePairPartition (iteratedExactRefinement initial t)
      (iteratedExactRefinement initial (t + k)) := by
  induction k with
  | zero =>
      rw [Nat.add_zero]
      intro x y x' y'
      exact Iff.rfl
  | succ k ih =>
      rw [Nat.add_succ]
      exact ih.trans (hstable.add k)

namespace StablePairPartition

/-- A stable partition refines every finite exact-refinement round generated
from `initial`: pairs of the same stable color have the same round color.
-/
def RefinesExactRounds [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K) : Prop :=
  forall (s : Nat) {x y x' y' : X}, P.color x y = P.color x' y' ->
    iteratedExactRefinement initial s x y =
      iteratedExactRefinement initial s x' y'

/-- The exact round-`s` label carried by a stable relation, evaluated at an
arbitrary representative of that relation.
-/
noncomputable def exactRoundLabel [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (s : Nat) (rho : C) : IteratedExactColor K s :=
  iteratedExactRefinement initial s
    (P.representative rho).1 (P.representative rho).2

omit [Fintype C] in
/-- A stable relation's round label agrees with the round color at every pair
in its support; hence it is independent of the chosen representative.
-/
theorem exactRoundLabel_color [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (hRefines : P.RefinesExactRounds initial)
    (s : Nat) (x y : X) :
    P.exactRoundLabel initial s (P.color x y) =
      iteratedExactRefinement initial s x y := by
  apply hRefines s
  exact P.color_representative (P.color x y)

/-- The replacement-token multiplicity reconstructed only from stable
intersection numbers and the fibres of the previous-round labels.  The token
order is `(color(z,y), color(x,z))`, while `p rho sigma tau` counts
`color(x,z)=rho` and `color(z,y)=sigma`.
-/
noncomputable def roundTokenCount [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (s : Nat) (tau : C)
    (alpha beta : IteratedExactColor K s) : Nat :=
  ∑ rho : C, ∑ sigma : C,
    if P.exactRoundLabel initial s rho = beta ∧
        P.exactRoundLabel initial s sigma = alpha then
      P.intersectionNumber rho sigma tau
    else 0

/-- Fibre aggregation formula for a replacement-token multiplicity.  This is
the numerical heart of the converse induction in Appendix A.1.
-/
theorem roundTokenCount_eq_tokenMultiplicity [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (hRefines : P.RefinesExactRounds initial)
    (s : Nat) (tau : C)
    (alpha beta : IteratedExactColor K s) :
    P.roundTokenCount initial s tau alpha beta =
      tokenMultiplicity (iteratedExactRefinement initial s) alpha beta
        (P.representative tau).1 (P.representative tau).2 := by
  classical
  let x := (P.representative tau).1
  let y := (P.representative tau).2
  have htau : P.color x y = tau := P.color_representative tau
  simp only [roundTokenCount]
  simp_rw [P.intersectionNumber_eq_count _ _ _ htau]
  simp only [intersectionCount, tokenMultiplicity]
  simp_rw [Finset.card_eq_sum_ones, Finset.sum_filter]
  have ite_sum (p : Prop) [Decidable p] (f : X -> Nat) :
      (if p then ∑ z : X, f z else 0) =
        ∑ z : X, if p then f z else 0 := by
    by_cases hp : p <;> simp [hp]
  simp_rw [ite_sum]
  rw [show (∑ rho : C, ∑ sigma : C, ∑ z : X,
        if P.exactRoundLabel initial s rho = beta ∧
            P.exactRoundLabel initial s sigma = alpha then
          if P.color x z = rho ∧ P.color z y = sigma then 1 else 0
        else 0) =
      ∑ z : X, ∑ rho : C, ∑ sigma : C,
        if P.exactRoundLabel initial s rho = beta ∧
            P.exactRoundLabel initial s sigma = alpha then
          if P.color x z = rho ∧ P.color z y = sigma then 1 else 0
        else 0 by
      calc
        _ = ∑ rho : C, ∑ z : X, ∑ sigma : C,
              if P.exactRoundLabel initial s rho = beta ∧
                  P.exactRoundLabel initial s sigma = alpha then
                if P.color x z = rho ∧ P.color z y = sigma then 1 else 0
              else 0 := by
            apply Finset.sum_congr rfl
            intro rho _
            exact Finset.sum_comm
        _ = _ := Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro z _
  rw [Finset.sum_eq_single (P.color x z)]
  · rw [Finset.sum_eq_single (P.color z y)]
    · rw [P.exactRoundLabel_color initial hRefines,
        P.exactRoundLabel_color initial hRefines]
      simp [x, y, and_comm]
    · intro sigma _ hsigma
      simp [Ne.symm hsigma]
    · simp
  · intro rho _ hrho
    simp [Ne.symm hrho]
  · simp

/-- Reindexing the stable colors transports every reconstructed token count
when it transports intersection numbers and the preceding round labels.
-/
theorem roundTokenCount_transport [DecidableEq K]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (e : C ≃ D)
    (hIntersection : forall rho sigma tau : C,
      Q.intersectionNumber (e rho) (e sigma) (e tau) =
        P.intersectionNumber rho sigma tau)
    (s : Nat)
    (hLabels : forall rho : C,
      P.exactRoundLabel initialX s rho =
        Q.exactRoundLabel initialY s (e rho))
    (tau : C) (alpha beta : IteratedExactColor K s) :
    Q.roundTokenCount initialY s (e tau) alpha beta =
      P.roundTokenCount initialX s tau alpha beta := by
  classical
  simp only [roundTokenCount]
  symm
  apply Fintype.sum_equiv e
  intro rho
  apply Fintype.sum_equiv e
  intro sigma
  rw [← hLabels rho, ← hLabels sigma,
    hIntersection rho sigma tau]

omit [Fintype C] [Fintype D] in
/-- Corresponding stable relations carry the same exact color at every round
once this is true initially and the intersection tables correspond.  The
successor step compares full token multisets through `roundTokenCount`; it
does not assume equality of refinement signatures.
-/
theorem exactRoundLabel_eq_of_intersectionNumbers
    [DecidableEq K] [Finite C] [Finite D]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (hRefinesP : P.RefinesExactRounds initialX)
    (hRefinesQ : Q.RefinesExactRounds initialY)
    (e : C ≃ D)
    (hIntersection : forall rho sigma tau : C,
      Q.intersectionNumber (e rho) (e sigma) (e tau) =
        P.intersectionNumber rho sigma tau)
    (hInitial : forall rho : C,
      P.exactRoundLabel initialX 0 rho =
        Q.exactRoundLabel initialY 0 (e rho)) :
    forall (s : Nat) (rho : C),
      P.exactRoundLabel initialX s rho =
        Q.exactRoundLabel initialY s (e rho) := by
  letI := Fintype.ofFinite C
  letI := Fintype.ofFinite D
  intro s
  induction s with
  | zero => exact hInitial
  | succ s ih =>
      intro tau
      apply Prod.ext
      · exact ih tau
      · apply Multiset.ext.mpr
        rintro ⟨alpha, beta⟩
        simp only [exactRoundLabel, iteratedExactRefinement,
          exactJointRefinement_snd]
        rw [replacementTokenMultiset_count,
          replacementTokenMultiset_count]
        rw [← P.roundTokenCount_eq_tokenMultiplicity initialX hRefinesP,
          ← Q.roundTokenCount_eq_tokenMultiplicity initialY hRefinesQ]
        exact (P.roundTokenCount_transport Q initialX initialY e
          hIntersection s ih tau alpha beta).symm

/-- The exact round histogram reconstructed as a sum of the sizes of all
stable relations in a round-label fibre.
-/
noncomputable def roundRelationSizeSum [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (s : Nat) (gamma : IteratedExactColor K s) : Nat :=
  ∑ rho : C,
    if P.exactRoundLabel initial s rho = gamma then P.relationSize rho else 0

/-- Stable relation sizes partition the exact round histogram. -/
theorem roundRelationSizeSum_eq_exactRoundHistogram [DecidableEq K]
    (P : StablePairPartition X C) (initial : X -> X -> K)
    (hRefines : P.RefinesExactRounds initial)
    (s : Nat) (gamma : IteratedExactColor K s) :
    P.roundRelationSizeSum initial s gamma =
      exactRoundHistogram initial s gamma := by
  classical
  simp only [roundRelationSizeSum, relationSize, exactRoundHistogram]
  simp_rw [Finset.card_eq_sum_ones, Finset.sum_filter]
  have ite_sum (p : Prop) [Decidable p] (f : X × X -> Nat) :
      (if p then ∑ xy : X × X, f xy else 0) =
        ∑ xy : X × X, if p then f xy else 0 := by
    by_cases hp : p <;> simp [hp]
  simp_rw [ite_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro xy _
  rw [Finset.sum_eq_single (P.color xy.1 xy.2)]
  · rw [P.exactRoundLabel_color initial hRefines]
    simp
  · intro rho _ hrho
    simp [Ne.symm hrho]
  · simp

/-- Reindexing stable colors transports the relation-size sum whenever it
transports both round labels and individual stable relation sizes.
-/
theorem roundRelationSizeSum_transport [DecidableEq K]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (e : C ≃ D)
    (s : Nat)
    (hLabels : forall rho : C,
      P.exactRoundLabel initialX s rho =
        Q.exactRoundLabel initialY s (e rho))
    (hSizes : forall rho : C,
      Q.relationSize (e rho) = P.relationSize rho)
    (gamma : IteratedExactColor K s) :
    Q.roundRelationSizeSum initialY s gamma =
      P.roundRelationSizeSum initialX s gamma := by
  classical
  simp only [roundRelationSizeSum]
  symm
  apply Fintype.sum_equiv e
  intro rho
  rw [← hLabels rho, hSizes rho]

omit [Fintype C] [Fintype D] in
/-- Consequently, corresponding round labels and stable relation sizes force
equality of the full exact color histogram at that round.
-/
theorem exactRoundHistogram_eq_of_relationSizes
    [DecidableEq K] [Finite C] [Finite D]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (hRefinesP : P.RefinesExactRounds initialX)
    (hRefinesQ : Q.RefinesExactRounds initialY)
    (e : C ≃ D)
    (s : Nat)
    (hLabels : forall rho : C,
      P.exactRoundLabel initialX s rho =
        Q.exactRoundLabel initialY s (e rho))
    (hSizes : forall rho : C,
      Q.relationSize (e rho) = P.relationSize rho)
    (gamma : IteratedExactColor K s) :
    exactRoundHistogram initialY s gamma =
      exactRoundHistogram initialX s gamma := by
  letI := Fintype.ofFinite C
  letI := Fintype.ofFinite D
  rw [← Q.roundRelationSizeSum_eq_exactRoundHistogram initialY hRefinesQ,
    ← P.roundRelationSizeSum_eq_exactRoundHistogram initialX hRefinesP]
  exact P.roundRelationSizeSum_transport Q initialX initialY e s
    hLabels hSizes gamma

/-- A realized stable partition at any proved fixed round refines every
finite round, including rounds after that fixed point.
-/
theorem realizedStablePairPartitionOfStabilizedRound_refinesExactRounds
    [DecidableEq K] (initial : X -> X -> K) (t : Nat)
    (hstable : ExactRefinementStabilizesAt initial t) :
    RefinesExactRounds
      (realizedStablePairPartitionOfStabilizedRound initial t hstable)
      initial := by
  intro s x y x' y' hcolor
  have ht : iteratedExactRefinement initial t x y =
      iteratedExactRefinement initial t x' y' :=
    congrArg Subtype.val hcolor
  rcases le_total s t with hst | hts
  · exact iteratedExactRefinement_eq_of_le initial hst ht
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hts
    exact (samePairPartition_stable_add initial t hstable k).mp ht

/-- The canonical stable partition constructed from exact refinement really
refines every finite round.
-/
theorem stablePairPartitionOfExactRefinement_refinesExactRounds
    [DecidableEq K] (initial : X -> X -> K) :
    (stablePairPartitionOfExactRefinement initial).RefinesExactRounds
      initial :=
  realizedStablePairPartitionOfStabilizedRound_refinesExactRounds initial
    (exactStabilizationRound initial)
    (exactRefinementStabilizesAt_exactStabilizationRound initial)

/-- In particular, the canonical graph stable partition refines every round
of exact graph pair refinement.
-/
theorem graphStablePairPartition_refinesExactRounds
    (G : SimpleGraph X) :
    (graphStablePairPartition G).RefinesExactRounds
      (graphInitialColor G) :=
  stablePairPartitionOfExactRefinement_refinesExactRounds
    (graphInitialColor G)

omit [Fintype C] [Fintype D] in
/-- Transport of the equality and adjacency predicates is exactly enough to
identify the shared three-valued initial graph color on corresponding stable
relations.
-/
theorem graphInitial_exactRoundLabel_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (G : SimpleGraph X) (H : SimpleGraph Y) (e : C ≃ D)
    (hEquality : forall rho : C,
      ((P.representative rho).1 = (P.representative rho).2 ↔
        (Q.representative (e rho)).1 = (Q.representative (e rho)).2))
    (hAdjacency : forall rho : C,
      (G.Adj (P.representative rho).1 (P.representative rho).2 ↔
        H.Adj (Q.representative (e rho)).1
          (Q.representative (e rho)).2))
    (rho : C) :
    P.exactRoundLabel (graphInitialColor G) 0 rho =
      Q.exactRoundLabel (graphInitialColor H) 0 (e rho) := by
  change graphInitialColor G (P.representative rho).1
      (P.representative rho).2 =
    graphInitialColor H (Q.representative (e rho)).1
      (Q.representative (e rho)).2
  by_cases heq : (P.representative rho).1 = (P.representative rho).2
  · have heq' := (hEquality rho).mp heq
    simp [graphInitialColor, heq, heq']
  · have heq' : (Q.representative (e rho)).1 ≠
        (Q.representative (e rho)).2 := by
      exact fun h => heq ((hEquality rho).mpr h)
    by_cases hadj : G.Adj (P.representative rho).1
        (P.representative rho).2
    · have hadj' := (hAdjacency rho).mp hadj
      simp [graphInitialColor, heq, heq', hadj, hadj']
    · have hadj' : ¬H.Adj (Q.representative (e rho)).1
          (Q.representative (e rho)).2 := by
        exact fun h => hadj ((hAdjacency rho).mpr h)
      simp [graphInitialColor, heq, heq', hadj, hadj']

namespace AlgebraicColorEquiv

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}

omit [Fintype C] [Fintype D] in
/-- The generic converse induction packaged for the algebraic bridge data.
Intersection-number preservation is read from `E`; refinement of the stable
partitions and agreement of the initial relation labels remain explicit.
-/
theorem exactRoundLabel_eq [DecidableEq K] [Finite C] [Finite D]
    (E : AlgebraicColorEquiv P Q)
    (initialX : X -> X -> K) (initialY : Y -> Y -> K)
    (hRefinesP : P.RefinesExactRounds initialX)
    (hRefinesQ : Q.RefinesExactRounds initialY)
    (hInitial : forall rho : C,
      P.exactRoundLabel initialX 0 rho =
        Q.exactRoundLabel initialY 0 (E.colorEquiv rho)) :
    forall (s : Nat) (rho : C),
      P.exactRoundLabel initialX s rho =
        Q.exactRoundLabel initialY s (E.colorEquiv rho) :=
  P.exactRoundLabel_eq_of_intersectionNumbers Q initialX initialY
    hRefinesP hRefinesQ E.colorEquiv E.intersectionNumber_eq hInitial

/-- Equality- and adjacency-class transport initialize the converse
induction for the canonical graph stable partitions.  Thus every
corresponding stable relation receives the same literal exact color at every
finite round.
-/
theorem graph_exactRoundLabel_eq
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (E : AlgebraicColorEquiv
      (graphStablePairPartition G) (graphStablePairPartition H))
    (hEquality : EqualityTransport E)
    (hAdjacency : AdjacencyTransport E G.Adj H.Adj) :
    forall (s : Nat)
      (rho : RealizedPairColor
        (iteratedExactRefinement (graphInitialColor G)
          (exactStabilizationRound (graphInitialColor G)))),
      (graphStablePairPartition G).exactRoundLabel
          (graphInitialColor G) s rho =
        (graphStablePairPartition H).exactRoundLabel
          (graphInitialColor H) s (E.colorEquiv rho) :=
  E.exactRoundLabel_eq (graphInitialColor G) (graphInitialColor H)
    (graphStablePairPartition_refinesExactRounds G)
    (graphStablePairPartition_refinesExactRounds H)
    (fun rho =>
      (graphStablePairPartition G).graphInitial_exactRoundLabel_eq
        (graphStablePairPartition H) G H E.colorEquiv
        hEquality.representative_iff hAdjacency.representative_iff rho)

omit [Fintype C] [Fintype D] in
/-- General graph-level converse for any stable partitions known to refine
the exact graph rounds.  This theorem exposes every hypothesis used by the
paper's converse: initial equality/adjacency transport, intersection-number
transport (inside `E`), and relation-size transport.
-/
theorem exactGraphPairRefinementEquivalent_of_refines
    [Finite C] [Finite D]
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (E : AlgebraicColorEquiv P Q)
    (hRefinesP : P.RefinesExactRounds (graphInitialColor G))
    (hRefinesQ : Q.RefinesExactRounds (graphInitialColor H))
    (hEquality : EqualityTransport E)
    (hAdjacency : AdjacencyTransport E G.Adj H.Adj)
    (hSizes : RelationSizeTransport E) :
    PairFWLEquivalent (graphInitialColor G) (graphInitialColor H) := by
  have hInitial : forall rho : C,
      P.exactRoundLabel (graphInitialColor G) 0 rho =
        Q.exactRoundLabel (graphInitialColor H) 0 (E.colorEquiv rho) :=
    fun rho => P.graphInitial_exactRoundLabel_eq Q G H E.colorEquiv
      hEquality.representative_iff hAdjacency.representative_iff rho
  have hLabels := E.exactRoundLabel_eq
    (graphInitialColor G) (graphInitialColor H)
    hRefinesP hRefinesQ hInitial
  intro s gamma
  exact (P.exactRoundHistogram_eq_of_relationSizes Q
    (graphInitialColor G) (graphInitialColor H)
    hRefinesP hRefinesQ E.colorEquiv s (hLabels s) hSizes gamma).symm

/-- The full non-circular converse: a stable-color bijection preserving the
initial equality/adjacency classes, all intersection numbers, and stable
relation sizes implies equality of the exact pair-refinement histogram at
every round.
-/
theorem exactGraphPairRefinementEquivalent
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (E : AlgebraicColorEquiv
      (graphStablePairPartition G) (graphStablePairPartition H))
    (hEquality : EqualityTransport E)
    (hAdjacency : AdjacencyTransport E G.Adj H.Adj)
    (hSizes : RelationSizeTransport E) :
    ExactGraphPairRefinementEquivalent G H :=
  E.exactGraphPairRefinementEquivalent_of_refines
    (graphStablePairPartition G) (graphStablePairPartition H) G H
    (graphStablePairPartition_refinesExactRounds G)
    (graphStablePairPartition_refinesExactRounds H)
    hEquality hAdjacency hSizes

end AlgebraicColorEquiv

end StablePairPartition

end ILGProof.PairRefinement
