import ILGProof.Finite.Stabilization
import ILGProof.PairRefinement.Stable
import Mathlib.Data.Fintype.OfMap
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Multiset.Filter

/-!
# Exact joint pair refinement

This file replaces the paper's informal `HASH` notation by an exact finite
object.  At an ordered pair `(x,y)`, one refinement round records the old
color together with the multiset

`[(color z y, color x z) : z in X]`.

Thus equality of new colors means literal equality of the old colors and of
the complete replacement-token multisets; there is no possibility of a hash
collision.  We also define iteration and partition stabilization, and prove
that a fixed point has precisely the token-multiplicity constancy required by
`StablePairPartition`.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v w q r

variable {X : Type u} {C : Type v} {D : Type w} [Fintype X]

/-- The exact finite multiset of ordered replacement tokens at `(x,y)`.

The first component is the color of `(z,y)` and the second is the color of
`(x,z)`, matching the component order in the paper.
-/
def replacementTokenMultiset (color : X -> X -> C) (x y : X) : Multiset (C × C) :=
  (Finset.univ : Finset X).val.map fun z => (color z y, color x z)

/-- Counting a token in the exact replacement multiset gives the
`tokenMultiplicity` used by `StablePairPartition`.
-/
theorem replacementTokenMultiset_count [DecidableEq C]
    (color : X -> X -> C) (alpha beta : C) (x y : X) :
    (replacementTokenMultiset color x y).count (alpha, beta) =
      tokenMultiplicity color alpha beta x y := by
  simp [replacementTokenMultiset, Multiset.count_map, tokenMultiplicity,
    Finset.card, Finset.filter_val, eq_comm]

/-- One collision-free joint pair-refinement round.  A new color is the old
color paired with the complete finite multiset of replacement tokens.
-/
def exactJointRefinement (color : X -> X -> C) :
    X -> X -> C × Multiset (C × C) :=
  fun x y => (color x y, replacementTokenMultiset color x y)

@[simp]
theorem exactJointRefinement_fst (color : X -> X -> C) (x y : X) :
    (exactJointRefinement color x y).1 = color x y := rfl

@[simp]
theorem exactJointRefinement_snd (color : X -> X -> C) (x y : X) :
    (exactJointRefinement color x y).2 = replacementTokenMultiset color x y := rfl

/-- Equality of exact refined colors is exactly equality of the old color and
of the full replacement-token multiset.
-/
theorem exactJointRefinement_eq_iff (color : X -> X -> C)
    (x y x' y' : X) :
    exactJointRefinement color x y = exactJointRefinement color x' y' ↔
      color x y = color x' y' ∧
        replacementTokenMultiset color x y =
          replacementTokenMultiset color x' y' := by
  simp [exactJointRefinement]

/-- Exact refinement never merges two old color classes.
-/
theorem color_eq_of_exactJointRefinement_eq (color : X -> X -> C)
    {x y x' y' : X}
    (h : exactJointRefinement color x y = exactJointRefinement color x' y') :
    color x y = color x' y' :=
  congrArg Prod.fst h

/-- Two pair colorings induce the same partition of ordered pairs.

Their codomain types may differ; only equality classes on `X × X` matter.
-/
def SamePairPartition (color : X -> X -> C) (color' : X -> X -> D) : Prop :=
  forall {x y x' y' : X},
    color x y = color x' y' ↔ color' x y = color' x' y'

omit [Fintype X] in
/-- Equality of induced pair partitions is symmetric.
-/
theorem SamePairPartition.symm {color : X -> X -> C} {color' : X -> X -> D}
    (h : SamePairPartition color color') : SamePairPartition color' color := by
  intro x y x' y'
  exact Iff.symm (h (x := x) (y := y) (x' := x') (y' := y'))

/-- Under a relabeling that preserves all color classes, token multiplicities
at realized corresponding colors agree exactly.
-/
theorem tokenMultiplicity_eq_of_samePairPartition
    [DecidableEq C] [DecidableEq D]
    {color : X -> X -> C} {color' : X -> X -> D}
    (h : SamePairPartition color color')
    (u v r s x y : X) :
    tokenMultiplicity color' (color' u v) (color' r s) x y =
      tokenMultiplicity color (color u v) (color r s) x y := by
  unfold tokenMultiplicity
  apply congrArg Finset.card
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨halpha, hbeta⟩
    exact ⟨h.mpr halpha, h.mpr hbeta⟩
  · rintro ⟨halpha, hbeta⟩
    exact ⟨h.mp halpha, h.mp hbeta⟩

/-- A token whose first color is not realized has multiplicity zero.
-/
theorem tokenMultiplicity_eq_zero_of_left_not_realized [DecidableEq C]
    (color : X -> X -> C) (alpha beta : C)
    (halpha : forall u v, color u v ≠ alpha) (x y : X) :
    tokenMultiplicity color alpha beta x y = 0 := by
  unfold tokenMultiplicity
  rw [Finset.card_eq_zero]
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    Finset.notMem_empty, iff_false]
  exact fun h => halpha z y h.1

/-- A token whose second color is not realized has multiplicity zero.
-/
theorem tokenMultiplicity_eq_zero_of_right_not_realized [DecidableEq C]
    (color : X -> X -> C) (alpha beta : C)
    (hbeta : forall u v, color u v ≠ beta) (x y : X) :
    tokenMultiplicity color alpha beta x y = 0 := by
  unfold tokenMultiplicity
  rw [Finset.card_eq_zero]
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    Finset.notMem_empty, iff_false]
  exact fun h => hbeta x z h.2

/-- An equality of exact refined colors transports across any relabeling that
preserves the current color classes.
-/
theorem exactJointRefinement_eq_of_samePairPartition
    {color : X -> X -> C} {color' : X -> X -> D}
    (h : SamePairPartition color color') {x y x' y' : X}
    (hrefined : exactJointRefinement color x y =
      exactJointRefinement color x' y') :
    exactJointRefinement color' x y =
      exactJointRefinement color' x' y' := by
  classical
  rw [exactJointRefinement_eq_iff] at hrefined ⊢
  refine ⟨h.mp hrefined.1, Multiset.ext.mpr ?_⟩
  rintro ⟨alpha, beta⟩
  rw [replacementTokenMultiset_count, replacementTokenMultiset_count]
  by_cases halpha : exists u v, color' u v = alpha
  · obtain ⟨u, v, rfl⟩ := halpha
    by_cases hbeta : exists r s, color' r s = beta
    · obtain ⟨r, s, rfl⟩ := hbeta
      rw [tokenMultiplicity_eq_of_samePairPartition h,
        tokenMultiplicity_eq_of_samePairPartition h]
      have hcount := congrArg
        (fun m => m.count (color u v, color r s)) hrefined.2
      simpa only [replacementTokenMultiset_count] using hcount
    · have hnot : forall r s, color' r s ≠ beta := by
        intro r s hrs
        exact hbeta ⟨r, s, hrs⟩
      rw [tokenMultiplicity_eq_zero_of_right_not_realized
        color' (color' u v) beta hnot,
        tokenMultiplicity_eq_zero_of_right_not_realized
          color' (color' u v) beta hnot]
  · have hnot : forall u v, color' u v ≠ alpha := by
      intro u v huv
      exact halpha ⟨u, v, huv⟩
    rw [tokenMultiplicity_eq_zero_of_left_not_realized
      color' alpha beta hnot,
      tokenMultiplicity_eq_zero_of_left_not_realized
        color' alpha beta hnot]

/-- Exact refinement depends only on the partition into current color
classes, not on the names or types used for those colors.
-/
theorem samePairPartition_exactJointRefinement
    {color : X -> X -> C} {color' : X -> X -> D}
    (h : SamePairPartition color color') :
    SamePairPartition (exactJointRefinement color)
      (exactJointRefinement color') := by
  intro x y x' y'
  constructor
  · intro hrefined
    exact exactJointRefinement_eq_of_samePairPartition
      (X := X) (C := C) (D := D) (color := color) (color' := color')
      h hrefined
  · intro hrefined
    exact exactJointRefinement_eq_of_samePairPartition
      (X := X) (C := D) (D := C) (color := color') (color' := color)
      (SamePairPartition.symm (X := X) (C := C) (D := D)
        (color := color) (color' := color') h) hrefined

/-- The subtype of colors that actually occur on an ordered pair.
-/
def RealizedPairColor (color : X -> X -> C) :=
  Set.range (fun p : X × X => color p.1 p.2)

/-- Any pair coloring can be restricted canonically to its realized colors.
-/
def realizedPairColoring (color : X -> X -> C) (x y : X) :
    RealizedPairColor color :=
  ⟨color x y, ⟨(x, y), rfl⟩⟩

omit [Fintype X] in
/-- The canonical coloring by realized colors is surjective by construction.
-/
theorem realizedPairColoring_surjective (color : X -> X -> C) :
    Function.Surjective
      (fun p : X × X => realizedPairColoring color p.1 p.2) := by
  rintro ⟨c, ⟨⟨x, y⟩, hxy⟩⟩
  refine ⟨(x, y), ?_⟩
  apply Subtype.ext
  exact hxy

/-- The realized color type is finite because it is the image of the finite
set `X × X`.
-/
instance realizedPairColorFintype [DecidableEq C] (color : X -> X -> C) :
    Fintype (RealizedPairColor color) :=
  Fintype.ofSurjective
    (fun p : X × X => realizedPairColoring color p.1 p.2)
    (realizedPairColoring_surjective color)

/-- Restricting the codomain to realized colors does not change any
replacement-token multiplicity.
-/
theorem tokenMultiplicity_realizedPairColoring [DecidableEq C]
    (color : X -> X -> C) (alpha beta : RealizedPairColor color) (x y : X) :
    tokenMultiplicity (realizedPairColoring color) alpha beta x y =
      tokenMultiplicity color alpha.1 beta.1 x y := by
  unfold tokenMultiplicity
  apply congrArg Finset.card
  ext z
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨halpha, hbeta⟩
    exact ⟨congrArg Subtype.val halpha, congrArg Subtype.val hbeta⟩
  · rintro ⟨halpha, hbeta⟩
    constructor
    · apply Subtype.ext
      exact halpha
    · apply Subtype.ext
      exact hbeta

/-- A pair coloring is a fixed point when one more exact joint-refinement
round induces the same partition of `X × X`.
-/
def IsExactFixedPoint (color : X -> X -> C) : Prop :=
  SamePairPartition color (exactJointRefinement color)

/-- Once exact refinement reaches a fixed partition, applying one further
round also yields a fixed partition.
-/
theorem isExactFixedPoint_exactJointRefinement
    (color : X -> X -> C) (hfixed : IsExactFixedPoint color) :
    IsExactFixedPoint (exactJointRefinement color) :=
  samePairPartition_exactJointRefinement hfixed

/-- At an exact fixed point, equal colors have equal multiplicities of every
ordered replacement token.
-/
theorem tokenMultiplicity_eq_of_isExactFixedPoint [DecidableEq C]
    (color : X -> X -> C) (hfixed : IsExactFixedPoint color)
    {x y x' y' : X} (hcolor : color x y = color x' y')
    (alpha beta : C) :
    tokenMultiplicity color alpha beta x y =
      tokenMultiplicity color alpha beta x' y' := by
  have hrefined :
      exactJointRefinement color x y = exactJointRefinement color x' y' :=
    hfixed.mp hcolor
  have htokens :
      replacementTokenMultiset color x y =
        replacementTokenMultiset color x' y' :=
    congrArg Prod.snd hrefined
  calc
    tokenMultiplicity color alpha beta x y =
        (replacementTokenMultiset color x y).count (alpha, beta) :=
      (replacementTokenMultiset_count color alpha beta x y).symm
    _ = (replacementTokenMultiset color x' y').count (alpha, beta) := by
      rw [htokens]
    _ = tokenMultiplicity color alpha beta x' y' :=
      replacementTokenMultiset_count color alpha beta x' y'

/-- Exact fixed points are equivalently characterized by constancy of every
replacement-token multiplicity on each current color class.
-/
theorem isExactFixedPoint_iff_tokenMultiplicityStable [DecidableEq C]
    (color : X -> X -> C) :
    IsExactFixedPoint color ↔
      forall {x y x' y' : X}, color x y = color x' y' ->
        forall alpha beta : C,
          tokenMultiplicity color alpha beta x y =
            tokenMultiplicity color alpha beta x' y' := by
  constructor
  · intro hfixed x y x' y' hcolor alpha beta
    exact tokenMultiplicity_eq_of_isExactFixedPoint
      color hfixed hcolor alpha beta
  · intro hstable x y x' y'
    constructor
    · intro hcolor
      rw [exactJointRefinement_eq_iff]
      refine ⟨hcolor, Multiset.ext.mpr ?_⟩
      rintro ⟨alpha, beta⟩
      rw [replacementTokenMultiset_count, replacementTokenMultiset_count]
      exact hstable hcolor alpha beta
    · exact color_eq_of_exactJointRefinement_eq color

/-- A surjective exact fixed-point coloring supplies all fields of the
abstract stable pair partition used in Appendix A.1.
-/
def stablePairPartitionOfExactFixedPoint [DecidableEq C]
    (color : X -> X -> C)
    (color_surjective : Function.Surjective
      (fun p : X × X => color p.1 p.2))
    (hfixed : IsExactFixedPoint color) : StablePairPartition X C where
  color := color
  color_surjective := color_surjective
  token_stable := by
    intro x y x' y' hcolor alpha beta
    exact tokenMultiplicity_eq_of_isExactFixedPoint
      color hfixed hcolor alpha beta

/-- Every exact fixed point yields a stable pair partition without a separate
surjectivity assumption, by restricting its codomain to realized colors.
-/
def realizedStablePairPartitionOfExactFixedPoint [DecidableEq C]
    (color : X -> X -> C) (hfixed : IsExactFixedPoint color) :
    StablePairPartition X (RealizedPairColor color) where
  color := realizedPairColoring color
  color_surjective := realizedPairColoring_surjective color
  token_stable := by
    intro x y x' y' hcolor alpha beta
    have hbase : color x y = color x' y' :=
      congrArg Subtype.val hcolor
    rw [tokenMultiplicity_realizedPairColoring,
      tokenMultiplicity_realizedPairColoring]
    exact tokenMultiplicity_eq_of_isExactFixedPoint
      color hfixed hbase alpha.1 beta.1

/-- The color type obtained after `t` exact refinement rounds.
-/
def IteratedExactColor (C : Type v) : Nat -> Type v
  | 0 => C
  | t + 1 =>
      IteratedExactColor C t ×
        Multiset (IteratedExactColor C t × IteratedExactColor C t)

/-- Exact color types retain decidable equality through every finite round.
-/
instance iteratedExactColorDecidableEq [DecidableEq C] (t : Nat) :
    DecidableEq (IteratedExactColor C t) := by
  induction t with
  | zero => simpa [IteratedExactColor] using (inferInstance : DecidableEq C)
  | succ t ih =>
      simpa [IteratedExactColor] using
        (inferInstance : DecidableEq
          (IteratedExactColor C t ×
            Multiset (IteratedExactColor C t × IteratedExactColor C t)))

/-- The exact pair coloring at a specified finite refinement round.
-/
def iteratedExactRefinement [DecidableEq C]
    (initial : X -> X -> C) :
    (t : Nat) -> X -> X -> IteratedExactColor C t
  | 0 => initial
  | t + 1 => exactJointRefinement (iteratedExactRefinement initial t)

/-- Exact refinement has stabilized at round `t` when rounds `t` and `t+1`
induce the same partition of ordered pairs.
-/
def ExactRefinementStabilizesAt [DecidableEq C]
    (initial : X -> X -> C) (t : Nat) : Prop :=
  SamePairPartition (iteratedExactRefinement initial t)
    (iteratedExactRefinement initial (t + 1))

/-- The finite equality relation induced by a pair coloring, encoded as a
finset of pairs of ordered pairs.
-/
def pairColorEqualityFinset [DecidableEq C] (color : X -> X -> C) :
    Finset ((X × X) × (X × X)) :=
  Finset.univ.filter fun q =>
    color q.1.1 q.1.2 = color q.2.1 q.2.2

/-- Equality of the finite equality-relation encodings is equivalent to the
two colorings inducing the same pair partition.
-/
theorem samePairPartition_iff_equalityFinset_eq
    [DecidableEq C] [DecidableEq D]
    (color : X -> X -> C) (color' : X -> X -> D) :
    SamePairPartition color color' ↔
      pairColorEqualityFinset color = pairColorEqualityFinset color' := by
  constructor
  · intro hpartition
    ext q
    rcases q with ⟨⟨x, y⟩, ⟨x', y'⟩⟩
    simp only [pairColorEqualityFinset, Finset.mem_filter,
      Finset.mem_univ, true_and]
    exact hpartition
  · intro heq x y x' y'
    have hmem := Finset.ext_iff.mp heq ((x, y), (x', y'))
    simpa only [pairColorEqualityFinset, Finset.mem_filter,
      Finset.mem_univ, true_and] using hmem

/-- The equality relation can only shrink in an exact refinement round.
-/
theorem pairColorEqualityFinset_exactJointRefinement_subset
    [DecidableEq C] (color : X -> X -> C) :
    pairColorEqualityFinset (exactJointRefinement color) ⊆
      pairColorEqualityFinset color := by
  intro q hq
  rcases q with ⟨⟨x, y⟩, ⟨x', y'⟩⟩
  simp only [pairColorEqualityFinset, Finset.mem_filter,
    Finset.mem_univ, true_and] at hq ⊢
  exact color_eq_of_exactJointRefinement_eq color hq

/-- Consequently, equality relations form a descending chain over the exact
finite refinement rounds.
-/
theorem iteratedEqualityFinset_succ_subset [DecidableEq C]
    (initial : X -> X -> C) (t : Nat) :
    pairColorEqualityFinset (iteratedExactRefinement initial (t + 1)) ⊆
      pairColorEqualityFinset (iteratedExactRefinement initial t) := by
  intro q hq
  rcases q with ⟨⟨x, y⟩, ⟨x', y'⟩⟩
  simp only [pairColorEqualityFinset, Finset.mem_filter,
    Finset.mem_univ, true_and] at hq ⊢
  apply color_eq_of_exactJointRefinement_eq
    (iteratedExactRefinement initial t)
  exact hq

/-- Exact joint pair refinement on a finite vertex set always reaches a
stable partition after finitely many rounds.
-/
theorem exists_exactRefinementStabilizesAt [DecidableEq C]
    (initial : X -> X -> C) :
    exists t, ExactRefinementStabilizesAt initial t := by
  classical
  obtain ⟨t, ht⟩ := ILGProof.Finite.exists_eq_succ_of_antitone_finset
    (fun t => pairColorEqualityFinset (iteratedExactRefinement initial t))
    (iteratedEqualityFinset_succ_subset initial)
  refine ⟨t, (samePairPartition_iff_equalityFinset_eq
    (iteratedExactRefinement initial t)
    (iteratedExactRefinement initial (t + 1))).mpr ?_⟩
  exact ht.symm

/-- Stabilization at round `t` is the fixed-point property for the coloring
present at round `t`.
-/
theorem exactRefinementStabilizesAt_iff [DecidableEq C]
    (initial : X -> X -> C) (t : Nat) :
    ExactRefinementStabilizesAt initial t ↔
      IsExactFixedPoint (iteratedExactRefinement initial t) := by
  rfl

/-- Stabilization persists to the next exact refinement round.
-/
theorem ExactRefinementStabilizesAt.succ [DecidableEq C]
    {initial : X -> X -> C} {t : Nat}
    (hstable : ExactRefinementStabilizesAt initial t) :
    ExactRefinementStabilizesAt initial (t + 1) := by
  apply (exactRefinementStabilizesAt_iff initial (t + 1)).mpr
  change IsExactFixedPoint
    (exactJointRefinement (iteratedExactRefinement initial t))
  exact isExactFixedPoint_exactJointRefinement
    (iteratedExactRefinement initial t)
    ((exactRefinementStabilizesAt_iff initial t).mp hstable)

/-- Stabilization persists through any finite number of later rounds.
-/
theorem ExactRefinementStabilizesAt.add [DecidableEq C]
    {initial : X -> X -> C} {t : Nat}
    (hstable : ExactRefinementStabilizesAt initial t) (k : Nat) :
    ExactRefinementStabilizesAt initial (t + k) := by
  induction k with
  | zero =>
      rw [Nat.add_zero]
      exact hstable
  | succ k ih =>
      rw [Nat.add_succ]
      exact ih.succ

/-- Stabilization therefore persists to every later round.
-/
theorem ExactRefinementStabilizesAt.of_le [DecidableEq C]
    {initial : X -> X -> C} {t s : Nat}
    (hstable : ExactRefinementStabilizesAt initial t) (hts : t ≤ s) :
    ExactRefinementStabilizesAt initial s := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hts
  exact hstable.add k

/-- Two exact refinements on finite domains have a common round at which
both partitions are stable.
-/
theorem exists_common_exactRefinementStabilizesAt
    {Y : Type q} {E : Type r} [Fintype Y]
    [DecidableEq C] [DecidableEq E]
    (initial : X -> X -> C) (initial' : Y -> Y -> E) :
    exists t,
      ExactRefinementStabilizesAt initial t ∧
        ExactRefinementStabilizesAt initial' t := by
  obtain ⟨t, ht⟩ := exists_exactRefinementStabilizesAt initial
  obtain ⟨s, hs⟩ := exists_exactRefinementStabilizesAt initial'
  refine ⟨max t s, ht.of_le (Nat.le_max_left t s), ?_⟩
  exact hs.of_le (Nat.le_max_right t s)

/-- A stabilized, surjective round of exact refinement yields the stable pair
partition consumed by the intersection-number development.
-/
def stablePairPartitionOfStabilizedRound [DecidableEq C]
    (initial : X -> X -> C) (t : Nat)
    (color_surjective : Function.Surjective
      (fun p : X × X =>
        iteratedExactRefinement initial t p.1 p.2))
    (hstable : ExactRefinementStabilizesAt initial t) :
    StablePairPartition X (IteratedExactColor C t) :=
  stablePairPartitionOfExactFixedPoint
    (iteratedExactRefinement initial t) color_surjective
    ((exactRefinementStabilizesAt_iff initial t).mp hstable)

/-- The canonical usable form of a stabilized round: restrict to the realized
round-`t` colors, so surjectivity and finiteness of the color type are
automatic.
-/
def realizedStablePairPartitionOfStabilizedRound [DecidableEq C]
    (initial : X -> X -> C) (t : Nat)
    (hstable : ExactRefinementStabilizesAt initial t) :
    StablePairPartition X
      (RealizedPairColor (iteratedExactRefinement initial t)) :=
  realizedStablePairPartitionOfExactFixedPoint
    (iteratedExactRefinement initial t)
    ((exactRefinementStabilizesAt_iff initial t).mp hstable)

/-- A chosen round at which the exact finite refinement has stabilized.
-/
noncomputable def exactStabilizationRound [DecidableEq C]
    (initial : X -> X -> C) : Nat :=
  Classical.choose (exists_exactRefinementStabilizesAt initial)

/-- The chosen stabilization round really is stable.
-/
theorem exactRefinementStabilizesAt_exactStabilizationRound [DecidableEq C]
    (initial : X -> X -> C) :
    ExactRefinementStabilizesAt initial (exactStabilizationRound initial) :=
  Classical.choose_spec (exists_exactRefinementStabilizesAt initial)

/-- End-to-end construction of the stable pair partition generated by exact
joint pair refinement from an arbitrary finite initial coloring.
-/
noncomputable def stablePairPartitionOfExactRefinement [DecidableEq C]
    (initial : X -> X -> C) :
    StablePairPartition X
      (RealizedPairColor
        (iteratedExactRefinement initial (exactStabilizationRound initial))) :=
  realizedStablePairPartitionOfStabilizedRound initial
    (exactStabilizationRound initial)
    (exactRefinementStabilizesAt_exactStabilizationRound initial)

end ILGProof.PairRefinement
