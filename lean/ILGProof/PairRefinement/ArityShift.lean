import ILGProof.Framework.DirectILG
import ILGProof.PairRefinement.InitialProfileCertificate

/-!
# The exact 3-WL / 2-FWL arity shift

This module proves the arity-shift theorem for exact refinement: two finite
graphs have equal separate-coordinate `3`-tuple refinement signatures at
every round exactly when they are exact pair/2-FWL equivalent.  This is the
standard equivalence in graph-distinguishing power between
separate-coordinate `3`-WL and `2`-FWL (Grohe 2017), here proved for the
literal collision-free presentations used throughout this development.

The tuple-color translations in both directions are round-synchronous and
fully constructive.  At graph-signature level, reconstructing the round-`t`
triple histogram uses the round-`(t + 1)` pair histogram, while the converse
uses round `t`; no stable partitions or coherent-algebra transport are
required.

* `pairColorsOfTupleColor` recovers, from the round-`s` separate-coordinate
  color of the triple `(x, y, z)`, the three round-`s` exact pair colors of
  `(x, y)`, `(x, z)`, and `(z, y)`.  The key observation is that each
  coordinate-replacement multiset of the triple determines, through the
  recursion, the *joint* replacement-token multiset of one of the pairs.
* `tupleColorOfPairColors` conversely rebuilds the round-`t`
  separate-coordinate triple color from the three round-`t` exact pair
  colors.  Here the joint token `(color z y, color x z)` of one pair
  supplies exactly the two coordinates that a separate replacement multiset
  of the triple needs at once, with the recursive transpose action
  `iteratedExactColorTranspose` mediating orientation.
* At graph level, `univTuple3_val_map` and `univProdPair_val_eq_bind`
  decompose the triple universe so that the round-`t` triple signature is a
  function of the round-`(t + 1)` pair histogram
  (`tripleCorrelation_eq_bind_histogram`), and conversely the pair histogram
  is recovered from the triple signature after cancelling one factor of
  `|X|` (`count_tupleSignature_pairProjection`).

The headline statement is
`exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent`.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

open ILGProof.Framework

universe u v

variable {X : Type u} {Y : Type v}

/-! ## Ordered triples as three-coordinate tuples -/

/-- The ordered triple `(x, y, z)` as a three-coordinate tuple. -/
def tripleTuple (x y z : X) : Tuple 3 X := ![x, y, z]

@[simp]
theorem tripleTuple_zero (x y z : X) : tripleTuple x y z 0 = x := rfl

@[simp]
theorem tripleTuple_one (x y z : X) : tripleTuple x y z 1 = y := rfl

@[simp]
theorem tripleTuple_two (x y z : X) : tripleTuple x y z 2 = z := rfl

/-- Every three-coordinate tuple is the triple of its coordinates. -/
theorem tripleTuple_eta (tuple : Tuple 3 X) :
    tripleTuple (tuple 0) (tuple 1) (tuple 2) = tuple := by
  funext i
  fin_cases i <;> rfl

@[simp]
theorem replaceCoordinate_tripleTuple_zero (x y z w : X) :
    replaceCoordinate (tripleTuple x y z) 0 w = tripleTuple w y z := by
  funext i
  fin_cases i <;> simp [replaceCoordinate, tripleTuple]

@[simp]
theorem replaceCoordinate_tripleTuple_one (x y z w : X) :
    replaceCoordinate (tripleTuple x y z) 1 w = tripleTuple x w z := by
  funext i
  fin_cases i <;> simp [replaceCoordinate, tripleTuple]

@[simp]
theorem replaceCoordinate_tripleTuple_two (x y z w : X) :
    replaceCoordinate (tripleTuple x y z) 2 w = tripleTuple x y w := by
  funext i
  fin_cases i <;> simp [replaceCoordinate, tripleTuple]

/-! ## Direction A: the triple color determines the three pair colors -/

/-- Recover the three exact pair colors of `(x, y)`, `(x, z)`, and `(z, y)`
from the round-`s` separate-coordinate color of the triple `(x, y, z)`.

At a successor round the coordinate-`2` replacement multiset consists of
triple colors of `(x, y, w)`; recursively extracting the pair colors of
`(w, y)` and `(x, w)` from each element rebuilds the joint replacement-token
multiset of the pair `(x, y)`, and similarly for the other two coordinates
after the recursive transpose. -/
def pairColorsOfTupleColor :
    (s : Nat) ->
      IteratedExactTupleColor 3 (GraphTupleAtomicColor 3) s ->
        IteratedExactColor GraphInitialColor s ×
          IteratedExactColor GraphInitialColor s ×
          IteratedExactColor GraphInitialColor s
  | 0, atomic => (atomic 0 1, atomic 0 2, atomic 2 1)
  | s + 1, color =>
      ((( pairColorsOfTupleColor s color.1).1,
          (color.2 2).map fun gamma =>
            ((pairColorsOfTupleColor s gamma).2.2,
              (pairColorsOfTupleColor s gamma).2.1)),
        ((pairColorsOfTupleColor s color.1).2.1,
          (color.2 1).map fun gamma =>
            (iteratedExactColorTranspose id s
                (pairColorsOfTupleColor s gamma).2.2,
              (pairColorsOfTupleColor s gamma).1)),
        ((pairColorsOfTupleColor s color.1).2.2,
          (color.2 0).map fun gamma =>
            ((pairColorsOfTupleColor s gamma).1,
              iteratedExactColorTranspose id s
                (pairColorsOfTupleColor s gamma).2.1)))

/-- The extraction is correct at every round: the separate-coordinate triple
color of `(x, y, z)` determines the exact pair colors of `(x, y)`, `(x, z)`,
and `(z, y)` at the same round. -/
theorem pairColorsOfTupleColor_exactGraphTupleColor
    [Fintype X] (G : SimpleGraph X) (s : Nat) (x y z : X) :
    pairColorsOfTupleColor s
        (exactGraphTupleColor (k := 3) G s (tripleTuple x y z)) =
      (iteratedExactRefinement (graphInitialColor G) s x y,
        iteratedExactRefinement (graphInitialColor G) s x z,
        iteratedExactRefinement (graphInitialColor G) s z y) := by
  induction s generalizing x y z with
  | zero =>
      simp [pairColorsOfTupleColor, exactGraphTupleColor,
        iteratedExactTupleRefinement, graphTupleAtomicColor,
        iteratedExactRefinement]
  | succ s ih =>
      have hstep :
          exactGraphTupleColor (k := 3) G (s + 1) (tripleTuple x y z) =
            (exactGraphTupleColor (k := 3) G s (tripleTuple x y z),
              tupleReplacementProfile
                (exactGraphTupleColor (k := 3) G s)
                (tripleTuple x y z)) := rfl
      rw [hstep]
      refine Prod.ext ?_ (Prod.ext ?_ ?_)
      · -- the pair `(x, y)` from the coordinate-`2` replacement multiset
        refine Prod.ext (congrArg (fun p => p.1) (ih x y z)) ?_
        change ((tupleReplacementProfile
            (exactGraphTupleColor (k := 3) G s)
            (tripleTuple x y z) 2).map _) =
          replacementTokenMultiset
            (iteratedExactRefinement (graphInitialColor G) s) x y
        unfold tupleReplacementProfile tupleReplacementMultiset
          replacementTokenMultiset
        rw [Multiset.map_map]
        refine Multiset.map_congr rfl ?_
        intro w _
        simp only [Function.comp_apply, replaceCoordinate_tripleTuple_two]
        rw [ih x y w]
      · -- the pair `(x, z)` from the coordinate-`1` replacement multiset
        refine Prod.ext (congrArg (fun p => p.2.1) (ih x y z)) ?_
        change ((tupleReplacementProfile
            (exactGraphTupleColor (k := 3) G s)
            (tripleTuple x y z) 1).map _) =
          replacementTokenMultiset
            (iteratedExactRefinement (graphInitialColor G) s) x z
        unfold tupleReplacementProfile tupleReplacementMultiset
          replacementTokenMultiset
        rw [Multiset.map_map]
        refine Multiset.map_congr rfl ?_
        intro w _
        simp only [Function.comp_apply, replaceCoordinate_tripleTuple_one]
        rw [ih x w z]
        change (iteratedExactColorTranspose id s
            (iteratedExactRefinement (graphInitialColor G) s z w),
          iteratedExactRefinement (graphInitialColor G) s x w) = _
        rw [← iteratedGraphColor_swap G s z w]
      · -- the pair `(z, y)` from the coordinate-`0` replacement multiset
        refine Prod.ext (congrArg (fun p => p.2.2) (ih x y z)) ?_
        change ((tupleReplacementProfile
            (exactGraphTupleColor (k := 3) G s)
            (tripleTuple x y z) 0).map _) =
          replacementTokenMultiset
            (iteratedExactRefinement (graphInitialColor G) s) z y
        unfold tupleReplacementProfile tupleReplacementMultiset
          replacementTokenMultiset
        rw [Multiset.map_map]
        refine Multiset.map_congr rfl ?_
        intro w _
        simp only [Function.comp_apply, replaceCoordinate_tripleTuple_zero]
        rw [ih w y z]
        change (iteratedExactRefinement (graphInitialColor G) s w y,
          iteratedExactColorTranspose id s
            (iteratedExactRefinement (graphInitialColor G) s w z)) = _
        rw [← iteratedGraphColor_swap G s w z]

/-! ## Direction B: the three pair colors determine the triple color -/

/-- The atomic triple matrix built from the three atomic pair colors of
`(x, y)`, `(x, z)`, and `(z, y)`.  Diagonal entries are always the diagonal
class, and the graph atomic color is symmetric. -/
def tripleAtomicOfPairColors
    (xy xz zy : GraphInitialColor) : GraphTupleAtomicColor 3 :=
  ![![.diagonal, xy, xz], ![xy, .diagonal, zy], ![xz, zy, .diagonal]]

/-- Rebuild the round-`t` separate-coordinate triple color of `(x, y, z)`
from the three round-`t` exact pair colors of `(x, y)`, `(x, z)`, and
`(z, y)`.

At a successor round, the joint replacement-token multiset of one pair
provides both pair colors that one separate coordinate-replacement multiset
of the triple needs simultaneously; the recursive transpose reorients
tokens where required. -/
def tupleColorOfPairColors :
    (t : Nat) ->
      IteratedExactColor GraphInitialColor t ×
        IteratedExactColor GraphInitialColor t ×
        IteratedExactColor GraphInitialColor t ->
        IteratedExactTupleColor 3 (GraphTupleAtomicColor 3) t
  | 0, colors => tripleAtomicOfPairColors colors.1 colors.2.1 colors.2.2
  | t + 1, colors =>
      (tupleColorOfPairColors t (colors.1.1, colors.2.1.1, colors.2.2.1),
        ![colors.2.2.2.map fun token =>
            tupleColorOfPairColors t
              (token.1, iteratedExactColorTranspose id t token.2,
                colors.2.2.1),
          colors.2.1.2.map fun token =>
            tupleColorOfPairColors t
              (token.2, colors.2.1.1,
                iteratedExactColorTranspose id t token.1),
          colors.1.2.map fun token =>
            tupleColorOfPairColors t (colors.1.1, token.2, token.1)])

/-- The atomic reconstruction is correct. -/
theorem tripleAtomicOfPairColors_graphTupleAtomicColor
    (G : SimpleGraph X) (x y z : X) :
    tripleAtomicOfPairColors
        (graphInitialColor G x y) (graphInitialColor G x z)
        (graphInitialColor G z y) =
      graphTupleAtomicColor G (tripleTuple x y z) := by
  have hdiag : forall w : X, graphInitialColor G w w = .diagonal :=
    fun w => (graphInitialColor_eq_diagonal_iff G w w).2 rfl
  funext i j
  fin_cases i <;> fin_cases j <;>
    simp [tripleAtomicOfPairColors, graphTupleAtomicColor, tripleTuple,
      hdiag, graphInitialColor_swap]

/-- The reconstruction is correct at every round: the three exact pair
colors of `(x, y)`, `(x, z)`, and `(z, y)` determine the
separate-coordinate triple color of `(x, y, z)` at the same round. -/
theorem tupleColorOfPairColors_exactGraphTupleColor
    [Fintype X] (G : SimpleGraph X) (t : Nat) (x y z : X) :
    tupleColorOfPairColors t
        (iteratedExactRefinement (graphInitialColor G) t x y,
          iteratedExactRefinement (graphInitialColor G) t x z,
          iteratedExactRefinement (graphInitialColor G) t z y) =
      exactGraphTupleColor (k := 3) G t (tripleTuple x y z) := by
  induction t generalizing x y z with
  | zero =>
      exact tripleAtomicOfPairColors_graphTupleAtomicColor G x y z
  | succ t ih =>
      refine Prod.ext ?_ ?_
      · exact ih x y z
      · funext i
        fin_cases i
        · -- coordinate `0`: tokens of the pair `(z, y)`
          change (replacementTokenMultiset
              (iteratedExactRefinement (graphInitialColor G) t) z y).map _ =
            tupleReplacementMultiset
              (exactGraphTupleColor (k := 3) G t) (tripleTuple x y z) 0
          unfold replacementTokenMultiset tupleReplacementMultiset
          rw [Multiset.map_map]
          refine Multiset.map_congr rfl ?_
          intro w _
          simp only [Function.comp_apply, replaceCoordinate_tripleTuple_zero]
          rw [← iteratedGraphColor_swap G t z w]
          exact ih w y z
        · -- coordinate `1`: tokens of the pair `(x, z)`
          change (replacementTokenMultiset
              (iteratedExactRefinement (graphInitialColor G) t) x z).map _ =
            tupleReplacementMultiset
              (exactGraphTupleColor (k := 3) G t) (tripleTuple x y z) 1
          unfold replacementTokenMultiset tupleReplacementMultiset
          rw [Multiset.map_map]
          refine Multiset.map_congr rfl ?_
          intro w _
          simp only [Function.comp_apply, replaceCoordinate_tripleTuple_one]
          rw [← iteratedGraphColor_swap G t w z]
          exact ih x w z
        · -- coordinate `2`: tokens of the pair `(x, y)`
          change (replacementTokenMultiset
              (iteratedExactRefinement (graphInitialColor G) t) x y).map _ =
            tupleReplacementMultiset
              (exactGraphTupleColor (k := 3) G t) (tripleTuple x y z) 2
          unfold replacementTokenMultiset tupleReplacementMultiset
          rw [Multiset.map_map]
          refine Multiset.map_congr rfl ?_
          intro w _
          simp only [Function.comp_apply, replaceCoordinate_tripleTuple_two]
          exact ih x y w

/-! ## Decomposing the triple universe -/

/-- Ordered triples are pairs of an ordered pair and one further vertex. -/
def tripleProdEquiv : ((X × X) × X) ≃ Tuple 3 X where
  toFun q := tripleTuple q.1.1 q.1.2 q.2
  invFun tuple := ((tuple 0, tuple 1), tuple 2)
  left_inv _ := rfl
  right_inv tuple := tripleTuple_eta tuple

/-- Re-index a triple-universe multiset image over pair-and-vertex data. -/
theorem univTuple3_val_map {C : Type v} [Fintype X]
    (phi : Tuple 3 X -> C) :
    (Finset.univ : Finset (Tuple 3 X)).val.map phi =
      (Finset.univ : Finset ((X × X) × X)).val.map
        (fun q => phi (tripleTuple q.1.1 q.1.2 q.2)) := by
  rw [← Finset.map_univ_equiv (tripleProdEquiv (X := X)), Finset.map_val,
    Multiset.map_map]
  rfl

/-- The pair-and-vertex universe as an iterated union over ordered pairs. -/
theorem univProdPair_val_eq_bind [Fintype X] :
    (Finset.univ : Finset ((X × X) × X)).val =
      (Finset.univ : Finset (X × X)).val.bind
        (fun p => (Finset.univ : Finset X).val.map (Prod.mk p)) := by
  rw [← Finset.univ_product_univ, Finset.product_val]
  rfl

/-! ## Graph level, direction A: the triple signature determines the pair
histogram -/

/-- Projecting the round-`s` triple signature to first extracted pair colors
counts every pair color once for each choice of the free third vertex. -/
theorem count_tupleSignature_pairProjection [Fintype X]
    (G : SimpleGraph X) (s : Nat)
    (gamma : IteratedExactColor GraphInitialColor s) :
    ((exactGraphTupleSignature (k := 3) G s).map
        (fun c => (pairColorsOfTupleColor s c).1)).count gamma =
      Fintype.card X *
        (pairColorHistogram
          (iteratedExactRefinement (graphInitialColor G) s)).count gamma := by
  have hproject : (exactGraphTupleSignature (k := 3) G s).map
      (fun c => (pairColorsOfTupleColor s c).1) =
      (Finset.univ : Finset ((X × X) × X)).val.map (fun q =>
        iteratedExactRefinement (graphInitialColor G) s q.1.1 q.1.2) := by
    unfold exactGraphTupleSignature tupleColorSignature
    rw [Multiset.map_map, univTuple3_val_map]
    refine Multiset.map_congr rfl fun q _ => ?_
    simp only [Function.comp_apply]
    exact congrArg Prod.fst
      (pairColorsOfTupleColor_exactGraphTupleColor G s q.1.1 q.1.2 q.2)
  rw [hproject, univProdPair_val_eq_bind, Multiset.map_bind,
    Multiset.count_bind]
  have hinner : ((Finset.univ : Finset (X × X)).val.map fun p =>
      Multiset.count gamma
        (((Finset.univ : Finset X).val.map (Prod.mk p)).map fun q =>
          iteratedExactRefinement (graphInitialColor G) s q.1.1 q.1.2)) =
      ((Finset.univ : Finset (X × X)).val.map fun p =>
        if iteratedExactRefinement (graphInitialColor G) s p.1 p.2 = gamma
          then Fintype.card X else 0) := by
    refine Multiset.map_congr rfl fun p _ => ?_
    rw [Multiset.map_map]
    have hconst : ((Finset.univ : Finset X).val.map
        ((fun q : (X × X) × X =>
            iteratedExactRefinement (graphInitialColor G) s q.1.1 q.1.2) ∘
          Prod.mk p)) =
        (Finset.univ : Finset X).val.map fun _ =>
          iteratedExactRefinement (graphInitialColor G) s p.1 p.2 :=
      Multiset.map_congr rfl fun z _ => rfl
    rw [hconst, Multiset.map_const', Multiset.count_replicate]
    have hcard : ((Finset.univ : Finset X).val.card) = Fintype.card X := by
      rw [← Finset.card_def, Finset.card_univ]
    rw [hcard]
  rw [hinner]
  change (∑ p ∈ (Finset.univ : Finset (X × X)),
      if iteratedExactRefinement (graphInitialColor G) s p.1 p.2 = gamma
        then Fintype.card X else 0) = _
  rw [← Finset.sum_filter, Finset.sum_const, smul_eq_mul, mul_comm]
  refine congrArg (fun m => Fintype.card X * m) ?_
  rw [pairColorHistogram_count]
  rfl

/-- Equal triple signatures force equal vertex counts. -/
theorem card_eq_of_tupleThreeEquivalent [Fintype X] [Fintype Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (h : ExactGraphTupleRefinementEquivalent (k := 3) G H) :
    Fintype.card X = Fintype.card Y := by
  have hcard := congrArg Multiset.card (h 0)
  unfold exactGraphTupleSignature tupleColorSignature at hcard
  rw [Multiset.card_map, Multiset.card_map, ← Finset.card_def,
    ← Finset.card_def, Finset.card_univ, Finset.card_univ] at hcard
  have hpow : Fintype.card X ^ 3 = Fintype.card Y ^ 3 := by
    simpa [Fintype.card_fun, Fintype.card_fin] using hcard
  exact Nat.pow_left_injective (by norm_num) hpow

/-- Direction A of the arity shift: separate-coordinate triple equivalence
implies exact pair/2-FWL equivalence. -/
theorem pairRefinementEquivalent_of_tupleThreeEquivalent
    [Fintype X] [Fintype Y] {G : SimpleGraph X} {H : SimpleGraph Y}
    (h : ExactGraphTupleRefinementEquivalent (k := 3) G H) :
    ExactGraphPairRefinementEquivalent G H := by
  have hcard := card_eq_of_tupleThreeEquivalent h
  intro s gamma
  rw [roundColorMultiplicity, roundColorMultiplicity,
    ← pairColorHistogram_count, ← pairColorHistogram_count]
  rcases Nat.eq_zero_or_pos (Fintype.card X) with hzero | hpos
  · have hemptyX : (pairColorHistogram
        (iteratedExactRefinement (graphInitialColor G) s)).card = 0 := by
      rw [pairColorHistogram, Multiset.card_map, ← Finset.card_def,
        Finset.card_univ, Fintype.card_prod, hzero]
    have hemptyY : (pairColorHistogram
        (iteratedExactRefinement (graphInitialColor H) s)).card = 0 := by
      rw [pairColorHistogram, Multiset.card_map, ← Finset.card_def,
        Finset.card_univ, Fintype.card_prod, ← hcard, hzero]
    rw [Multiset.card_eq_zero.1 hemptyX, Multiset.card_eq_zero.1 hemptyY]
  · have hmapped := congrArg
      (fun m => Multiset.count gamma
        (Multiset.map (fun c => (pairColorsOfTupleColor s c).1) m)) (h s)
    rw [count_tupleSignature_pairProjection G s gamma,
      count_tupleSignature_pairProjection H s gamma, ← hcard] at hmapped
    exact Nat.eq_of_mul_eq_mul_left hpos hmapped

/-! ## Graph level, direction B: the pair histogram determines the triple
signature -/

/-- The multiset, over all ordered triples, of the three exact pair colors
read off at `(x, y)`, `(x, z)`, and `(z, y)`. -/
noncomputable def tripleCorrelation [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    Multiset (IteratedExactColor GraphInitialColor t ×
      IteratedExactColor GraphInitialColor t ×
      IteratedExactColor GraphInitialColor t) :=
  (Finset.univ : Finset ((X × X) × X)).val.map fun q =>
    (iteratedExactRefinement (graphInitialColor G) t q.1.1 q.1.2,
      iteratedExactRefinement (graphInitialColor G) t q.1.1 q.2,
      iteratedExactRefinement (graphInitialColor G) t q.2 q.1.2)

/-- The triple signature is the image of the correlation multiset under the
uniform reconstruction map. -/
theorem exactGraphTupleSignature_eq_map_tripleCorrelation [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    exactGraphTupleSignature (k := 3) G t =
      (tripleCorrelation G t).map (tupleColorOfPairColors t) := by
  unfold exactGraphTupleSignature tupleColorSignature tripleCorrelation
  rw [univTuple3_val_map, Multiset.map_map]
  refine Multiset.map_congr rfl fun q _ => ?_
  simp only [Function.comp_apply]
  exact (tupleColorOfPairColors_exactGraphTupleColor
    G t q.1.1 q.1.2 q.2).symm

/-- The correlation multiset at round `t` is determined by the pair-color
histogram at round `t + 1`: each round-`(t + 1)` pair color contributes its
own previous color paired with each of its joint replacement tokens. -/
theorem tripleCorrelation_eq_bind_histogram [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    tripleCorrelation G t =
      (pairColorHistogram
          (iteratedExactRefinement (graphInitialColor G) (t + 1))).bind
        fun c => c.2.map fun token => (c.1, token.2, token.1) := by
  unfold tripleCorrelation pairColorHistogram
  rw [Multiset.bind_map, univProdPair_val_eq_bind, Multiset.map_bind]
  refine Multiset.bind_congr fun p _ => ?_
  rw [Multiset.map_map]
  change _ = (replacementTokenMultiset
      (iteratedExactRefinement (graphInitialColor G) t) p.1 p.2).map _
  unfold replacementTokenMultiset
  rw [Multiset.map_map]
  rfl

/-- Direction B of the arity shift: exact pair/2-FWL equivalence implies
separate-coordinate triple equivalence. -/
theorem tupleThreeEquivalent_of_pairRefinementEquivalent
    [Fintype X] [Fintype Y] {G : SimpleGraph X} {H : SimpleGraph Y}
    (h : ExactGraphPairRefinementEquivalent G H) :
    ExactGraphTupleRefinementEquivalent (k := 3) G H := by
  intro t
  rw [exactGraphTupleSignature_eq_map_tripleCorrelation G t,
    exactGraphTupleSignature_eq_map_tripleCorrelation H t,
    tripleCorrelation_eq_bind_histogram G t,
    tripleCorrelation_eq_bind_histogram H t,
    pairColorHistogram_eq_of_pairFWLEquivalent h (t + 1)]

/-! ## The arity-shift theorem -/

/-- **The exact 3-WL / 2-FWL arity shift.**  Two finite graphs have equal
separate-coordinate `3`-tuple refinement signatures at every round exactly
when they are exact pair/2-FWL equivalent. -/
theorem exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent
    [Fintype X] [Fintype Y] (G : SimpleGraph X) (H : SimpleGraph Y) :
    ExactGraphTupleRefinementEquivalent (k := 3) G H ↔
      ExactGraphPairRefinementEquivalent G H :=
  ⟨pairRefinementEquivalent_of_tupleThreeEquivalent,
    tupleThreeEquivalent_of_pairRefinementEquivalent⟩

end ILGProof.PairRefinement
