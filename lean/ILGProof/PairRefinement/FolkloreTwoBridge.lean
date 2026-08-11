import ILGProof.Framework.GlobalEdge
import Mathlib.Logic.Equiv.Functor

/-!
# Exact bridge between joint pair refinement and `2`-FWL

The pair presentation used in the backward-transfer proof stores a token
`(color z y, color x z)` for each replacement vertex `z`.  The general
folklore presentation stores the same token as a function `Fin 2 -> C`.
This file proves that these are exactly the same collision-free refinement,
up to the canonical equivalence `(Fin 2 -> C) ≃ C × C`.

This is the exact `k = 3` presentation bridge used by the paper.  The further
statement that standard separate-coordinate `k`-WL and simultaneous
`(k - 1)`-FWL have the same graph-distinguishing power is a nontrivial
arity-shift theorem from the WL literature, not a definitional identity.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

open ILGProof.Framework

universe u v w q

variable {X : Type u} {Y : Type q} {C : Type v} {D : Type w}

/-- The ordered pair `(x,y)` as a two-coordinate tuple. -/
def pairTuple (x y : X) : Tuple 2 X :=
  (finTwoArrowEquiv X).symm (x, y)

@[simp]
theorem pairTuple_zero (x y : X) : pairTuple x y 0 = x := by
  simp [pairTuple]

@[simp]
theorem pairTuple_one (x y : X) : pairTuple x y 1 = y := by
  simp [pairTuple]

/-- A curried pair coloring viewed as a coloring of two-tuples. -/
def pairColorOnTwoTuples (color : X -> X -> C) : Tuple 2 X -> C :=
  fun tuple => color (tuple 0) (tuple 1)

@[simp]
theorem pairColorOnTwoTuples_pairTuple
    (color : X -> X -> C) (x y : X) :
    pairColorOnTwoTuples color (pairTuple x y) = color x y := by
  simp [pairColorOnTwoTuples]

@[simp]
theorem replaceCoordinate_pairTuple_zero (x y z : X) :
    replaceCoordinate (pairTuple x y) 0 z = pairTuple z y := by
  apply (finTwoArrowEquiv X).injective
  apply Prod.ext <;> simp [pairTuple, replaceCoordinate]

@[simp]
theorem replaceCoordinate_pairTuple_one (x y z : X) :
    replaceCoordinate (pairTuple x y) 1 z = pairTuple x z := by
  apply (finTwoArrowEquiv X).injective
  apply Prod.ext <;> simp [pairTuple, replaceCoordinate]

/-- Convert a pair-refinement replacement token to the function-valued token
used by the general two-coordinate folklore presentation. -/
def pairTokenToFolklore (mapColor : C -> D) (token : C × C) : Fin 2 -> D :=
  (finTwoArrowEquiv D).symm (mapColor token.1, mapColor token.2)

/-- Lift a map of old colors through one pair/folklore refinement step. -/
def pairFolkloreStepMap (mapColor : C -> D) :
    C × Multiset (C × C) -> D × Multiset (Fin 2 -> D) :=
  fun color =>
    (mapColor color.1, color.2.map (pairTokenToFolklore mapColor))

/-- Recursively translate a literal exact pair color into the corresponding
literal exact two-coordinate folklore color. -/
def pairToFolkloreColor (base : C -> D) :
    (t : Nat) -> IteratedExactColor C t ->
      IteratedExactFolkloreColor 2 D t
  | 0, color => base color
  | t + 1, color =>
      pairFolkloreStepMap (pairToFolkloreColor base t) color

/-- Injective base encodings remain injective through every exact round. -/
theorem pairToFolkloreColor_injective
    (base : C -> D) (hbase : Function.Injective base) (t : Nat) :
    Function.Injective (pairToFolkloreColor base t) := by
  induction t with
  | zero =>
      change Function.Injective base
      exact hbase
  | succ t ih =>
      intro left right heq
      have htoken : Function.Injective
          (pairTokenToFolklore (pairToFolkloreColor base t)) := by
        intro a b hab
        have hab' := congrArg (finTwoArrowEquiv
          (IteratedExactFolkloreColor 2 D t)) hab
        change
          (pairToFolkloreColor base t a.1,
              pairToFolkloreColor base t a.2) =
            (pairToFolkloreColor base t b.1,
              pairToFolkloreColor base t b.2) at hab'
        exact Prod.ext (ih (congrArg Prod.fst hab'))
          (ih (congrArg Prod.snd hab'))
      apply Prod.ext
      · exact ih (congrArg Prod.fst heq)
      · exact Multiset.map_injective htoken (congrArg Prod.snd heq)

/-- The round-`t` pair-to-folklore translation as an embedding. -/
def pairToFolkloreColorEmbedding (base : C ↪ D) (t : Nat) :
    IteratedExactColor C t ↪ IteratedExactFolkloreColor 2 D t where
  toFun := pairToFolkloreColor base t
  inj' := pairToFolkloreColor_injective base base.injective t

/-- One exact joint-pair step commutes with the translation to the general
two-coordinate folklore step. -/
theorem pairFolkloreStepMap_exactJointRefinement
    [Fintype X]
    (mapColor : C -> D)
    (pairColor : X -> X -> C) (tupleColor : Tuple 2 X -> D)
    (hcolor : forall x y,
      mapColor (pairColor x y) = tupleColor (pairTuple x y))
    (x y : X) :
    pairFolkloreStepMap mapColor (exactJointRefinement pairColor x y) =
      exactFolkloreRefinement tupleColor (pairTuple x y) := by
  apply Prod.ext
  · exact hcolor x y
  · unfold pairFolkloreStepMap exactJointRefinement
      exactFolkloreRefinement replacementTokenMultiset
      simultaneousReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro z hz
      apply (finTwoArrowEquiv D).injective
      apply Prod.ext
      · simpa [pairTokenToFolklore, simultaneousReplacementToken] using
          hcolor z y
      · simpa [pairTokenToFolklore, simultaneousReplacementToken] using
          hcolor x z

/-- At every round and ordered pair, exact joint pair refinement is exactly
the `r = 2` simultaneous-replacement refinement after the canonical color
translation. -/
theorem pairToFolkloreColor_iteratedExactRefinement
    [Fintype X] [DecidableEq C]
    (base : C -> D)
    (pairInitial : X -> X -> C) (tupleInitial : Tuple 2 X -> D)
    (hinitial : forall x y,
      base (pairInitial x y) = tupleInitial (pairTuple x y))
    (t : Nat) (x y : X) :
    pairToFolkloreColor base t
        (iteratedExactRefinement pairInitial t x y) =
      iteratedExactFolkloreRefinement tupleInitial t (pairTuple x y) := by
  induction t generalizing x y with
  | zero => exact hinitial x y
  | succ t ih =>
      exact pairFolkloreStepMap_exactJointRefinement
        (pairToFolkloreColor base t)
        (iteratedExactRefinement pairInitial t)
        (iteratedExactFolkloreRefinement tupleInitial t)
        ih x y

/-! ## Graph-level signatures -/

/-- The literal multiset of all exact pair colors at round `t`. -/
def exactPairRoundSignature
    [Fintype X] [DecidableEq C]
    (initial : X -> X -> C) (t : Nat) :
    Multiset (IteratedExactColor C t) :=
  (Finset.univ : Finset (X × X)).val.map fun pair =>
    iteratedExactRefinement initial t pair.1 pair.2

/-- Counting a color in the pair signature is the canonical round
multiplicity used by `PairFWLEquivalent`. -/
theorem exactPairRoundSignature_count
    [Fintype X] [DecidableEq C]
    (initial : X -> X -> C) (t : Nat)
    (gamma : IteratedExactColor C t) :
    (exactPairRoundSignature initial t).count gamma =
      roundColorMultiplicity initial t gamma := by
  simp [exactPairRoundSignature, roundColorMultiplicity,
    pairColorMultiplicity, Multiset.count_map, Finset.card,
    Finset.filter_val, eq_comm]

/-- The two-coordinate folklore signature is exactly the pair signature
mapped through the canonical round-color embedding. -/
theorem exactTwoFolkloreSignature_eq_map_pairSignature
    [Fintype X] [DecidableEq C]
    (base : C ↪ D)
    (pairInitial : X -> X -> C) (tupleInitial : Tuple 2 X -> D)
    (hinitial : forall x y,
      base (pairInitial x y) = tupleInitial (pairTuple x y))
    (t : Nat) :
    tupleColorSignature
        (iteratedExactFolkloreRefinement tupleInitial t) =
      (exactPairRoundSignature pairInitial t).map
        (pairToFolkloreColorEmbedding base t) := by
  unfold tupleColorSignature exactPairRoundSignature
  rw [← Finset.map_univ_equiv (finTwoArrowEquiv X).symm,
    Finset.map_val, Multiset.map_map, Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro pair hpair
    exact (pairToFolkloreColor_iteratedExactRefinement
      base pairInitial tupleInitial hinitial t pair.1 pair.2).symm

/-- Exact all-round pair equivalence is equivalent to equality of all exact
two-coordinate folklore signatures whenever both presentations use one
shared injective encoding of their initial colors. -/
theorem pairFWLEquivalent_iff_exactTwoFolkloreSignatures
    [Fintype X] [Fintype Y] [DecidableEq C]
    (base : C ↪ D)
    (pairInitialX : X -> X -> C) (pairInitialY : Y -> Y -> C)
    (tupleInitialX : Tuple 2 X -> D) (tupleInitialY : Tuple 2 Y -> D)
    (hinitialX : forall x y,
      base (pairInitialX x y) = tupleInitialX (pairTuple x y))
    (hinitialY : forall x y,
      base (pairInitialY x y) = tupleInitialY (pairTuple x y)) :
    PairFWLEquivalent pairInitialX pairInitialY ↔
      forall t,
        tupleColorSignature
            (iteratedExactFolkloreRefinement tupleInitialX t) =
          tupleColorSignature
            (iteratedExactFolkloreRefinement tupleInitialY t) := by
  constructor
  · intro hequiv t
    rw [exactTwoFolkloreSignature_eq_map_pairSignature
        base pairInitialX tupleInitialX hinitialX t,
      exactTwoFolkloreSignature_eq_map_pairSignature
        base pairInitialY tupleInitialY hinitialY t]
    apply congrArg (Multiset.map (pairToFolkloreColorEmbedding base t))
    apply Multiset.ext.mpr
    intro gamma
    rw [exactPairRoundSignature_count,
      exactPairRoundSignature_count]
    exact hequiv t gamma
  · intro hequiv t gamma
    have hmapped :
        (exactPairRoundSignature pairInitialX t).map
            (pairToFolkloreColorEmbedding base t) =
          (exactPairRoundSignature pairInitialY t).map
            (pairToFolkloreColorEmbedding base t) := by
      rw [← exactTwoFolkloreSignature_eq_map_pairSignature
          base pairInitialX tupleInitialX hinitialX t,
        ← exactTwoFolkloreSignature_eq_map_pairSignature
          base pairInitialY tupleInitialY hinitialY t]
      exact hequiv t
    have hsignatures :
        exactPairRoundSignature pairInitialX t =
          exactPairRoundSignature pairInitialY t :=
      Multiset.map_injective
        (pairToFolkloreColorEmbedding base t).injective hmapped
    have hcount := congrArg
      (fun signature : Multiset (IteratedExactColor C t) =>
        signature.count gamma) hsignatures
    simpa only [exactPairRoundSignature_count] using hcount

/-- In particular, an arbitrary colored joint-pair process is exactly its
uncurried two-coordinate folklore process at graph level. -/
theorem pairFWLEquivalent_iff_uncurriedExactTwoFolklore
    [Fintype X] [Fintype Y] [DecidableEq C]
    (initialX : X -> X -> C) (initialY : Y -> Y -> C) :
    PairFWLEquivalent initialX initialY ↔
      forall t,
        tupleColorSignature (iteratedExactFolkloreRefinement
          (pairColorOnTwoTuples initialX) t) =
        tupleColorSignature (iteratedExactFolkloreRefinement
          (pairColorOnTwoTuples initialY) t) := by
  exact pairFWLEquivalent_iff_exactTwoFolkloreSignatures
    (Function.Embedding.refl C)
    initialX initialY
    (pairColorOnTwoTuples initialX)
    (pairColorOnTwoTuples initialY)
    (fun _ _ => rfl) (fun _ _ => rfl)

/-! ## Graph atomic colors -/

/-- Encode the three-valued pair atomic type as the complete atomic matrix
of a two-tuple. -/
def graphPairAtomicCode (color : GraphInitialColor) :
    GraphTupleAtomicColor 2 :=
  fun i j => if i = j then .diagonal else color

/-- The two-tuple atomic matrix retains the off-diagonal pair color, so this
encoding is injective. -/
def graphPairAtomicEmbedding :
    GraphInitialColor ↪ GraphTupleAtomicColor 2 where
  toFun := graphPairAtomicCode
  inj' := by
    intro left right heq
    have hentry := congrFun (congrFun heq (0 : Fin 2)) (1 : Fin 2)
    simpa [graphPairAtomicCode] using hentry

/-- On an actual graph pair, the encoded three-valued pair color is exactly
the complete graph atomic matrix of the corresponding two-tuple. -/
theorem graphPairAtomicEmbedding_graphInitial
    (G : SimpleGraph X) (x y : X) :
    graphPairAtomicEmbedding (graphInitialColor G x y) =
      graphTupleAtomicColor G (pairTuple x y) := by
  funext i j
  fin_cases i <;> fin_cases j
  · change GraphInitialColor.diagonal =
      graphInitialColor G (pairTuple x y 0) (pairTuple x y 0)
    rw [pairTuple_zero]
    simp [graphInitialColor]
  · change graphInitialColor G x y =
      graphInitialColor G (pairTuple x y 0) (pairTuple x y 1)
    rw [pairTuple_zero, pairTuple_one]
  · change graphInitialColor G x y =
      graphInitialColor G (pairTuple x y 1) (pairTuple x y 0)
    rw [pairTuple_zero, pairTuple_one, graphInitialColor_swap]
  · change GraphInitialColor.diagonal =
      graphInitialColor G (pairTuple x y 1) (pairTuple x y 1)
    rw [pairTuple_one]
    simp [graphInitialColor]

/-- The graph-level exact pair refinement used by Theorem 1 is exactly the
`r = 2` instance of the repository's general exact folklore refinement,
including the graph atomic initialization and every finite round. -/
theorem exactGraphPairRefinementEquivalent_iff_exactGraphTwoFolkloreEquivalent
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) :
    ExactGraphPairRefinementEquivalent G H ↔
      ExactGraphFolkloreEquivalent (r := 2) G H := by
  change PairFWLEquivalent (graphInitialColor G) (graphInitialColor H) ↔
    forall t,
      tupleColorSignature (iteratedExactFolkloreRefinement
        (graphTupleAtomicColor G) t) =
      tupleColorSignature (iteratedExactFolkloreRefinement
        (graphTupleAtomicColor H) t)
  exact pairFWLEquivalent_iff_exactTwoFolkloreSignatures
    (X := X) (Y := Y) graphPairAtomicEmbedding
    (graphInitialColor G) (graphInitialColor H)
    (graphTupleAtomicColor G) (graphTupleAtomicColor H)
    (graphPairAtomicEmbedding_graphInitial G)
    (graphPairAtomicEmbedding_graphInitial H)

/-! ## Existing global-edge APIs at `k = 3` -/

/-- The pair-specific global-edge ILG-3 color is the generic `r = 2`
global-edge folklore color after the same canonical round-color embedding. -/
theorem globalEdgeILGThreeColor_to_genericTwoFolklore
    {Z : Type u} (G : SimpleGraph Z) [Fintype G.edgeSet]
    (t : Nat) (edge other : G.edgeSet) :
    pairToFolkloreColor graphPairAtomicEmbedding t
        (globalEdgeILGThreeColor G t edge other) =
      globalEdgeILGColor (r := 2) G t (pairTuple edge other) := by
  apply pairToFolkloreColor_iteratedExactRefinement
    graphPairAtomicEmbedding
    (rootEdgePairInitialColor G) (directILGAtomicColor G)
  intro e f
  rw [rootEdgePairInitialColor_eq_lineGraphInitialColor]
  rw [directILGAtomicColor_eq_lineGraph G]
  exact graphPairAtomicEmbedding_graphInitial G.lineGraph e f

/-- Consequently, the pair-specific global-edge ILG-3 equivalence notion is
exactly the `r = 2` instance of the generic global-edge folklore notion. -/
theorem globalEdgeILGThreeEquivalent_iff_genericTwoFolklore
    {Z : Type u} {W : Type q}
    (G : SimpleGraph Z) (H : SimpleGraph W)
    [Fintype G.edgeSet] [Fintype H.edgeSet] :
    GlobalEdgeILGThreeEquivalent G H ↔
      GlobalEdgeILGEquivalent (r := 2) G H := by
  rw [globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement,
    globalEdgeILGEquivalent_iff_lineGraphFolklore,
    exactGraphPairRefinementEquivalent_iff_exactGraphTwoFolkloreEquivalent]

end ILGProof.PairRefinement
