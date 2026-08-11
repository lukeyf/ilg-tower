import ILGProof.Framework.DirectILG
import ILGProof.PairRefinement.BridgeForward

/-!
# Global-edge ILG is folklore refinement on the line graph

This file formalizes the line-graph specialization in the paper's global-edge
construction.  For an ordered `r`-tuple, one replacement element is inserted
simultaneously into every coordinate, producing an `r`-component token.  The
complete multiset of these tokens is retained literally, so no hash or
encoding collision is assumed.

For a root graph `G`, the tuple domain is `G.edgeSet`, the atomic color is
computed directly from root-edge equality and endpoint incidence, and the
replacement range is all root edges.  We prove that this root presentation is
literally exact folklore refinement on `G.lineGraph` at every round.  In the
paper, `r = k - 1` and `k >= 3`, hence `r >= 2`.

The separate, standard theorem that folklore refinement on `(k - 1)`-tuples
has the same graph-distinguishing power as ordinary `k`-WL is not assumed or
reproved here.
-/

set_option autoImplicit false

namespace ILGProof.Framework

universe u v

/-! ## Exact simultaneous-replacement refinement -/

/-- The coordinate-indexed token obtained by replacing every coordinate of
`tuple` by the same element `z`, one coordinate at a time. -/
def simultaneousReplacementToken
    {r : Nat} {X : Type u} {C : Type v}
    (color : Tuple r X -> C) (tuple : Tuple r X) (z : X) : Fin r -> C :=
  fun i => color (replaceCoordinate tuple i z)

/-- The exact multiset of simultaneous-replacement tokens, with one token for
every element of the finite replacement domain. -/
def simultaneousReplacementMultiset
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) (tuple : Tuple r X) :
    Multiset (Fin r -> C) :=
  (Finset.univ : Finset X).val.map fun z =>
    simultaneousReplacementToken color tuple z

/-- One collision-free folklore-refinement round. -/
def exactFolkloreRefinement
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) :
    Tuple r X -> C × Multiset (Fin r -> C) :=
  fun tuple => (color tuple, simultaneousReplacementMultiset color tuple)

/-- Equality after one exact folklore round is equality of the old color and
the complete simultaneous-replacement multiset. -/
theorem exactFolkloreRefinement_eq_iff
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) (a b : Tuple r X) :
    exactFolkloreRefinement color a = exactFolkloreRefinement color b ↔
      color a = color b ∧
        simultaneousReplacementMultiset color a =
          simultaneousReplacementMultiset color b := by
  simp [exactFolkloreRefinement]

/-- Exact folklore refinement never merges two old color classes. -/
theorem color_eq_of_exactFolkloreRefinement_eq
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) {a b : Tuple r X}
    (h : exactFolkloreRefinement color a = exactFolkloreRefinement color b) :
    color a = color b :=
  congrArg Prod.fst h

/-- The literal color type after `t` folklore-refinement rounds. -/
def IteratedExactFolkloreColor (r : Nat) (C : Type v) : Nat -> Type v
  | 0 => C
  | t + 1 =>
      IteratedExactFolkloreColor r C t ×
        Multiset (Fin r -> IteratedExactFolkloreColor r C t)

/-- Iterated folklore colors retain decidable equality. -/
instance iteratedExactFolkloreColorDecidableEq
    {r : Nat} {C : Type v} [DecidableEq C] (t : Nat) :
    DecidableEq (IteratedExactFolkloreColor r C t) := by
  induction t with
  | zero =>
      simpa [IteratedExactFolkloreColor] using
        (inferInstance : DecidableEq C)
  | succ t ih =>
      simpa [IteratedExactFolkloreColor] using
        (inferInstance : DecidableEq
          (IteratedExactFolkloreColor r C t ×
            Multiset (Fin r -> IteratedExactFolkloreColor r C t)))

/-- Exact folklore refinement iterated for `t` rounds. -/
def iteratedExactFolkloreRefinement
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (initial : Tuple r X -> C) :
    (t : Nat) -> Tuple r X -> IteratedExactFolkloreColor r C t
  | 0 => initial
  | t + 1 =>
      exactFolkloreRefinement (iteratedExactFolkloreRefinement initial t)

/-- Equal initial colorings give literally equal colors at every round. -/
theorem iteratedExactFolkloreRefinement_congr
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    {initial initial' : Tuple r X -> C}
    (h : initial = initial') (t : Nat) :
    iteratedExactFolkloreRefinement initial t =
      iteratedExactFolkloreRefinement initial' t := by
  subst initial'
  rfl

/-! ## Graph and root-edge presentations -/

/-- Exact folklore refinement of graph tuples. -/
noncomputable def exactGraphFolkloreColor
    {r : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) (tuple : Tuple r X) :
    IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t :=
  iteratedExactFolkloreRefinement (graphTupleAtomicColor G) t tuple

/-- The root-edge global-edge coloring, initialized without materializing the
line graph. -/
noncomputable def globalEdgeILGColor
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple r G.edgeSet) :
    IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t :=
  iteratedExactFolkloreRefinement (directILGAtomicColor G) t tuple

/-- At every round, global-edge ILG on root-edge tuples is literally folklore
refinement on the corresponding vertices of `L(G)`. -/
theorem globalEdgeILGColor_eq_lineGraphFolklore
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple r G.edgeSet) :
    globalEdgeILGColor G t tuple =
      exactGraphFolkloreColor G.lineGraph t tuple := by
  unfold globalEdgeILGColor exactGraphFolkloreColor
  rw [directILGAtomicColor_eq_lineGraph G]

/-! ## Signatures and graph-level equivalence -/

/-- The graph-level global-edge signature at round `t`. -/
noncomputable def globalEdgeILGSignature
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) :
    Multiset (IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t) :=
  tupleColorSignature (globalEdgeILGColor (r := r) G t)

/-- The graph-level exact folklore-refinement signature. -/
noncomputable def exactGraphFolkloreSignature
    {r : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    Multiset (IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t) :=
  tupleColorSignature (exactGraphFolkloreColor (r := r) G t)

/-- The complete global-edge signature equals the folklore-refinement
signature of the line graph at every round. -/
theorem globalEdgeILGSignature_eq_lineGraphFolklore
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) :
    globalEdgeILGSignature (r := r) G t =
      exactGraphFolkloreSignature (r := r) G.lineGraph t := by
  unfold globalEdgeILGSignature exactGraphFolkloreSignature
  rw [show globalEdgeILGColor G t = exactGraphFolkloreColor G.lineGraph t from
    funext fun tuple => globalEdgeILGColor_eq_lineGraphFolklore G t tuple]

/-- Every literal global-edge color has the same multiplicity as the
corresponding folklore color on the line graph. -/
theorem globalEdgeILGColorMultiplicity_eq_lineGraphFolklore
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat)
    (gamma : IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t) :
    tupleColorMultiplicity (globalEdgeILGColor G t) gamma =
      tupleColorMultiplicity (exactGraphFolkloreColor G.lineGraph t) gamma := by
  unfold tupleColorMultiplicity
  rw [show tupleColorSignature (globalEdgeILGColor G t) =
      tupleColorSignature (exactGraphFolkloreColor G.lineGraph t) from
    globalEdgeILGSignature_eq_lineGraphFolklore G t]

/-- All-round exact global-edge equivalence of two root graphs. -/
def GlobalEdgeILGEquivalent
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] : Prop :=
  forall t, globalEdgeILGSignature (r := r) G t =
    globalEdgeILGSignature (r := r) H t

/-- All-round exact folklore-refinement equivalence of two graphs. -/
def ExactGraphFolkloreEquivalent
    {r : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) : Prop :=
  forall t, exactGraphFolkloreSignature (r := r) G t =
    exactGraphFolkloreSignature (r := r) H t

/-- Root global-edge equivalence is exactly folklore-refinement equivalence
of the two line graphs. -/
theorem globalEdgeILGEquivalent_iff_lineGraphFolklore
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] :
    GlobalEdgeILGEquivalent (r := r) G H ↔
      ExactGraphFolkloreEquivalent (r := r) G.lineGraph H.lineGraph := by
  constructor
  · intro h t
    rw [← globalEdgeILGSignature_eq_lineGraphFolklore G t,
      ← globalEdgeILGSignature_eq_lineGraphFolklore H t]
    exact h t
  · intro h t
    rw [globalEdgeILGSignature_eq_lineGraphFolklore G t,
      globalEdgeILGSignature_eq_lineGraphFolklore H t]
    exact h t

/-! ## The `k = 3` pair presentation used by Theorem 1 -/

/-- Global-edge ILG-3 as exact joint refinement of ordered root-edge pairs.
The initial relation is computed directly from root-edge equality and shared
endpoints. -/
noncomputable def globalEdgeILGThreeColor
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (edge other : G.edgeSet) :
    ILGProof.PairRefinement.IteratedExactColor
      ILGProof.PairRefinement.GraphInitialColor t :=
  ILGProof.PairRefinement.iteratedExactRefinement
    (rootEdgePairInitialColor G) t edge other

/-- The root-edge pair presentation is literally exact pair/2-FWL on the
line graph at every round. Combined with the standard external 2-FWL/3-WL
arity-shift theorem, this gives the paper's global-edge ILG-3/3-WL
graph-distinguishing-power identification. -/
theorem globalEdgeILGThreeColor_eq_lineGraphPairRefinement
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (edge other : G.edgeSet) :
    globalEdgeILGThreeColor G t edge other =
      ILGProof.PairRefinement.iteratedExactRefinement
        (ILGProof.PairRefinement.graphInitialColor G.lineGraph)
        t edge other := by
  have hinitial :
      rootEdgePairInitialColor G =
        ILGProof.PairRefinement.graphInitialColor G.lineGraph := by
    funext e f
    exact rootEdgePairInitialColor_eq_lineGraphInitialColor G e f
  unfold globalEdgeILGThreeColor
  rw [hinitial]

/-- Multiplicity of one literal global-edge ILG-3 pair color. -/
noncomputable def globalEdgeILGThreeRoundMultiplicity
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat)
    (gamma : ILGProof.PairRefinement.IteratedExactColor
      ILGProof.PairRefinement.GraphInitialColor t) : Nat :=
  ILGProof.PairRefinement.pairColorMultiplicity
    (globalEdgeILGThreeColor G t) gamma

/-- Every global-edge ILG-3 color has the same multiplicity as the
corresponding exact pair-refinement color on the line graph. -/
theorem globalEdgeILGThreeRoundMultiplicity_eq_lineGraph
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat)
    (gamma : ILGProof.PairRefinement.IteratedExactColor
      ILGProof.PairRefinement.GraphInitialColor t) :
    globalEdgeILGThreeRoundMultiplicity G t gamma =
      ILGProof.PairRefinement.roundColorMultiplicity
        (ILGProof.PairRefinement.graphInitialColor G.lineGraph) t gamma := by
  unfold globalEdgeILGThreeRoundMultiplicity
    ILGProof.PairRefinement.roundColorMultiplicity
  rw [show globalEdgeILGThreeColor G t =
      ILGProof.PairRefinement.iteratedExactRefinement
        (ILGProof.PairRefinement.graphInitialColor G.lineGraph) t from
    funext fun e => funext fun f =>
      globalEdgeILGThreeColor_eq_lineGraphPairRefinement G t e f]

/-- All-round exact global-edge ILG-3 equivalence of two root graphs. -/
def GlobalEdgeILGThreeEquivalent
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] : Prop :=
  forall (t : Nat)
    (gamma : ILGProof.PairRefinement.IteratedExactColor
      ILGProof.PairRefinement.GraphInitialColor t),
    globalEdgeILGThreeRoundMultiplicity G t gamma =
      globalEdgeILGThreeRoundMultiplicity H t gamma

/-- Graph-level global-edge ILG-3 equivalence is exactly exact pair/2-FWL
equivalence of the line graphs. -/
theorem globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] :
    GlobalEdgeILGThreeEquivalent G H ↔
      ILGProof.PairRefinement.ExactGraphPairRefinementEquivalent
        G.lineGraph H.lineGraph := by
  constructor
  · intro h t gamma
    rw [← globalEdgeILGThreeRoundMultiplicity_eq_lineGraph G t gamma,
      ← globalEdgeILGThreeRoundMultiplicity_eq_lineGraph H t gamma]
    exact h t gamma
  · intro h t gamma
    rw [globalEdgeILGThreeRoundMultiplicity_eq_lineGraph G t gamma,
      globalEdgeILGThreeRoundMultiplicity_eq_lineGraph H t gamma]
    exact h t gamma

end ILGProof.Framework
