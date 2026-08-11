import ILGProof.PairRefinement.GraphInitial
import Mathlib.Combinatorics.SimpleGraph.LineGraph

/-!
# Direct ILG tuple refinement is tuple refinement on the line graph

This file gives a collision-free definition of arbitrary-dimensional tuple
refinement.  A color is never represented by an unspecified hash: at each
round it is the previous color together with, for every coordinate, the full
multiset of colors obtained by replacing that coordinate.

For a root graph `G`, the direct ILG atomic color of a tuple of root edges is
computed solely from equality and endpoint incidence of those edges.  We
prove that this atomic color is literally the graph atomic color of the same
tuple in `G.lineGraph`.  Consequently the direct ILG colors, their
multiplicities, and their whole-graph signatures are equal at every round to
the corresponding tuple-refinement objects on the line graph.

The paper uses this tuple construction only for `k >= 2`.  The definition
below is mathematically meaningful for every `k`, but at `k = 1` it is the
singleton-tuple replacement procedure, not ordinary neighbor-based `1`-WL.
The paper's separate `k = 1` branch is formalized in `ILGOneWL.lean`.
-/

set_option autoImplicit false

namespace ILGProof.Framework

open ILGProof.PairRefinement

universe u v

/-- An ordered `k`-tuple over `X`. -/
abbrev Tuple (k : Nat) (X : Type u) := Fin k -> X

/-- Replace coordinate `i` of a tuple by `z`. -/
def replaceCoordinate {k : Nat} {X : Type u}
    (tuple : Tuple k X) (i : Fin k) (z : X) : Tuple k X :=
  Function.update tuple i z

@[simp]
theorem replaceCoordinate_same {k : Nat} {X : Type u}
    (tuple : Tuple k X) (i : Fin k) (z : X) :
    replaceCoordinate tuple i z i = z := by
  simp [replaceCoordinate]

@[simp]
theorem replaceCoordinate_other {k : Nat} {X : Type u}
    (tuple : Tuple k X) {i j : Fin k} (hij : j ≠ i) (z : X) :
    replaceCoordinate tuple i z j = tuple j := by
  simp [replaceCoordinate, hij]

/-- For one coordinate, the exact multiset of colors obtained by replacing
that coordinate by every element of the finite domain. -/
def tupleReplacementMultiset {k : Nat} {X : Type u} {C : Type v}
    [Fintype X] (color : Tuple k X -> C)
    (tuple : Tuple k X) (i : Fin k) : Multiset C :=
  (Finset.univ : Finset X).val.map fun z =>
    color (replaceCoordinate tuple i z)

/-- The coordinate-indexed collection of all replacement multisets. -/
def tupleReplacementProfile {k : Nat} {X : Type u} {C : Type v}
    [Fintype X] (color : Tuple k X -> C) (tuple : Tuple k X) :
    Fin k -> Multiset C :=
  fun i => tupleReplacementMultiset color tuple i

/-- One exact, collision-free round of ordinary `k`-tuple refinement. -/
def exactTupleRefinement {k : Nat} {X : Type u} {C : Type v}
    [Fintype X] (color : Tuple k X -> C) :
    Tuple k X -> C × (Fin k -> Multiset C) :=
  fun tuple => (color tuple, tupleReplacementProfile color tuple)

/-- Equality after one exact round means literal equality of the previous
color and of every coordinate replacement multiset. -/
theorem exactTupleRefinement_eq_iff {k : Nat} {X : Type u} {C : Type v}
    [Fintype X] (color : Tuple k X -> C) (a b : Tuple k X) :
    exactTupleRefinement color a = exactTupleRefinement color b ↔
      color a = color b ∧
        ∀ i, tupleReplacementMultiset color a i =
          tupleReplacementMultiset color b i := by
  simp only [exactTupleRefinement, Prod.mk.injEq,
    tupleReplacementProfile, funext_iff]

/-- Exact tuple refinement can split a color class but never merge two old
color classes. -/
theorem color_eq_of_exactTupleRefinement_eq
    {k : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple k X -> C) {a b : Tuple k X}
    (h : exactTupleRefinement color a = exactTupleRefinement color b) :
    color a = color b :=
  congrArg Prod.fst h

/-- The exact color type after `t` rounds of `k`-tuple refinement. -/
def IteratedExactTupleColor (k : Nat) (C : Type v) : Nat -> Type v
  | 0 => C
  | t + 1 =>
      IteratedExactTupleColor k C t ×
        (Fin k -> Multiset (IteratedExactTupleColor k C t))

/-- Exact tuple colors have decidable equality whenever the atomic colors do. -/
instance iteratedExactTupleColorDecidableEq
    {k : Nat} {C : Type v} [DecidableEq C] (t : Nat) :
    DecidableEq (IteratedExactTupleColor k C t) := by
  induction t with
  | zero =>
      simpa [IteratedExactTupleColor] using
        (inferInstance : DecidableEq C)
  | succ t ih =>
      simpa [IteratedExactTupleColor] using
        (inferInstance : DecidableEq
          (IteratedExactTupleColor k C t ×
            (Fin k -> Multiset (IteratedExactTupleColor k C t))))

/-- The literal exact tuple color at round `t`. -/
def iteratedExactTupleRefinement
    {k : Nat} {X : Type u} {C : Type v} [Fintype X]
    (initial : Tuple k X -> C) :
    (t : Nat) -> Tuple k X -> IteratedExactTupleColor k C t
  | 0 => initial
  | t + 1 => exactTupleRefinement (iteratedExactTupleRefinement initial t)

/-- Pointwise-equal atomic colorings have pointwise-equal exact colors at
every round. -/
theorem iteratedExactTupleRefinement_congr
    {k : Nat} {X : Type u} {C : Type v} [Fintype X]
    {initial initial' : Tuple k X -> C}
    (h : initial = initial') (t : Nat) :
    iteratedExactTupleRefinement initial t =
      iteratedExactTupleRefinement initial' t := by
  subst initial'
  rfl

/-- The atomic type of a graph tuple: the complete matrix of equality,
adjacency, and distinct-nonadjacency colors between coordinates. -/
abbrev GraphTupleAtomicColor (k : Nat) :=
  Fin k -> Fin k -> GraphInitialColor

/-- The exact atomic color of an ordered tuple in a graph. -/
noncomputable def graphTupleAtomicColor
    {k : Nat} {X : Type u} (G : SimpleGraph X)
    (tuple : Tuple k X) : GraphTupleAtomicColor k :=
  fun i j => graphInitialColor G (tuple i) (tuple j)

/-- Collision-free `k`-tuple refinement of a graph at round `t`. -/
noncomputable def exactGraphTupleColor
    {k : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) (tuple : Tuple k X) :
    IteratedExactTupleColor k (GraphTupleAtomicColor k) t :=
  iteratedExactTupleRefinement (graphTupleAtomicColor G) t tuple

/-- The atomic pair color of two root edges, computed directly from root-edge
equality and shared-endpoint incidence. -/
noncomputable def rootEdgePairInitialColor
    {X : Type u} (G : SimpleGraph X) (edge other : G.edgeSet) :
    GraphInitialColor := by
  classical
  exact if edge = other then .diagonal
    else if ∃ vertex : X,
        vertex ∈ (edge.1 : Sym2 X) ∧ vertex ∈ (other.1 : Sym2 X)
      then .adjacent
      else .distinctNonadjacent

@[simp]
theorem rootEdgePairInitialColor_eq_diagonal_iff
    {X : Type u} (G : SimpleGraph X) (edge other : G.edgeSet) :
    rootEdgePairInitialColor G edge other = .diagonal ↔ edge = other := by
  classical
  by_cases heq : edge = other
  · simp [rootEdgePairInitialColor, heq]
  · by_cases hinc : ∃ vertex : X,
        vertex ∈ (edge.1 : Sym2 X) ∧ vertex ∈ (other.1 : Sym2 X)
    · simp [rootEdgePairInitialColor, heq, hinc]
    · simp [rootEdgePairInitialColor, heq, hinc]

@[simp]
theorem rootEdgePairInitialColor_eq_adjacent_iff
    {X : Type u} (G : SimpleGraph X) (edge other : G.edgeSet) :
    rootEdgePairInitialColor G edge other = .adjacent ↔
      edge ≠ other ∧ ∃ vertex : X,
        vertex ∈ (edge.1 : Sym2 X) ∧ vertex ∈ (other.1 : Sym2 X) := by
  classical
  by_cases heq : edge = other
  · simp [rootEdgePairInitialColor, heq]
  · by_cases hinc : ∃ vertex : X,
        vertex ∈ (edge.1 : Sym2 X) ∧ vertex ∈ (other.1 : Sym2 X)
    · simp [rootEdgePairInitialColor, heq, hinc]
    · simp [rootEdgePairInitialColor, heq, hinc]

/-- Direct root-edge atomic colors are literally the graph initial colors of
the corresponding vertices of the line graph. -/
theorem rootEdgePairInitialColor_eq_lineGraphInitialColor
    {X : Type u} (G : SimpleGraph X) (edge other : G.edgeSet) :
    rootEdgePairInitialColor G edge other =
      graphInitialColor G.lineGraph edge other := by
  classical
  by_cases heq : edge = other
  · simp [rootEdgePairInitialColor, graphInitialColor, heq]
  · by_cases hinc : ∃ vertex : X,
        vertex ∈ (edge.1 : Sym2 X) ∧ vertex ∈ (other.1 : Sym2 X)
    · have hadj : G.lineGraph.Adj edge other :=
        SimpleGraph.lineGraph_adj_iff_exists.mpr ⟨heq, hinc⟩
      simp [rootEdgePairInitialColor, graphInitialColor, heq, hinc, hadj]
    · have hnadj : ¬G.lineGraph.Adj edge other := by
        rw [SimpleGraph.lineGraph_adj_iff_exists]
        exact fun h => hinc h.2
      simp [rootEdgePairInitialColor, graphInitialColor, heq, hinc, hnadj]

/-- The direct ILG atomic color of a root-edge tuple. -/
noncomputable def directILGAtomicColor
    {k : Nat} {X : Type u} (G : SimpleGraph X)
    (tuple : Tuple k G.edgeSet) : GraphTupleAtomicColor k :=
  fun i j => rootEdgePairInitialColor G (tuple i) (tuple j)

/-- Direct ILG atomic coloring is exactly the atomic coloring on `L(G)`. -/
theorem directILGAtomicColor_eq_lineGraph
    {k : Nat} {X : Type u} (G : SimpleGraph X) :
    directILGAtomicColor (k := k) G =
      graphTupleAtomicColor G.lineGraph := by
  funext tuple i j
  exact rootEdgePairInitialColor_eq_lineGraphInitialColor
    G (tuple i) (tuple j)

/-- Direct, collision-free refinement on `k`-tuples of root edges.  This is
the paper's direct ILG-`k` construction when `k >= 2`; see `ILGOneWL.lean`
for the neighbor-based `k = 1` definition. -/
noncomputable def directILGColor
    {k : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple k G.edgeSet) :
    IteratedExactTupleColor k (GraphTupleAtomicColor k) t :=
  iteratedExactTupleRefinement (directILGAtomicColor G) t tuple

/-- At every round and on every edge tuple, the direct tuple procedure has
literally the same exact color as ordinary `k`-tuple refinement on the line
graph.  This is the paper's direct ILG-`k` statement when `k >= 2`. -/
theorem directILGColor_eq_lineGraph
    {k : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple k G.edgeSet) :
    directILGColor G t tuple = exactGraphTupleColor G.lineGraph t tuple := by
  unfold directILGColor exactGraphTupleColor
  rw [directILGAtomicColor_eq_lineGraph G]

/-- The multiset of all tuple colors is the graph-level exact signature. -/
def tupleColorSignature
    {k : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple k X -> C) : Multiset C :=
  (Finset.univ : Finset (Tuple k X)).val.map color

/-- Multiplicity of one literal color in the graph-level tuple signature. -/
def tupleColorMultiplicity
    {k : Nat} {X : Type u} {C : Type v}
    [Fintype X] [DecidableEq C]
    (color : Tuple k X -> C) (gamma : C) : Nat :=
  (tupleColorSignature color).count gamma

/-- The graph-level signature of direct ILG-`k` at round `t`. -/
noncomputable def directILGSignature
    {k : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) :
    Multiset (IteratedExactTupleColor k (GraphTupleAtomicColor k) t) :=
  tupleColorSignature (directILGColor (k := k) G t)

/-- The graph-level signature of ordinary `k`-tuple refinement. -/
noncomputable def exactGraphTupleSignature
    {k : Nat} {X : Type u} [Fintype X]
    (G : SimpleGraph X) (t : Nat) :
    Multiset (IteratedExactTupleColor k (GraphTupleAtomicColor k) t) :=
  tupleColorSignature (exactGraphTupleColor (k := k) G t)

/-- The entire direct ILG signature equals the corresponding line-graph
tuple-refinement signature at every round. -/
theorem directILGSignature_eq_lineGraph
    {k : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) :
    directILGSignature (k := k) G t =
      exactGraphTupleSignature (k := k) G.lineGraph t := by
  unfold directILGSignature exactGraphTupleSignature tupleColorSignature
  rw [show directILGColor G t = exactGraphTupleColor G.lineGraph t from
    funext fun tuple => directILGColor_eq_lineGraph G t tuple]

/-- Each literal direct ILG color has the same graph-level multiplicity as
the corresponding line-graph tuple-refinement color. -/
theorem directILGColorMultiplicity_eq_lineGraph
    {k : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat)
    (gamma : IteratedExactTupleColor k (GraphTupleAtomicColor k) t) :
    tupleColorMultiplicity (directILGColor G t) gamma =
      tupleColorMultiplicity (exactGraphTupleColor G.lineGraph t) gamma := by
  unfold tupleColorMultiplicity
  rw [show tupleColorSignature (directILGColor G t) =
      tupleColorSignature (exactGraphTupleColor G.lineGraph t) from
    directILGSignature_eq_lineGraph G t]

/-- Two root graphs have all-round exact direct-tuple equivalence when their
graph-level signatures agree at every finite round.  For the paper's direct
ILG terminology this definition is used at `k >= 2`. -/
def DirectILGEquivalent
    {k : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] : Prop :=
  ∀ t, directILGSignature (k := k) G t =
    directILGSignature (k := k) H t

/-- Ordinary exact `k`-tuple refinement equivalence of two finite graphs. -/
def ExactGraphTupleRefinementEquivalent
    {k : Nat} {X : Type u} {Y : Type v}
    [Fintype X] [Fintype Y]
    (G : SimpleGraph X) (H : SimpleGraph Y) : Prop :=
  ∀ t, exactGraphTupleSignature (k := k) G t =
    exactGraphTupleSignature (k := k) H t

/-- Graph-level all-round exact direct-tuple equivalence is exactly
`k`-tuple-refinement equivalence of the line graphs.  This is the paper's
direct ILG-`k` branch when `k >= 2`. -/
theorem directILGEquivalent_iff_lineGraph
    {k : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] :
    DirectILGEquivalent (k := k) G H ↔
      ExactGraphTupleRefinementEquivalent (k := k) G.lineGraph H.lineGraph := by
  constructor
  · intro h t
    rw [← directILGSignature_eq_lineGraph G t,
      ← directILGSignature_eq_lineGraph H t]
    exact h t
  · intro h t
    rw [directILGSignature_eq_lineGraph G t,
      directILGSignature_eq_lineGraph H t]
    exact h t

end ILGProof.Framework
