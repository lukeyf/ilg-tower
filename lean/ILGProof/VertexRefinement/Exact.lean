import ILGProof.Finite.Stabilization
import Mathlib.Combinatorics.SimpleGraph.Finite
import Mathlib.Data.Multiset.Filter

/-!
# Exact ordinary vertex refinement

This file gives a collision-free definition of ordinary vertex `1`-WL on a
finite simple graph.  A refinement color is the old color paired with the
literal multiset of colors on neighboring vertices.  Consequently no hashing
assumption occurs anywhere in the definition.

Besides one-step refinement and iteration, the file supplies the two notions
used when comparing graphs: equality of the color histograms at a specified
round, and equality of every color multiplicity.  These are proved equivalent.
It also proves finite stabilization of the color partition on each finite
graph.  Cross-graph `1`-WL equivalence is deliberately defined as equality at
every round; this avoids silently identifying independently stabilized color
names.
-/

set_option autoImplicit false

namespace ILGProof.VertexRefinement

universe u v w q

variable {X : Type u} {Y : Type q} {C : Type v} {D : Type w}

/-- The exact multiset of colors on the neighbors of `x`. -/
def neighborColorMultiset [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (x : X) : Multiset C :=
  (G.neighborFinset x).val.map color

/-- The number of neighbors of `x` having color `c`. -/
def neighborColorMultiplicity [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (c : C) (x : X) : Nat :=
  ((G.neighborFinset x).filter fun y => color y = c).card

/-- Counting in the exact neighbor multiset equals the corresponding
neighbor-color multiplicity. -/
theorem neighborColorMultiset_count [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (c : C) (x : X) :
    (neighborColorMultiset G color x).count c =
      neighborColorMultiplicity G color c x := by
  simp [neighborColorMultiset, neighborColorMultiplicity, Multiset.count_map,
    Finset.card, Finset.filter_val, eq_comm]

/-- One collision-free ordinary vertex-refinement round. -/
def exactVertexRefinement [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) : X -> C × Multiset C :=
  fun x => (color x, neighborColorMultiset G color x)

@[simp]
theorem exactVertexRefinement_fst [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (x : X) :
    (exactVertexRefinement G color x).1 = color x := rfl

@[simp]
theorem exactVertexRefinement_snd [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (x : X) :
    (exactVertexRefinement G color x).2 = neighborColorMultiset G color x := rfl

/-- Equality of refined colors is literal equality of both pieces of the
refinement signature. -/
theorem exactVertexRefinement_eq_iff [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (x x' : X) :
    exactVertexRefinement G color x = exactVertexRefinement G color x' ↔
      color x = color x' ∧
        neighborColorMultiset G color x = neighborColorMultiset G color x' := by
  simp [exactVertexRefinement]

/-- Exact refinement never merges old color classes. -/
theorem color_eq_of_exactVertexRefinement_eq [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) {x x' : X}
    (h : exactVertexRefinement G color x = exactVertexRefinement G color x') :
    color x = color x' :=
  congrArg Prod.fst h

/-- Two colorings induce the same partition of a common vertex set.  Their
color types need not agree. -/
def SameVertexPartition (color : X -> C) (color' : X -> D) : Prop :=
  forall {x x' : X}, color x = color x' ↔ color' x = color' x'

/-- Equality of induced vertex partitions is symmetric. -/
theorem SameVertexPartition.symm {color : X -> C} {color' : X -> D}
    (h : SameVertexPartition color color') : SameVertexPartition color' color := by
  intro x x'
  exact Iff.symm h

/-- A coloring is a partition fixed point when a further exact refinement
does not split any color class. -/
def IsExactFixedPoint [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (color : X -> C) : Prop :=
  SameVertexPartition color (exactVertexRefinement G color)

/-- At a fixed point, each old color class has a constant complete
neighbor-color multiset. -/
theorem neighborColorMultiset_eq_of_isExactFixedPoint
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (color : X -> C) (hfixed : IsExactFixedPoint G color)
    {x x' : X} (hcolor : color x = color x') :
    neighborColorMultiset G color x = neighborColorMultiset G color x' := by
  exact congrArg Prod.snd (hfixed.mp hcolor)

/-- Fixed points can equivalently be stated as constancy of the full neighbor
multiset on every color class. -/
theorem isExactFixedPoint_iff_neighborColorMultiset_stable
    [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (color : X -> C) :
    IsExactFixedPoint G color ↔
      forall {x x' : X}, color x = color x' ->
        neighborColorMultiset G color x = neighborColorMultiset G color x' := by
  constructor
  · intro hfixed x x' hcolor
    exact neighborColorMultiset_eq_of_isExactFixedPoint G color hfixed hcolor
  · intro hstable x x'
    constructor
    · intro hcolor
      exact Prod.ext hcolor (hstable hcolor)
    · exact color_eq_of_exactVertexRefinement_eq G color

/-- The exact color-signature type after `t` ordinary refinement rounds. -/
def IteratedVertexColor (C : Type v) : Nat -> Type v
  | 0 => C
  | t + 1 => IteratedVertexColor C t × Multiset (IteratedVertexColor C t)

/-- Exact iterated vertex colors retain decidable equality. -/
instance iteratedVertexColorDecidableEq [DecidableEq C] (t : Nat) :
    DecidableEq (IteratedVertexColor C t) := by
  induction t with
  | zero => simpa [IteratedVertexColor] using (inferInstance : DecidableEq C)
  | succ t ih =>
      simpa [IteratedVertexColor] using
        (inferInstance : DecidableEq
          (IteratedVertexColor C t × Multiset (IteratedVertexColor C t)))

/-- The exact vertex coloring after `t` rounds. -/
def iteratedExactRefinement [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (initial : X -> C) :
    (t : Nat) -> X -> IteratedVertexColor C t
  | 0 => initial
  | t + 1 => exactVertexRefinement G (iteratedExactRefinement G initial t)

/-- Stabilization at round `t` means equality of the partitions at rounds
`t` and `t+1`. -/
def ExactRefinementStabilizesAt [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (initial : X -> C) (t : Nat) : Prop :=
  SameVertexPartition (iteratedExactRefinement G initial t)
    (iteratedExactRefinement G initial (t + 1))

/-- The finite equivalence relation induced by a coloring. -/
def vertexColorEqualityFinset [Fintype X] [DecidableEq X] [DecidableEq C]
    (color : X -> C) : Finset (X × X) :=
  Finset.univ.filter fun p => color p.1 = color p.2

/-- Equality of the finite relation encodings is exactly equality of the
induced partitions. -/
theorem sameVertexPartition_iff_equalityFinset_eq
    [Fintype X] [DecidableEq X] [DecidableEq C] [DecidableEq D]
    (color : X -> C) (color' : X -> D) :
    SameVertexPartition color color' ↔
      vertexColorEqualityFinset color = vertexColorEqualityFinset color' := by
  constructor
  · intro hpartition
    ext p
    rcases p with ⟨x, x'⟩
    simp only [vertexColorEqualityFinset, Finset.mem_filter,
      Finset.mem_univ, true_and]
    exact hpartition
  · intro heq x x'
    have hmem := Finset.ext_iff.mp heq (x, x')
    simpa only [vertexColorEqualityFinset, Finset.mem_filter,
      Finset.mem_univ, true_and] using hmem

/-- The vertex-color equality relation can only shrink in one exact round. -/
theorem vertexColorEqualityFinset_exactRefinement_subset
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (color : X -> C) :
    vertexColorEqualityFinset (exactVertexRefinement G color) ⊆
      vertexColorEqualityFinset color := by
  intro p hp
  rcases p with ⟨x, x'⟩
  simp only [vertexColorEqualityFinset, Finset.mem_filter,
    Finset.mem_univ, true_and] at hp ⊢
  exact color_eq_of_exactVertexRefinement_eq G color hp

/-- The equality relations of the iterated coloring form a descending chain. -/
theorem iteratedEqualityFinset_succ_subset
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (initial : X -> C) (t : Nat) :
    vertexColorEqualityFinset (iteratedExactRefinement G initial (t + 1)) ⊆
      vertexColorEqualityFinset (iteratedExactRefinement G initial t) := by
  exact vertexColorEqualityFinset_exactRefinement_subset G
    (iteratedExactRefinement G initial t)

/-- Exact ordinary vertex refinement stabilizes on every finite graph. -/
theorem exists_exactRefinementStabilizesAt
    [Fintype X] [DecidableEq X] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (initial : X -> C) :
    exists t, ExactRefinementStabilizesAt G initial t := by
  classical
  obtain ⟨t, ht⟩ := ILGProof.Finite.exists_eq_succ_of_antitone_finset
    (fun t => vertexColorEqualityFinset (iteratedExactRefinement G initial t))
    (iteratedEqualityFinset_succ_subset G initial)
  refine ⟨t, (sameVertexPartition_iff_equalityFinset_eq
    (iteratedExactRefinement G initial t)
    (iteratedExactRefinement G initial (t + 1))).mpr ?_⟩
  exact ht.symm

/-- The multiset of colors appearing on all vertices. -/
def colorHistogram [Fintype X] (color : X -> C) : Multiset C :=
  (Finset.univ : Finset X).val.map color

/-- The total number of vertices carrying `c`. -/
def colorMultiplicity [Fintype X] [DecidableEq C]
    (color : X -> C) (c : C) : Nat :=
  ((Finset.univ : Finset X).filter fun x => color x = c).card

/-- Counting a color in the histogram gives its vertex multiplicity. -/
theorem colorHistogram_count [Fintype X] [DecidableEq C]
    (color : X -> C) (c : C) :
    (colorHistogram color).count c = colorMultiplicity color c := by
  simp [colorHistogram, colorMultiplicity, Multiset.count_map,
    Finset.card, Finset.filter_val, eq_comm]

/-- Two colorings on possibly different finite vertex types have the same
color histogram.  The common color type makes the comparison canonical. -/
def SameColorHistogram [Fintype X] [Fintype Y]
    (color : X -> C) (color' : Y -> C) : Prop :=
  colorHistogram color = colorHistogram color'

/-- Histogram equality is equivalent to equality of the multiplicity of
every color, including colors absent from one or both graphs. -/
theorem sameColorHistogram_iff_multiplicity_eq
    [Fintype X] [Fintype Y] [DecidableEq C]
    (color : X -> C) (color' : Y -> C) :
    SameColorHistogram color color' ↔
      forall c : C, colorMultiplicity color c = colorMultiplicity color' c := by
  constructor
  · intro h c
    have := congrArg (fun m : Multiset C => m.count c) h
    simpa only [colorHistogram_count] using this
  · intro h
    apply Multiset.ext.mpr
    intro c
    simpa only [colorHistogram_count] using h c

/-- Two colored finite graphs are indistinguishable at round `t` exactly when
their canonical exact color histograms agree at that round. -/
def EquivalentAt [Fintype X] [DecidableEq X]
    [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (initial : X -> C)
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (initial' : Y -> C) (t : Nat) : Prop :=
  SameColorHistogram (iteratedExactRefinement G initial t)
    (iteratedExactRefinement H initial' t)

/-- Round-`t` equivalence can equivalently be checked by comparing the
multiplicity of every exact round-`t` color. -/
theorem equivalentAt_iff_multiplicity_eq
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (initial : X -> C)
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (initial' : Y -> C) (t : Nat) :
    EquivalentAt G initial H initial' t ↔
      forall c : IteratedVertexColor C t,
        colorMultiplicity (iteratedExactRefinement G initial t) c =
          colorMultiplicity (iteratedExactRefinement H initial' t) c :=
  sameColorHistogram_iff_multiplicity_eq
    (iteratedExactRefinement G initial t)
    (iteratedExactRefinement H initial' t)

/-- Exact colored `1`-WL equivalence: the color histograms agree at every
finite refinement round. -/
def OneWLEquivalent [Fintype X] [DecidableEq X]
    [Fintype Y] [DecidableEq Y] [DecidableEq C]
    (G : SimpleGraph X) [DecidableRel G.Adj] (initial : X -> C)
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (initial' : Y -> C) : Prop :=
  forall t, EquivalentAt G initial H initial' t

/-- The common initial coloring for ordinary unlabeled graph `1`-WL. -/
def uniformInitialColor (X : Type u) : X -> Unit := fun _ => ()

/-- Round-`t` equivalence of two unlabeled graphs under ordinary `1`-WL. -/
abbrev GraphEquivalentAt [Fintype X] [DecidableEq X]
    [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj] (t : Nat) : Prop :=
  EquivalentAt G (uniformInitialColor X) H (uniformInitialColor Y) t

/-- Ordinary `1`-WL equivalence of two finite unlabeled graphs. -/
abbrev GraphOneWLEquivalent [Fintype X] [DecidableEq X]
    [Fintype Y] [DecidableEq Y]
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (H : SimpleGraph Y) [DecidableRel H.Adj] : Prop :=
  OneWLEquivalent G (uniformInitialColor X) H (uniformInitialColor Y)

end ILGProof.VertexRefinement
