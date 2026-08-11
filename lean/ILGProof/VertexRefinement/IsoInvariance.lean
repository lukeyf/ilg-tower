import ILGProof.VertexRefinement.Exact
import Mathlib.Combinatorics.SimpleGraph.Maps

/-!
# Isomorphism invariance of exact ordinary vertex refinement

Exact vertex-refinement signatures commute with graph isomorphisms.  Hence
isomorphic finite colored graphs have identical literal color histograms at
every round, without renaming or hashing colors.
-/

set_option autoImplicit false

namespace ILGProof.VertexRefinement

universe u v w

variable {X : Type u} {Y : Type v} {C : Type w}

/-- A graph isomorphism maps a neighbor finset exactly onto the corresponding
neighbor finset. -/
theorem map_neighborFinset_iso
    [Fintype X] [Fintype Y]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    (e : G ≃g H) (x : X) :
    (G.neighborFinset x).map e.toEquiv.toEmbedding =
      H.neighborFinset (e x) := by
  ext y
  simp only [Finset.mem_map, SimpleGraph.mem_neighborFinset]
  constructor
  · rintro ⟨z, hz, rfl⟩
    exact e.map_adj_iff.mpr hz
  · intro hy
    refine ⟨e.symm y, ?_, e.apply_symm_apply y⟩
    apply e.map_adj_iff.mp
    simpa using hy

/-- Neighbor-color multisets commute with a graph isomorphism whenever the
current colors do. -/
theorem neighborColorMultiset_iso
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    (e : G ≃g H) (colorG : X -> C) (colorH : Y -> C)
    (hcolor : forall x, colorH (e x) = colorG x) (x : X) :
    neighborColorMultiset H colorH (e x) =
      neighborColorMultiset G colorG x := by
  unfold neighborColorMultiset
  rw [← map_neighborFinset_iso e x]
  simp only [Finset.map_val, Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro z hz
    change colorH (e z) = colorG z
    exact hcolor z

/-- Every exact iterated vertex color is equivariant under a color-preserving
graph isomorphism. -/
theorem iteratedExactRefinement_iso
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    (e : G ≃g H) (initialG : X -> C) (initialH : Y -> C)
    (hinitial : forall x, initialH (e x) = initialG x) :
    forall (t : Nat) (x : X),
      iteratedExactRefinement H initialH t (e x) =
        iteratedExactRefinement G initialG t x := by
  intro t
  induction t with
  | zero => exact hinitial
  | succ t ih =>
      intro x
      apply Prod.ext
      · exact ih x
      · exact neighborColorMultiset_iso e
          (iteratedExactRefinement G initialG t)
          (iteratedExactRefinement H initialH t) ih x

/-- Histogram equality is symmetric. -/
theorem SameColorHistogram.symm
    [Fintype X] [Fintype Y]
    {colorG : X -> C} {colorH : Y -> C}
    (h : SameColorHistogram colorG colorH) :
    SameColorHistogram colorH colorG :=
  Eq.symm h

/-- Histogram equality is transitive. -/
theorem SameColorHistogram.trans
    {Z : Type*} [Fintype X] [Fintype Y] [Fintype Z]
    {colorG : X -> C} {colorH : Y -> C} {colorK : Z -> C}
    (hGH : SameColorHistogram colorG colorH)
    (hHK : SameColorHistogram colorH colorK) :
    SameColorHistogram colorG colorK :=
  Eq.trans hGH hHK

/-- A color-preserving graph isomorphism implies exact colored `1`-WL
equivalence. -/
theorem oneWLEquivalent_of_iso
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    (e : G ≃g H) (initialG : X -> C) (initialH : Y -> C)
    (hinitial : forall x, initialH (e x) = initialG x) :
    OneWLEquivalent G initialG H initialH := by
  intro t
  unfold EquivalentAt SameColorHistogram colorHistogram
  rw [← Finset.map_univ_equiv e.toEquiv]
  simp only [Finset.map_val, Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro x hx
    simp only [Function.comp_apply]
    exact (iteratedExactRefinement_iso e initialG initialH hinitial t x).symm

/-- Isomorphic finite graphs are ordinary `1`-WL equivalent. -/
theorem graphOneWLEquivalent_of_iso
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    (e : G ≃g H) : GraphOneWLEquivalent G H := by
  apply oneWLEquivalent_of_iso e (uniformInitialColor X) (uniformInitialColor Y)
  intro x
  rfl

/-- Exact colored `1`-WL equivalence is symmetric. -/
theorem OneWLEquivalent.symm
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    {initialG : X -> C} {initialH : Y -> C}
    (h : OneWLEquivalent G initialG H initialH) :
    OneWLEquivalent H initialH G initialG := by
  intro t
  exact (h t).symm

/-- Exact colored `1`-WL equivalence is transitive. -/
theorem OneWLEquivalent.trans
    {Z : Type*}
    [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y]
    [Fintype Z] [DecidableEq Z] [DecidableEq C]
    {G : SimpleGraph X} [DecidableRel G.Adj]
    {H : SimpleGraph Y} [DecidableRel H.Adj]
    {K : SimpleGraph Z} [DecidableRel K.Adj]
    {initialG : X -> C} {initialH : Y -> C} {initialK : Z -> C}
    (hGH : OneWLEquivalent G initialG H initialH)
    (hHK : OneWLEquivalent H initialH K initialK) :
    OneWLEquivalent G initialG K initialK := by
  intro t
  exact (hGH t).trans (hHK t)

end ILGProof.VertexRefinement
