import ILGProof.PairRefinement.BridgeForward
import Mathlib.Combinatorics.SimpleGraph.Maps

/-!
# Isomorphism invariance of exact pair refinement

Exact pair refinement is equivariant under a bijective relabelling of the
underlying finite set.  Specializing the relabelling to a graph isomorphism
shows that isomorphic finite graphs are exactly pair-refinement equivalent.

This is the final link needed by the directly-resolved-root branch of the
backward-transfer proof: that branch reconstructs a graph isomorphism, while
the theorem itself concludes exact pair-refinement equivalence.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v w

variable {X : Type u} {Y : Type v} {C : Type w}

/-- Replacement-token multisets are unchanged by a bijective relabelling of
the underlying vertices, provided the current pair colors are equivariant. -/
theorem replacementTokenMultiset_equiv
    [Fintype X] [Fintype Y]
    (e : X ≃ Y) (colorX : X → X → C) (colorY : Y → Y → C)
    (hcolor : ∀ x y, colorY (e x) (e y) = colorX x y)
    (x y : X) :
    replacementTokenMultiset colorY (e x) (e y) =
      replacementTokenMultiset colorX x y := by
  classical
  unfold replacementTokenMultiset
  rw [← Finset.map_univ_equiv e]
  simp only [Finset.map_val, Multiset.map_map]
  apply Multiset.map_congr rfl
  intro z hz
  simp only [Function.comp_apply]
  change (colorY (e z) (e y), colorY (e x) (e z)) =
    (colorX z y, colorX x z)
  rw [hcolor z y, hcolor x z]

/-- Every literal exact-refinement color is equivariant under a bijective
relabelling that preserves the initial pair color. -/
theorem iteratedExactRefinement_equiv
    [Fintype X] [Fintype Y] [DecidableEq C]
    (e : X ≃ Y) (initialX : X → X → C) (initialY : Y → Y → C)
    (hinitial : ∀ x y, initialY (e x) (e y) = initialX x y) :
    ∀ (s : Nat) (x y : X),
      iteratedExactRefinement initialY s (e x) (e y) =
        iteratedExactRefinement initialX s x y := by
  intro s
  induction s with
  | zero =>
      exact hinitial
  | succ s ih =>
      intro x y
      apply Prod.ext
      · exact ih x y
      · exact replacementTokenMultiset_equiv e
          (iteratedExactRefinement initialX s)
          (iteratedExactRefinement initialY s) ih x y

/-- The common three-valued graph initial color is invariant under graph
isomorphism. -/
theorem graphInitialColor_iso
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (e : G ≃g H) (x y : X) :
    graphInitialColor H (e x) (e y) = graphInitialColor G x y := by
  classical
  by_cases hxy : x = y
  · subst y
    simp [graphInitialColor]
  · have hexy : e x ≠ e y := e.injective.ne hxy
    by_cases hadj : G.Adj x y
    · have headj : H.Adj (e x) (e y) := e.map_adj_iff.mpr hadj
      simp [graphInitialColor, hxy, hexy, hadj, headj]
    · have headj : ¬H.Adj (e x) (e y) := by
        intro h
        exact hadj (e.map_adj_iff.mp h)
      simp [graphInitialColor, hxy, hexy, hadj, headj]

/-- Isomorphic finite graphs have equal literal exact pair-refinement
histograms at every round. -/
theorem exactGraphPairRefinementEquivalent_of_iso
    [Fintype X] [Fintype Y]
    {G : SimpleGraph X} {H : SimpleGraph Y}
    (e : G ≃g H) :
    ExactGraphPairRefinementEquivalent G H := by
  intro s gamma
  unfold roundColorMultiplicity pairColorMultiplicity
  apply Finset.card_equiv (e.toEquiv.prodCongr e.toEquiv)
  intro xy
  simp only [Finset.mem_filter, Finset.mem_univ, true_and,
    Equiv.prodCongr_apply]
  change iteratedExactRefinement (graphInitialColor G) s xy.1 xy.2 = gamma ↔
    iteratedExactRefinement (graphInitialColor H) s (e xy.1) (e xy.2) = gamma
  have hround :
      iteratedExactRefinement (graphInitialColor H) s (e xy.1) (e xy.2) =
        iteratedExactRefinement (graphInitialColor G) s xy.1 xy.2 := by
    simpa using iteratedExactRefinement_equiv e.toEquiv
      (graphInitialColor G) (graphInitialColor H) (graphInitialColor_iso e)
      s xy.1 xy.2
  rw [hround]

end ILGProof.PairRefinement
