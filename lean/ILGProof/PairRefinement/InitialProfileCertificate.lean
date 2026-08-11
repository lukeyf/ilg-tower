import ILGProof.PairRefinement.BridgeForward
import ILGProof.PairRefinement.GraphInitial

/-!
# Finite initial-profile certificates for exact pair refinement

If two finite pair colorings have the same initial color histogram and the
same replacement-token multiset as a function of the initial color, then
their exact joint refinements have identical histograms at every round.
This packages the standard strongly-regular-graph argument without assuming
the desired refinement equivalence.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v w

variable {X : Type u} {Y : Type v} {K : Type w}

/-- The exact histogram of a finite ordered-pair coloring. -/
def pairColorHistogram [Fintype X] (color : X → X → K) : Multiset K :=
  (Finset.univ : Finset (X × X)).val.map fun p => color p.1 p.2

/-- Histogram multiplicity agrees with the existing filtered-finset
definition used by `PairFWLEquivalent`. -/
theorem pairColorHistogram_count
    [Fintype X] [DecidableEq K]
    (color : X → X → K) (gamma : K) :
    (pairColorHistogram color).count gamma =
      pairColorMultiplicity color gamma := by
  simp [pairColorHistogram, pairColorMultiplicity, Multiset.count_map,
    Finset.card, Finset.filter_val, eq_comm]

/-- Pair/FWL equivalence is equivalently strong enough to identify the full
literal pair-color histogram at any specified round. -/
theorem pairColorHistogram_eq_of_pairFWLEquivalent
    [Fintype X] [Fintype Y] [DecidableEq K]
    {initialX : X → X → K} {initialY : Y → Y → K}
    (h : PairFWLEquivalent initialX initialY) (t : Nat) :
    pairColorHistogram (iteratedExactRefinement initialX t) =
      pairColorHistogram (iteratedExactRefinement initialY t) := by
  apply Multiset.ext.mpr
  intro gamma
  rw [pairColorHistogram_count, pairColorHistogram_count]
  exact h t gamma

/-- Exact pair/FWL equivalence is symmetric. -/
theorem PairFWLEquivalent.symm
    [Fintype X] [Fintype Y] [DecidableEq K]
    {initialX : X → X → K} {initialY : Y → Y → K}
    (h : PairFWLEquivalent initialX initialY) :
    PairFWLEquivalent initialY initialX := by
  intro t gamma
  exact (h t gamma).symm

/-- Exact pair/FWL equivalence is transitive. -/
theorem PairFWLEquivalent.trans
    {Z : Type*} [Fintype X] [Fintype Y] [Fintype Z] [DecidableEq K]
    {initialX : X → X → K} {initialY : Y → Y → K}
    {initialZ : Z → Z → K}
    (hXY : PairFWLEquivalent initialX initialY)
    (hYZ : PairFWLEquivalent initialY initialZ) :
    PairFWLEquivalent initialX initialZ := by
  intro t gamma
  exact (hXY t gamma).trans (hYZ t gamma)

/-- Number of ordered pairs whose color satisfies a decidable property. -/
def pairColorPropertyCount [Fintype X]
    (color : X → X → K) (property : K → Prop)
    [DecidablePred property] : Nat :=
  ((Finset.univ : Finset (X × X)).filter fun p ↦
    property (color p.1 p.2)).card

/-- Counting a property directly on ordered pairs agrees with filtering the
literal color histogram.  This form is useful for small kernel certificates:
it avoids first constructing an unnecessarily large intermediate histogram. -/
theorem pairColorPropertyCount_eq_histogram_filter_card
    [Fintype X] (color : X → X → K) (property : K → Prop)
    [DecidablePred property] :
    pairColorPropertyCount color property =
      ((pairColorHistogram color).filter property).card := by
  unfold pairColorPropertyCount pairColorHistogram
  rw [Multiset.filter_map, Multiset.card_map]
  rfl

/-- A computable presentation of the common graph initial colors. -/
def decidableGraphInitialColor
    [DecidableEq X] (G : SimpleGraph X) [DecidableRel G.Adj]
    (x y : X) : GraphInitialColor :=
  if x = y then .diagonal
  else if G.Adj x y then .adjacent
  else .distinctNonadjacent

/-- The computable presentation is extensionally the paper's graph initial
coloring. -/
theorem decidableGraphInitialColor_eq_graphInitialColor
    [DecidableEq X] (G : SimpleGraph X) [DecidableRel G.Adj] :
    decidableGraphInitialColor G = graphInitialColor G := by
  funext x y
  classical
  by_cases hxy : x = y
  · simp [decidableGraphInitialColor, graphInitialColor, hxy]
  · by_cases hadj : G.Adj x y <;>
      simp [decidableGraphInitialColor, graphInitialColor, hxy, hadj]

@[simp]
theorem decidableGraphInitialColor_eq_adjacent_iff
    [DecidableEq X] (G : SimpleGraph X) [DecidableRel G.Adj]
    (x y : X) :
    decidableGraphInitialColor G x y = .adjacent ↔ G.Adj x y := by
  rw [decidableGraphInitialColor_eq_graphInitialColor]
  exact graphInitialColor_eq_adjacent_iff G x y

@[simp]
theorem decidableGraphInitialColor_eq_distinctNonadjacent_iff
    [DecidableEq X] (G : SimpleGraph X) [DecidableRel G.Adj]
    (x y : X) :
    decidableGraphInitialColor G x y = .distinctNonadjacent ↔
      x ≠ y ∧ ¬G.Adj x y := by
  rw [decidableGraphInitialColor_eq_graphInitialColor]
  exact graphInitialColor_eq_distinctNonadjacent_iff G x y

/-- A common initial-profile certificate.  `tokens rho` is the complete
replacement-token multiset at every ordered pair of initial color `rho`, in
both finite structures. -/
structure CommonInitialPairProfile
    [Fintype X] [Fintype Y] [DecidableEq K]
    (initialX : X → X → K) (initialY : Y → Y → K) where
  tokens : K → Multiset (K × K)
  tokens_left : ∀ x y,
    replacementTokenMultiset initialX x y = tokens (initialX x y)
  tokens_right : ∀ x y,
    replacementTokenMultiset initialY x y = tokens (initialY x y)
  initial_histogram :
    pairColorHistogram initialX = pairColorHistogram initialY

/-- The common literal color assigned to an initial class after `t` exact
rounds. -/
def iteratedInitialProfileLabel
    [DecidableEq K] (tokens : K → Multiset (K × K)) :
    (t : Nat) → K → IteratedExactColor K t
  | 0 => id
  | t + 1 => fun rho =>
      (iteratedInitialProfileLabel tokens t rho,
        (tokens rho).map fun token =>
          (iteratedInitialProfileLabel tokens t token.1,
            iteratedInitialProfileLabel tokens t token.2))

/-- A coloring with the certified initial token profile factors at every
round through the common literal label of its initial color. -/
theorem iteratedExactRefinement_eq_initialProfileLabel
    [Fintype X] [DecidableEq K]
    (initial : X → X → K)
    (tokens : K → Multiset (K × K))
    (htokens : ∀ x y,
      replacementTokenMultiset initial x y = tokens (initial x y)) :
    ∀ (t : Nat) (x y : X),
      iteratedExactRefinement initial t x y =
        iteratedInitialProfileLabel tokens t (initial x y) := by
  intro t
  induction t with
  | zero =>
      intro x y
      rfl
  | succ t ih =>
      intro x y
      apply Prod.ext
      · exact ih x y
      · simp only [iteratedExactRefinement, exactJointRefinement_snd,
          iteratedInitialProfileLabel]
        rw [← htokens x y]
        unfold replacementTokenMultiset
        rw [Multiset.map_map]
        apply Multiset.map_congr
        · rfl
        · intro z hz
          simp only [Function.comp_apply]
          exact Prod.ext (ih z y) (ih x z)

/-- A common initial profile gives equal exact pair-color histograms at every
finite round. -/
theorem CommonInitialPairProfile.iterated_histogram_eq
    [Fintype X] [Fintype Y] [DecidableEq K]
    {initialX : X → X → K} {initialY : Y → Y → K}
    (certificate : CommonInitialPairProfile initialX initialY)
    (t : Nat) :
    pairColorHistogram (iteratedExactRefinement initialX t) =
      pairColorHistogram (iteratedExactRefinement initialY t) := by
  let label := iteratedInitialProfileLabel certificate.tokens t
  calc
    pairColorHistogram (iteratedExactRefinement initialX t) =
        (pairColorHistogram initialX).map label := by
      unfold pairColorHistogram
      rw [Multiset.map_map]
      apply Multiset.map_congr
      · rfl
      · intro p hp
        exact iteratedExactRefinement_eq_initialProfileLabel
          initialX certificate.tokens certificate.tokens_left t p.1 p.2
    _ = (pairColorHistogram initialY).map label := by
      rw [certificate.initial_histogram]
    _ = pairColorHistogram (iteratedExactRefinement initialY t) := by
      unfold pairColorHistogram
      rw [Multiset.map_map]
      symm
      apply Multiset.map_congr
      · rfl
      · intro p hp
        exact iteratedExactRefinement_eq_initialProfileLabel
          initialY certificate.tokens certificate.tokens_right t p.1 p.2

/-- A common initial profile proves genuine exact pair/FWL equivalence at
all finite rounds. -/
theorem CommonInitialPairProfile.pairFWLEquivalent
    [Fintype X] [Fintype Y] [DecidableEq K]
    {initialX : X → X → K} {initialY : Y → Y → K}
    (certificate : CommonInitialPairProfile initialX initialY) :
    PairFWLEquivalent initialX initialY := by
  intro t gamma
  unfold roundColorMultiplicity
  rw [← pairColorHistogram_count, ← pairColorHistogram_count,
    certificate.iterated_histogram_eq t]

end ILGProof.PairRefinement
