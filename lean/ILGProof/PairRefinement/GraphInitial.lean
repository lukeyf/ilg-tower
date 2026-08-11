import ILGProof.PairRefinement.CoherentAlgebra
import ILGProof.PairRefinement.Exact
import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Tactic.DeriveFintype

/-!
# Graph initial colors for exact pair refinement

This file instantiates exact joint pair refinement with the paper's shared
three-valued initial color: diagonal, adjacent, and distinct nonadjacent.  It
proves that all later exact colors retain equality and adjacency information.

It also defines the recursive action of coordinate reversal on exact color
signatures.  The graph coloring is equivariant for this action, which supplies
the equality, adjacency, and transpose compatibility hypotheses used by the
coherent-algebra development.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v

variable {X : Type u} {C : Type v} [Fintype X]

/-- The common initial pair-color type for every simple graph.
-/
inductive GraphInitialColor
  | diagonal
  | adjacent
  | distinctNonadjacent
  deriving DecidableEq, Fintype

open scoped Classical in
/-- The paper's three initial pair classes: equality, adjacency, and distinct
nonadjacency.
-/
noncomputable def graphInitialColor (G : SimpleGraph X) (x y : X) :
    GraphInitialColor :=
  if x = y then .diagonal
  else if G.Adj x y then .adjacent
  else .distinctNonadjacent

omit [Fintype X] in
/-- A pair has the diagonal initial color exactly when its coordinates agree.
-/
@[simp]
theorem graphInitialColor_eq_diagonal_iff
    (G : SimpleGraph X) (x y : X) :
    graphInitialColor G x y = .diagonal ↔ x = y := by
  classical
  by_cases hxy : x = y
  · simp [graphInitialColor, hxy]
  · by_cases hadj : G.Adj x y <;>
      simp [graphInitialColor, hxy, hadj]

omit [Fintype X] in
/-- A pair has the adjacent initial color exactly when it is an edge.
-/
@[simp]
theorem graphInitialColor_eq_adjacent_iff
    (G : SimpleGraph X) (x y : X) :
    graphInitialColor G x y = .adjacent ↔ G.Adj x y := by
  classical
  by_cases hxy : x = y
  · subst y
    simp [graphInitialColor]
  · by_cases hadj : G.Adj x y <;>
      simp [graphInitialColor, hxy, hadj]

omit [Fintype X] in
/-- The third initial color records distinct nonadjacent pairs exactly.
-/
@[simp]
theorem graphInitialColor_eq_distinctNonadjacent_iff
    (G : SimpleGraph X) (x y : X) :
    graphInitialColor G x y = .distinctNonadjacent ↔
      x ≠ y ∧ ¬G.Adj x y := by
  classical
  by_cases hxy : x = y <;>
    by_cases hadj : G.Adj x y <;>
    simp [graphInitialColor, hxy, hadj]

omit [Fintype X] in
/-- The graph initial color is invariant under reversing coordinates.
-/
theorem graphInitialColor_swap (G : SimpleGraph X) (x y : X) :
    graphInitialColor G y x = graphInitialColor G x y := by
  classical
  by_cases hxy : x = y
  · subst y
    rfl
  · have hyx : y ≠ x := Ne.symm hxy
    by_cases hadj : G.Adj x y
    · simp [graphInitialColor, hxy, hyx, hadj, hadj.symm]
    · have hnadj : ¬G.Adj y x := fun h => hadj h.symm
      simp [graphInitialColor, hxy, hyx, hadj, hnadj]

/-- Equality of exact colors at any round implies equality of their initial
colors.  Exact refinement can split initial classes but never merge them.
-/
theorem initialColor_eq_of_iteratedExactRefinement_eq [DecidableEq C]
    (initial : X -> X -> C) (t : Nat) {x y x' y' : X}
    (hcolor : iteratedExactRefinement initial t x y =
      iteratedExactRefinement initial t x' y') :
    initial x y = initial x' y' := by
  induction t with
  | zero => exact hcolor
  | succ t ih =>
      apply ih
      exact congrArg Prod.fst hcolor

/-- Equal round-`t` graph colors cannot confuse diagonal and off-diagonal
pairs.
-/
theorem equality_iff_of_iteratedGraphColor_eq
    (G : SimpleGraph X) (t : Nat) {x y x' y' : X}
    (hcolor : iteratedExactRefinement (graphInitialColor G) t x y =
      iteratedExactRefinement (graphInitialColor G) t x' y') :
    (x = y ↔ x' = y') := by
  have hinitial := initialColor_eq_of_iteratedExactRefinement_eq
    (graphInitialColor G) t hcolor
  calc
    x = y ↔ graphInitialColor G x y = .diagonal :=
      (graphInitialColor_eq_diagonal_iff G x y).symm
    _ ↔ graphInitialColor G x' y' = .diagonal := by rw [hinitial]
    _ ↔ x' = y' := graphInitialColor_eq_diagonal_iff G x' y'

/-- Equal round-`t` graph colors cannot confuse adjacent and nonadjacent
pairs.
-/
theorem adjacency_iff_of_iteratedGraphColor_eq
    (G : SimpleGraph X) (t : Nat) {x y x' y' : X}
    (hcolor : iteratedExactRefinement (graphInitialColor G) t x y =
      iteratedExactRefinement (graphInitialColor G) t x' y') :
    (G.Adj x y ↔ G.Adj x' y') := by
  have hinitial := initialColor_eq_of_iteratedExactRefinement_eq
    (graphInitialColor G) t hcolor
  calc
    G.Adj x y ↔ graphInitialColor G x y = .adjacent :=
      (graphInitialColor_eq_adjacent_iff G x y).symm
    _ ↔ graphInitialColor G x' y' = .adjacent := by rw [hinitial]
    _ ↔ G.Adj x' y' := graphInitialColor_eq_adjacent_iff G x' y'

/-- Recursive coordinate reversal on an exact color.  At a successor round,
the old color is reversed recursively and each replacement token `(a,b)` is
sent to `(transpose b, transpose a)`.
-/
def iteratedExactColorTranspose (baseTranspose : C -> C) :
    (t : Nat) -> IteratedExactColor C t -> IteratedExactColor C t
  | 0, color => baseTranspose color
  | t + 1, color =>
      (iteratedExactColorTranspose baseTranspose t color.1,
        color.2.map fun token =>
          (iteratedExactColorTranspose baseTranspose t token.2,
            iteratedExactColorTranspose baseTranspose t token.1))

/-- If the initial coloring is equivariant under coordinate reversal, every
exact refinement round is equivariant under the recursive transpose action.
-/
theorem iteratedExactRefinement_swap [DecidableEq C]
    (initial : X -> X -> C) (baseTranspose : C -> C)
    (hinitial : forall x y, initial y x = baseTranspose (initial x y))
    (t : Nat) (x y : X) :
    iteratedExactRefinement initial t y x =
      iteratedExactColorTranspose baseTranspose t
        (iteratedExactRefinement initial t x y) := by
  induction t generalizing x y with
  | zero => exact hinitial x y
  | succ t ih =>
      apply Prod.ext
      · exact ih x y
      · simp only [iteratedExactRefinement, exactJointRefinement,
          iteratedExactColorTranspose]
        unfold replacementTokenMultiset
        rw [Multiset.map_map]
        apply congrArg
          (fun f => (Finset.univ : Finset X).val.map f)
        funext z
        simp only [Function.comp_apply]
        rw [ih x z, ih z y]

/-- For graph initial colors, the base transpose is the identity.
-/
theorem iteratedGraphColor_swap (G : SimpleGraph X)
    (t : Nat) (x y : X) :
    iteratedExactRefinement (graphInitialColor G) t y x =
      iteratedExactColorTranspose id t
        (iteratedExactRefinement (graphInitialColor G) t x y) :=
  iteratedExactRefinement_swap (graphInitialColor G) id
    (graphInitialColor_swap G) t x y

/-- The stable pair partition produced from the graph's exact refinement.
-/
noncomputable abbrev graphStablePairPartition (G : SimpleGraph X) :=
  stablePairPartitionOfExactRefinement (graphInitialColor G)

/-- The automatically stabilized graph partition preserves equality.
-/
theorem graphStablePairPartition_equalityCompatible (G : SimpleGraph X) :
    StablePairPartition.EqualityCompatible (graphStablePairPartition G) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply equality_iff_of_iteratedGraphColor_eq G
    (exactStabilizationRound (graphInitialColor G))
  exact congrArg Subtype.val hcolor

/-- The automatically stabilized graph partition preserves adjacency.
-/
theorem graphStablePairPartition_adjacencyCompatible (G : SimpleGraph X) :
    StablePairPartition.AdjacencyCompatible
      (graphStablePairPartition G) G.Adj := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply adjacency_iff_of_iteratedGraphColor_eq G
    (exactStabilizationRound (graphInitialColor G))
  exact congrArg Subtype.val hcolor

/-- The automatically stabilized graph partition is compatible with
coordinate reversal, and therefore supports transpose closure.
-/
theorem graphStablePairPartition_swapCompatible (G : SimpleGraph X) :
    StablePairPartition.SwapCompatible (graphStablePairPartition G) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  apply Subtype.ext
  change iteratedExactRefinement (graphInitialColor G)
      (exactStabilizationRound (graphInitialColor G)) y x =
    iteratedExactRefinement (graphInitialColor G)
      (exactStabilizationRound (graphInitialColor G)) y' x'
  have hbase : iteratedExactRefinement (graphInitialColor G)
      (exactStabilizationRound (graphInitialColor G)) x y =
    iteratedExactRefinement (graphInitialColor G)
      (exactStabilizationRound (graphInitialColor G)) x' y' :=
    congrArg Subtype.val hcolor
  calc
    iteratedExactRefinement (graphInitialColor G)
        (exactStabilizationRound (graphInitialColor G)) y x =
      iteratedExactColorTranspose id
        (exactStabilizationRound (graphInitialColor G))
        (iteratedExactRefinement (graphInitialColor G)
          (exactStabilizationRound (graphInitialColor G)) x y) :=
      iteratedGraphColor_swap G
        (exactStabilizationRound (graphInitialColor G)) x y
    _ = iteratedExactColorTranspose id
        (exactStabilizationRound (graphInitialColor G))
        (iteratedExactRefinement (graphInitialColor G)
          (exactStabilizationRound (graphInitialColor G)) x' y') :=
      congrArg
        (iteratedExactColorTranspose id
          (exactStabilizationRound (graphInitialColor G))) hbase
    _ = iteratedExactRefinement (graphInitialColor G)
        (exactStabilizationRound (graphInitialColor G)) y' x' :=
      (iteratedGraphColor_swap G
        (exactStabilizationRound (graphInitialColor G)) x' y').symm

end ILGProof.PairRefinement
