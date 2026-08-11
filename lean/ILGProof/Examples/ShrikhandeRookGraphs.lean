import ILGProof.PairRefinement.InitialProfileCertificate
import ILGProof.PairRefinement.NamedRoots
import Mathlib.Combinatorics.SimpleGraph.StronglyRegular

/-!
# The Shrikhande and four-by-four rook graphs

Both graphs use the paper and implementation's row-major labeling of
`Z/4Z × Z/4Z` by `Fin 16`.  The rook graph joins equal rows or columns.
The Shrikhande graph is the Cayley graph with generators
`±(1,0)`, `±(0,1)`, and `±(1,1)`.
-/

set_option autoImplicit false
set_option maxRecDepth 100000

namespace ILGProof.Examples

open ILGProof.PairRefinement

/-- Row coordinate in the row-major `4 × 4` labeling. -/
def gridRow (v : Fin 16) : Nat := v.val / 4

/-- Column coordinate in the row-major `4 × 4` labeling. -/
def gridColumn (v : Fin 16) : Nat := v.val % 4

/-- The `4 × 4` rook graph. -/
def rook4x4Graph : SimpleGraph (Fin 16) :=
  SimpleGraph.fromRel fun x y =>
    gridRow x = gridRow y ∨ gridColumn x = gridColumn y

/-- A forward half of the symmetric Shrikhande connection set. -/
def shrikhandeForward (x y : Fin 16) : Prop :=
  (gridRow y = (gridRow x + 1) % 4 ∧
      gridColumn y = gridColumn x) ∨
  (gridRow y = gridRow x ∧
      gridColumn y = (gridColumn x + 1) % 4) ∨
  (gridRow y = (gridRow x + 1) % 4 ∧
      gridColumn y = (gridColumn x + 1) % 4)

/-- The Shrikhande graph with the same row-major labeling as the code. -/
def shrikhandeGraph : SimpleGraph (Fin 16) :=
  SimpleGraph.fromRel shrikhandeForward

instance rook4x4GraphAdjDecidable : DecidableRel rook4x4Graph.Adj := by
  intro x y
  unfold rook4x4Graph
  infer_instance

instance shrikhandeGraphAdjDecidable : DecidableRel shrikhandeGraph.Adj := by
  intro x y
  unfold shrikhandeGraph shrikhandeForward
  infer_instance

/-- Computable common-neighbor count for a finite decidable graph. -/
def commonNeighborCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (x y : X) : Nat :=
  (G.neighborFinset x ∩ G.neighborFinset y).card

/-- The computable count agrees with Mathlib's common-neighbor subtype
cardinality. -/
theorem card_commonNeighbors_eq_commonNeighborCount
    {X : Type*} [Fintype X] [DecidableEq X]
    (G : SimpleGraph X) [DecidableRel G.Adj] (x y : X) :
    Fintype.card (G.commonNeighbors x y) = commonNeighborCount G x y := by
  rw [← Set.toFinset_card]
  simp [SimpleGraph.commonNeighbors, commonNeighborCount,
    ← SimpleGraph.neighborFinset_def]

/-- Every rook-graph vertex has degree six. -/
theorem rook4x4_degree_six : ∀ v, rook4x4Graph.degree v = 6 := by
  decide +kernel

/-- Every distinct rook-graph pair has two common neighbors. -/
theorem rook4x4_common_neighbors_two : ∀ v w,
    v ≠ w → commonNeighborCount rook4x4Graph v w = 2 := by
  decide +kernel

/-- Every Shrikhande vertex has degree six. -/
theorem shrikhande_degree_six : ∀ v, shrikhandeGraph.degree v = 6 := by
  decide +kernel

/-- Every distinct Shrikhande pair has two common neighbors. -/
theorem shrikhande_common_neighbors_two : ∀ v w,
    v ≠ w → commonNeighborCount shrikhandeGraph v w = 2 := by
  decide +kernel

/-- The rook graph has the paper's strongly regular parameters. -/
theorem rook4x4_isSRG : rook4x4Graph.IsSRGWith 16 6 2 2 := by
  refine ⟨by decide +kernel, ?_, ?_, ?_⟩
  · exact rook4x4_degree_six
  · intro v w hadj
    rw [card_commonNeighbors_eq_commonNeighborCount]
    exact rook4x4_common_neighbors_two v w hadj.ne
  · intro v w hvw hnonadj
    rw [card_commonNeighbors_eq_commonNeighborCount]
    exact rook4x4_common_neighbors_two v w hvw

/-- The Shrikhande graph has the same strongly regular parameters. -/
theorem shrikhande_isSRG : shrikhandeGraph.IsSRGWith 16 6 2 2 := by
  refine ⟨by decide +kernel, ?_, ?_, ?_⟩
  · exact shrikhande_degree_six
  · intro v w hadj
    rw [card_commonNeighbors_eq_commonNeighborCount]
    exact shrikhande_common_neighbors_two v w hadj.ne
  · intro v w hvw hnonadj
    rw [card_commonNeighbors_eq_commonNeighborCount]
    exact shrikhande_common_neighbors_two v w hvw

/-- Each root has the stated 48 edges. -/
theorem shrikhande_rook_edge_counts :
    Fintype.card shrikhandeGraph.edgeSet = 48 ∧
      Fintype.card rook4x4Graph.edgeSet = 48 := by
  decide +kernel

/-- The Shrikhande root is in the paper's Whitney-general class. -/
theorem shrikhande_whitneyGeneral : WhitneyGeneral shrikhandeGraph := by
  refine ⟨by decide +kernel, ?_, ?_⟩
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard

/-- The rook root is in the paper's Whitney-general class. -/
theorem rook4x4_whitneyGeneral : WhitneyGeneral rook4x4Graph := by
  refine ⟨by decide +kernel, ?_, ?_⟩
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard
  · rintro ⟨e⟩
    have hcard := Fintype.card_congr e.toEquiv
    norm_num at hcard

/-! ## Root exact pair-refinement certificate -/

/-- The common initial replacement-token profile, represented by one
Shrikhande pair from each of the diagonal, adjacent, and nonadjacent classes. -/
def shrikhandeRookInitialTokens :
    GraphInitialColor → Multiset (GraphInitialColor × GraphInitialColor)
  | .diagonal => replacementTokenMultiset
      (decidableGraphInitialColor shrikhandeGraph) 0 0
  | .adjacent => replacementTokenMultiset
      (decidableGraphInitialColor shrikhandeGraph) 0 1
  | .distinctNonadjacent => replacementTokenMultiset
      (decidableGraphInitialColor shrikhandeGraph) 0 2

/-- In the Shrikhande graph, the initial replacement profile depends only on
the initial equality/adjacency class. -/
theorem shrikhande_initial_tokens : ∀ x y,
    replacementTokenMultiset
        (decidableGraphInitialColor shrikhandeGraph) x y =
      shrikhandeRookInitialTokens
        (decidableGraphInitialColor shrikhandeGraph x y) := by
  decide +kernel

/-- The rook graph has literally the same initial replacement profile. -/
theorem rook4x4_initial_tokens : ∀ x y,
    replacementTokenMultiset
        (decidableGraphInitialColor rook4x4Graph) x y =
      shrikhandeRookInitialTokens
        (decidableGraphInitialColor rook4x4Graph x y) := by
  decide +kernel

/-- The initial diagonal, adjacency, and nonadjacency class sizes agree. -/
theorem shrikhande_rook_initial_histogram :
    pairColorHistogram (decidableGraphInitialColor shrikhandeGraph) =
      pairColorHistogram (decidableGraphInitialColor rook4x4Graph) := by
  decide +kernel

/-- A reusable finite initial-profile certificate for the root pair. -/
def shrikhandeRookInitialProfile : CommonInitialPairProfile
    (decidableGraphInitialColor shrikhandeGraph)
    (decidableGraphInitialColor rook4x4Graph) where
  tokens := shrikhandeRookInitialTokens
  tokens_left := shrikhande_initial_tokens
  tokens_right := rook4x4_initial_tokens
  initial_histogram := shrikhande_rook_initial_histogram

/-- The roots have identical exact pair/2-FWL histograms at every round. -/
theorem shrikhande_rook_root_pair_equivalent :
    ExactGraphPairRefinementEquivalent shrikhandeGraph rook4x4Graph := by
  change PairFWLEquivalent (graphInitialColor shrikhandeGraph)
    (graphInitialColor rook4x4Graph)
  rw [← decidableGraphInitialColor_eq_graphInitialColor shrikhandeGraph,
    ← decidableGraphInitialColor_eq_graphInitialColor rook4x4Graph]
  exact shrikhandeRookInitialProfile.pairFWLEquivalent

end ILGProof.Examples
