import ILGTower.WL.ComponentParabolicMatching
import Mathlib.Combinatorics.SimpleGraph.Sum

/-!
# Direct sums of stable pair partitions

Componentwise paper-3-WL congruence requires a stable partition on a disjoint
union assembled from stable partitions on its summands.  The cross-summand
relations cannot be represented by one undifferentiated nonadjacency color:
their source and target diagonal fibers must remain visible.  This module
constructs exactly that direct-sum partition and proves its graph-initial
compatibility and refinement of every literal exact pair-refinement round.

The later algebraic transport between two such direct sums is deliberately
kept separate.  The construction here is unconditional and contains the
cross-fiber multiplicities needed by that transport.  Refinement is proved
only in the stable-to-exact direction; no reverse refinement, identification
with the canonical stabilized partition, or cross-sum transport is claimed.
-/

set_option autoImplicit false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower
namespace ComponentwiseCongruence

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.ComponentParabolicMatching

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Stable colors for a binary disjoint sum.  The first two summands are the
internal relations.  A cross relation is indexed by the diagonal fiber of
each endpoint, with the two orientations kept distinct. -/
abbrev StableSumColor
    (P : StablePairPartition X C) (Q : StablePairPartition Y D) :=
  C ⊕ (D ⊕ ((FiberColor P × FiberColor Q) ⊕
    (FiberColor Q × FiberColor P)))

/-- The direct-sum coloring induced by two equality-compatible stable
partitions. -/
noncomputable def stableSumColor
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q) :
    (X ⊕ Y) → (X ⊕ Y) → StableSumColor P Q
  | .inl x, .inl y => .inl (P.color x y)
  | .inr x, .inr y => .inr (.inl (Q.color x y))
  | .inl x, .inr y => .inr (.inr (.inl
      (P.diagonalFiberColor hEqP x, Q.diagonalFiberColor hEqQ y)))
  | .inr x, .inl y => .inr (.inr (.inr
      (Q.diagonalFiberColor hEqQ x, P.diagonalFiberColor hEqP y)))

private theorem replacementTokenMultiset_eq_of_color_eq
    {A K : Type*} [Fintype A] [DecidableEq K]
    (P : StablePairPartition A K) {x y x' y' : A}
    (h : P.color x y = P.color x' y') :
    replacementTokenMultiset P.color x y =
      replacementTokenMultiset P.color x' y' := by
  apply Multiset.ext.mpr
  rintro ⟨alpha, beta⟩
  rw [replacementTokenMultiset_count, replacementTokenMultiset_count]
  exact P.token_stable h alpha beta

private theorem stableSumColor_surjective
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q) :
    Function.Surjective (fun p : (X ⊕ Y) × (X ⊕ Y) ↦
      stableSumColor P Q hEqP hEqQ p.1 p.2) := by
  intro rho
  rcases rho with rho | rho
  · obtain ⟨⟨x, y⟩, hxy⟩ := P.color_surjective rho
    exact ⟨(.inl x, .inl y), congrArg Sum.inl hxy⟩
  · rcases rho with rho | rho
    · obtain ⟨⟨x, y⟩, hxy⟩ := Q.color_surjective rho
      exact ⟨(.inr x, .inr y), congrArg (Sum.inr ∘ Sum.inl) hxy⟩
    · rcases rho with rho | rho
      · rcases rho with ⟨alpha, beta⟩
        let x := (P.representative alpha.1).1
        let y := (Q.representative beta.1).1
        refine ⟨(.inl x, .inr y), ?_⟩
        simp only [stableSumColor, Sum.inr.injEq]
        congr 1
        apply Prod.ext
        · apply Subtype.ext
          change P.color x x = alpha.1
          calc
            P.color x x = P.color x (P.representative alpha.1).2 :=
              congrArg (P.color x) alpha.2
            _ = alpha.1 := P.color_representative alpha.1
        · apply Subtype.ext
          change Q.color y y = beta.1
          calc
            Q.color y y = Q.color y (Q.representative beta.1).2 :=
              congrArg (Q.color y) beta.2
            _ = beta.1 := Q.color_representative beta.1
      · rcases rho with ⟨beta, alpha⟩
        let x := (Q.representative beta.1).1
        let y := (P.representative alpha.1).1
        refine ⟨(.inr x, .inl y), ?_⟩
        simp only [stableSumColor, Sum.inr.injEq]
        congr 1
        · apply Subtype.ext
          change Q.color x x = beta.1
          calc
            Q.color x x = Q.color x (Q.representative beta.1).2 :=
              congrArg (Q.color x) beta.2
            _ = beta.1 := Q.color_representative beta.1
        · apply Subtype.ext
          change P.color y y = alpha.1
          calc
            P.color y y = P.color y (P.representative alpha.1).2 :=
              congrArg (P.color y) alpha.2
            _ = alpha.1 := P.color_representative alpha.1

private theorem replacement_inl_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (x y : X) :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x) (.inl y) =
      (replacementTokenMultiset P.color x y).map
          (fun token ↦
            (Sum.inl token.1, Sum.inl token.2)) +
        (Finset.univ : Finset Y).val.map (fun z ↦
          (Sum.inr (Sum.inr (Sum.inr
              (Q.diagonalFiberColor hEqQ z,
                P.diagonalFiberColor hEqP y))),
            Sum.inr (Sum.inr (Sum.inl
              (P.diagonalFiberColor hEqP x,
                Q.diagonalFiberColor hEqQ z))))) := by
  unfold replacementTokenMultiset
  change ((Finset.univ.disjSum Finset.univ).val.map _) = _
  rw [Finset.val_disjSum, Multiset.map_disjSum, Multiset.map_map]
  rfl

private theorem replacement_inr_inr
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (x y : Y) :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x) (.inr y) =
      (Finset.univ : Finset X).val.map (fun z ↦
          (Sum.inr (Sum.inr (Sum.inl
              (P.diagonalFiberColor hEqP z,
                Q.diagonalFiberColor hEqQ y))),
            Sum.inr (Sum.inr (Sum.inr
              (Q.diagonalFiberColor hEqQ x,
                P.diagonalFiberColor hEqP z))))) +
        (replacementTokenMultiset Q.color x y).map
          (fun token ↦
            (Sum.inr (Sum.inl token.1),
              Sum.inr (Sum.inl token.2))) := by
  unfold replacementTokenMultiset
  change ((Finset.univ.disjSum Finset.univ).val.map _) = _
  rw [Finset.val_disjSum, Multiset.map_disjSum, Multiset.map_map]
  rfl

private theorem replacement_inl_inr
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (x : X) (y : Y) :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x) (.inr y) =
      (replacementTokenMultiset P.color x x).map (fun token ↦
          (Sum.inr (Sum.inr (Sum.inl
              (P.targetFiberColor hEqP token.2,
                Q.diagonalFiberColor hEqQ y))),
            Sum.inl token.2)) +
        (replacementTokenMultiset Q.color y y).map (fun token ↦
          (Sum.inr (Sum.inl token.1),
            Sum.inr (Sum.inr (Sum.inl
              (P.diagonalFiberColor hEqP x,
                Q.sourceFiberColor hEqQ token.1))))) := by
  unfold replacementTokenMultiset
  change ((Finset.univ.disjSum Finset.univ).val.map _) = _
  rw [Finset.val_disjSum, Multiset.map_disjSum,
    Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · apply Multiset.map_congr rfl
    intro z _hz
    simp only [Function.comp_apply, stableSumColor]
    rw [P.targetFiberColor_color hEqP x z]
  · apply Multiset.map_congr rfl
    intro z _hz
    simp only [Function.comp_apply, stableSumColor]
    rw [Q.sourceFiberColor_color hEqQ z y]

private theorem replacement_inr_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (x : Y) (y : X) :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x) (.inl y) =
      (replacementTokenMultiset P.color y y).map (fun token ↦
          (Sum.inl token.1,
            Sum.inr (Sum.inr (Sum.inr
              (Q.diagonalFiberColor hEqQ x,
                P.sourceFiberColor hEqP token.1))))) +
        (replacementTokenMultiset Q.color x x).map (fun token ↦
          (Sum.inr (Sum.inr (Sum.inr
              (Q.targetFiberColor hEqQ token.2,
                P.diagonalFiberColor hEqP y))),
            Sum.inr (Sum.inl token.2))) := by
  unfold replacementTokenMultiset
  change ((Finset.univ.disjSum Finset.univ).val.map _) = _
  rw [Finset.val_disjSum, Multiset.map_disjSum,
    Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · apply Multiset.map_congr rfl
    intro z _hz
    simp only [Function.comp_apply, stableSumColor]
    rw [P.sourceFiberColor_color hEqP z y]
  · apply Multiset.map_congr rfl
    intro z _hz
    simp only [Function.comp_apply, stableSumColor]
    rw [Q.targetFiberColor_color hEqQ x z]

private theorem replacement_eq_inl_inl_of_color_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    {x y x' y' : X} (h : P.color x y = P.color x' y') :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x) (.inl y) =
      replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x') (.inl y') := by
  rw [replacement_inl_inl, replacement_inl_inl,
    replacementTokenMultiset_eq_of_color_eq P h]
  have hSource := P.sourceFiberColor_color hEqP x y
  have hSource' := P.sourceFiberColor_color hEqP x' y'
  have hTarget := P.targetFiberColor_color hEqP x y
  have hTarget' := P.targetFiberColor_color hEqP x' y'
  rw [← hSource, ← hSource', ← hTarget, ← hTarget', h]

private theorem replacement_eq_inr_inr_of_color_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    {x y x' y' : Y} (h : Q.color x y = Q.color x' y') :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x) (.inr y) =
      replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x') (.inr y') := by
  rw [replacement_inr_inr, replacement_inr_inr,
    replacementTokenMultiset_eq_of_color_eq Q h]
  have hSource := Q.sourceFiberColor_color hEqQ x y
  have hSource' := Q.sourceFiberColor_color hEqQ x' y'
  have hTarget := Q.targetFiberColor_color hEqQ x y
  have hTarget' := Q.targetFiberColor_color hEqQ x' y'
  rw [← hSource, ← hSource', ← hTarget, ← hTarget', h]

private theorem replacement_eq_inl_inr_of_fibers_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    {x x' : X} {y y' : Y}
    (hx : P.diagonalFiberColor hEqP x =
      P.diagonalFiberColor hEqP x')
    (hy : Q.diagonalFiberColor hEqQ y =
      Q.diagonalFiberColor hEqQ y') :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x) (.inr y) =
      replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inl x') (.inr y') := by
  rw [replacement_inl_inr, replacement_inl_inr]
  have hxdiag : P.color x x = P.color x' x' := by
    simpa only [StablePairPartition.diagonalFiberColor_val,
      StablePairPartition.vertexColor] using congrArg Subtype.val hx
  have hydiag : Q.color y y = Q.color y' y' := by
    simpa only [StablePairPartition.diagonalFiberColor_val,
      StablePairPartition.vertexColor] using congrArg Subtype.val hy
  rw [replacementTokenMultiset_eq_of_color_eq P hxdiag,
    replacementTokenMultiset_eq_of_color_eq Q hydiag, hx, hy]

private theorem replacement_eq_inr_inl_of_fibers_eq
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    {x x' : Y} {y y' : X}
    (hx : Q.diagonalFiberColor hEqQ x =
      Q.diagonalFiberColor hEqQ x')
    (hy : P.diagonalFiberColor hEqP y =
      P.diagonalFiberColor hEqP y') :
    replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x) (.inl y) =
      replacementTokenMultiset (stableSumColor P Q hEqP hEqQ)
        (.inr x') (.inl y') := by
  rw [replacement_inr_inl, replacement_inr_inl]
  have hxdiag : Q.color x x = Q.color x' x' := by
    simpa only [StablePairPartition.diagonalFiberColor_val,
      StablePairPartition.vertexColor] using congrArg Subtype.val hx
  have hydiag : P.color y y = P.color y' y' := by
    simpa only [StablePairPartition.diagonalFiberColor_val,
      StablePairPartition.vertexColor] using congrArg Subtype.val hy
  rw [replacementTokenMultiset_eq_of_color_eq P hydiag,
    replacementTokenMultiset_eq_of_color_eq Q hxdiag, hx, hy]

/-- The direct-sum coloring is token-stable.  The cross-summand cases use
the diagonal replacement multiset at each endpoint; this is exactly why the
cross colors retain both endpoint fiber labels. -/
private theorem stableSumColor_token_stable
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q) :
    ∀ {x y x' y' : X ⊕ Y},
      stableSumColor P Q hEqP hEqQ x y =
          stableSumColor P Q hEqP hEqQ x' y' →
        ∀ alpha beta : StableSumColor P Q,
          tokenMultiplicity (stableSumColor P Q hEqP hEqQ)
              alpha beta x y =
            tokenMultiplicity (stableSumColor P Q hEqP hEqQ)
              alpha beta x' y' := by
  classical
  intro x y x' y' hcolor alpha beta
  rw [← replacementTokenMultiset_count,
    ← replacementTokenMultiset_count]
  rcases x with x | x <;> rcases y with y | y <;>
    rcases x' with x' | x' <;> rcases y' with y' | y' <;>
    simp only [stableSumColor, Sum.inl.injEq, Sum.inr.injEq,
      Prod.mk.injEq, reduceCtorEq] at hcolor
  next x y x' y' =>
    rw [replacement_eq_inl_inl_of_color_eq P Q hEqP hEqQ hcolor]
  next x y x' y' =>
    rw [replacement_eq_inl_inr_of_fibers_eq
      P Q hEqP hEqQ hcolor.1 hcolor.2]
  next x y x' y' =>
    rw [replacement_eq_inr_inl_of_fibers_eq
      P Q hEqP hEqQ hcolor.1 hcolor.2]
  next x y x' y' =>
    rw [replacement_eq_inr_inr_of_color_eq P Q hEqP hEqQ hcolor]

/-- The stable direct sum of two equality-compatible stable pair
partitions. -/
noncomputable def stableSumPartition
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q) :
    StablePairPartition (X ⊕ Y) (StableSumColor P Q) where
  color := stableSumColor P Q hEqP hEqQ
  color_surjective := stableSumColor_surjective P Q hEqP hEqQ
  token_stable := stableSumColor_token_stable P Q hEqP hEqQ

/-- Equality remains visible in the stable direct sum. -/
theorem stableSumPartition_equalityCompatible
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q) :
    EqualityCompatible (stableSumPartition P Q hEqP hEqQ) := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  rcases x with x | x <;> rcases y with y | y <;>
    rcases x' with x' | x' <;> rcases y' with y' | y' <;>
    simp only [stableSumPartition, stableSumColor, Sum.inl.injEq,
      Sum.inr.injEq, reduceCtorEq] at hcolor ⊢
  all_goals
    first
    | simpa using hEqP.iff_of_color_eq hcolor
    | simpa using hEqQ.iff_of_color_eq hcolor

/-- Adjacency remains visible in the stable direct sum. -/
theorem stableSumPartition_adjacencyCompatible
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj) :
    AdjacencyCompatible (stableSumPartition P Q hEqP hEqQ)
      (G ⊕g H).Adj := by
  refine ⟨?_⟩
  intro x y x' y' hcolor
  rcases x with x | x <;> rcases y with y | y <;>
    rcases x' with x' | x' <;> rcases y' with y' | y' <;>
    simp only [stableSumPartition, stableSumColor, Sum.inl.injEq,
      Sum.inr.injEq, reduceCtorEq] at hcolor
  all_goals
    first
    | simpa only [SimpleGraph.sum_adj_inl] using
        hAdjP.iff_of_color_eq hcolor
    | simpa only [SimpleGraph.sum_adj_inr] using
        hAdjQ.iff_of_color_eq hcolor
    | simp

/-- The stable direct sum refines every literal exact pair-refinement round
of the disjoint-union graph. -/
theorem stableSumPartition_refinesGraphExactRounds
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj) :
    (stableSumPartition P Q hEqP hEqQ).RefinesExactRounds
      (graphInitialColor (G ⊕g H)) := by
  apply refinesGraphExactRounds_of_compatible
  · exact stableSumPartition_equalityCompatible P Q hEqP hEqQ
  · exact stableSumPartition_adjacencyCompatible
      G H P Q hEqP hEqQ hAdjP hAdjQ

end ComponentwiseCongruence
end ILGTower
