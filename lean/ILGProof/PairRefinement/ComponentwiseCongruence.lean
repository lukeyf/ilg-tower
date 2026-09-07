import ILGProof.PairRefinement.StablePairBridge
import ILGProof.PairRefinement.FiberStructure
import ILGProof.PairRefinement.FiberTransport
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

namespace ILGProof.PairRefinement
namespace ComponentwiseCongruence

open StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Token stability plus graph-initial compatibility makes a stable partition
refine every literal pair-refinement round. -/
theorem refinesExactRounds_of_initialCompatible
    {A KColor Base : Type*} [Fintype A]
    [DecidableEq KColor] [DecidableEq Base]
    (R : StablePairPartition A KColor)
    (initial : A → A → Base)
    (hInitial : ∀ {x y x' y' : A},
      R.color x y = R.color x' y' → initial x y = initial x' y') :
    R.RefinesExactRounds initial := by
  classical
  intro s
  induction s with
  | zero =>
      intro x y x' y' hcolor
      exact hInitial hcolor
  | succ s ih =>
      intro x y x' y' hcolor
      apply Prod.ext
      · exact ih hcolor
      · let label : KColor → IteratedExactColor Base s := fun rho ↦
          iteratedExactRefinement initial s
            (R.representative rho).1 (R.representative rho).2
        let mapToken : (KColor × KColor) →
            (IteratedExactColor Base s × IteratedExactColor Base s) :=
          fun token ↦ (label token.1, label token.2)
        have hfactor (a b : A) :
            replacementTokenMultiset
                (iteratedExactRefinement initial s) a b =
              (replacementTokenMultiset R.color a b).map mapToken := by
          unfold replacementTokenMultiset
          rw [Multiset.map_map]
          apply Multiset.map_congr rfl
          intro z _hz
          simp only [Function.comp_apply, mapToken, label]
          apply Prod.ext
          · exact ih (R.color_representative (R.color z b)).symm
          · exact ih (R.color_representative (R.color a z)).symm
        have hstable :
            replacementTokenMultiset R.color x y =
              replacementTokenMultiset R.color x' y' := by
          apply Multiset.ext.mpr
          rintro ⟨alpha, beta⟩
          rw [replacementTokenMultiset_count,
            replacementTokenMultiset_count]
          exact R.token_stable hcolor alpha beta
        simp only [iteratedExactRefinement, exactJointRefinement_snd]
        rw [hfactor x y, hfactor x' y', hstable]

/-- Equality and adjacency compatibility specialize the preceding induction
to graph initial colors. -/
theorem refinesGraphExactRounds_of_compatible
    {A KColor : Type*} [Fintype A] [DecidableEq KColor]
    (J : SimpleGraph A) (R : StablePairPartition A KColor)
    (hEq : EqualityCompatible R)
    (hAdj : AdjacencyCompatible R J.Adj) :
    R.RefinesExactRounds (graphInitialColor J) := by
  apply refinesExactRounds_of_initialCompatible R (graphInitialColor J)
  intro x y x' y' hcolor
  have heq := hEq.iff_of_color_eq hcolor
  have hadj := hAdj.iff_of_color_eq hcolor
  by_cases hxy : x = y
  · have hxy' : x' = y' := heq.mp hxy
    simp [graphInitialColor, hxy, hxy']
  · have hxy' : x' ≠ y' := fun h ↦ hxy (heq.mpr h)
    by_cases ha : J.Adj x y
    · have ha' : J.Adj x' y' := hadj.mp ha
      simp [graphInitialColor, hxy, hxy', ha, ha']
    · have ha' : ¬J.Adj x' y' := fun h ↦ ha (hadj.mpr h)
      simp [graphInitialColor, hxy, hxy', ha, ha']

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

theorem stableSumPartition_relationSize_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (rho : C) :
    (stableSumPartition P Q hEqP hEqQ).relationSize (.inl rho) =
      P.relationSize rho := by
  classical
  unfold relationSize
  symm
  apply Finset.card_bij (fun xy _ ↦
    ((Sum.inl xy.1 : X ⊕ Y), (Sum.inl xy.2 : X ⊕ Y)))
  · intro xy hxy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hxy ⊢
    simpa only [stableSumPartition, stableSumColor,
      Sum.inl.injEq] using hxy
  · intro xy _ zw _ h
    exact Prod.ext (Sum.inl.inj (congrArg Prod.fst h))
      (Sum.inl.inj (congrArg Prod.snd h))
  · rintro ⟨z, w⟩ hzw
    rcases z with z | z <;> rcases w with w | w
    · refine ⟨(z, w), ?_, rfl⟩
      simpa only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inl.injEq] using hzw
    all_goals
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, reduceCtorEq] at hzw

theorem stableSumPartition_relationSize_inr_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (rho : D) :
    (stableSumPartition P Q hEqP hEqQ).relationSize (.inr (.inl rho)) =
      Q.relationSize rho := by
  classical
  unfold relationSize
  symm
  apply Finset.card_bij (fun xy _ ↦
    ((Sum.inr xy.1 : X ⊕ Y), (Sum.inr xy.2 : X ⊕ Y)))
  · intro xy hxy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hxy ⊢
    simpa only [stableSumPartition, stableSumColor,
      Sum.inr.injEq, Sum.inl.injEq] using hxy
  · intro xy _ zw _ h
    exact Prod.ext (Sum.inr.inj (congrArg Prod.fst h))
      (Sum.inr.inj (congrArg Prod.snd h))
  · rintro ⟨z, w⟩ hzw
    rcases z with z | z <;> rcases w with w | w
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, reduceCtorEq] at hzw
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw
    · refine ⟨(z, w), ?_, rfl⟩
      simpa only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        Sum.inl.injEq] using hzw

theorem stableSumPartition_relationSize_cross_lr
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (alpha : FiberColor P) (beta : FiberColor Q) :
    (stableSumPartition P Q hEqP hEqQ).relationSize
        (.inr (.inr (.inl (alpha, beta)))) =
      (P.diagonalFiberFinset alpha).card *
        (Q.diagonalFiberFinset beta).card := by
  classical
  unfold relationSize
  rw [← Finset.card_product]
  symm
  apply Finset.card_bij (fun xy _ ↦
    ((Sum.inl xy.1 : X ⊕ Y), (Sum.inr xy.2 : X ⊕ Y)))
  · intro xy hxy
    rw [Finset.mem_product] at hxy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      stableSumPartition, stableSumColor, Sum.inr.injEq,
      Sum.inl.injEq, Prod.mk.injEq]
    constructor
    · apply Subtype.ext
      simpa only [diagonalFiberColor_val, vertexColor] using
        (P.mem_diagonalFiberFinset_iff alpha xy.1).mp hxy.1
    · apply Subtype.ext
      simpa only [diagonalFiberColor_val, vertexColor] using
        (Q.mem_diagonalFiberFinset_iff beta xy.2).mp hxy.2
  · intro xy _ zw _ h
    exact Prod.ext (Sum.inl.inj (congrArg Prod.fst h))
      (Sum.inr.inj (congrArg Prod.snd h))
  · rintro ⟨z, w⟩ hzw
    rcases z with z | z <;> rcases w with w | w
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, reduceCtorEq] at hzw
    · refine ⟨(z, w), ?_, rfl⟩
      rw [Finset.mem_product]
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        Sum.inl.injEq, Prod.mk.injEq] at hzw
      constructor
      · apply (P.mem_diagonalFiberFinset_iff alpha z).mpr
        exact congrArg Subtype.val hzw.1
      · apply (Q.mem_diagonalFiberFinset_iff beta w).mpr
        exact congrArg Subtype.val hzw.2
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw

theorem stableSumPartition_relationSize_cross_rl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (beta : FiberColor Q) (alpha : FiberColor P) :
    (stableSumPartition P Q hEqP hEqQ).relationSize
        (.inr (.inr (.inr (beta, alpha)))) =
      (Q.diagonalFiberFinset beta).card *
        (P.diagonalFiberFinset alpha).card := by
  classical
  unfold relationSize
  rw [← Finset.card_product]
  symm
  apply Finset.card_bij (fun xy _ ↦
    ((Sum.inr xy.1 : X ⊕ Y), (Sum.inl xy.2 : X ⊕ Y)))
  · intro xy hxy
    rw [Finset.mem_product] at hxy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and,
      stableSumPartition, stableSumColor, Sum.inr.injEq,
      Prod.mk.injEq]
    constructor
    · apply Subtype.ext
      simpa only [diagonalFiberColor_val, vertexColor] using
        (Q.mem_diagonalFiberFinset_iff beta xy.1).mp hxy.1
    · apply Subtype.ext
      simpa only [diagonalFiberColor_val, vertexColor] using
        (P.mem_diagonalFiberFinset_iff alpha xy.2).mp hxy.2
  · intro xy _ zw _ h
    exact Prod.ext (Sum.inr.inj (congrArg Prod.fst h))
      (Sum.inl.inj (congrArg Prod.snd h))
  · rintro ⟨z, w⟩ hzw
    rcases z with z | z <;> rcases w with w | w
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, reduceCtorEq] at hzw
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw
    · refine ⟨(z, w), ?_, rfl⟩
      rw [Finset.mem_product]
      simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        Prod.mk.injEq] at hzw
      constructor
      · apply (Q.mem_diagonalFiberFinset_iff beta z).mpr
        exact congrArg Subtype.val hzw.1
      · apply (P.mem_diagonalFiberFinset_iff alpha w).mpr
        exact congrArg Subtype.val hzw.2
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and,
        stableSumPartition, stableSumColor, Sum.inr.injEq,
        reduceCtorEq] at hzw

theorem diagonalFiberColor_representative_fst
    (P : StablePairPartition X C) (hEqP : EqualityCompatible P)
    (alpha : FiberColor P) :
    P.diagonalFiberColor hEqP (P.representative alpha.1).1 = alpha := by
  apply Subtype.ext
  change P.color (P.representative alpha.1).1
      (P.representative alpha.1).1 = alpha.1
  calc
    P.color (P.representative alpha.1).1
        (P.representative alpha.1).1 =
      P.color (P.representative alpha.1).1
        (P.representative alpha.1).2 :=
      congrArg (P.color (P.representative alpha.1).1) alpha.2
    _ = alpha.1 := P.color_representative alpha.1

theorem stableSumPartition_representative_eq_iff_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (rho : C) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (PS.representative (.inl rho)).1 = (PS.representative (.inl rho)).2 ↔
      (P.representative rho).1 = (P.representative rho).2 := by
  let PS := stableSumPartition P Q hEqP hEqQ
  have hcolor : PS.color (PS.representative (.inl rho)).1
      (PS.representative (.inl rho)).2 =
      PS.color (.inl (P.representative rho).1)
        (.inl (P.representative rho).2) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor,
      P.color_representative]
  have h := (stableSumPartition_equalityCompatible P Q hEqP hEqQ).iff_of_color_eq
    hcolor
  simpa only [Sum.inl.injEq] using h

theorem stableSumPartition_representative_eq_iff_inr_inl
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (rho : D) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (PS.representative (.inr (.inl rho))).1 =
        (PS.representative (.inr (.inl rho))).2 ↔
      (Q.representative rho).1 = (Q.representative rho).2 := by
  let PS := stableSumPartition P Q hEqP hEqQ
  have hcolor : PS.color (PS.representative (.inr (.inl rho))).1
      (PS.representative (.inr (.inl rho))).2 =
      PS.color (.inr (Q.representative rho).1)
        (.inr (Q.representative rho).2) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor,
      Q.color_representative]
  have h := (stableSumPartition_equalityCompatible P Q hEqP hEqQ).iff_of_color_eq
    hcolor
  simpa only [Sum.inr.injEq] using h

theorem stableSumPartition_representative_cross_lr_ne
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (alpha : FiberColor P) (beta : FiberColor Q) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (PS.representative (.inr (.inr (.inl (alpha, beta))))).1 ≠
      (PS.representative (.inr (.inr (.inl (alpha, beta))))).2 := by
  dsimp only
  let PS := stableSumPartition P Q hEqP hEqQ
  let x := (P.representative alpha.1).1
  let y := (Q.representative beta.1).1
  have hcolor : PS.color (PS.representative (.inr (.inr (.inl (alpha, beta))))).1
      (PS.representative (.inr (.inr (.inl (alpha, beta))))).2 =
      PS.color (.inl x) (.inr y) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor, x, y,
      diagonalFiberColor_representative_fst]
  have hiff := (stableSumPartition_equalityCompatible P Q hEqP hEqQ).iff_of_color_eq
    hcolor
  intro heq
  have := hiff.mp heq
  simp only [reduceCtorEq] at this

theorem stableSumPartition_representative_cross_rl_ne
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (beta : FiberColor Q) (alpha : FiberColor P) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (PS.representative (.inr (.inr (.inr (beta, alpha))))).1 ≠
      (PS.representative (.inr (.inr (.inr (beta, alpha))))).2 := by
  dsimp only
  let PS := stableSumPartition P Q hEqP hEqQ
  let x := (Q.representative beta.1).1
  let y := (P.representative alpha.1).1
  have hcolor : PS.color (PS.representative (.inr (.inr (.inr (beta, alpha))))).1
      (PS.representative (.inr (.inr (.inr (beta, alpha))))).2 =
      PS.color (.inr x) (.inl y) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor, x, y,
      diagonalFiberColor_representative_fst]
  have hiff := (stableSumPartition_equalityCompatible P Q hEqP hEqQ).iff_of_color_eq
    hcolor
  intro heq
  have := hiff.mp heq
  simp only [reduceCtorEq] at this

theorem stableSumPartition_representative_adj_iff_inl
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj)
    (rho : C) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (G ⊕g H).Adj (PS.representative (.inl rho)).1
        (PS.representative (.inl rho)).2 ↔
      G.Adj (P.representative rho).1 (P.representative rho).2 := by
  let PS := stableSumPartition P Q hEqP hEqQ
  have hcolor : PS.color (PS.representative (.inl rho)).1
      (PS.representative (.inl rho)).2 =
      PS.color (.inl (P.representative rho).1)
        (.inl (P.representative rho).2) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor,
      P.color_representative]
  have h := (stableSumPartition_adjacencyCompatible
    G H P Q hEqP hEqQ hAdjP hAdjQ).iff_of_color_eq hcolor
  simpa only [SimpleGraph.sum_adj_inl] using h

theorem stableSumPartition_representative_adj_iff_inr_inl
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj)
    (rho : D) :
    let PS := stableSumPartition P Q hEqP hEqQ
    (G ⊕g H).Adj (PS.representative (.inr (.inl rho))).1
        (PS.representative (.inr (.inl rho))).2 ↔
      H.Adj (Q.representative rho).1 (Q.representative rho).2 := by
  let PS := stableSumPartition P Q hEqP hEqQ
  have hcolor : PS.color (PS.representative (.inr (.inl rho))).1
      (PS.representative (.inr (.inl rho))).2 =
      PS.color (.inr (Q.representative rho).1)
        (.inr (Q.representative rho).2) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor,
      Q.color_representative]
  have h := (stableSumPartition_adjacencyCompatible
    G H P Q hEqP hEqQ hAdjP hAdjQ).iff_of_color_eq hcolor
  simpa only [SimpleGraph.sum_adj_inr] using h

theorem stableSumPartition_representative_cross_lr_not_adj
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj)
    (alpha : FiberColor P) (beta : FiberColor Q) :
    let PS := stableSumPartition P Q hEqP hEqQ
    ¬(G ⊕g H).Adj (PS.representative (.inr (.inr (.inl (alpha, beta))))).1
      (PS.representative (.inr (.inr (.inl (alpha, beta))))).2 := by
  dsimp only
  let PS := stableSumPartition P Q hEqP hEqQ
  let x := (P.representative alpha.1).1
  let y := (Q.representative beta.1).1
  have hcolor : PS.color (PS.representative (.inr (.inr (.inl (alpha, beta))))).1
      (PS.representative (.inr (.inr (.inl (alpha, beta))))).2 =
      PS.color (.inl x) (.inr y) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor, x, y,
      diagonalFiberColor_representative_fst]
  have hcompat := stableSumPartition_adjacencyCompatible
    G H P Q hEqP hEqQ hAdjP hAdjQ
  have hiff := hcompat.iff_of_color_eq hcolor
  intro hadj
  have := hiff.mp hadj
  simp [SimpleGraph.sum] at this

theorem stableSumPartition_representative_cross_rl_not_adj
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (hEqP : EqualityCompatible P) (hEqQ : EqualityCompatible Q)
    (hAdjP : AdjacencyCompatible P G.Adj)
    (hAdjQ : AdjacencyCompatible Q H.Adj)
    (beta : FiberColor Q) (alpha : FiberColor P) :
    let PS := stableSumPartition P Q hEqP hEqQ
    ¬(G ⊕g H).Adj (PS.representative (.inr (.inr (.inr (beta, alpha))))).1
      (PS.representative (.inr (.inr (.inr (beta, alpha))))).2 := by
  dsimp only
  let PS := stableSumPartition P Q hEqP hEqQ
  let x := (Q.representative beta.1).1
  let y := (P.representative alpha.1).1
  have hcolor : PS.color (PS.representative (.inr (.inr (.inr (beta, alpha))))).1
      (PS.representative (.inr (.inr (.inr (beta, alpha))))).2 =
      PS.color (.inr x) (.inl y) := by
    rw [PS.color_representative]
    simp only [PS, stableSumPartition, stableSumColor, x, y,
      diagonalFiberColor_representative_fst]
  have hcompat := stableSumPartition_adjacencyCompatible
    G H P Q hEqP hEqQ hAdjP hAdjQ
  have hiff := hcompat.iff_of_color_eq hcolor
  intro hadj
  have := hiff.mp hadj
  simp [SimpleGraph.sum] at this

/-! ## Transport between binary stable sums -/

section SumTransport

variable {X' Y' C' D' : Type*}
variable [Fintype X'] [Fintype Y'] [Fintype C'] [Fintype D']
variable [DecidableEq C'] [DecidableEq D']
variable {P : StablePairPartition X C}
variable {Q : StablePairPartition Y D}
variable {P' : StablePairPartition X' C'}
variable {Q' : StablePairPartition Y' D'}
variable {adjX : X → X → Prop} {adjX' : X' → X' → Prop}
variable {adjY : Y → Y → Prop} {adjY' : Y' → Y' → Prop}
variable {eP : C ≃ C'} {eQ : D ≃ D'}

/-- The color bijection induced on binary stable sums by two component
bridges. -/
noncomputable def stableSumColorEquiv
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) :
    StableSumColor P Q ≃ StableSumColor P' Q' :=
  Equiv.sumCongr eP <|
    Equiv.sumCongr eQ <|
      Equiv.sumCongr
        (Equiv.prodCongr BP.fiberColorEquiv BQ.fiberColorEquiv)
        (Equiv.prodCongr BQ.fiberColorEquiv BP.fiberColorEquiv)

@[simp]
theorem stableSumColorEquiv_inl
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) (rho : C) :
    stableSumColorEquiv BP BQ (.inl rho) = .inl (eP rho) := rfl

@[simp]
theorem stableSumColorEquiv_inr_inl
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) (rho : D) :
    stableSumColorEquiv BP BQ (.inr (.inl rho)) =
      .inr (.inl (eQ rho)) := rfl

@[simp]
theorem stableSumColorEquiv_cross_lr
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    (alpha : FiberColor P) (beta : FiberColor Q) :
    stableSumColorEquiv BP BQ (.inr (.inr (.inl (alpha, beta)))) =
      .inr (.inr (.inl
        (BP.fiberColorEquiv alpha, BQ.fiberColorEquiv beta))) := rfl

@[simp]
theorem stableSumColorEquiv_cross_rl
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    (beta : FiberColor Q) (alpha : FiberColor P) :
    stableSumColorEquiv BP BQ (.inr (.inr (.inr (beta, alpha)))) =
      .inr (.inr (.inr
        (BQ.fiberColorEquiv beta, BP.fiberColorEquiv alpha))) := rfl

/-- A component bridge transports the complete replacement-token multiset
at any two pairs carrying corresponding stable colors. -/
theorem replacementTokenMultiset_map_eq_of_bridge
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    {x y : X} {x' y' : X'}
    (hcolor : P'.color x' y' = eP (P.color x y)) :
    (replacementTokenMultiset P.color x y).map
        (Equiv.prodCongr eP eP) =
      replacementTokenMultiset P'.color x' y' := by
  classical
  apply Multiset.ext.mpr
  intro token'
  let token : C × C :=
    ((Equiv.prodCongr eP eP).symm token')
  have htoken : token' = Equiv.prodCongr eP eP token := by
    exact ((Equiv.prodCongr eP eP).apply_symm_apply token').symm
  rw [htoken, Multiset.count_map_eq_count'
    (Equiv.prodCongr eP eP) _ (Equiv.prodCongr eP eP).injective]
  rw [replacementTokenMultiset_count,
    replacementTokenMultiset_count,
    ← intersectionCount_eq_tokenMultiplicity,
    ← intersectionCount_eq_tokenMultiplicity,
    P.count_eq_intersectionNumber_color,
    P'.count_eq_intersectionNumber_color,
    hcolor]
  exact (BP.intersectionNumber_eq token.2 token.1 (P.color x y)).symm

theorem diagonalFiberColor_multiset_count
    (P : StablePairPartition X C) (hEqP : EqualityCompatible P)
    (alpha : FiberColor P) :
    ((Finset.univ : Finset X).val.map
      (P.diagonalFiberColor hEqP)).count alpha =
      (P.diagonalFiberFinset alpha).card := by
  classical
  rw [Multiset.count_map]
  change ((Finset.univ.filter fun x : X =>
    alpha = P.diagonalFiberColor hEqP x).card) =
      (P.diagonalFiberFinset alpha).card
  have hfinset :
      (Finset.univ.filter fun x : X =>
        alpha = P.diagonalFiberColor hEqP x) =
        P.diagonalFiberFinset alpha := by
    apply Finset.ext
    intro x
    rw [Finset.mem_filter, mem_diagonalFiberFinset_iff]
    simp only [Finset.mem_univ, true_and]
    constructor
    · intro h
      have := congrArg Subtype.val h.symm
      simpa only [diagonalFiberColor_val, vertexColor] using this
    · intro h
      apply Subtype.ext
      simpa only [diagonalFiberColor_val, vertexColor] using h.symm
  rw [hfinset]

/-- A component bridge transports the multiset of diagonal-fiber labels,
with each label repeated by the number of vertices in that fiber. -/
theorem diagonalFiberColor_multiset_map_eq_of_bridge
    (BP : BasisAlgebraBridge P P' adjX adjX' eP) :
    ((Finset.univ : Finset X).val.map
        (P.diagonalFiberColor BP.equalityCompatibleP)).map
        BP.fiberColorEquiv =
      (Finset.univ : Finset X').val.map
        (P'.diagonalFiberColor BP.equalityCompatibleQ) := by
  classical
  apply Multiset.ext.mpr
  intro alpha'
  let alpha : FiberColor P := BP.fiberColorEquiv.symm alpha'
  have halpha : alpha' = BP.fiberColorEquiv alpha := by
    exact (BP.fiberColorEquiv.apply_symm_apply alpha').symm
  rw [halpha, Multiset.count_map_eq_count'
    BP.fiberColorEquiv _ BP.fiberColorEquiv.injective]
  rw [diagonalFiberColor_multiset_count,
    diagonalFiberColor_multiset_count,
    BP.diagonalFiberFinset_card_eq]

theorem fiberColorEquiv_diagonal_left_of_color
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    {x y : X} {x' y' : X'}
    (hcolor : P'.color x' y' = eP (P.color x y)) :
    BP.fiberColorEquiv
        (P.diagonalFiberColor BP.equalityCompatibleP x) =
      P'.diagonalFiberColor BP.equalityCompatibleQ x' := by
  classical
  rw [← P.sourceFiberColor_color BP.equalityCompatibleP x y,
    BP.fiberColorEquiv_source,
    ← hcolor,
    P'.sourceFiberColor_color BP.equalityCompatibleQ x' y']

theorem fiberColorEquiv_diagonal_right_of_color
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    {x y : X} {x' y' : X'}
    (hcolor : P'.color x' y' = eP (P.color x y)) :
    BP.fiberColorEquiv
        (P.diagonalFiberColor BP.equalityCompatibleP y) =
      P'.diagonalFiberColor BP.equalityCompatibleQ y' := by
  classical
  rw [← P.targetFiberColor_color BP.equalityCompatibleP x y,
    BP.fiberColorEquiv_target,
    ← hcolor,
    P'.targetFiberColor_color BP.equalityCompatibleQ x' y']

theorem color_diagonal_eq_of_fiberColorEquiv
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    {x : X} {x' : X'}
    (hfiber : BP.fiberColorEquiv
        (P.diagonalFiberColor BP.equalityCompatibleP x) =
      P'.diagonalFiberColor BP.equalityCompatibleQ x') :
    P'.color x' x' = eP (P.color x x) := by
  have hval := congrArg Subtype.val hfiber
  simpa only [BasisAlgebraBridge.fiberColorEquiv_val,
    diagonalFiberColor_val, vertexColor] using hval.symm

theorem stableSum_replacement_map_eq_inl_inl
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    {x y : X} {x' y' : X'}
    (hcolor : P'.color x' y' = eP (P.color x y)) :
    (replacementTokenMultiset
        (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
        (.inl x) (.inl y)).map
        (Equiv.prodCongr (stableSumColorEquiv BP BQ)
          (stableSumColorEquiv BP BQ)) =
      replacementTokenMultiset
        (stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ)
        (.inl x') (.inl y') := by
  classical
  rw [replacement_inl_inl, replacement_inl_inl,
    Multiset.map_add, Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · have hlocal := replacementTokenMultiset_map_eq_of_bridge BP hcolor
    have hmapped := congrArg
      (Multiset.map fun token : C' × C' ↦
        ((Sum.inl token.1 : StableSumColor P' Q'),
          (Sum.inl token.2 : StableSumColor P' Q'))) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_inl] using hmapped
  · have hfibers := diagonalFiberColor_multiset_map_eq_of_bridge BQ
    have hmapped := congrArg
      (Multiset.map fun delta : FiberColor Q' ↦
        ((Sum.inr (Sum.inr (Sum.inr
            (delta, P'.diagonalFiberColor BP.equalityCompatibleQ y'))),
          Sum.inr (Sum.inr (Sum.inl
            (P'.diagonalFiberColor BP.equalityCompatibleQ x', delta)))) :
          StableSumColor P' Q' × StableSumColor P' Q'))
      hfibers
    have hx := fiberColorEquiv_diagonal_left_of_color BP hcolor
    have hy := fiberColorEquiv_diagonal_right_of_color BP hcolor
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_cross_lr, stableSumColorEquiv_cross_rl,
      hx, hy] using hmapped

theorem stableSum_replacement_map_eq_inr_inr
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    {x y : Y} {x' y' : Y'}
    (hcolor : Q'.color x' y' = eQ (Q.color x y)) :
    (replacementTokenMultiset
        (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
        (.inr x) (.inr y)).map
        (Equiv.prodCongr (stableSumColorEquiv BP BQ)
          (stableSumColorEquiv BP BQ)) =
      replacementTokenMultiset
        (stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ)
        (.inr x') (.inr y') := by
  classical
  rw [replacement_inr_inr, replacement_inr_inr,
    Multiset.map_add, Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · have hfibers := diagonalFiberColor_multiset_map_eq_of_bridge BP
    have hmapped := congrArg
      (Multiset.map fun alpha : FiberColor P' ↦
        ((Sum.inr (Sum.inr (Sum.inl
            (alpha, Q'.diagonalFiberColor BQ.equalityCompatibleQ y'))),
          Sum.inr (Sum.inr (Sum.inr
            (Q'.diagonalFiberColor BQ.equalityCompatibleQ x', alpha)))) :
          StableSumColor P' Q' × StableSumColor P' Q'))
      hfibers
    have hx := fiberColorEquiv_diagonal_left_of_color BQ hcolor
    have hy := fiberColorEquiv_diagonal_right_of_color BQ hcolor
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_cross_lr, stableSumColorEquiv_cross_rl,
      hx, hy] using hmapped
  · have hlocal := replacementTokenMultiset_map_eq_of_bridge BQ hcolor
    have hmapped := congrArg
      (Multiset.map fun token : D' × D' ↦
        ((Sum.inr (Sum.inl token.1) : StableSumColor P' Q'),
          (Sum.inr (Sum.inl token.2) : StableSumColor P' Q'))) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_inr_inl] using hmapped

theorem stableSum_replacement_map_eq_inl_inr
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    {x : X} {y : Y} {x' : X'} {y' : Y'}
    (hx : BP.fiberColorEquiv
        (P.diagonalFiberColor BP.equalityCompatibleP x) =
      P'.diagonalFiberColor BP.equalityCompatibleQ x')
    (hy : BQ.fiberColorEquiv
        (Q.diagonalFiberColor BQ.equalityCompatibleP y) =
      Q'.diagonalFiberColor BQ.equalityCompatibleQ y') :
    (replacementTokenMultiset
        (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
        (.inl x) (.inr y)).map
        (Equiv.prodCongr (stableSumColorEquiv BP BQ)
          (stableSumColorEquiv BP BQ)) =
      replacementTokenMultiset
        (stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ)
        (.inl x') (.inr y') := by
  classical
  rw [replacement_inl_inr, replacement_inl_inr,
    Multiset.map_add, Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · have hdiag := color_diagonal_eq_of_fiberColorEquiv BP hx
    have hlocal := replacementTokenMultiset_map_eq_of_bridge BP hdiag
    have hmapped := congrArg
      (Multiset.map fun token : C' × C' ↦
        ((Sum.inr (Sum.inr (Sum.inl
            (P'.targetFiberColor BP.equalityCompatibleQ token.2,
              Q'.diagonalFiberColor BQ.equalityCompatibleQ y'))),
          Sum.inl token.2) :
          StableSumColor P' Q' × StableSumColor P' Q')) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_cross_lr, stableSumColorEquiv_inl,
      BP.fiberColorEquiv_target, hy] using hmapped
  · have hdiag := color_diagonal_eq_of_fiberColorEquiv BQ hy
    have hlocal := replacementTokenMultiset_map_eq_of_bridge BQ hdiag
    have hmapped := congrArg
      (Multiset.map fun token : D' × D' ↦
        ((Sum.inr (Sum.inl token.1),
          Sum.inr (Sum.inr (Sum.inl
            (P'.diagonalFiberColor BP.equalityCompatibleQ x',
              Q'.sourceFiberColor BQ.equalityCompatibleQ token.1)))) :
          StableSumColor P' Q' × StableSumColor P' Q')) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_inr_inl, stableSumColorEquiv_cross_lr,
      BQ.fiberColorEquiv_source, hx] using hmapped

theorem stableSum_replacement_map_eq_inr_inl
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    {x : Y} {y : X} {x' : Y'} {y' : X'}
    (hx : BQ.fiberColorEquiv
        (Q.diagonalFiberColor BQ.equalityCompatibleP x) =
      Q'.diagonalFiberColor BQ.equalityCompatibleQ x')
    (hy : BP.fiberColorEquiv
        (P.diagonalFiberColor BP.equalityCompatibleP y) =
      P'.diagonalFiberColor BP.equalityCompatibleQ y') :
    (replacementTokenMultiset
        (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
        (.inr x) (.inl y)).map
        (Equiv.prodCongr (stableSumColorEquiv BP BQ)
          (stableSumColorEquiv BP BQ)) =
      replacementTokenMultiset
        (stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ)
        (.inr x') (.inl y') := by
  classical
  rw [replacement_inr_inl, replacement_inr_inl,
    Multiset.map_add, Multiset.map_map, Multiset.map_map]
  apply congrArg₂ (fun a b ↦ a + b)
  · have hdiag := color_diagonal_eq_of_fiberColorEquiv BP hy
    have hlocal := replacementTokenMultiset_map_eq_of_bridge BP hdiag
    have hmapped := congrArg
      (Multiset.map fun token : C' × C' ↦
        ((Sum.inl token.1,
          Sum.inr (Sum.inr (Sum.inr
            (Q'.diagonalFiberColor BQ.equalityCompatibleQ x',
              P'.sourceFiberColor BP.equalityCompatibleQ token.1)))) :
          StableSumColor P' Q' × StableSumColor P' Q')) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_inl, stableSumColorEquiv_cross_rl,
      BP.fiberColorEquiv_source, hx] using hmapped
  · have hdiag := color_diagonal_eq_of_fiberColorEquiv BQ hx
    have hlocal := replacementTokenMultiset_map_eq_of_bridge BQ hdiag
    have hmapped := congrArg
      (Multiset.map fun token : D' × D' ↦
        ((Sum.inr (Sum.inr (Sum.inr
            (Q'.targetFiberColor BQ.equalityCompatibleQ token.2,
              P'.diagonalFiberColor BP.equalityCompatibleQ y'))),
          Sum.inr (Sum.inl token.2)) :
          StableSumColor P' Q' × StableSumColor P' Q')) hlocal
    simpa only [Multiset.map_map, Function.comp_apply,
      Equiv.prodCongr_apply, Prod.map_apply, Prod.map,
      stableSumColorEquiv_cross_rl, stableSumColorEquiv_inr_inl,
      BQ.fiberColorEquiv_target, hy] using hmapped

/-- Corresponding pairs in two bridged binary sums have corresponding full
replacement-token multisets. -/
theorem stableSum_replacementTokenMultiset_map_eq
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ)
    {x y : X ⊕ Y} {x' y' : X' ⊕ Y'}
    (hcolor :
      stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ x' y' =
        stableSumColorEquiv BP BQ
          (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP x y)) :
    (replacementTokenMultiset
        (stableSumColor P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
        x y).map
        (Equiv.prodCongr (stableSumColorEquiv BP BQ)
          (stableSumColorEquiv BP BQ)) =
      replacementTokenMultiset
        (stableSumColor P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ)
        x' y' := by
  rcases x with x | x <;> rcases y with y | y <;>
    rcases x' with x' | x' <;> rcases y' with y' | y' <;>
    simp only [stableSumColor, stableSumColorEquiv_inl,
      stableSumColorEquiv_inr_inl, stableSumColorEquiv_cross_lr,
      stableSumColorEquiv_cross_rl, Sum.inl.injEq, Sum.inr.injEq,
      Prod.mk.injEq, reduceCtorEq] at hcolor
  next x y x' y' =>
    exact stableSum_replacement_map_eq_inl_inl BP BQ hcolor
  next x y x' y' =>
    exact stableSum_replacement_map_eq_inl_inr BP BQ
      hcolor.1.symm hcolor.2.symm
  next x y x' y' =>
    exact stableSum_replacement_map_eq_inr_inl BP BQ
      hcolor.1.symm hcolor.2.symm
  next x y x' y' =>
    exact stableSum_replacement_map_eq_inr_inr BP BQ hcolor

/-- Component algebra bridges induce an algebraic stable-color equivalence
on the binary direct sums. -/
noncomputable def stableSumAlgebraicColorEquiv
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) :
    AlgebraicColorEquiv
      (stableSumPartition P Q BP.equalityCompatibleP BQ.equalityCompatibleP)
      (stableSumPartition P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ) where
  colorEquiv := stableSumColorEquiv BP BQ
  intersectionNumber_eq := by
    letI decSumP : DecidableEq (StableSumColor P Q) := inferInstance
    letI decSumQ : DecidableEq (StableSumColor P' Q') := inferInstance
    intro rho sigma tau
    let PS := stableSumPartition P Q
      BP.equalityCompatibleP BQ.equalityCompatibleP
    let QS := stableSumPartition P' Q'
      BP.equalityCompatibleQ BQ.equalityCompatibleQ
    let eS := stableSumColorEquiv BP BQ
    let xy := PS.representative tau
    let xy' := QS.representative (eS tau)
    have hcolor : QS.color xy'.1 xy'.2 = eS (PS.color xy.1 xy.2) := by
      rw [PS.color_representative, QS.color_representative]
    have htokens := stableSum_replacementTokenMultiset_map_eq BP BQ hcolor
    have hcount := congrArg (Multiset.count (eS sigma, eS rho)) htokens
    have hpair : (eS sigma, eS rho) =
        (Equiv.prodCongr eS eS) (sigma, rho) := rfl
    rw [hpair] at hcount
    rw [Multiset.count_map_eq_count' (Equiv.prodCongr eS eS)
      _ (Equiv.prodCongr eS eS).injective] at hcount
    change QS.intersectionNumber (eS rho) (eS sigma) (eS tau) =
      PS.intersectionNumber rho sigma tau
    rw [QS.intersectionNumber_eq_count _ _ _
        (QS.color_representative (eS tau)),
      PS.intersectionNumber_eq_count _ _ _
        (PS.color_representative tau),
      intersectionCount_eq_tokenMultiplicity,
      intersectionCount_eq_tokenMultiplicity,
      ← replacementTokenMultiset_count,
      ← replacementTokenMultiset_count]
    simpa only [hpair, PS, QS, xy, xy', eS, stableSumPartition] using
      hcount.symm

theorem stableSumRelationSizeTransport
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) :
    RelationSizeTransport (stableSumAlgebraicColorEquiv BP BQ) := by
  classical
  intro rho
  rcases rho with rho | rho
  · simp only [stableSumAlgebraicColorEquiv,
      stableSumColorEquiv_inl]
    rw [stableSumPartition_relationSize_inl,
      stableSumPartition_relationSize_inl]
    exact BP.relationSize_eq rho
  · rcases rho with rho | rho
    · simp only [stableSumAlgebraicColorEquiv,
        stableSumColorEquiv_inr_inl]
      rw [stableSumPartition_relationSize_inr_inl,
        stableSumPartition_relationSize_inr_inl]
      exact BQ.relationSize_eq rho
    · rcases rho with ⟨alpha, beta⟩ | ⟨beta, alpha⟩
      · simp only [stableSumAlgebraicColorEquiv,
          stableSumColorEquiv_cross_lr]
        rw [stableSumPartition_relationSize_cross_lr,
          stableSumPartition_relationSize_cross_lr,
          BP.diagonalFiberFinset_card_eq,
          BQ.diagonalFiberFinset_card_eq]
      · simp only [stableSumAlgebraicColorEquiv,
          stableSumColorEquiv_cross_rl]
        rw [stableSumPartition_relationSize_cross_rl,
          stableSumPartition_relationSize_cross_rl,
          BQ.diagonalFiberFinset_card_eq,
          BP.diagonalFiberFinset_card_eq]

theorem stableSumEqualityTransport
    (BP : BasisAlgebraBridge P P' adjX adjX' eP)
    (BQ : BasisAlgebraBridge Q Q' adjY adjY' eQ) :
    EqualityTransport (stableSumAlgebraicColorEquiv BP BQ) where
  left_compatible := stableSumPartition_equalityCompatible
    P Q BP.equalityCompatibleP BQ.equalityCompatibleP
  right_compatible := stableSumPartition_equalityCompatible
    P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
  representative_iff := by
    intro rho
    rcases rho with rho | rho
    · exact (stableSumPartition_representative_eq_iff_inl
        P Q BP.equalityCompatibleP BQ.equalityCompatibleP rho).trans <|
        (BP.equalityRepresentative_iff rho).trans <|
        (stableSumPartition_representative_eq_iff_inl
          P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ (eP rho)).symm
    · rcases rho with rho | rho
      · exact (stableSumPartition_representative_eq_iff_inr_inl
          P Q BP.equalityCompatibleP BQ.equalityCompatibleP rho).trans <|
          (BQ.equalityRepresentative_iff rho).trans <|
          (stableSumPartition_representative_eq_iff_inr_inl
            P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ (eQ rho)).symm
      · rcases rho with ⟨alpha, beta⟩ | ⟨beta, alpha⟩
        · constructor
          · intro h
            exact (stableSumPartition_representative_cross_lr_ne
              P Q BP.equalityCompatibleP BQ.equalityCompatibleP alpha beta) h |>.elim
          · intro h
            exact (stableSumPartition_representative_cross_lr_ne
              P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
                (BP.fiberColorEquiv alpha) (BQ.fiberColorEquiv beta)) h |>.elim
        · constructor
          · intro h
            exact (stableSumPartition_representative_cross_rl_ne
              P Q BP.equalityCompatibleP BQ.equalityCompatibleP beta alpha) h |>.elim
          · intro h
            exact (stableSumPartition_representative_cross_rl_ne
              P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
                (BQ.fiberColorEquiv beta) (BP.fiberColorEquiv alpha)) h |>.elim

theorem stableSumAdjacencyTransport
    {G : SimpleGraph X} {G' : SimpleGraph X'}
    {H : SimpleGraph Y} {H' : SimpleGraph Y'}
    (BP : BasisAlgebraBridge P P' G.Adj G'.Adj eP)
    (BQ : BasisAlgebraBridge Q Q' H.Adj H'.Adj eQ) :
    AdjacencyTransport (stableSumAlgebraicColorEquiv BP BQ)
      (G ⊕g H).Adj (G' ⊕g H').Adj where
  left_compatible := stableSumPartition_adjacencyCompatible
    G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
      BP.adjacencyCompatibleP BQ.adjacencyCompatibleP
  right_compatible := stableSumPartition_adjacencyCompatible
    G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
      BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ
  representative_iff := by
    intro rho
    rcases rho with rho | rho
    · exact (stableSumPartition_representative_adj_iff_inl
        G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
          BP.adjacencyCompatibleP BQ.adjacencyCompatibleP rho).trans <|
        (BP.adjacencyRepresentative_iff rho).trans <|
        (stableSumPartition_representative_adj_iff_inl
          G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
            BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ (eP rho)).symm
    · rcases rho with rho | rho
      · exact (stableSumPartition_representative_adj_iff_inr_inl
          G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
            BP.adjacencyCompatibleP BQ.adjacencyCompatibleP rho).trans <|
          (BQ.adjacencyRepresentative_iff rho).trans <|
          (stableSumPartition_representative_adj_iff_inr_inl
            G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
              BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ (eQ rho)).symm
      · rcases rho with ⟨alpha, beta⟩ | ⟨beta, alpha⟩
        · constructor
          · intro h
            exact (stableSumPartition_representative_cross_lr_not_adj
              G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
                BP.adjacencyCompatibleP BQ.adjacencyCompatibleP alpha beta) h |>.elim
          · intro h
            exact (stableSumPartition_representative_cross_lr_not_adj
              G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
                BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ
                (BP.fiberColorEquiv alpha) (BQ.fiberColorEquiv beta)) h |>.elim
        · constructor
          · intro h
            exact (stableSumPartition_representative_cross_rl_not_adj
              G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
                BP.adjacencyCompatibleP BQ.adjacencyCompatibleP beta alpha) h |>.elim
          · intro h
            exact (stableSumPartition_representative_cross_rl_not_adj
              G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
                BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ
                (BQ.fiberColorEquiv beta) (BP.fiberColorEquiv alpha)) h |>.elim

/-- Two component algebra bridges give literal exact pair-refinement
equivalence of the two binary disjoint sums. -/
theorem exactGraphPairRefinementEquivalent_sum_of_basisAlgebraBridges
    {G : SimpleGraph X} {G' : SimpleGraph X'}
    {H : SimpleGraph Y} {H' : SimpleGraph Y'}
    (BP : BasisAlgebraBridge P P' G.Adj G'.Adj eP)
    (BQ : BasisAlgebraBridge Q Q' H.Adj H'.Adj eQ) :
    ExactGraphPairRefinementEquivalent (G ⊕g H) (G' ⊕g H') := by
  let PS := stableSumPartition P Q
    BP.equalityCompatibleP BQ.equalityCompatibleP
  let QS := stableSumPartition P' Q'
    BP.equalityCompatibleQ BQ.equalityCompatibleQ
  let E := stableSumAlgebraicColorEquiv BP BQ
  exact E.exactGraphPairRefinementEquivalent_of_refines
    PS QS (G ⊕g H) (G' ⊕g H')
      (stableSumPartition_refinesGraphExactRounds
        G H P Q BP.equalityCompatibleP BQ.equalityCompatibleP
          BP.adjacencyCompatibleP BQ.adjacencyCompatibleP)
      (stableSumPartition_refinesGraphExactRounds
        G' H' P' Q' BP.equalityCompatibleQ BQ.equalityCompatibleQ
          BP.adjacencyCompatibleQ BQ.adjacencyCompatibleQ)
      (stableSumEqualityTransport BP BQ)
      (stableSumAdjacencyTransport BP BQ)
      (stableSumRelationSizeTransport BP BQ)

end SumTransport

/-- Literal exact pair refinement is a congruence for binary disjoint graph
sums. -/
theorem exactGraphPairRefinementEquivalent_sum
    {X' Y' : Type*} [Fintype X'] [Fintype Y']
    (G : SimpleGraph X) (G' : SimpleGraph X')
    (H : SimpleGraph Y) (H' : SimpleGraph Y')
    (hG : ExactGraphPairRefinementEquivalent G G')
    (hH : ExactGraphPairRefinementEquivalent H H') :
    ExactGraphPairRefinementEquivalent (G ⊕g H) (G' ⊕g H') := by
  classical
  obtain ⟨eG, BG⟩ :=
    (exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge G G').mp hG
  obtain ⟨eH, BH⟩ :=
    (exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge H H').mp hH
  exact exactGraphPairRefinementEquivalent_sum_of_basisAlgebraBridges BG BH

end ComponentwiseCongruence
end ILGProof.PairRefinement
