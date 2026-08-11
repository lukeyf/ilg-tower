import ILGProof.Framework.GlobalEdgeGNN

/-!
# Uniform finite-family neural simulation

The paper's neural lower bound is restricted to a bounded graph class, a
finite input alphabet, and a fixed number of rounds.  At that scope only
finitely many colors and replacement tokens are encountered.  This file
makes the resulting uniformity explicit: for an arbitrary finite family of
finite replacement domains, it constructs one finite real coordinate space
shared by every family member.  For a fixed depth, a second finite coordinate
space is shared by every round.

Summed real one-hot vectors retain the exact replacement-token multiset.
Consequently an arbitrary pure update function can map the old state and the
sum aggregate to the next exact folklore-refinement state.  The construction
is finite combinatorics; it does not use universal approximation or assert a
realization by a particular MLP activation.

For the paper's feature- and relation-augmented message type, lift the shared
message below by projection to its tuple-state component.  The auxiliary
inputs may be ignored by this existence witness because their information is
already retained in the feature-labeled initial exact color.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.Framework

universe u v w

/-! ## One common token space for a finite family -/

/-- Replacement tokens realized anywhere in a family of tuple domains. -/
def FamilyRealizedReplacementToken
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    (color : forall i, Tuple r (X i) -> C) :=
  Set.range fun input : Sigma fun i => Tuple r (X i) × X i =>
    simultaneousReplacementToken (color input.1) input.2.1 input.2.2

/-- Insert one actually realized token into the common family token space. -/
def familyRealizedReplacementToken
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    (color : forall i, Tuple r (X i) -> C)
    (i : I) (tuple : Tuple r (X i)) (replacement : X i) :
    FamilyRealizedReplacementToken color :=
  ⟨simultaneousReplacementToken (color i) tuple replacement,
    ⟨⟨i, (tuple, replacement)⟩, rfl⟩⟩

/-- Every member of the common token space has a family realization. -/
theorem familyRealizedReplacementToken_surjective
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    (color : forall i, Tuple r (X i) -> C) :
    Function.Surjective
      (fun input : Sigma fun i => Tuple r (X i) × X i =>
        familyRealizedReplacementToken color input.1 input.2.1 input.2.2) := by
  rintro ⟨token, ⟨⟨i, tuple, replacement⟩, htoken⟩⟩
  refine ⟨⟨i, (tuple, replacement)⟩, ?_⟩
  apply Subtype.ext
  exact htoken

/-- A finite family of finite domains realizes only finitely many tokens. -/
noncomputable instance familyRealizedReplacementTokenFintype
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) :
    Fintype (FamilyRealizedReplacementToken color) := by
  classical
  exact Fintype.ofSurjective
    (fun input : Sigma fun i => Tuple r (X i) × X i =>
      familyRealizedReplacementToken color input.1 input.2.1 input.2.2)
    (familyRealizedReplacementToken_surjective color)

/-- Replacement-token multiset of one tuple, embedded into the common family
coordinate type. -/
def familyRealizedReplacementTokenMultiset
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C)
    (i : I) (tuple : Tuple r (X i)) :
    Multiset (FamilyRealizedReplacementToken color) :=
  (Finset.univ : Finset (X i)).val.map fun replacement =>
    familyRealizedReplacementToken color i tuple replacement

/-- Erasing the family realization witness recovers the literal token
multiset. -/
theorem familyRealizedReplacementTokenMultiset_map_val
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C)
    (i : I) (tuple : Tuple r (X i)) :
    (familyRealizedReplacementTokenMultiset color i tuple).map Subtype.val =
      simultaneousReplacementMultiset (color i) tuple := by
  unfold familyRealizedReplacementTokenMultiset
    simultaneousReplacementMultiset
  rw [Multiset.map_map]
  rfl

/-- One shared finite-dimensional summed layer for every member of a finite
family. -/
noncomputable def familyOneHotGlobalReplacementLayer
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C)
    (i : I) : Tuple r (X i) ->
      C × (FamilyRealizedReplacementToken color -> Real) := by
  classical
  exact fun tuple =>
    (color i tuple,
      summedRealOneHot
        (familyRealizedReplacementTokenMultiset color i tuple))

/-- Across any two family members, equality of the shared summed layer is
exactly equality after one literal folklore-refinement round. -/
theorem familyOneHotGlobalReplacementLayer_eq_iff_exactRefinement_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C)
    (i j : I) (left : Tuple r (X i)) (right : Tuple r (X j)) :
    familyOneHotGlobalReplacementLayer color i left =
        familyOneHotGlobalReplacementLayer color j right ↔
      exactFolkloreRefinement (color i) left =
        exactFolkloreRefinement (color j) right := by
  classical
  unfold exactFolkloreRefinement
  constructor
  · intro hlayer
    have hold : color i left = color j right := congrArg Prod.fst hlayer
    have hsum :
        summedRealOneHot
            (familyRealizedReplacementTokenMultiset color i left) =
          summedRealOneHot
            (familyRealizedReplacementTokenMultiset color j right) :=
      congrArg Prod.snd hlayer
    have hfamily :
        familyRealizedReplacementTokenMultiset color i left =
          familyRealizedReplacementTokenMultiset color j right :=
      summedRealOneHot_injective hsum
    have htokens := congrArg (Multiset.map Subtype.val) hfamily
    rw [familyRealizedReplacementTokenMultiset_map_val,
      familyRealizedReplacementTokenMultiset_map_val] at htokens
    exact Prod.ext hold htokens
  · intro hrefine
    have hold : color i left = color j right := congrArg Prod.fst hrefine
    have htokens : simultaneousReplacementMultiset (color i) left =
        simultaneousReplacementMultiset (color j) right :=
      congrArg Prod.snd hrefine
    have hfamily :
        familyRealizedReplacementTokenMultiset color i left =
          familyRealizedReplacementTokenMultiset color j right := by
      apply Multiset.map_injective Subtype.val_injective
      simpa only [familyRealizedReplacementTokenMultiset_map_val] using htokens
    unfold familyOneHotGlobalReplacementLayer
    exact Prod.ext hold (congrArg summedRealOneHot hfamily)

/-! ## Fixed-depth state and token coordinates -/

/-- Colors realized by some family member at one fixed round. -/
def FamilyRealizedTupleColor
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    (color : forall i, Tuple r (X i) -> C) :=
  Set.range fun input : Sigma fun i => Tuple r (X i) =>
    color input.1 input.2

/-- Insert a realized tuple color into the common family color space. -/
def familyRealizedTupleColor
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    (color : forall i, Tuple r (X i) -> C)
    (i : I) (tuple : Tuple r (X i)) : FamilyRealizedTupleColor color :=
  ⟨color i tuple, ⟨⟨i, tuple⟩, rfl⟩⟩

/-- A finite family of finite tuple domains realizes finitely many colors. -/
noncomputable instance familyRealizedTupleColorFintype
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) :
    Fintype (FamilyRealizedTupleColor color) := by
  classical
  let realize : (Sigma fun i => Tuple r (X i)) ->
      FamilyRealizedTupleColor color := fun input =>
    familyRealizedTupleColor color input.1 input.2
  apply Fintype.ofSurjective realize
  rintro ⟨c, ⟨⟨i, tuple⟩, hc⟩⟩
  refine ⟨⟨i, tuple⟩, ?_⟩
  apply Subtype.ext
  exact hc

/-- One finite state-coordinate type shared by all family members and every
round from `0` through `depth`. -/
def FiniteDepthFamilyStateCoordinate
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (depth : Nat) :=
  Sigma fun t : Fin (depth + 1) =>
    FamilyRealizedTupleColor (fun i =>
      iteratedExactFolkloreRefinement (initial i) t.1)

/-- The fixed-depth state-coordinate space is finite. -/
noncomputable instance finiteDepthFamilyStateCoordinateFintype
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (depth : Nat) :
    Fintype (FiniteDepthFamilyStateCoordinate initial depth) := by
  classical
  unfold FiniteDepthFamilyStateCoordinate
  infer_instance

/-- One finite aggregate-coordinate type shared by every family member and
every layer strictly before `depth`. -/
def FiniteDepthFamilyTokenCoordinate
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (depth : Nat) :=
  Sigma fun t : Fin depth =>
    FamilyRealizedReplacementToken (fun i =>
      iteratedExactFolkloreRefinement (initial i) t.1)

/-- The fixed-depth aggregate-coordinate space is finite. -/
noncomputable instance finiteDepthFamilyTokenCoordinateFintype
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (depth : Nat) :
    Fintype (FiniteDepthFamilyTokenCoordinate initial depth) := by
  classical
  unfold FiniteDepthFamilyTokenCoordinate
  infer_instance

/-- Tag one round-`t` state color in the fixed-depth coordinate space. -/
def finiteDepthFamilyStateCoordinate
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin (depth + 1)) (i : I) (tuple : Tuple r (X i)) :
    FiniteDepthFamilyStateCoordinate initial depth :=
  ⟨t, familyRealizedTupleColor
    (fun i => iteratedExactFolkloreRefinement (initial i) t.1) i tuple⟩

/-- Exact tuple state as a real one-hot vector in the one common state space. -/
noncomputable def finiteDepthFamilyExactState
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin (depth + 1)) (i : I) (tuple : Tuple r (X i)) :
    FiniteDepthFamilyStateCoordinate initial depth -> Real := by
  classical
  exact realOneHot (finiteDepthFamilyStateCoordinate initial t i tuple)

/-- The shared one-hot state separates exactly the literal round colors,
including comparisons between different family members. -/
theorem finiteDepthFamilyExactState_eq_iff_color_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin (depth + 1)) (i j : I)
    (left : Tuple r (X i)) (right : Tuple r (X j)) :
    finiteDepthFamilyExactState initial t i left =
        finiteDepthFamilyExactState initial t j right ↔
      iteratedExactFolkloreRefinement (initial i) t.1 left =
        iteratedExactFolkloreRefinement (initial j) t.1 right := by
  classical
  constructor
  · intro hstate
    have hcoordinate :
        finiteDepthFamilyStateCoordinate initial t i left =
          finiteDepthFamilyStateCoordinate initial t j right := by
      have hinjective : Function.Injective
          (realOneHot : FiniteDepthFamilyStateCoordinate initial depth ->
            FiniteDepthFamilyStateCoordinate initial depth -> Real) := by
        intro a b hab
        have hvalue := congrFun hab a
        by_contra hne
        have hba : b ≠ a := Ne.symm hne
        simp [realOneHot, hba] at hvalue
      exact hinjective hstate
    have hsnd := (Sigma.mk.inj_iff.mp hcoordinate).2
    have hsubtype :
        familyRealizedTupleColor
            (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
            i left =
          familyRealizedTupleColor
            (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
            j right :=
      eq_of_heq hsnd
    exact congrArg Subtype.val hsubtype
  · intro hcolor
    apply congrArg realOneHot
    unfold finiteDepthFamilyStateCoordinate
    exact Sigma.ext rfl (heq_of_eq (Subtype.ext hcolor))

/-- Round-`t` replacement multiset embedded in the one coordinate type shared
by every layer below the fixed depth. -/
def finiteDepthFamilyTokenMultiset
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin depth) (i : I) (tuple : Tuple r (X i)) :
    Multiset (FiniteDepthFamilyTokenCoordinate initial depth) :=
  (familyRealizedReplacementTokenMultiset
    (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
    i tuple).map fun token => ⟨t, token⟩

/-- The shared sum aggregate at one layer. -/
noncomputable def finiteDepthFamilyExactAggregate
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin depth) (i : I) (tuple : Tuple r (X i)) :
    FiniteDepthFamilyTokenCoordinate initial depth -> Real := by
  classical
  exact summedRealOneHot
    (finiteDepthFamilyTokenMultiset initial t i tuple)

/-- At a shared layer, equality of finite sum aggregates is exactly equality
of the literal replacement-token multisets. -/
theorem finiteDepthFamilyExactAggregate_eq_iff_tokenMultiset_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin depth) (i j : I)
    (left : Tuple r (X i)) (right : Tuple r (X j)) :
    finiteDepthFamilyExactAggregate initial t i left =
        finiteDepthFamilyExactAggregate initial t j right ↔
      simultaneousReplacementMultiset
          (iteratedExactFolkloreRefinement (initial i) t.1) left =
        simultaneousReplacementMultiset
          (iteratedExactFolkloreRefinement (initial j) t.1) right := by
  classical
  let roundColor : forall i, Tuple r (X i) ->
      IteratedExactFolkloreColor r C t.1 := fun i =>
    iteratedExactFolkloreRefinement (initial i) t.1
  let embed : FamilyRealizedReplacementToken roundColor ->
      FiniteDepthFamilyTokenCoordinate initial depth := fun token =>
    ⟨t, token⟩
  have hembed : Function.Injective embed := by
    intro a b hab
    have hsnd : HEq a b :=
      (Sigma.mk.inj_iff.mp hab).2
    exact eq_of_heq hsnd
  constructor
  · intro haggregate
    have htagged :
        finiteDepthFamilyTokenMultiset initial t i left =
          finiteDepthFamilyTokenMultiset initial t j right :=
      summedRealOneHot_injective haggregate
    have hfamily :
        familyRealizedReplacementTokenMultiset roundColor i left =
          familyRealizedReplacementTokenMultiset roundColor j right := by
      change (familyRealizedReplacementTokenMultiset roundColor i left).map
          embed =
        (familyRealizedReplacementTokenMultiset roundColor j right).map embed
        at htagged
      exact Multiset.map_injective hembed htagged
    have hvalues := congrArg (Multiset.map Subtype.val) hfamily
    simpa only [familyRealizedReplacementTokenMultiset_map_val] using hvalues
  · intro htokens
    have hfamily :
        familyRealizedReplacementTokenMultiset roundColor i left =
          familyRealizedReplacementTokenMultiset roundColor j right := by
      apply Multiset.map_injective Subtype.val_injective
      simpa only [familyRealizedReplacementTokenMultiset_map_val] using htokens
    apply congrArg summedRealOneHot
    change (familyRealizedReplacementTokenMultiset roundColor i left).map
        embed =
      (familyRealizedReplacementTokenMultiset roundColor j right).map embed
    exact congrArg (Multiset.map embed) hfamily

/-! ## Exact arbitrary-function update and graph readout -/

/-- The old shared state paired with the shared sum aggregate. -/
noncomputable def finiteDepthFamilyLayerInput
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin depth) (i : I) (tuple : Tuple r (X i)) :=
  (finiteDepthFamilyExactState initial
      ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i tuple,
    finiteDepthFamilyExactAggregate initial t i tuple)

/-- Shared finite layer inputs have exactly the equality classes of the next
literal folklore-refinement color. -/
theorem finiteDepthFamilyLayerInput_eq_iff_nextColor_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin depth) (i j : I)
    (left : Tuple r (X i)) (right : Tuple r (X j)) :
    finiteDepthFamilyLayerInput initial t i left =
        finiteDepthFamilyLayerInput initial t j right ↔
      iteratedExactFolkloreRefinement (initial i) (Nat.succ t.1) left =
        iteratedExactFolkloreRefinement (initial j) (Nat.succ t.1) right := by
  constructor
  · intro hinput
    have hparts := Prod.ext_iff.mp hinput
    have hold :=
      (finiteDepthFamilyExactState_eq_iff_color_eq initial
        ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩
        i j left right).1 hparts.1
    have htokens :=
      (finiteDepthFamilyExactAggregate_eq_iff_tokenMultiset_eq
        initial t i j left right).1 hparts.2
    simpa only [iteratedExactFolkloreRefinement,
      IteratedExactFolkloreColor, exactFolkloreRefinement] using
      Prod.ext hold htokens
  · intro hnext
    have hnext' :
        (iteratedExactFolkloreRefinement (initial i) t.1 left,
            simultaneousReplacementMultiset
              (iteratedExactFolkloreRefinement (initial i) t.1) left) =
          (iteratedExactFolkloreRefinement (initial j) t.1 right,
            simultaneousReplacementMultiset
              (iteratedExactFolkloreRefinement (initial j) t.1) right) := by
      simpa only [iteratedExactFolkloreRefinement,
        IteratedExactFolkloreColor, exactFolkloreRefinement] using hnext
    have hparts := Prod.ext_iff.mp hnext'
    apply Prod.ext
    · exact (finiteDepthFamilyExactState_eq_iff_color_eq initial
        ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩
        i j left right).2 hparts.1
    · exact (finiteDepthFamilyExactAggregate_eq_iff_tokenMultiset_eq
        initial t i j left right).2 hparts.2

/-- Any target constant on the fibers of an input representation extends to
a total pure function. -/
theorem exists_pureFunction_factor
    {A : Type u} {B : Type v} {D : Type w} [Inhabited D]
    (input : A -> B) (target : A -> D)
    (hconstant : forall a b, input a = input b -> target a = target b) :
    exists update : B -> D, forall a, update (input a) = target a := by
  classical
  let update : B -> D := fun b =>
    if h : exists a, input a = b then target (Classical.choose h) else default
  refine ⟨update, ?_⟩
  intro a
  unfold update
  rw [dif_pos ⟨a, rfl⟩]
  apply hconstant
  exact Classical.choose_spec (show exists x, input x = input a from ⟨a, rfl⟩)

/-- For every layer below the fixed depth there is one shared arbitrary pure
update function taking the finite real old-state and sum-aggregate vectors to
the next exact one-hot state for every member of the family. -/
theorem exists_finiteDepthFamilyExactUpdate
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (t : Fin depth) :
    exists update :
        (FiniteDepthFamilyStateCoordinate initial depth -> Real) ->
        (FiniteDepthFamilyTokenCoordinate initial depth -> Real) ->
        (FiniteDepthFamilyStateCoordinate initial depth -> Real),
      forall i tuple,
        update
            (finiteDepthFamilyLayerInput initial t i tuple).1
            (finiteDepthFamilyLayerInput initial t i tuple).2 =
          finiteDepthFamilyExactState initial
            ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ i tuple := by
  classical
  let Domain := Sigma fun i => Tuple r (X i)
  let Input :=
    (FiniteDepthFamilyStateCoordinate initial depth -> Real) ×
      (FiniteDepthFamilyTokenCoordinate initial depth -> Real)
  let Hidden := FiniteDepthFamilyStateCoordinate initial depth -> Real
  let input : Domain -> Input := fun item =>
    finiteDepthFamilyLayerInput initial t item.1 item.2
  let target : Domain -> Hidden := fun item =>
    finiteDepthFamilyExactState initial
      ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ item.1 item.2
  have hconstant : forall a b, input a = input b -> target a = target b := by
    intro a b hab
    apply (finiteDepthFamilyExactState_eq_iff_color_eq initial
      ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ a.1 b.1 a.2 b.2).2
    exact (finiteDepthFamilyLayerInput_eq_iff_nextColor_eq
      initial t a.1 b.1 a.2 b.2).1 hab
  obtain ⟨factor, hfactor⟩ :=
    exists_pureFunction_factor input target hconstant
  refine ⟨fun state aggregate => factor (state, aggregate), ?_⟩
  intro i tuple
  exact hfactor ⟨i, tuple⟩

/-! ## Realization as an abstract summed-message layer -/

/-- The one-hot message vector of one realized token at a fixed layer.  This
wrapper pins the classical equality decision internally, so theorem
statements do not expose an implementation-dependent `DecidableEq` instance. -/
noncomputable def finiteDepthFamilyTokenOneHot
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (t : Fin depth)
    (token : FamilyRealizedReplacementToken (fun i =>
      iteratedExactFolkloreRefinement (initial i) t.1)) :
    FiniteDepthFamilyTokenCoordinate initial depth -> Real := by
  classical
  exact realOneHot
    (⟨t, token⟩ : FiniteDepthFamilyTokenCoordinate initial depth)

/-- At each round there is one shared message map from simultaneous
replacement hidden-state tokens to finite real one-hot message vectors.  On
every token actually encountered anywhere in the family, it returns the
one-hot vector of the corresponding exact color token. -/
theorem exists_finiteDepthFamilyExactMessage
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (t : Fin depth) :
    exists message :
        (Fin r -> (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
          (FiniteDepthFamilyTokenCoordinate initial depth -> Real),
      forall i tuple replacement,
        message
            (simultaneousReplacementToken
              (finiteDepthFamilyExactState initial
                ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
              tuple replacement) =
          finiteDepthFamilyTokenOneHot initial t
            (familyRealizedReplacementToken
              (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
              i tuple replacement) := by
  classical
  let current : Fin (depth + 1) :=
    ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩
  let Domain := Sigma fun i => Tuple r (X i) × X i
  let Hidden := FiniteDepthFamilyStateCoordinate initial depth -> Real
  let Message := FiniteDepthFamilyTokenCoordinate initial depth -> Real
  let input : Domain -> (Fin r -> Hidden) := fun item =>
    simultaneousReplacementToken
      (finiteDepthFamilyExactState initial current item.1)
      item.2.1 item.2.2
  let target : Domain -> Message := fun item =>
    finiteDepthFamilyTokenOneHot initial t
      (familyRealizedReplacementToken
        (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
        item.1 item.2.1 item.2.2)
  have hconstant : forall a b, input a = input b -> target a = target b := by
    rintro ⟨i, tuple, replacement⟩ ⟨j, other, replacement'⟩ hinput
    apply congrArg (finiteDepthFamilyTokenOneHot initial t)
    apply Subtype.ext
    funext coordinate
    have hhidden := congrFun hinput coordinate
    exact (finiteDepthFamilyExactState_eq_iff_color_eq initial current
      i j (replaceCoordinate tuple coordinate replacement)
      (replaceCoordinate other coordinate replacement')).1 hhidden
  obtain ⟨message, hmessage⟩ :=
    exists_pureFunction_factor input target hconstant
  refine ⟨message, ?_⟩
  intro i tuple replacement
  simpa only [input, target, current] using
    hmessage ⟨i, (tuple, replacement)⟩

/-- Summing the shared message vectors over the replacement multiset gives
exactly the previously defined shared finite-dimensional aggregate. -/
theorem finiteDepthFamilyExactMessage_sum_eq_aggregate
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (t : Fin depth)
    (message :
      (Fin r -> (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
        (FiniteDepthFamilyTokenCoordinate initial depth -> Real))
    (hmessage : forall i tuple replacement,
      message
          (simultaneousReplacementToken
            (finiteDepthFamilyExactState initial
              ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
            tuple replacement) =
        finiteDepthFamilyTokenOneHot initial t
          (familyRealizedReplacementToken
            (fun i => iteratedExactFolkloreRefinement (initial i) t.1)
            i tuple replacement))
    (i : I) (tuple : Tuple r (X i)) :
    ((simultaneousReplacementMultiset
        (finiteDepthFamilyExactState initial
          ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
        tuple).map message).sum =
      finiteDepthFamilyExactAggregate initial t i tuple := by
  classical
  apply congrArg Multiset.sum
  unfold simultaneousReplacementMultiset finiteDepthFamilyTokenMultiset
    familyRealizedReplacementTokenMultiset
  simp only [Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro replacement hreplacement
    simpa only [finiteDepthFamilyTokenOneHot, Function.comp_apply] using
      hmessage i tuple replacement

/-- A genuine shared abstract neural layer: one pure message map, ordinary
multiset summation, and one pure update map send every family member's exact
round-`t` hidden states to its exact round-`t+1` hidden states. -/
theorem exists_finiteDepthFamilyExactAbstractLayer
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) (t : Fin depth) :
    exists message :
        (Fin r -> (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
          (FiniteDepthFamilyTokenCoordinate initial depth -> Real),
      exists update :
          (FiniteDepthFamilyStateCoordinate initial depth -> Real) ->
          (FiniteDepthFamilyTokenCoordinate initial depth -> Real) ->
          (FiniteDepthFamilyStateCoordinate initial depth -> Real),
        forall i tuple,
          abstractGlobalStateLayer
              (finiteDepthFamilyExactState initial
                ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
              message (fun messages => messages.sum) update tuple =
            finiteDepthFamilyExactState initial
              ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ i tuple := by
  classical
  obtain ⟨message, hmessage⟩ :=
    exists_finiteDepthFamilyExactMessage initial t
  obtain ⟨update, hupdate⟩ :=
    exists_finiteDepthFamilyExactUpdate initial t
  refine ⟨message, update, ?_⟩
  intro i tuple
  unfold abstractGlobalStateLayer
  have hsum := finiteDepthFamilyExactMessage_sum_eq_aggregate
    initial t message hmessage i tuple
  change update _
      ((simultaneousReplacementMultiset
        (finiteDepthFamilyExactState initial
          ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
        tuple).map message).sum = _
  rw [hsum]
  simpa only [finiteDepthFamilyLayerInput] using hupdate i tuple

/-- A graph-level color multiset embedded in the common realized color space
of one round. -/
def familyRealizedTupleColorSignature
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) (i : I) :
    Multiset (FamilyRealizedTupleColor color) :=
  tupleColorSignature (familyRealizedTupleColor color i)

/-- Forgetting realization witnesses recovers the literal color signature. -/
theorem familyRealizedTupleColorSignature_map_val
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) (i : I) :
    (familyRealizedTupleColorSignature color i).map Subtype.val =
      tupleColorSignature (color i) := by
  unfold familyRealizedTupleColorSignature tupleColorSignature
    familyRealizedTupleColor
  rw [Multiset.map_map]
  rfl

/-- A shared finite-dimensional exact graph readout for one family round. -/
noncomputable def familyExactTupleHistogramVector
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) (i : I) :
    FamilyRealizedTupleColor color -> Real := by
  classical
  exact summedRealOneHot (familyRealizedTupleColorSignature color i)

/-- The family-shared finite graph readout is equal exactly when the literal
tuple-color histograms are equal. -/
theorem familyExactTupleHistogramVector_eq_iff_signature_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (color : forall i, Tuple r (X i) -> C) (i j : I) :
    familyExactTupleHistogramVector color i =
        familyExactTupleHistogramVector color j ↔
      tupleColorSignature (color i) = tupleColorSignature (color j) := by
  classical
  constructor
  · intro hvectors
    have hfamily : familyRealizedTupleColorSignature color i =
        familyRealizedTupleColorSignature color j :=
      summedRealOneHot_injective hvectors
    have hvalues := congrArg (Multiset.map Subtype.val) hfamily
    simpa only [familyRealizedTupleColorSignature_map_val] using hvalues
  · intro hsignatures
    apply congrArg summedRealOneHot
    apply Multiset.map_injective Subtype.val_injective
    simpa only [familyRealizedTupleColorSignature_map_val] using hsignatures

/-- The shared exact readout at one fixed round of a finite-depth run. -/
noncomputable def finiteDepthFamilyExactReadout
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin (depth + 1)) (i : I) :=
  familyExactTupleHistogramVector
    (fun i => iteratedExactFolkloreRefinement (initial i) t.1) i

/-- The fixed-round shared readout is exact. -/
theorem finiteDepthFamilyExactReadout_eq_iff_signature_eq
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C)
    (t : Fin (depth + 1)) (i j : I) :
    finiteDepthFamilyExactReadout initial t i =
        finiteDepthFamilyExactReadout initial t j ↔
      tupleColorSignature
          (iteratedExactFolkloreRefinement (initial i) t.1) =
        tupleColorSignature
          (iteratedExactFolkloreRefinement (initial j) t.1) := by
  exact familyExactTupleHistogramVector_eq_iff_signature_eq
    (fun i => iteratedExactFolkloreRefinement (initial i) t.1) i j

/-- Fixed-depth semantic neural lower bound for a finite family: all layers
share finite-dimensional real state and sum-aggregate spaces, every layer has
a shared pure exact update, and the shared finite-dimensional readout is
exactly the discrete tuple-color histogram. -/
theorem finiteFamily_fixedDepth_semanticNeuralSimulation
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    (initial : forall i, Tuple r (X i) -> C) :
    (forall t : Fin depth,
      exists message :
          (Fin r ->
            (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
            (FiniteDepthFamilyTokenCoordinate initial depth -> Real),
        exists update :
            (FiniteDepthFamilyStateCoordinate initial depth -> Real) ->
            (FiniteDepthFamilyTokenCoordinate initial depth -> Real) ->
            (FiniteDepthFamilyStateCoordinate initial depth -> Real),
          forall i tuple,
            abstractGlobalStateLayer
                (finiteDepthFamilyExactState initial
                  ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
                message (fun messages => messages.sum) update tuple =
              finiteDepthFamilyExactState initial
                ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ i tuple) ∧
      (forall t : Fin (depth + 1), forall i j,
        finiteDepthFamilyExactReadout initial t i =
            finiteDepthFamilyExactReadout initial t j ↔
          tupleColorSignature
              (iteratedExactFolkloreRefinement (initial i) t.1) =
            tupleColorSignature
              (iteratedExactFolkloreRefinement (initial j) t.1)) := by
  constructor
  · exact fun t => exists_finiteDepthFamilyExactAbstractLayer initial t
  · exact fun t i j =>
      finiteDepthFamilyExactReadout_eq_iff_signature_eq initial t i j

end ILGProof.Framework
