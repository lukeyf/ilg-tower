import ILGProof.Framework.FiniteMultisetEncoding
import ILGProof.Framework.GlobalEdge

/-!
# Abstract global-edge neural simulation and graph readout

This file isolates the discrete content of the paper's global-edge GNN
expressivity proof.  A layer receives the old tuple state and the exact
multiset of simultaneous-replacement tokens.  Any message, multiset
aggregation, and update functions therefore factor through one exact
folklore-refinement color.  Conversely, summing explicit real one-hot token
embeddings retains that multiset exactly and induces the same partition as
the discrete refinement step.  Iterating shared arbitrary layers gives a
joint color-to-state factor across two graphs, so equal exact tuple-color
histograms force equal tuple-state multisets and equal graph readouts.  At the
other direction, a finite realized-color coordinate space encodes each fixed
finite graph pair's exact tuple-color histograms without loss.

The results are deliberately about pure functions, literal multisets, and
exact real vectors.  They do not formalize a particular MLP library, a
fixed-width architecture uniform over all graph sizes and depths, or an
analytic universal-approximation theorem.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.Framework

universe u v m a h

/-! ## Arbitrary layers cannot exceed one exact refinement step -/

/-- One abstract simultaneous-replacement message-passing layer. -/
def abstractGlobalReplacementLayer
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    {Message : Type m} {Aggregate : Type a} {HiddenOut : Type h}
    (color : Tuple r X -> C)
    (message : (Fin r -> C) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : C -> Aggregate -> HiddenOut) : Tuple r X -> HiddenOut :=
  fun tuple =>
    update (color tuple)
      (aggregate
        ((simultaneousReplacementMultiset color tuple).map message))

/-- Equal exact refinement colors force equal outputs for every abstract
message, aggregation, and update choice. -/
theorem abstractGlobalReplacementLayer_eq_of_exactRefinement_eq
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    {Message : Type m} {Aggregate : Type a} {HiddenOut : Type h}
    (color : Tuple r X -> C)
    (message : (Fin r -> C) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : C -> Aggregate -> HiddenOut)
    {left right : Tuple r X}
    (hrefine : exactFolkloreRefinement color left =
      exactFolkloreRefinement color right) :
    abstractGlobalReplacementLayer color message aggregate update left =
      abstractGlobalReplacementLayer color message aggregate update right := by
  rw [exactFolkloreRefinement_eq_iff] at hrefine
  unfold abstractGlobalReplacementLayer
  rw [hrefine.1, hrefine.2]

/-! ## An explicit injective summed layer -/

/-- The old color paired with the summed real one-hot encoding of the full
replacement-token multiset. -/
def oneHotGlobalReplacementLayer
    {r : Nat} {X : Type u} {C : Type v}
    [Fintype X] [DecidableEq C]
    (color : Tuple r X -> C) :
    Tuple r X -> C × ((Fin r -> C) -> Real) :=
  fun tuple =>
    (color tuple,
      summedRealOneHot (simultaneousReplacementMultiset color tuple))

/-- The explicit summed layer and exact folklore refinement induce exactly
the same equality classes on tuple states. -/
theorem oneHotGlobalReplacementLayer_eq_iff_exactRefinement_eq
    {r : Nat} {X : Type u} {C : Type v}
    [Fintype X] [DecidableEq C]
    (color : Tuple r X -> C) (left right : Tuple r X) :
    oneHotGlobalReplacementLayer color left =
        oneHotGlobalReplacementLayer color right ↔
      exactFolkloreRefinement color left =
        exactFolkloreRefinement color right := by
  rw [exactFolkloreRefinement_eq_iff]
  constructor
  · intro h
    have hold : color left = color right := congrArg Prod.fst h
    have hsum :
        summedRealOneHot (simultaneousReplacementMultiset color left) =
          summedRealOneHot
            (simultaneousReplacementMultiset color right) :=
      congrArg Prod.snd h
    exact ⟨hold, summedRealOneHot_injective hsum⟩
  · rintro ⟨hold, htokens⟩
    unfold oneHotGlobalReplacementLayer
    rw [hold, htokens]

/-- In particular, whenever the current color alphabet is finite, the exact
one-step simulation uses a finite-dimensional real sum aggregation. -/
theorem exists_finiteDimensional_exactGlobalReplacementLayer
    {r : Nat} {X : Type u} {C : Type v}
    [Fintype X] [Fintype C] [DecidableEq C]
    (color : Tuple r X -> C) :
    exists layer : Tuple r X -> C × ((Fin r -> C) -> Real),
      forall left right,
        layer left = layer right ↔
          exactFolkloreRefinement color left =
            exactFolkloreRefinement color right := by
  exact ⟨oneHotGlobalReplacementLayer color,
    oneHotGlobalReplacementLayer_eq_iff_exactRefinement_eq color⟩

/-! ## Finite realized-token coordinates at every round -/

/-- The subtype of replacement tokens that actually occur for a fixed
coloring on a fixed finite state domain. -/
def RealizedReplacementToken
    {r : Nat} {X : Type u} {C : Type v}
    (color : Tuple r X -> C) :=
  Set.range fun input : Tuple r X × X =>
    simultaneousReplacementToken color input.1 input.2

/-- A replacement token equipped with its realization witness. -/
def realizedReplacementToken
    {r : Nat} {X : Type u} {C : Type v}
    (color : Tuple r X -> C) (tuple : Tuple r X) (replacement : X) :
    RealizedReplacementToken color :=
  ⟨simultaneousReplacementToken color tuple replacement,
    ⟨(tuple, replacement), rfl⟩⟩

/-- Every realized replacement token has a realizing tuple and replacement
element. -/
theorem realizedReplacementToken_surjective
    {r : Nat} {X : Type u} {C : Type v}
    (color : Tuple r X -> C) :
    Function.Surjective
      (fun input : Tuple r X × X =>
        realizedReplacementToken color input.1 input.2) := by
  rintro ⟨token, ⟨⟨tuple, replacement⟩, htoken⟩⟩
  refine ⟨(tuple, replacement), ?_⟩
  apply Subtype.ext
  exact htoken

/-- The realized token type is finite because it is the image of the finite
tuple/replacement domain. -/
noncomputable instance realizedReplacementTokenFintype
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) : Fintype (RealizedReplacementToken color) := by
  classical
  exact Fintype.ofSurjective
    (fun input : Tuple r X × X =>
      realizedReplacementToken color input.1 input.2)
    (realizedReplacementToken_surjective color)

/-- The exact multiset of replacement tokens, with every token restricted to
the finite realized-token subtype. -/
def realizedReplacementTokenMultiset
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) (tuple : Tuple r X) :
    Multiset (RealizedReplacementToken color) :=
  (Finset.univ : Finset X).val.map fun replacement =>
    realizedReplacementToken color tuple replacement

/-- Forgetting realization witnesses recovers the ordinary replacement-token
multiset. -/
theorem realizedReplacementTokenMultiset_map_val
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) (tuple : Tuple r X) :
    (realizedReplacementTokenMultiset color tuple).map Subtype.val =
      simultaneousReplacementMultiset color tuple := by
  unfold realizedReplacementTokenMultiset simultaneousReplacementMultiset
  rw [Multiset.map_map]
  rfl

/-- A finite-dimensional one-hot layer using only token coordinates that
actually occur for the current coloring. -/
noncomputable def realizedOneHotGlobalReplacementLayer
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) :
    Tuple r X -> C × (RealizedReplacementToken color -> Real) := by
  classical
  exact fun tuple =>
    (color tuple,
      summedRealOneHot (realizedReplacementTokenMultiset color tuple))

/-- At every round on a finite graph, a finite-dimensional summed one-hot
layer induces exactly the same tuple partition as one discrete folklore
refinement step, even when the ambient color type itself is infinite. -/
theorem realizedOneHotGlobalReplacementLayer_eq_iff_exactRefinement_eq
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) (left right : Tuple r X) :
    realizedOneHotGlobalReplacementLayer color left =
        realizedOneHotGlobalReplacementLayer color right ↔
      exactFolkloreRefinement color left =
        exactFolkloreRefinement color right := by
  classical
  rw [exactFolkloreRefinement_eq_iff]
  constructor
  · intro h
    have hold : color left = color right := congrArg Prod.fst h
    have hsum := congrArg Prod.snd h
    have hrealized :
        realizedReplacementTokenMultiset color left =
          realizedReplacementTokenMultiset color right :=
      summedRealOneHot_injective hsum
    have htokens := congrArg (Multiset.map Subtype.val) hrealized
    rw [realizedReplacementTokenMultiset_map_val,
      realizedReplacementTokenMultiset_map_val] at htokens
    exact ⟨hold, htokens⟩
  · rintro ⟨hold, htokens⟩
    have hrealized :
        realizedReplacementTokenMultiset color left =
          realizedReplacementTokenMultiset color right := by
      apply Multiset.map_injective Subtype.val_injective
      simpa only [realizedReplacementTokenMultiset_map_val] using htokens
    unfold realizedOneHotGlobalReplacementLayer
    rw [hold, hrealized]

/-- Decode the injective summed one-hot aggregate and return the literal next
exact-refinement color.  The inverse is only queried on vectors produced by
the encoder. -/
noncomputable def decodedRealizedOneHotGlobalReplacementLayer
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) :
    Tuple r X -> C × Multiset (Fin r -> C) := by
  classical
  exact fun tuple =>
    let realizedTokens := realizedReplacementTokenMultiset color tuple
    let aggregate := summedRealOneHot realizedTokens
    let decoded : Multiset (RealizedReplacementToken color) :=
      Function.invFun summedRealOneHot aggregate
    (color tuple, decoded.map Subtype.val)

/-- The finite-dimensional summed layer with its exact decoder is pointwise
equal to one literal folklore-refinement step. -/
theorem decodedRealizedOneHotGlobalReplacementLayer_eq_exactRefinement
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (color : Tuple r X -> C) :
    decodedRealizedOneHotGlobalReplacementLayer color =
      exactFolkloreRefinement color := by
  classical
  funext tuple
  apply Prod.ext
  · rfl
  · change
      (Function.invFun summedRealOneHot
        (summedRealOneHot
          (realizedReplacementTokenMultiset color tuple))).map Subtype.val =
        simultaneousReplacementMultiset color tuple
    rw [Function.leftInverse_invFun summedRealOneHot_injective]
    exact realizedReplacementTokenMultiset_map_val color tuple

/-- Consequently every finite refinement round admits an exact next-layer
implementation by a finite-dimensional summed one-hot aggregate and a pure
decoder/update function. -/
theorem decodedRealizedOneHotGlobalReplacementLayer_at_round
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (initial : Tuple r X -> C) (t : Nat) :
    decodedRealizedOneHotGlobalReplacementLayer
        (iteratedExactFolkloreRefinement initial t) =
      iteratedExactFolkloreRefinement initial (t + 1) := by
  exact decodedRealizedOneHotGlobalReplacementLayer_eq_exactRefinement
    (iteratedExactFolkloreRefinement initial t)

/-! ## Converse factorization for arbitrary hidden states -/

/-- One global replacement layer acting on arbitrary hidden states. -/
def abstractGlobalStateLayer
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden : Type v} {Message : Type m}
    {Aggregate : Type a} {HiddenOut : Type h}
    (state : Tuple r X -> Hidden)
    (message : (Fin r -> Hidden) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> HiddenOut) :
    Tuple r X -> HiddenOut :=
  fun tuple =>
    update (state tuple)
      (aggregate
        ((simultaneousReplacementMultiset state tuple).map message))

/-- A state assignment factors through a discrete coloring when equal colors
always carry equal states. -/
def StateFactorsThrough
    {r : Nat} {X : Type u} {C : Type v} {Hidden : Type m}
    (color : Tuple r X -> C) (state : Tuple r X -> Hidden) : Prop :=
  forall {left right}, color left = color right -> state left = state right

/-- If current hidden states factor through the current discrete colors, then
every arbitrary shared message/aggregation/update layer is constant on the
next exact-refinement color classes.  This is the induction step for the
paper's neural upper bound. -/
theorem abstractGlobalStateLayer_factorsThrough_exactRefinement
    {r : Nat} {X : Type u} [Fintype X]
    {C : Type v} {Hidden : Type m} {Message : Type a}
    {Aggregate : Type h} {HiddenOut : Type*}
    (color : Tuple r X -> C) (state : Tuple r X -> Hidden)
    (hfactor : StateFactorsThrough color state)
    (message : (Fin r -> Hidden) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> HiddenOut) :
    StateFactorsThrough (exactFolkloreRefinement color)
      (abstractGlobalStateLayer state message aggregate update) := by
  classical
  intro left right hrefine
  letI : Nonempty (Tuple r X) := ⟨left⟩
  rw [exactFolkloreRefinement_eq_iff] at hrefine
  let liftState : C -> Hidden := fun c =>
    state (Function.invFun color c)
  have hlift (tuple : Tuple r X) :
      liftState (color tuple) = state tuple := by
    apply hfactor
    exact Function.invFun_eq ⟨tuple, rfl⟩
  have hreplacements (tuple : Tuple r X) :
      simultaneousReplacementMultiset state tuple =
        (simultaneousReplacementMultiset color tuple).map
          (fun token i => liftState (token i)) := by
    unfold simultaneousReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro replacement hreplacement
      funext i
      exact (hlift (replaceCoordinate tuple i replacement)).symm
  have holdState : state left = state right := hfactor hrefine.1
  have hreplacementStates :
      simultaneousReplacementMultiset state left =
        simultaneousReplacementMultiset state right := by
    rw [hreplacements left, hreplacements right, hrefine.2]
  unfold abstractGlobalStateLayer
  rw [holdState, hreplacementStates]

/-- Run an arbitrary sequence of shared global replacement layers with a
fixed hidden-state type. -/
def abstractGlobalStateRun
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden : Type v} {Message : Type m} {Aggregate : Type a}
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r X -> Hidden) :
    Nat -> Tuple r X -> Hidden
  | 0 => initialState
  | t + 1 =>
      abstractGlobalStateLayer
        (abstractGlobalStateRun messages aggregates updates initialState t)
        (messages t) (aggregates t) (updates t)

/-- If the initial hidden states factor through the initial discrete colors,
then arbitrary shared global replacement layers factor through the exact
color at every depth. -/
theorem abstractGlobalStateRun_factorsThrough_iteratedRefinement
    {r : Nat} {X : Type u} [Fintype X]
    {C : Type v} {Hidden : Type m} {Message : Type a} {Aggregate : Type h}
    (initialColor : Tuple r X -> C)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r X -> Hidden)
    (hinitial : StateFactorsThrough initialColor initialState) :
    forall t,
      StateFactorsThrough
        (iteratedExactFolkloreRefinement initialColor t)
        (abstractGlobalStateRun messages aggregates updates initialState t) := by
  intro t
  induction t with
  | zero => exact hinitial
  | succ t ih =>
      exact abstractGlobalStateLayer_factorsThrough_exactRefinement
        (iteratedExactFolkloreRefinement initialColor t)
        (abstractGlobalStateRun messages aggregates updates initialState t)
        ih (messages t) (aggregates t) (updates t)

/-! ## A graph-independent factor for two shared runs -/

/-- Hidden states on two tuple domains factor jointly through one common
color type.  This includes within-domain and cross-domain equality. -/
def JointStateFactorsThrough
    {r : Nat} {X : Type u} {Y : Type v}
    {C : Type m} {Hidden : Type a}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden) : Prop :=
  forall {left right : Sum (Tuple r X) (Tuple r Y)},
    Sum.elim colorX colorY left = Sum.elim colorX colorY right ->
      Sum.elim stateX stateY left = Sum.elim stateX stateY right

/-- With a common color-to-state factor across two domains, equal cross-graph
exact signatures force equal outputs of a shared arbitrary layer. -/
theorem abstractGlobalStateLayer_cross_eq_of_joint_factor
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate HiddenOut : Type*}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (message : (Fin r -> Hidden) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> HiddenOut)
    (left : Tuple r X) (right : Tuple r Y)
    (hrefine : exactFolkloreRefinement colorX left =
      exactFolkloreRefinement colorY right) :
    abstractGlobalStateLayer stateX message aggregate update left =
      abstractGlobalStateLayer stateY message aggregate update right := by
  classical
  let jointColor : Sum (Tuple r X) (Tuple r Y) -> C :=
    Sum.elim colorX colorY
  let jointState : Sum (Tuple r X) (Tuple r Y) -> Hidden :=
    Sum.elim stateX stateY
  letI : Nonempty (Sum (Tuple r X) (Tuple r Y)) := ⟨Sum.inl left⟩
  let liftState : C -> Hidden := fun c =>
    jointState (Function.invFun jointColor c)
  have hlift (tuple : Sum (Tuple r X) (Tuple r Y)) :
      liftState (jointColor tuple) = jointState tuple := by
    apply hfactor
    exact Function.invFun_eq ⟨tuple, rfl⟩
  have hreplacementsX (tuple : Tuple r X) :
      simultaneousReplacementMultiset stateX tuple =
        (simultaneousReplacementMultiset colorX tuple).map
          (fun token i => liftState (token i)) := by
    unfold simultaneousReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro replacement hreplacement
      funext i
      exact (hlift (Sum.inl (replaceCoordinate tuple i replacement))).symm
  have hreplacementsY (tuple : Tuple r Y) :
      simultaneousReplacementMultiset stateY tuple =
        (simultaneousReplacementMultiset colorY tuple).map
          (fun token i => liftState (token i)) := by
    unfold simultaneousReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro replacement hreplacement
      funext i
      exact (hlift (Sum.inr (replaceCoordinate tuple i replacement))).symm
  have holdColor : colorX left = colorY right := congrArg Prod.fst hrefine
  have holdState : stateX left = stateY right := by
    exact hfactor (left := Sum.inl left) (right := Sum.inr right) holdColor
  have htokenColors :
      simultaneousReplacementMultiset colorX left =
        simultaneousReplacementMultiset colorY right :=
    congrArg Prod.snd hrefine
  have htokenStates :
      simultaneousReplacementMultiset stateX left =
        simultaneousReplacementMultiset stateY right := by
    rw [hreplacementsX left, hreplacementsY right, htokenColors]
  unfold abstractGlobalStateLayer
  rw [holdState, htokenStates]

/-- Joint factorization is preserved by one shared arbitrary layer on both
finite tuple domains. -/
theorem jointStateFactorsThrough_next_exactRefinement
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate : Type*}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (message : (Fin r -> Hidden) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> Hidden) :
    JointStateFactorsThrough
      (exactFolkloreRefinement colorX)
      (abstractGlobalStateLayer stateX message aggregate update)
      (exactFolkloreRefinement colorY)
      (abstractGlobalStateLayer stateY message aggregate update) := by
  intro left right hrefine
  rcases left with left | left
  · rcases right with right | right
    · have hwithinX : StateFactorsThrough colorX stateX := by
        intro a b hab
        exact hfactor (left := Sum.inl a) (right := Sum.inl b) hab
      exact abstractGlobalStateLayer_factorsThrough_exactRefinement
        colorX stateX hwithinX message aggregate update hrefine
    · exact abstractGlobalStateLayer_cross_eq_of_joint_factor
        colorX stateX colorY stateY hfactor message aggregate update
        left right hrefine
  · rcases right with right | right
    · have hfactorSwap :
          JointStateFactorsThrough colorY stateY colorX stateX := by
        intro a b hab
        rcases a with a | a <;> rcases b with b | b
        · exact hfactor (left := Sum.inr a) (right := Sum.inr b) hab
        · exact hfactor (left := Sum.inr a) (right := Sum.inl b) hab
        · exact hfactor (left := Sum.inl a) (right := Sum.inr b) hab
        · exact hfactor (left := Sum.inl a) (right := Sum.inl b) hab
      have hrefineSwap :
          exactFolkloreRefinement colorY left =
            exactFolkloreRefinement colorX right := by
        simpa using hrefine
      exact abstractGlobalStateLayer_cross_eq_of_joint_factor
        colorY stateY colorX stateX hfactorSwap message aggregate update
        left right hrefineSwap
    · have hwithinY : StateFactorsThrough colorY stateY := by
        intro a b hab
        exact hfactor (left := Sum.inr a) (right := Sum.inr b) hab
      exact abstractGlobalStateLayer_factorsThrough_exactRefinement
        colorY stateY hwithinY message aggregate update hrefine

/-- Two runs with shared layer functions retain one graph-independent
color-to-state factor at every depth. -/
theorem jointAbstractGlobalStateRun_factorsThrough_iteratedRefinement
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate : Type*}
    (initialColorX : Tuple r X -> C) (initialStateX : Tuple r X -> Hidden)
    (initialColorY : Tuple r Y -> C) (initialStateY : Tuple r Y -> Hidden)
    (hinitial : JointStateFactorsThrough
      initialColorX initialStateX initialColorY initialStateY)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden) :
    forall t,
      JointStateFactorsThrough
        (iteratedExactFolkloreRefinement initialColorX t)
        (abstractGlobalStateRun messages aggregates updates initialStateX t)
        (iteratedExactFolkloreRefinement initialColorY t)
        (abstractGlobalStateRun messages aggregates updates initialStateY t) := by
  intro t
  induction t with
  | zero => exact hinitial
  | succ t ih =>
      exact jointStateFactorsThrough_next_exactRefinement
        (iteratedExactFolkloreRefinement initialColorX t)
        (abstractGlobalStateRun messages aggregates updates initialStateX t)
        (iteratedExactFolkloreRefinement initialColorY t)
        (abstractGlobalStateRun messages aggregates updates initialStateY t)
        ih (messages t) (aggregates t) (updates t)

/-! ## Graph-level tuple-state multisets and readouts -/

/-- The graph-level multiset of tuple states.  It retains one occurrence for
every ordered tuple, so it is the hidden-state analogue of
`tupleColorSignature`. -/
def tupleStateMultiset
    {r : Nat} {X : Type u} {Hidden : Type v} [Fintype X]
    (state : Tuple r X -> Hidden) : Multiset Hidden :=
  tupleColorSignature state

/-- Apply an arbitrary permutation-invariant graph readout to the complete
tuple-state multiset.  Permutation invariance is represented by taking a
`Multiset` as input, rather than imposed as an additional axiom. -/
def tupleStateReadout
    {r : Nat} {X : Type u} {Hidden : Type v} [Fintype X]
    {Output : Type m}
    (readout : Multiset Hidden -> Output)
    (state : Tuple r X -> Hidden) : Output :=
  readout (tupleStateMultiset state)

/-- A shared encoder applied to a common color type gives a joint factor on
any two tuple domains. -/
theorem jointStateFactorsThrough_sharedEncoder
    {r : Nat} {X : Type u} {Y : Type v}
    {C : Type m} {Hidden : Type a}
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C)
    (encode : C -> Hidden) :
    JointStateFactorsThrough colorX (fun tuple => encode (colorX tuple))
      colorY (fun tuple => encode (colorY tuple)) := by
  intro left right hcolor
  rcases left with left | left <;> rcases right with right | right <;>
    exact congrArg encode hcolor

/-- If two finite tuple domains have the same exact color histogram and their
states share one color-to-state factor, then their complete state multisets
are equal.  The empty-domain case is handled separately, so no inhabitedness
of the color or hidden-state types is assumed. -/
theorem tupleStateMultiset_eq_of_joint_factor_and_colorSignature_eq
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (hsignature : tupleColorSignature colorX = tupleColorSignature colorY) :
    tupleStateMultiset stateX = tupleStateMultiset stateY := by
  classical
  let jointColor : Sum (Tuple r X) (Tuple r Y) -> C :=
    Sum.elim colorX colorY
  let jointState : Sum (Tuple r X) (Tuple r Y) -> Hidden :=
    Sum.elim stateX stateY
  rcases isEmpty_or_nonempty (Sum (Tuple r X) (Tuple r Y)) with hempty | hnonempty
  · letI : IsEmpty (Tuple r X) :=
      ⟨fun tuple => hempty.false (Sum.inl tuple)⟩
    letI : IsEmpty (Tuple r Y) :=
      ⟨fun tuple => hempty.false (Sum.inr tuple)⟩
    simp [tupleStateMultiset, tupleColorSignature]
  · letI : Nonempty (Sum (Tuple r X) (Tuple r Y)) := hnonempty
    let factor : C -> Hidden := fun color =>
      jointState (Function.invFun jointColor color)
    have hfactorAt (tuple : Sum (Tuple r X) (Tuple r Y)) :
        factor (jointColor tuple) = jointState tuple := by
      apply hfactor
      exact Function.invFun_eq ⟨tuple, rfl⟩
    have hstateX : stateX = fun tuple => factor (colorX tuple) := by
      funext tuple
      exact (hfactorAt (Sum.inl tuple)).symm
    have hstateY : stateY = fun tuple => factor (colorY tuple) := by
      funext tuple
      exact (hfactorAt (Sum.inr tuple)).symm
    calc
      tupleStateMultiset stateX =
          (tupleColorSignature colorX).map factor := by
        rw [hstateX]
        simp [tupleStateMultiset, tupleColorSignature, Multiset.map_map]
      _ = (tupleColorSignature colorY).map factor :=
        congrArg (Multiset.map factor) hsignature
      _ = tupleStateMultiset stateY := by
        rw [hstateY]
        simp [tupleStateMultiset, tupleColorSignature, Multiset.map_map]

/-- Under the same hypotheses, every shared multiset readout has the same
graph-level value. -/
theorem tupleStateReadout_eq_of_joint_factor_and_colorSignature_eq
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Output : Type h}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (hsignature : tupleColorSignature colorX = tupleColorSignature colorY)
    (readout : Multiset Hidden -> Output) :
    tupleStateReadout readout stateX = tupleStateReadout readout stateY := by
  unfold tupleStateReadout
  rw [tupleStateMultiset_eq_of_joint_factor_and_colorSignature_eq
    colorX stateX colorY stateY hfactor hsignature]

/-- The tuple-state multiset produced by a run of shared global-replacement
layers at one depth. -/
def abstractGlobalStateRunMultiset
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden : Type v} {Message : Type m} {Aggregate : Type a}
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r X -> Hidden) (t : Nat) : Multiset Hidden :=
  tupleStateMultiset
    (abstractGlobalStateRun messages aggregates updates initialState t)

/-- An arbitrary graph-level multiset readout of a shared global-replacement
run. -/
def abstractGlobalStateRunReadout
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden : Type v} {Message : Type m} {Aggregate : Type a}
    {Output : Type h}
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r X -> Hidden) (t : Nat)
    (readout : Multiset Hidden -> Output) : Output :=
  readout
    (abstractGlobalStateRunMultiset messages aggregates updates initialState t)

/-- Equal exact tuple-color histograms at depth `t` force equal complete
tuple-state multisets for two runs using the same layer functions. -/
theorem abstractGlobalStateRunMultiset_eq_of_exactSignature_eq
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate : Type*}
    (initialColorX : Tuple r X -> C) (initialStateX : Tuple r X -> Hidden)
    (initialColorY : Tuple r Y -> C) (initialStateY : Tuple r Y -> Hidden)
    (hinitial : JointStateFactorsThrough
      initialColorX initialStateX initialColorY initialStateY)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (t : Nat)
    (hsignature :
      tupleColorSignature (iteratedExactFolkloreRefinement initialColorX t) =
        tupleColorSignature
          (iteratedExactFolkloreRefinement initialColorY t)) :
    abstractGlobalStateRunMultiset messages aggregates updates initialStateX t =
      abstractGlobalStateRunMultiset
        messages aggregates updates initialStateY t := by
  apply tupleStateMultiset_eq_of_joint_factor_and_colorSignature_eq
    (iteratedExactFolkloreRefinement initialColorX t)
    (abstractGlobalStateRun messages aggregates updates initialStateX t)
    (iteratedExactFolkloreRefinement initialColorY t)
    (abstractGlobalStateRun messages aggregates updates initialStateY t)
  · exact jointAbstractGlobalStateRun_factorsThrough_iteratedRefinement
      initialColorX initialStateX initialColorY initialStateY hinitial
      messages aggregates updates t
  · exact hsignature

/-- Equal exact tuple-color histograms at depth `t` force equality of every
shared graph-level multiset readout after `t` arbitrary shared layers. -/
theorem abstractGlobalStateRunReadout_eq_of_exactSignature_eq
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate Output : Type*}
    (initialColorX : Tuple r X -> C) (initialStateX : Tuple r X -> Hidden)
    (initialColorY : Tuple r Y -> C) (initialStateY : Tuple r Y -> Hidden)
    (hinitial : JointStateFactorsThrough
      initialColorX initialStateX initialColorY initialStateY)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Output)
    (t : Nat)
    (hsignature :
      tupleColorSignature (iteratedExactFolkloreRefinement initialColorX t) =
        tupleColorSignature
          (iteratedExactFolkloreRefinement initialColorY t)) :
    abstractGlobalStateRunReadout
        messages aggregates updates initialStateX t readout =
      abstractGlobalStateRunReadout
        messages aggregates updates initialStateY t readout := by
  unfold abstractGlobalStateRunReadout
  rw [abstractGlobalStateRunMultiset_eq_of_exactSignature_eq
    initialColorX initialStateX initialColorY initialStateY hinitial
    messages aggregates updates t hsignature]

/-- All-depth exact histogram equivalence is an upper bound on every shared
arbitrary global-replacement run followed by an arbitrary multiset readout. -/
theorem abstractGlobalStateRun_graphUpperBound
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C : Type m} {Hidden : Type a} {Message : Type h}
    {Aggregate Output : Type*}
    (initialColorX : Tuple r X -> C) (initialStateX : Tuple r X -> Hidden)
    (initialColorY : Tuple r Y -> C) (initialStateY : Tuple r Y -> Hidden)
    (hinitial : JointStateFactorsThrough
      initialColorX initialStateX initialColorY initialStateY)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Output)
    (hsignatures : forall t,
      tupleColorSignature (iteratedExactFolkloreRefinement initialColorX t) =
        tupleColorSignature
          (iteratedExactFolkloreRefinement initialColorY t)) :
    forall t,
      abstractGlobalStateRunReadout
          messages aggregates updates initialStateX t readout =
        abstractGlobalStateRunReadout
          messages aggregates updates initialStateY t readout := by
  intro t
  exact abstractGlobalStateRunReadout_eq_of_exactSignature_eq
    initialColorX initialStateX initialColorY initialStateY hinitial
    messages aggregates updates readout t (hsignatures t)

/-! ## Root-graph global-edge upper bound -/

/-- The graph-level tuple-state multiset of a global-edge run on the root
edges of `G`. -/
def globalEdgeStateRunMultiset
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    {Hidden : Type v} {Message : Type m} {Aggregate : Type a}
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r G.edgeSet -> Hidden) (t : Nat) : Multiset Hidden :=
  abstractGlobalStateRunMultiset
    messages aggregates updates initialState t

/-- An arbitrary graph readout of the global-edge tuple states on `G`. -/
def globalEdgeStateRunReadout
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    {Hidden : Type v} {Message : Type m} {Aggregate : Type a}
    {Output : Type h}
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r G.edgeSet -> Hidden) (t : Nat)
    (readout : Multiset Hidden -> Output) : Output :=
  readout
    (globalEdgeStateRunMultiset G messages aggregates updates initialState t)

/-- Depth-`t` signature equality forces equal global-edge state
multisets for every pair of shared arbitrary runs whose initial states have a
common atomic-color factor. -/
theorem globalEdgeStateRunMultiset_eq_of_signature_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Hidden : Type m} {Message : Type a} {Aggregate : Type h}
    (initialStateG : Tuple r G.edgeSet -> Hidden)
    (initialStateH : Tuple r H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (directILGAtomicColor G) initialStateG
      (directILGAtomicColor H) initialStateH)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (t : Nat)
    (hsignature : globalEdgeILGSignature (r := r) G t =
      globalEdgeILGSignature (r := r) H t) :
    globalEdgeStateRunMultiset G
        messages aggregates updates initialStateG t =
      globalEdgeStateRunMultiset H
        messages aggregates updates initialStateH t := by
  apply abstractGlobalStateRunMultiset_eq_of_exactSignature_eq
    (directILGAtomicColor G) initialStateG
    (directILGAtomicColor H) initialStateH hinitial
    messages aggregates updates t
  change tupleColorSignature (globalEdgeILGColor (r := r) G t) =
    tupleColorSignature (globalEdgeILGColor (r := r) H t)
  simpa only [globalEdgeILGSignature] using hsignature

/-- Exact global-edge ILG equivalence of two root graphs is an upper bound on
every shared arbitrary global-edge run and shared multiset readout. -/
theorem globalEdgeILGEquivalent_implies_sharedRunReadout_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Hidden : Type m} {Message : Type a} {Aggregate : Type h}
    {Output : Type*}
    (hequivalent : GlobalEdgeILGEquivalent (r := r) G H)
    (initialStateG : Tuple r G.edgeSet -> Hidden)
    (initialStateH : Tuple r H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (directILGAtomicColor G) initialStateG
      (directILGAtomicColor H) initialStateH)
    (messages : Nat -> (Fin r -> Hidden) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Output) :
    forall t,
      globalEdgeStateRunReadout G
          messages aggregates updates initialStateG t readout =
        globalEdgeStateRunReadout H
          messages aggregates updates initialStateH t readout := by
  intro t
  unfold globalEdgeStateRunReadout
  rw [globalEdgeStateRunMultiset_eq_of_signature_eq
    G H initialStateG initialStateH hinitial messages aggregates updates t
    (hequivalent t)]

/-! ## Exact finite-coordinate graph histograms -/

/-- Colors realized by at least one tuple in either of two finite domains.
This joint realized subtype supplies one common finite coordinate set for
comparing their graph-level color histograms. -/
def JointRealizedTupleColor
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :=
  Set.range (Sum.elim colorX colorY)

/-- Include a color from the left tuple domain in the common realized-color
coordinate type. -/
def leftJointRealizedTupleColor
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C)
    (tuple : Tuple r X) : JointRealizedTupleColor colorX colorY :=
  ⟨colorX tuple, ⟨Sum.inl tuple, rfl⟩⟩

/-- Include a color from the right tuple domain in the common realized-color
coordinate type. -/
def rightJointRealizedTupleColor
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C)
    (tuple : Tuple r Y) : JointRealizedTupleColor colorX colorY :=
  ⟨colorY tuple, ⟨Sum.inr tuple, rfl⟩⟩

/-- The joint realized-color coordinate type is finite because both tuple
domains are finite. -/
noncomputable instance jointRealizedTupleColorFintype
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    Fintype (JointRealizedTupleColor colorX colorY) := by
  classical
  let realize : Sum (Tuple r X) (Tuple r Y) ->
      JointRealizedTupleColor colorX colorY := fun input =>
    ⟨Sum.elim colorX colorY input, ⟨input, rfl⟩⟩
  apply Fintype.ofSurjective realize
  rintro ⟨color, ⟨input, hcolor⟩⟩
  refine ⟨input, ?_⟩
  apply Subtype.ext
  exact hcolor

/-- Forgetting the left realization witness recovers the original graph-level
color signature. -/
theorem leftJointRealizedTupleColor_signature_map_val
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    (tupleColorSignature
      (leftJointRealizedTupleColor colorX colorY)).map Subtype.val =
        tupleColorSignature colorX := by
  unfold tupleColorSignature leftJointRealizedTupleColor
  rw [Multiset.map_map]
  rfl

/-- Forgetting the right realization witness recovers the original
graph-level color signature. -/
theorem rightJointRealizedTupleColor_signature_map_val
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    (tupleColorSignature
      (rightJointRealizedTupleColor colorX colorY)).map Subtype.val =
        tupleColorSignature colorY := by
  unfold tupleColorSignature rightJointRealizedTupleColor
  rw [Multiset.map_map]
  rfl

/-- The left graph-level color histogram as a real multiplicity vector on the
finite joint realized-color coordinate type. -/
noncomputable def leftFiniteExactTupleHistogramVector
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    JointRealizedTupleColor colorX colorY -> Real := by
  classical
  exact summedRealOneHot
    (tupleColorSignature (leftJointRealizedTupleColor colorX colorY))

/-- The right graph-level color histogram in the same finite real coordinate
space as the left histogram. -/
noncomputable def rightFiniteExactTupleHistogramVector
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    JointRealizedTupleColor colorX colorY -> Real := by
  classical
  exact summedRealOneHot
    (tupleColorSignature (rightJointRealizedTupleColor colorX colorY))

/-- The finite real histogram vectors agree exactly when the original literal
tuple-color histograms agree.  This is an exact finite-coordinate graph
readout theorem, not a claim that a particular analytic MLP realizes it. -/
theorem finiteExactTupleHistogramVector_eq_iff_colorSignature_eq
    {r : Nat} {X : Type u} {Y : Type v} {C : Type m}
    [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (colorY : Tuple r Y -> C) :
    leftFiniteExactTupleHistogramVector colorX colorY =
        rightFiniteExactTupleHistogramVector colorX colorY ↔
      tupleColorSignature colorX = tupleColorSignature colorY := by
  classical
  constructor
  · intro hvectors
    have hrealized :
        tupleColorSignature (leftJointRealizedTupleColor colorX colorY) =
          tupleColorSignature
            (rightJointRealizedTupleColor colorX colorY) := by
      apply summedRealOneHot_injective
      exact hvectors
    have hvalues := congrArg (Multiset.map Subtype.val) hrealized
    simpa only [leftJointRealizedTupleColor_signature_map_val,
      rightJointRealizedTupleColor_signature_map_val] using hvalues
  · intro hsignatures
    apply congrArg summedRealOneHot
    apply Multiset.map_injective Subtype.val_injective
    simpa only [leftJointRealizedTupleColor_signature_map_val,
      rightJointRealizedTupleColor_signature_map_val] using hsignatures

/-! ## Exact finite-coordinate global-edge lower bound -/

/-- The left root graph's exact global-edge color histogram at depth `t`,
encoded in the finite coordinate space jointly realized by `G` and `H`. -/
noncomputable def leftFiniteGlobalEdgeHistogramVector
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] (t : Nat) :
    JointRealizedTupleColor
      (globalEdgeILGColor (r := r) G t)
      (globalEdgeILGColor (r := r) H t) -> Real :=
  leftFiniteExactTupleHistogramVector
    (globalEdgeILGColor (r := r) G t)
    (globalEdgeILGColor (r := r) H t)

/-- The right root graph's exact global-edge color histogram in the same
finite coordinate space. -/
noncomputable def rightFiniteGlobalEdgeHistogramVector
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] (t : Nat) :
    JointRealizedTupleColor
      (globalEdgeILGColor (r := r) G t)
      (globalEdgeILGColor (r := r) H t) -> Real :=
  rightFiniteExactTupleHistogramVector
    (globalEdgeILGColor (r := r) G t)
    (globalEdgeILGColor (r := r) H t)

/-- At every fixed depth and for every fixed finite graph pair, equality of
the finite real graph-readout vectors is exactly equality of the literal
global-edge ILG signatures. -/
theorem finiteGlobalEdgeHistogramVector_eq_iff_signature_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] (t : Nat) :
    leftFiniteGlobalEdgeHistogramVector (r := r) G H t =
        rightFiniteGlobalEdgeHistogramVector (r := r) G H t ↔
      globalEdgeILGSignature (r := r) G t =
        globalEdgeILGSignature (r := r) H t := by
  simpa [leftFiniteGlobalEdgeHistogramVector,
    rightFiniteGlobalEdgeHistogramVector, globalEdgeILGSignature] using
    finiteExactTupleHistogramVector_eq_iff_colorSignature_eq
      (globalEdgeILGColor (r := r) G t)
      (globalEdgeILGColor (r := r) H t)

/-- All-round global-edge ILG equivalence is exactly equality of the explicit
finite-coordinate graph histogram vectors at every depth.  The coordinate
type may depend on the fixed graph pair and depth; no fixed-width analytic
network realization is asserted. -/
theorem globalEdgeILGEquivalent_iff_finiteHistogramVectors_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet] :
    GlobalEdgeILGEquivalent (r := r) G H ↔
      forall t,
        leftFiniteGlobalEdgeHistogramVector (r := r) G H t =
          rightFiniteGlobalEdgeHistogramVector (r := r) G H t := by
  constructor
  · intro hequivalent t
    exact (finiteGlobalEdgeHistogramVector_eq_iff_signature_eq
      (r := r) G H t).2 (hequivalent t)
  · intro hvectors t
    exact (finiteGlobalEdgeHistogramVector_eq_iff_signature_eq
      (r := r) G H t).1 (hvectors t)

end ILGProof.Framework
