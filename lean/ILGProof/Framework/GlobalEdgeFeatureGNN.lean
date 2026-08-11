import ILGProof.Framework.GlobalEdgeGNN
import ILGProof.Framework.GlobalEdgeRelationCodes

/-!
# Feature- and relation-aware global-edge neural upper bound

The paper's global-edge layer supplies each message with simultaneous tuple
states, the replacement-edge feature, and its relation to every old tuple
coordinate.  `GlobalEdgeGNN.lean` proves the state-only graph-level result;
this module adds the two advertised auxiliary inputs.  Their values are
decoded from the retained feature-labeled exact tuple colors, so arbitrary
shared layers still factor through exact folklore refinement.

As elsewhere in the neural formalization, layers are pure functions and
aggregation consumes a literal multiset.  No analytic MLP approximation or
fixed-width claim is made here.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.Framework

open ILGProof.PairRefinement

universe u v

/-! ## One arbitrary augmented layer -/

/-- One arbitrary global-edge layer whose message receives the simultaneous
replacement states, the replacement feature, and all replacement-to-tuple
relation codes. -/
def abstractFeatureRelationGlobalStateLayer
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden Label Relation Message Aggregate HiddenOut : Type*}
    (state : Tuple r X -> Hidden) (label : X -> Label)
    (relation : X -> X -> Relation)
    (message : ((Fin r -> Hidden) ×
      (Label × (Fin r -> Relation))) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> HiddenOut) : Tuple r X -> HiddenOut :=
  fun tuple =>
    update (state tuple)
      (aggregate
        ((featureRelationAugmentedReplacementMultiset
          state label relation tuple).map message))

/-- If two graph domains share one color-to-state factor and one set of
feature/relation decoders, equality of exact next colors forces equality of
the outputs of every shared augmented layer. -/
theorem abstractFeatureRelationGlobalStateLayer_cross_eq
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C Hidden Label Relation Message Aggregate HiddenOut : Type*}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (labelX : X -> Label) (relationX : X -> X -> Relation)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (labelY : Y -> Label) (relationY : Y -> Y -> Relation)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabelX : forall tuple i,
      decodeLabel (colorX tuple) i = labelX (tuple i))
    (hdecodeLabelY : forall tuple i,
      decodeLabel (colorY tuple) i = labelY (tuple i))
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (hdecodeRelationX : forall tuple i j,
      decodeRelation (colorX tuple) i j = relationX (tuple i) (tuple j))
    (hdecodeRelationY : forall tuple i j,
      decodeRelation (colorY tuple) i j = relationY (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i)
    (message : ((Fin r -> Hidden) ×
      (Label × (Fin r -> Relation))) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> HiddenOut)
    (left : Tuple r X) (right : Tuple r Y)
    (hrefine : exactFolkloreRefinement colorX left =
      exactFolkloreRefinement colorY right) :
    abstractFeatureRelationGlobalStateLayer
        stateX labelX relationX message aggregate update left =
      abstractFeatureRelationGlobalStateLayer
        stateY labelY relationY message aggregate update right := by
  classical
  have holdColor : colorX left = colorY right := congrArg Prod.fst hrefine
  have hplainTokens :
      simultaneousReplacementMultiset colorX left =
        simultaneousReplacementMultiset colorY right :=
    congrArg Prod.snd hrefine
  let jointColor : Sum (Tuple r X) (Tuple r Y) -> C :=
    Sum.elim colorX colorY
  let jointState : Sum (Tuple r X) (Tuple r Y) -> Hidden :=
    Sum.elim stateX stateY
  letI : Nonempty (Sum (Tuple r X) (Tuple r Y)) := ⟨Sum.inl left⟩
  let liftState : C -> Hidden := fun color =>
    jointState (Function.invFun jointColor color)
  have hlift (tuple : Sum (Tuple r X) (Tuple r Y)) :
      liftState (jointColor tuple) = jointState tuple := by
    apply hfactor
    exact Function.invFun_eq ⟨tuple, rfl⟩
  let liftToken :
      ((Fin r -> C) × (Label × (Fin r -> Relation))) ->
        ((Fin r -> Hidden) × (Label × (Fin r -> Relation))) :=
    fun token => ((fun i => liftState (token.1 i)), token.2)
  have hliftX (tuple : Tuple r X) :
      featureRelationAugmentedReplacementMultiset
          stateX labelX relationX tuple =
        (featureRelationAugmentedReplacementMultiset
          colorX labelX relationX tuple).map liftToken := by
    unfold featureRelationAugmentedReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro replacement hreplacement
      apply Prod.ext
      · funext i
        exact (hlift
          (Sum.inl (replaceCoordinate tuple i replacement))).symm
      · rfl
  have hliftY (tuple : Tuple r Y) :
      featureRelationAugmentedReplacementMultiset
          stateY labelY relationY tuple =
        (featureRelationAugmentedReplacementMultiset
          colorY labelY relationY tuple).map liftToken := by
    unfold featureRelationAugmentedReplacementMultiset
    rw [Multiset.map_map]
    apply Multiset.map_congr
    · rfl
    · intro replacement hreplacement
      apply Prod.ext
      · funext i
        exact (hlift
          (Sum.inr (replaceCoordinate tuple i replacement))).symm
      · rfl
  have haugmentedColors :
      featureRelationAugmentedReplacementMultiset
          colorX labelX relationX left =
        featureRelationAugmentedReplacementMultiset
          colorY labelY relationY right :=
    (featureRelationAugmentedReplacementMultiset_cross_eq_iff
      colorX labelX relationX colorY labelY relationY
      decodeLabel hdecodeLabelX hdecodeLabelY
      decodeRelation hdecodeRelationX hdecodeRelationY
      chosen other hother left right).2 hplainTokens
  have holdState : stateX left = stateY right :=
    hfactor (left := Sum.inl left) (right := Sum.inr right) holdColor
  have haugmentedStates :
      featureRelationAugmentedReplacementMultiset
          stateX labelX relationX left =
        featureRelationAugmentedReplacementMultiset
          stateY labelY relationY right := by
    rw [hliftX left, hliftY right, haugmentedColors]
  unfold abstractFeatureRelationGlobalStateLayer
  rw [holdState, haugmentedStates]

/-! ## Joint factorization and iteration -/

/-- One shared augmented layer preserves a common graph-independent factor
through the next exact folklore colors. -/
theorem jointStateFactorsThrough_next_featureRelationLayer
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C Hidden Label Relation Message Aggregate : Type*}
    (colorX : Tuple r X -> C) (stateX : Tuple r X -> Hidden)
    (labelX : X -> Label) (relationX : X -> X -> Relation)
    (colorY : Tuple r Y -> C) (stateY : Tuple r Y -> Hidden)
    (labelY : Y -> Label) (relationY : Y -> Y -> Relation)
    (hfactor : JointStateFactorsThrough colorX stateX colorY stateY)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabelX : forall tuple i,
      decodeLabel (colorX tuple) i = labelX (tuple i))
    (hdecodeLabelY : forall tuple i,
      decodeLabel (colorY tuple) i = labelY (tuple i))
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (hdecodeRelationX : forall tuple i j,
      decodeRelation (colorX tuple) i j = relationX (tuple i) (tuple j))
    (hdecodeRelationY : forall tuple i j,
      decodeRelation (colorY tuple) i j = relationY (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i)
    (message : ((Fin r -> Hidden) ×
      (Label × (Fin r -> Relation))) -> Message)
    (aggregate : Multiset Message -> Aggregate)
    (update : Hidden -> Aggregate -> Hidden) :
    JointStateFactorsThrough
      (exactFolkloreRefinement colorX)
      (abstractFeatureRelationGlobalStateLayer
        stateX labelX relationX message aggregate update)
      (exactFolkloreRefinement colorY)
      (abstractFeatureRelationGlobalStateLayer
        stateY labelY relationY message aggregate update) := by
  have hselfX : JointStateFactorsThrough colorX stateX colorX stateX := by
    intro left right hcolor
    rcases left with left | left <;> rcases right with right | right <;>
      exact hfactor (left := Sum.inl left) (right := Sum.inl right) hcolor
  have hselfY : JointStateFactorsThrough colorY stateY colorY stateY := by
    intro left right hcolor
    rcases left with left | left <;> rcases right with right | right <;>
      exact hfactor (left := Sum.inr left) (right := Sum.inr right) hcolor
  have hswap : JointStateFactorsThrough colorY stateY colorX stateX := by
    intro left right hcolor
    rcases left with left | left <;> rcases right with right | right
    · exact hfactor (left := Sum.inr left) (right := Sum.inr right) hcolor
    · exact hfactor (left := Sum.inr left) (right := Sum.inl right) hcolor
    · exact hfactor (left := Sum.inl left) (right := Sum.inr right) hcolor
    · exact hfactor (left := Sum.inl left) (right := Sum.inl right) hcolor
  intro left right hrefine
  rcases left with left | left
  · rcases right with right | right
    · exact abstractFeatureRelationGlobalStateLayer_cross_eq
        colorX stateX labelX relationX colorX stateX labelX relationX
        hselfX decodeLabel hdecodeLabelX hdecodeLabelX
        decodeRelation hdecodeRelationX hdecodeRelationX
        chosen other hother message aggregate update left right hrefine
    · exact abstractFeatureRelationGlobalStateLayer_cross_eq
        colorX stateX labelX relationX colorY stateY labelY relationY
        hfactor decodeLabel hdecodeLabelX hdecodeLabelY
        decodeRelation hdecodeRelationX hdecodeRelationY
        chosen other hother message aggregate update left right hrefine
  · rcases right with right | right
    · have hrefineSwap :
          exactFolkloreRefinement colorY left =
            exactFolkloreRefinement colorX right := by
        simpa using hrefine
      exact abstractFeatureRelationGlobalStateLayer_cross_eq
        colorY stateY labelY relationY colorX stateX labelX relationX
        hswap decodeLabel hdecodeLabelY hdecodeLabelX
        decodeRelation hdecodeRelationY hdecodeRelationX
        chosen other hother message aggregate update left right hrefineSwap
    · exact abstractFeatureRelationGlobalStateLayer_cross_eq
        colorY stateY labelY relationY colorY stateY labelY relationY
        hselfY decodeLabel hdecodeLabelY hdecodeLabelY
        decodeRelation hdecodeRelationY hdecodeRelationY
        chosen other hother message aggregate update left right hrefine

/-- Iterate arbitrary shared feature/relation-aware global-edge layers. -/
def abstractFeatureRelationGlobalStateRun
    {r : Nat} {X : Type u} [Fintype X]
    {Hidden Label Relation Message Aggregate : Type*}
    (label : X -> Label) (relation : X -> X -> Relation)
    (messages : Nat -> ((Fin r -> Hidden) ×
      (Label × (Fin r -> Relation))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (initialState : Tuple r X -> Hidden) : Nat -> Tuple r X -> Hidden
  | 0 => initialState
  | t + 1 =>
      abstractFeatureRelationGlobalStateLayer
        (abstractFeatureRelationGlobalStateRun label relation
          messages aggregates updates initialState t)
        label relation (messages t) (aggregates t) (updates t)

/-- Shared augmented runs retain a common exact-color factor at every depth,
provided the exact colors expose shared feature and relation decoders. -/
theorem jointFeatureRelationGlobalStateRun_factorsThrough
    {r : Nat} {X : Type u} {Y : Type v} [Fintype X] [Fintype Y]
    {C Hidden Label Relation Message Aggregate : Type*}
    (initialColorX : Tuple r X -> C) (initialStateX : Tuple r X -> Hidden)
    (labelX : X -> Label) (relationX : X -> X -> Relation)
    (initialColorY : Tuple r Y -> C) (initialStateY : Tuple r Y -> Hidden)
    (labelY : Y -> Label) (relationY : Y -> Y -> Relation)
    (hinitial : JointStateFactorsThrough
      initialColorX initialStateX initialColorY initialStateY)
    (decodeLabel : forall t,
      IteratedExactFolkloreColor r C t -> Fin r -> Label)
    (hdecodeLabelX : forall t tuple i,
      decodeLabel t (iteratedExactFolkloreRefinement initialColorX t tuple) i =
        labelX (tuple i))
    (hdecodeLabelY : forall t tuple i,
      decodeLabel t (iteratedExactFolkloreRefinement initialColorY t tuple) i =
        labelY (tuple i))
    (decodeRelation : forall t,
      IteratedExactFolkloreColor r C t -> Fin r -> Fin r -> Relation)
    (hdecodeRelationX : forall t tuple i j,
      decodeRelation t
          (iteratedExactFolkloreRefinement initialColorX t tuple) i j =
        relationX (tuple i) (tuple j))
    (hdecodeRelationY : forall t tuple i j,
      decodeRelation t
          (iteratedExactFolkloreRefinement initialColorY t tuple) i j =
        relationY (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i)
    (messages : Nat -> ((Fin r -> Hidden) ×
      (Label × (Fin r -> Relation))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden) :
    forall t,
      JointStateFactorsThrough
        (iteratedExactFolkloreRefinement initialColorX t)
        (abstractFeatureRelationGlobalStateRun labelX relationX
          messages aggregates updates initialStateX t)
        (iteratedExactFolkloreRefinement initialColorY t)
        (abstractFeatureRelationGlobalStateRun labelY relationY
          messages aggregates updates initialStateY t) := by
  intro t
  induction t with
  | zero => exact hinitial
  | succ t ih =>
      exact jointStateFactorsThrough_next_featureRelationLayer
        (iteratedExactFolkloreRefinement initialColorX t)
        (abstractFeatureRelationGlobalStateRun labelX relationX
          messages aggregates updates initialStateX t)
        labelX relationX
        (iteratedExactFolkloreRefinement initialColorY t)
        (abstractFeatureRelationGlobalStateRun labelY relationY
          messages aggregates updates initialStateY t)
        labelY relationY ih (decodeLabel t)
        (hdecodeLabelX t) (hdecodeLabelY t)
        (decodeRelation t) (hdecodeRelationX t) (hdecodeRelationY t)
        chosen other hother (messages t) (aggregates t) (updates t)

/-! ## Graph-level feature-labeled arbitrary-arity upper bound -/

/-- The invariant multiset of input edge features. -/
def edgeFeatureMultiset
    {X : Type u} {Label : Type*} [Fintype X]
    (label : X -> Label) : Multiset Label :=
  (Finset.univ : Finset X).val.map label

/-- All-round exact equivalence for feature-labeled global-edge refinement at
tuple arity `r`, including equality of the input edge-feature multisets
consumed by the paper's second graph-readout branch. -/
def FeaturedGlobalEdgeEquivalent
    (r : Nat)
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label : Type*} (labelG : G.edgeSet -> Label)
    (labelH : H.edgeSet -> Label) : Prop :=
  edgeFeatureMultiset labelG = edgeFeatureMultiset labelH ∧
    forall t,
      tupleColorSignature
          (featuredGlobalEdgeILGColor (r := r) G labelG t) =
        tupleColorSignature
          (featuredGlobalEdgeILGColor (r := r) H labelH t)

/-- Pair-state compatibility name for feature-labeled global-edge
equivalence. -/
abbrev FeaturedGlobalEdgePairEquivalent
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label : Type*} (labelG : G.edgeSet -> Label)
    (labelH : H.edgeSet -> Label) : Prop :=
  FeaturedGlobalEdgeEquivalent 2 G H labelG labelH

/-- At every round and tuple arity at least two, the explicit
finite-dimensional realized-token one-hot layer induces exactly the same
tuple partition as the feature- and relation-augmented update. -/
theorem featuredGlobalEdge_realizedOneHot_eq_iff_augmentedUpdate_eq
    {r : Nat} {X : Type u} {Label : Type*}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (hr : 2 <= r) (t : Nat)
    (left right : Tuple r G.edgeSet) :
    realizedOneHotGlobalReplacementLayer
          (featuredGlobalEdgeILGColor G label t) left =
        realizedOneHotGlobalReplacementLayer
          (featuredGlobalEdgeILGColor G label t) right <->
      featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) left =
        featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) right := by
  rw [realizedOneHotGlobalReplacementLayer_eq_iff_exactRefinement_eq,
    featuredGlobalEdge_augmentedUpdate_eq_iff G label hr t]

/-- At every round of every finite feature-labeled root graph, the explicit
finite-dimensional realized-token one-hot layer induces exactly the same
tuple partition as the paper's feature- and relation-augmented update.  The
layer may ignore the redundant auxiliary inputs; their availability cannot
reduce expressivity. -/
theorem featuredGlobalEdgePair_realizedOneHot_eq_iff_augmentedUpdate_eq
    {X : Type u} {Label : Type*}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (left right : Tuple 2 G.edgeSet) :
    realizedOneHotGlobalReplacementLayer
          (featuredGlobalEdgeILGColor G label t) left =
        realizedOneHotGlobalReplacementLayer
          (featuredGlobalEdgeILGColor G label t) right <->
      featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) left =
        featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) right := by
  exact featuredGlobalEdge_realizedOneHot_eq_iff_augmentedUpdate_eq
    G label (by decide) t left right

/-- Feature-labeled global-edge equivalence at any tuple arity at least two
upper-bounds every shared feature/relation-aware pure-function architecture
with a multiset readout. -/
theorem featuredGlobalEdgeEquivalent_implies_readout_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label Hidden Message Aggregate Output : Type*}
    (labelG : G.edgeSet -> Label) (labelH : H.edgeSet -> Label)
    (hr : 2 <= r)
    (hequivalent : FeaturedGlobalEdgeEquivalent r G H labelG labelH)
    (initialStateG : Tuple r G.edgeSet -> Hidden)
    (initialStateH : Tuple r H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (featuredDirectILGAtomicColor G labelG) initialStateG
      (featuredDirectILGAtomicColor H labelH) initialStateH)
    (messages : Nat -> ((Fin r -> Hidden) ×
      (Label × (Fin r -> GraphInitialColor))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Output) :
    forall t,
      tupleStateReadout readout
          (abstractFeatureRelationGlobalStateRun labelG
            (rootEdgePairInitialColor G) messages aggregates updates
            initialStateG t) =
        tupleStateReadout readout
          (abstractFeatureRelationGlobalStateRun labelH
            (rootEdgePairInitialColor H) messages aggregates updates
            initialStateH t) := by
  intro t
  apply tupleStateReadout_eq_of_joint_factor_and_colorSignature_eq
    (featuredGlobalEdgeILGColor G labelG t)
    (abstractFeatureRelationGlobalStateRun labelG
      (rootEdgePairInitialColor G) messages aggregates updates
      initialStateG t)
    (featuredGlobalEdgeILGColor H labelH t)
    (abstractFeatureRelationGlobalStateRun labelH
      (rootEdgePairInitialColor H) messages aggregates updates
      initialStateH t)
  · exact jointFeatureRelationGlobalStateRun_factorsThrough
      (featuredDirectILGAtomicColor G labelG) initialStateG labelG
      (rootEdgePairInitialColor G)
      (featuredDirectILGAtomicColor H labelH) initialStateH labelH
      (rootEdgePairInitialColor H) hinitial
      featuredGlobalEdgeLabelDecoder
      (featuredGlobalEdgeLabelDecoder_apply G labelG)
      (featuredGlobalEdgeLabelDecoder_apply H labelH)
      featuredGlobalEdgeRelationDecoder
      (featuredGlobalEdgeRelationDecoder_apply G labelG)
      (featuredGlobalEdgeRelationDecoder_apply H labelH)
      (firstTupleCoordinate hr) (otherTupleCoordinate hr)
      (otherTupleCoordinate_ne hr) messages aggregates updates t
  · exact hequivalent.2 t

/-- Feature-labeled global-edge pair equivalence upper-bounds every shared
feature/relation-aware pure-function architecture with a multiset readout. -/
theorem featuredGlobalEdgePairEquivalent_implies_readout_eq
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label Hidden Message Aggregate Output : Type*}
    (labelG : G.edgeSet -> Label) (labelH : H.edgeSet -> Label)
    (hequivalent : FeaturedGlobalEdgePairEquivalent G H labelG labelH)
    (initialStateG : Tuple 2 G.edgeSet -> Hidden)
    (initialStateH : Tuple 2 H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (featuredDirectILGAtomicColor G labelG) initialStateG
      (featuredDirectILGAtomicColor H labelH) initialStateH)
    (messages : Nat -> ((Fin 2 -> Hidden) ×
      (Label × (Fin 2 -> GraphInitialColor))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Output) :
    forall t,
      tupleStateReadout readout
          (abstractFeatureRelationGlobalStateRun labelG
            (rootEdgePairInitialColor G) messages aggregates updates
            initialStateG t) =
        tupleStateReadout readout
          (abstractFeatureRelationGlobalStateRun labelH
            (rootEdgePairInitialColor H) messages aggregates updates
            initialStateH t) := by
  exact featuredGlobalEdgeEquivalent_implies_readout_eq
    G H labelG labelH (by decide) hequivalent
    initialStateG initialStateH hinitial messages aggregates updates readout

/-- The complete graph readout may consume both the final `r`-tuple-state
multiset and the original edge-feature multiset.  Feature-labeled exact
equivalence forces both inputs, hence every shared invariant readout, to
agree for every `r >= 2`. -/
theorem featuredGlobalEdgeEquivalent_implies_combinedReadout_eq
    {r : Nat} {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label Hidden Message Aggregate Output : Type*}
    (labelG : G.edgeSet -> Label) (labelH : H.edgeSet -> Label)
    (hr : 2 <= r)
    (hequivalent : FeaturedGlobalEdgeEquivalent r G H labelG labelH)
    (initialStateG : Tuple r G.edgeSet -> Hidden)
    (initialStateH : Tuple r H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (featuredDirectILGAtomicColor G labelG) initialStateG
      (featuredDirectILGAtomicColor H labelH) initialStateH)
    (messages : Nat -> ((Fin r -> Hidden) ×
      (Label × (Fin r -> GraphInitialColor))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Multiset Label -> Output) :
    forall t,
      readout
          (tupleStateMultiset
            (abstractFeatureRelationGlobalStateRun labelG
              (rootEdgePairInitialColor G) messages aggregates updates
              initialStateG t))
          (edgeFeatureMultiset labelG) =
        readout
          (tupleStateMultiset
            (abstractFeatureRelationGlobalStateRun labelH
              (rootEdgePairInitialColor H) messages aggregates updates
              initialStateH t))
          (edgeFeatureMultiset labelH) := by
  intro t
  have htuples :
      tupleStateMultiset
          (abstractFeatureRelationGlobalStateRun labelG
            (rootEdgePairInitialColor G) messages aggregates updates
            initialStateG t) =
        tupleStateMultiset
          (abstractFeatureRelationGlobalStateRun labelH
            (rootEdgePairInitialColor H) messages aggregates updates
            initialStateH t) := by
    apply tupleStateMultiset_eq_of_joint_factor_and_colorSignature_eq
      (featuredGlobalEdgeILGColor G labelG t)
      (abstractFeatureRelationGlobalStateRun labelG
        (rootEdgePairInitialColor G) messages aggregates updates
        initialStateG t)
      (featuredGlobalEdgeILGColor H labelH t)
      (abstractFeatureRelationGlobalStateRun labelH
        (rootEdgePairInitialColor H) messages aggregates updates
        initialStateH t)
    · exact jointFeatureRelationGlobalStateRun_factorsThrough
        (featuredDirectILGAtomicColor G labelG) initialStateG labelG
        (rootEdgePairInitialColor G)
        (featuredDirectILGAtomicColor H labelH) initialStateH labelH
        (rootEdgePairInitialColor H) hinitial
        featuredGlobalEdgeLabelDecoder
        (featuredGlobalEdgeLabelDecoder_apply G labelG)
        (featuredGlobalEdgeLabelDecoder_apply H labelH)
        featuredGlobalEdgeRelationDecoder
        (featuredGlobalEdgeRelationDecoder_apply G labelG)
        (featuredGlobalEdgeRelationDecoder_apply H labelH)
        (firstTupleCoordinate hr) (otherTupleCoordinate hr)
        (otherTupleCoordinate_ne hr) messages aggregates updates t
    · exact hequivalent.2 t
  rw [htuples, hequivalent.1]

/-- The paper's complete graph readout may consume both the final pair-state
multiset and the original edge-feature multiset.  Feature-labeled exact
equivalence forces both inputs, hence every shared invariant readout, to
agree. -/
theorem featuredGlobalEdgePairEquivalent_implies_combinedReadout_eq
    {X : Type u} {Y : Type v}
    (G : SimpleGraph X) (H : SimpleGraph Y)
    [Fintype G.edgeSet] [Fintype H.edgeSet]
    {Label Hidden Message Aggregate Output : Type*}
    (labelG : G.edgeSet -> Label) (labelH : H.edgeSet -> Label)
    (hequivalent : FeaturedGlobalEdgePairEquivalent G H labelG labelH)
    (initialStateG : Tuple 2 G.edgeSet -> Hidden)
    (initialStateH : Tuple 2 H.edgeSet -> Hidden)
    (hinitial : JointStateFactorsThrough
      (featuredDirectILGAtomicColor G labelG) initialStateG
      (featuredDirectILGAtomicColor H labelH) initialStateH)
    (messages : Nat -> ((Fin 2 -> Hidden) ×
      (Label × (Fin 2 -> GraphInitialColor))) -> Message)
    (aggregates : Nat -> Multiset Message -> Aggregate)
    (updates : Nat -> Hidden -> Aggregate -> Hidden)
    (readout : Multiset Hidden -> Multiset Label -> Output) :
    forall t,
      readout
          (tupleStateMultiset
            (abstractFeatureRelationGlobalStateRun labelG
              (rootEdgePairInitialColor G) messages aggregates updates
              initialStateG t))
          (edgeFeatureMultiset labelG) =
        readout
          (tupleStateMultiset
            (abstractFeatureRelationGlobalStateRun labelH
              (rootEdgePairInitialColor H) messages aggregates updates
              initialStateH t))
          (edgeFeatureMultiset labelH) := by
  exact featuredGlobalEdgeEquivalent_implies_combinedReadout_eq
    G H labelG labelH (by decide) hequivalent
    initialStateG initialStateH hinitial messages aggregates updates readout

end ILGProof.Framework
