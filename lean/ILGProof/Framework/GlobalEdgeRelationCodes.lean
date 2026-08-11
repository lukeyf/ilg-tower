import ILGProof.Framework.GlobalEdge

/-!
# Redundancy of explicit relation codes in global-edge replacement tokens

The paper's implementation appends the relation between a replacement edge
and every tuple coordinate to each simultaneous-replacement message.  For
tuple arity at least two, these codes are already recoverable from the tuple
colors: to recover the relation to coordinate `i`, inspect a replacement at
any different coordinate.  This file proves that observation without hashes
or informal color renaming.
-/

set_option autoImplicit false

namespace ILGProof.Framework

open ILGProof.PairRefinement

universe u v w z

/-- Relations from one replacement element to all coordinates of the old
tuple. -/
def replacementRelationCodes
    {r : Nat} {X : Type u} {Relation : Type w}
    (relation : X -> X -> Relation)
    (tuple : Tuple r X) (replacement : X) : Fin r -> Relation :=
  fun i => relation replacement (tuple i)

/-- A simultaneous-replacement token augmented with explicit relation codes. -/
def relationAugmentedReplacementToken
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (tuple : Tuple r X) (replacement : X) :
    (Fin r -> C) × (Fin r -> Relation) :=
  (simultaneousReplacementToken color tuple replacement,
    replacementRelationCodes relation tuple replacement)

/-- The multiset of relation-augmented simultaneous-replacement tokens. -/
def relationAugmentedReplacementMultiset
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    [Fintype X]
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (tuple : Tuple r X) :
    Multiset ((Fin r -> C) × (Fin r -> Relation)) :=
  (Finset.univ : Finset X).val.map fun replacement =>
    relationAugmentedReplacementToken color relation tuple replacement

/-- Recover all explicit relation codes from an ordinary replacement token.
For coordinate `i`, `other i` selects a different replaced coordinate, so
that the corresponding tuple color still contains the old coordinate `i`. -/
def relationCodesFromReplacementToken
    {r : Nat} {C : Type v} {Relation : Type w}
    (decode : C -> Fin r -> Fin r -> Relation)
    (other : Fin r -> Fin r) (token : Fin r -> C) : Fin r -> Relation :=
  fun i => decode (token (other i)) (other i) i

/-- If tuple colors decode their complete pairwise relation matrix, the
relation codes recovered from a replacement token are the literal appended
codes. -/
theorem relationCodesFromReplacementToken_eq
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (decode : C -> Fin r -> Fin r -> Relation)
    (hdecode : forall tuple i j,
      decode (color tuple) i j = relation (tuple i) (tuple j))
    (other : Fin r -> Fin r) (hother : forall i, other i ≠ i)
    (tuple : Tuple r X) (replacement : X) :
    relationCodesFromReplacementToken decode other
        (simultaneousReplacementToken color tuple replacement) =
      replacementRelationCodes relation tuple replacement := by
  funext i
  change decode (color (replaceCoordinate tuple (other i) replacement))
      (other i) i = relation replacement (tuple i)
  rw [hdecode, replaceCoordinate_same,
    replaceCoordinate_other tuple (Ne.symm (hother i)) replacement]

/-- Enrich a plain token by the relation codes decoded from it. -/
def enrichReplacementToken
    {r : Nat} {C : Type v} {Relation : Type w}
    (decode : C -> Fin r -> Fin r -> Relation)
    (other : Fin r -> Fin r) (token : Fin r -> C) :
    (Fin r -> C) × (Fin r -> Relation) :=
  (token, relationCodesFromReplacementToken decode other token)

/-- Token enrichment is injective because it retains the whole old token. -/
theorem enrichReplacementToken_injective
    {r : Nat} {C : Type v} {Relation : Type w}
    (decode : C -> Fin r -> Fin r -> Relation)
    (other : Fin r -> Fin r) :
    Function.Injective (enrichReplacementToken decode other) := by
  intro left right h
  exact congrArg Prod.fst h

/-- The explicitly augmented multiset is obtained by applying one fixed,
injective enrichment map to the ordinary replacement multiset. -/
theorem relationAugmentedReplacementMultiset_eq_map
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    [Fintype X]
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (decode : C -> Fin r -> Fin r -> Relation)
    (hdecode : forall tuple i j,
      decode (color tuple) i j = relation (tuple i) (tuple j))
    (other : Fin r -> Fin r) (hother : forall i, other i ≠ i)
    (tuple : Tuple r X) :
    relationAugmentedReplacementMultiset color relation tuple =
      (simultaneousReplacementMultiset color tuple).map
        (enrichReplacementToken decode other) := by
  unfold relationAugmentedReplacementMultiset
    simultaneousReplacementMultiset
  rw [Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro replacement hreplacement
    apply Prod.ext
    · rfl
    · exact (relationCodesFromReplacementToken_eq color relation decode
        hdecode other hother tuple replacement).symm

/-- Appending the decoded relation codes neither splits nor merges any
replacement-multiset equality class. -/
theorem relationAugmentedReplacementMultiset_eq_iff
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    [Fintype X]
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (decode : C -> Fin r -> Fin r -> Relation)
    (hdecode : forall tuple i j,
      decode (color tuple) i j = relation (tuple i) (tuple j))
    (other : Fin r -> Fin r) (hother : forall i, other i ≠ i)
    (left right : Tuple r X) :
    relationAugmentedReplacementMultiset color relation left =
        relationAugmentedReplacementMultiset color relation right <->
      simultaneousReplacementMultiset color left =
        simultaneousReplacementMultiset color right := by
  rw [relationAugmentedReplacementMultiset_eq_map color relation decode
      hdecode other hother left,
    relationAugmentedReplacementMultiset_eq_map color relation decode
      hdecode other hother right]
  constructor
  · intro h
    exact (Multiset.map_injective
      (enrichReplacementToken_injective decode other)) h
  · intro h
    rw [h]

/-- One exact update with explicit relation codes. -/
def relationAugmentedExactFolkloreRefinement
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    [Fintype X]
    (color : Tuple r X -> C) (relation : X -> X -> Relation) :
    Tuple r X -> C × Multiset ((Fin r -> C) × (Fin r -> Relation)) :=
  fun tuple =>
    (color tuple, relationAugmentedReplacementMultiset color relation tuple)

/-- Under the atomic-relation decoder hypothesis, the augmented update and
ordinary exact folklore update induce exactly the same tuple partition. -/
theorem relationAugmentedExactFolkloreRefinement_eq_iff
    {r : Nat} {X : Type u} {C : Type v} {Relation : Type w}
    [Fintype X]
    (color : Tuple r X -> C) (relation : X -> X -> Relation)
    (decode : C -> Fin r -> Fin r -> Relation)
    (hdecode : forall tuple i j,
      decode (color tuple) i j = relation (tuple i) (tuple j))
    (other : Fin r -> Fin r) (hother : forall i, other i ≠ i)
    (left right : Tuple r X) :
    relationAugmentedExactFolkloreRefinement color relation left =
        relationAugmentedExactFolkloreRefinement color relation right <->
      exactFolkloreRefinement color left =
        exactFolkloreRefinement color right := by
  rw [exactFolkloreRefinement_eq_iff]
  unfold relationAugmentedExactFolkloreRefinement
  rw [Prod.mk.injEq,
    relationAugmentedReplacementMultiset_eq_iff color relation decode
      hdecode other hother left right]

/-! ## Feature labels together with relation codes -/

/-- A replacement token carrying both the replacement element's feature and
its relations to all old tuple coordinates. -/
def featureRelationAugmentedReplacementToken
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z}
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation)
    (tuple : Tuple r X) (replacement : X) :
    (Fin r -> C) × (Label × (Fin r -> Relation)) :=
  (simultaneousReplacementToken color tuple replacement,
    (label replacement, replacementRelationCodes relation tuple replacement))

/-- The exact multiset of feature-and-relation-augmented tokens. -/
def featureRelationAugmentedReplacementMultiset
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z} [Fintype X]
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation) (tuple : Tuple r X) :
    Multiset ((Fin r -> C) × (Label × (Fin r -> Relation))) :=
  (Finset.univ : Finset X).val.map fun replacement =>
    featureRelationAugmentedReplacementToken color label relation tuple
      replacement

/-- Decode an element feature from any token coordinate at which that
element was inserted. -/
def replacementLabelFromToken
    {r : Nat} {C : Type v} {Label : Type w}
    (decodeLabel : C -> Fin r -> Label) (chosen : Fin r)
    (token : Fin r -> C) : Label :=
  decodeLabel (token chosen) chosen

/-- A tuple-color feature decoder recovers the literal replacement label. -/
theorem replacementLabelFromToken_eq
    {r : Nat} {X : Type u} {C : Type v} {Label : Type w}
    (color : Tuple r X -> C) (label : X -> Label)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabel : forall tuple i,
      decodeLabel (color tuple) i = label (tuple i))
    (chosen : Fin r) (tuple : Tuple r X) (replacement : X) :
    replacementLabelFromToken decodeLabel chosen
        (simultaneousReplacementToken color tuple replacement) =
      label replacement := by
  change decodeLabel (color (replaceCoordinate tuple chosen replacement))
      chosen = label replacement
  rw [hdecodeLabel, replaceCoordinate_same]

/-- Enrich a plain replacement token by all feature and relation information
decoded from that token. -/
def enrichReplacementTokenWithFeatureRelation
    {r : Nat} {C : Type v} {Label : Type w} {Relation : Type z}
    (decodeLabel : C -> Fin r -> Label)
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (chosen : Fin r) (other : Fin r -> Fin r) (token : Fin r -> C) :
    (Fin r -> C) × (Label × (Fin r -> Relation)) :=
  (token, (replacementLabelFromToken decodeLabel chosen token,
    relationCodesFromReplacementToken decodeRelation other token))

/-- Full token enrichment is injective because its first component is the
unchanged plain token. -/
theorem enrichReplacementTokenWithFeatureRelation_injective
    {r : Nat} {C : Type v} {Label : Type w} {Relation : Type z}
    (decodeLabel : C -> Fin r -> Label)
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (chosen : Fin r) (other : Fin r -> Fin r) :
    Function.Injective
      (enrichReplacementTokenWithFeatureRelation
        decodeLabel decodeRelation chosen other) := by
  intro left right h
  exact congrArg Prod.fst h

/-- When the current tuple colors decode their initial coordinate features
and pair relations, the fully augmented token multiset is an injective map of
the ordinary replacement multiset. -/
theorem featureRelationAugmentedReplacementMultiset_eq_map
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z} [Fintype X]
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabel : forall tuple i,
      decodeLabel (color tuple) i = label (tuple i))
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (hdecodeRelation : forall tuple i j,
      decodeRelation (color tuple) i j = relation (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i) (tuple : Tuple r X) :
    featureRelationAugmentedReplacementMultiset
        color label relation tuple =
      (simultaneousReplacementMultiset color tuple).map
        (enrichReplacementTokenWithFeatureRelation
          decodeLabel decodeRelation chosen other) := by
  unfold featureRelationAugmentedReplacementMultiset
    simultaneousReplacementMultiset
  rw [Multiset.map_map]
  apply Multiset.map_congr
  · rfl
  · intro replacement hreplacement
    apply Prod.ext
    · rfl
    · apply Prod.ext
      · exact (replacementLabelFromToken_eq color label decodeLabel
          hdecodeLabel chosen tuple replacement).symm
      · exact (relationCodesFromReplacementToken_eq color relation
          decodeRelation hdecodeRelation other hother tuple replacement).symm

/-- Appending both replacement features and relation codes preserves and
reflects equality of exact replacement multisets. -/
theorem featureRelationAugmentedReplacementMultiset_eq_iff
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z} [Fintype X]
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabel : forall tuple i,
      decodeLabel (color tuple) i = label (tuple i))
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (hdecodeRelation : forall tuple i j,
      decodeRelation (color tuple) i j = relation (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i) (left right : Tuple r X) :
    featureRelationAugmentedReplacementMultiset
          color label relation left =
        featureRelationAugmentedReplacementMultiset
          color label relation right <->
      simultaneousReplacementMultiset color left =
        simultaneousReplacementMultiset color right := by
  rw [featureRelationAugmentedReplacementMultiset_eq_map color label relation
      decodeLabel hdecodeLabel decodeRelation hdecodeRelation chosen other
      hother left,
    featureRelationAugmentedReplacementMultiset_eq_map color label relation
      decodeLabel hdecodeLabel decodeRelation hdecodeRelation chosen other
      hother right]
  constructor
  · intro h
    exact (Multiset.map_injective
      (enrichReplacementTokenWithFeatureRelation_injective
        decodeLabel decodeRelation chosen other)) h
  · intro h
    rw [h]

/-- Cross-domain form of the same fact.  When both colorings use the same
feature and relation decoders, their fully augmented replacement multisets
agree exactly when their plain replacement multisets agree. -/
theorem featureRelationAugmentedReplacementMultiset_cross_eq_iff
    {r : Nat} {X : Type u} {Y : Type v} {C : Type*}
    {Label : Type w} {Relation : Type z} [Fintype X] [Fintype Y]
    (colorX : Tuple r X -> C) (labelX : X -> Label)
    (relationX : X -> X -> Relation)
    (colorY : Tuple r Y -> C) (labelY : Y -> Label)
    (relationY : Y -> Y -> Relation)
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
    (left : Tuple r X) (right : Tuple r Y) :
    featureRelationAugmentedReplacementMultiset
          colorX labelX relationX left =
        featureRelationAugmentedReplacementMultiset
          colorY labelY relationY right <->
      simultaneousReplacementMultiset colorX left =
        simultaneousReplacementMultiset colorY right := by
  rw [featureRelationAugmentedReplacementMultiset_eq_map
      colorX labelX relationX decodeLabel hdecodeLabelX decodeRelation
      hdecodeRelationX chosen other hother left,
    featureRelationAugmentedReplacementMultiset_eq_map
      colorY labelY relationY decodeLabel hdecodeLabelY decodeRelation
      hdecodeRelationY chosen other hother right]
  constructor
  · intro h
    exact (Multiset.map_injective
      (enrichReplacementTokenWithFeatureRelation_injective
        decodeLabel decodeRelation chosen other)) h
  · intro h
    rw [h]

/-- One exact folklore update with both explicit replacement features and
relations. -/
def featureRelationAugmentedExactFolkloreRefinement
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z} [Fintype X]
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation) :
    Tuple r X ->
      C × Multiset ((Fin r -> C) × (Label × (Fin r -> Relation))) :=
  fun tuple =>
    (color tuple,
      featureRelationAugmentedReplacementMultiset
        color label relation tuple)

/-- The feature-and-relation-augmented update induces exactly the ordinary
folklore-refinement partition whenever current colors decode the retained
initial data. -/
theorem featureRelationAugmentedExactFolkloreRefinement_eq_iff
    {r : Nat} {X : Type u} {C : Type v}
    {Label : Type w} {Relation : Type z} [Fintype X]
    (color : Tuple r X -> C) (label : X -> Label)
    (relation : X -> X -> Relation)
    (decodeLabel : C -> Fin r -> Label)
    (hdecodeLabel : forall tuple i,
      decodeLabel (color tuple) i = label (tuple i))
    (decodeRelation : C -> Fin r -> Fin r -> Relation)
    (hdecodeRelation : forall tuple i j,
      decodeRelation (color tuple) i j = relation (tuple i) (tuple j))
    (chosen : Fin r) (other : Fin r -> Fin r)
    (hother : forall i, other i ≠ i) (left right : Tuple r X) :
    featureRelationAugmentedExactFolkloreRefinement
          color label relation left =
        featureRelationAugmentedExactFolkloreRefinement
          color label relation right <->
      exactFolkloreRefinement color left =
        exactFolkloreRefinement color right := by
  rw [exactFolkloreRefinement_eq_iff]
  unfold featureRelationAugmentedExactFolkloreRefinement
  rw [Prod.mk.injEq,
    featureRelationAugmentedReplacementMultiset_eq_iff color label relation
      decodeLabel hdecodeLabel decodeRelation hdecodeRelation chosen other
      hother left right]

/-! ## Canonical distinct coordinates at arbitrary arity -/

/-- The zeroth coordinate of a tuple whose arity is at least two. -/
def firstTupleCoordinate {r : Nat} (hr : 2 <= r) : Fin r :=
  ⟨0, lt_of_lt_of_le (by decide) hr⟩

/-- The first coordinate of a tuple whose arity is at least two. -/
def secondTupleCoordinate {r : Nat} (hr : 2 <= r) : Fin r :=
  ⟨1, lt_of_lt_of_le (by decide) hr⟩

/-- Select a coordinate different from `i`.  At every arity at least two,
coordinates zero and one provide a canonical witness: use one at `i = 0`
and zero everywhere else. -/
def otherTupleCoordinate {r : Nat} (hr : 2 <= r) (i : Fin r) : Fin r :=
  if i = firstTupleCoordinate hr then
    secondTupleCoordinate hr
  else
    firstTupleCoordinate hr

/-- `otherTupleCoordinate` is always genuinely different from its input. -/
theorem otherTupleCoordinate_ne {r : Nat} (hr : 2 <= r) (i : Fin r) :
    otherTupleCoordinate hr i ≠ i := by
  by_cases hi : i = firstTupleCoordinate hr
  · subst i
    simp [otherTupleCoordinate, firstTupleCoordinate, secondTupleCoordinate]
  · simp [otherTupleCoordinate, hi, Ne.symm hi]

/-! ## Relation decoding for arbitrary global-edge tuple arity -/

/-- The other coordinate of an ordered pair. -/
def otherPairCoordinate (i : Fin 2) : Fin 2 :=
  if i = 0 then 1 else 0

/-- The other coordinate is always distinct. -/
theorem otherPairCoordinate_ne (i : Fin 2) : otherPairCoordinate i ≠ i := by
  fin_cases i <;> decide

/-- Project an iterated folklore color back to its initial color. -/
def initialFolkloreColor
    {r : Nat} {C : Type v} :
    (t : Nat) -> IteratedExactFolkloreColor r C t -> C
  | 0 => id
  | t + 1 => fun color => initialFolkloreColor t color.1

/-- Exact folklore refinement retains the literal initial color at every
round. -/
theorem initialFolkloreColor_iteratedExactFolkloreRefinement
    {r : Nat} {X : Type u} {C : Type v} [Fintype X]
    (initial : Tuple r X -> C) (t : Nat) (tuple : Tuple r X) :
    initialFolkloreColor t
        (iteratedExactFolkloreRefinement initial t tuple) =
      initial tuple := by
  induction t with
  | zero => rfl
  | succ t ih => exact ih

/-- Decode the root-edge relation matrix retained in a current global-edge
tuple color of arbitrary arity. -/
def globalEdgeRelationDecoder
    {r : Nat} (t : Nat)
    (color : IteratedExactFolkloreColor r (GraphTupleAtomicColor r) t) :
    Fin r -> Fin r -> GraphInitialColor :=
  initialFolkloreColor t color

/-- The generic decoder returns the literal relation of the selected root
edges. -/
theorem globalEdgeRelationDecoder_apply
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple r G.edgeSet) (i j : Fin r) :
    globalEdgeRelationDecoder t (globalEdgeILGColor G t tuple) i j =
      rootEdgePairInitialColor G (tuple i) (tuple j) := by
  unfold globalEdgeRelationDecoder globalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- For every tuple arity at least two, appending all explicit line-graph
relation codes is partition-equivalent to the ordinary folklore update. -/
theorem globalEdge_relationAugmentedUpdate_eq_iff
    {r : Nat} {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (hr : 2 <= r) (t : Nat) (left right : Tuple r G.edgeSet) :
    relationAugmentedExactFolkloreRefinement
          (globalEdgeILGColor G t) (rootEdgePairInitialColor G) left =
        relationAugmentedExactFolkloreRefinement
          (globalEdgeILGColor G t) (rootEdgePairInitialColor G) right <->
      exactFolkloreRefinement (globalEdgeILGColor G t) left =
        exactFolkloreRefinement (globalEdgeILGColor G t) right := by
  exact relationAugmentedExactFolkloreRefinement_eq_iff
    (globalEdgeILGColor G t) (rootEdgePairInitialColor G)
    (globalEdgeRelationDecoder t)
    (globalEdgeRelationDecoder_apply G t)
    (otherTupleCoordinate hr) (otherTupleCoordinate_ne hr) left right

/-! ## The pair-state specialization used for global-edge ILG-3 -/

/-- Decode the root-edge relation matrix retained in a current global-edge
pair color. -/
def globalEdgePairRelationDecoder
    (t : Nat)
    (color : IteratedExactFolkloreColor 2 (GraphTupleAtomicColor 2) t) :
    Fin 2 -> Fin 2 -> GraphInitialColor :=
  initialFolkloreColor t color

/-- The decoder returns the literal pair relation of the selected root
edges. -/
theorem globalEdgePairRelationDecoder_apply
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (tuple : Tuple 2 G.edgeSet) (i j : Fin 2) :
    globalEdgePairRelationDecoder t (globalEdgeILGColor G t tuple) i j =
      rootEdgePairInitialColor G (tuple i) (tuple j) := by
  unfold globalEdgePairRelationDecoder globalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- In the paper's pair-state (`k = 3`) case, explicitly appending both
line-graph relation codes to every replacement token is partition-equivalent
to the ordinary exact pair/FWL update at every round. -/
theorem globalEdgePair_relationAugmentedUpdate_eq_iff
    {X : Type u} (G : SimpleGraph X) [Fintype G.edgeSet]
    (t : Nat) (left right : Tuple 2 G.edgeSet) :
    relationAugmentedExactFolkloreRefinement
          (globalEdgeILGColor G t) (rootEdgePairInitialColor G) left =
        relationAugmentedExactFolkloreRefinement
          (globalEdgeILGColor G t) (rootEdgePairInitialColor G) right <->
      exactFolkloreRefinement (globalEdgeILGColor G t) left =
        exactFolkloreRefinement (globalEdgeILGColor G t) right := by
  exact globalEdge_relationAugmentedUpdate_eq_iff
    G (by decide) t left right

/-! ## Feature-labeled arbitrary-arity specialization -/

/-- Initial pair colors containing both ordered edge features and the full
line-graph atomic relation matrix. -/
abbrev FeaturedGraphTupleAtomicColor (r : Nat) (Label : Type w) :=
  (Fin r -> Label) × GraphTupleAtomicColor r

/-- Literal feature-labeled atomic colors for tuples of root edges. -/
noncomputable def featuredDirectILGAtomicColor
    {r : Nat} {X : Type u} {Label : Type w}
    (G : SimpleGraph X) (label : G.edgeSet -> Label)
    (tuple : Tuple r G.edgeSet) : FeaturedGraphTupleAtomicColor r Label :=
  (fun i => label (tuple i), directILGAtomicColor G tuple)

/-- Exact feature-labeled global-edge colors on root-edge tuples. -/
noncomputable def featuredGlobalEdgeILGColor
    {r : Nat} {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat) (tuple : Tuple r G.edgeSet) :
    IteratedExactFolkloreColor r (FeaturedGraphTupleAtomicColor r Label) t :=
  iteratedExactFolkloreRefinement
    (featuredDirectILGAtomicColor G label) t tuple

/-- Decode all retained coordinate features from a current feature-labeled
global-edge color of arbitrary tuple arity. -/
def featuredGlobalEdgeLabelDecoder
    {r : Nat} {Label : Type w} (t : Nat)
    (color : IteratedExactFolkloreColor r
      (FeaturedGraphTupleAtomicColor r Label) t) : Fin r -> Label :=
  (initialFolkloreColor t color).1

/-- Decode the retained line-graph relation between arbitrary tuple
coordinates. -/
def featuredGlobalEdgeRelationDecoder
    {r : Nat} {Label : Type w} (t : Nat)
    (color : IteratedExactFolkloreColor r
      (FeaturedGraphTupleAtomicColor r Label) t) :
    Fin r -> Fin r -> GraphInitialColor :=
  (initialFolkloreColor t color).2

/-- Current feature-labeled exact colors retain every coordinate feature at
every tuple arity. -/
theorem featuredGlobalEdgeLabelDecoder_apply
    {r : Nat} {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (tuple : Tuple r G.edgeSet) (i : Fin r) :
    featuredGlobalEdgeLabelDecoder t
        (featuredGlobalEdgeILGColor G label t tuple) i =
      label (tuple i) := by
  unfold featuredGlobalEdgeLabelDecoder featuredGlobalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- Current feature-labeled exact colors retain every coordinate-pair
relation at every tuple arity. -/
theorem featuredGlobalEdgeRelationDecoder_apply
    {r : Nat} {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (tuple : Tuple r G.edgeSet) (i j : Fin r) :
    featuredGlobalEdgeRelationDecoder t
        (featuredGlobalEdgeILGColor G label t tuple) i j =
      rootEdgePairInitialColor G (tuple i) (tuple j) := by
  unfold featuredGlobalEdgeRelationDecoder featuredGlobalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- At every tuple arity at least two, adding the replacement feature and
all explicit line-relation codes is partition-equivalent to the ordinary
feature-labeled folklore update. -/
theorem featuredGlobalEdge_augmentedUpdate_eq_iff
    {r : Nat} {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (hr : 2 <= r) (t : Nat)
    (left right : Tuple r G.edgeSet) :
    featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) left =
        featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) right <->
      exactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) left =
        exactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) right := by
  exact featureRelationAugmentedExactFolkloreRefinement_eq_iff
    (featuredGlobalEdgeILGColor G label t) label
    (rootEdgePairInitialColor G)
    (featuredGlobalEdgeLabelDecoder t)
    (featuredGlobalEdgeLabelDecoder_apply G label t)
    (featuredGlobalEdgeRelationDecoder t)
    (featuredGlobalEdgeRelationDecoder_apply G label t)
    (firstTupleCoordinate hr) (otherTupleCoordinate hr)
    (otherTupleCoordinate_ne hr) left right

/-! ## Feature-labeled pair-state compatibility wrappers -/

/-- Decode the retained feature at one coordinate of a current pair color. -/
def featuredGlobalEdgePairLabelDecoder
    {Label : Type w} (t : Nat)
    (color : IteratedExactFolkloreColor 2
      (FeaturedGraphTupleAtomicColor 2 Label) t) : Fin 2 -> Label :=
  (initialFolkloreColor t color).1

/-- Decode the retained line-graph relation between two coordinates. -/
def featuredGlobalEdgePairRelationDecoder
    {Label : Type w} (t : Nat)
    (color : IteratedExactFolkloreColor 2
      (FeaturedGraphTupleAtomicColor 2 Label) t) :
    Fin 2 -> Fin 2 -> GraphInitialColor :=
  (initialFolkloreColor t color).2

/-- Current feature-labeled exact colors retain every coordinate feature. -/
theorem featuredGlobalEdgePairLabelDecoder_apply
    {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (tuple : Tuple 2 G.edgeSet) (i : Fin 2) :
    featuredGlobalEdgePairLabelDecoder t
        (featuredGlobalEdgeILGColor G label t tuple) i =
      label (tuple i) := by
  unfold featuredGlobalEdgePairLabelDecoder featuredGlobalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- Current feature-labeled exact colors retain every pair relation. -/
theorem featuredGlobalEdgePairRelationDecoder_apply
    {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (tuple : Tuple 2 G.edgeSet) (i j : Fin 2) :
    featuredGlobalEdgePairRelationDecoder t
        (featuredGlobalEdgeILGColor G label t tuple) i j =
      rootEdgePairInitialColor G (tuple i) (tuple j) := by
  unfold featuredGlobalEdgePairRelationDecoder featuredGlobalEdgeILGColor
  rw [initialFolkloreColor_iteratedExactFolkloreRefinement]
  rfl

/-- For feature-labeled pair states, adding the replacement feature `q_g`
and both explicit line-relation codes to every message is exactly
partition-equivalent to the ordinary feature-labeled pair/FWL update. -/
theorem featuredGlobalEdgePair_augmentedUpdate_eq_iff
    {X : Type u} {Label : Type w}
    (G : SimpleGraph X) [Fintype G.edgeSet]
    (label : G.edgeSet -> Label) (t : Nat)
    (left right : Tuple 2 G.edgeSet) :
    featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) left =
        featureRelationAugmentedExactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) label
          (rootEdgePairInitialColor G) right <->
      exactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) left =
        exactFolkloreRefinement
          (featuredGlobalEdgeILGColor G label t) right := by
  exact featuredGlobalEdge_augmentedUpdate_eq_iff
    G label (by decide) t left right

end ILGProof.Framework
