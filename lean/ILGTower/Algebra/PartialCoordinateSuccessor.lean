import ILGTower.Algebra.PartialCoordinateCopy
import ILGTower.Algebra.PhysicalEndpointFrame
import ILGTower.Algebra.CoherentPartialProduct
import ILGTower.Algebra.SelectedParentNormalization
import ILGTower.Algebra.IntrinsicNormalizerTerm

/-!
# A physical partial-coordinate successor

One actual endpoint frame extends a partial tuple frame by one coordinate.
Only selected endpoint pairs occur in the new tuple domain.  All coordinates
still point to the same lifted old root sort, and normalization inherits the
old coordinates using only the realized parent class.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.Algebra.PartialCoordinateSuccessor

open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentPartialProduct
open ILGTower.Algebra.PartialBlockNormalizedProduct
open ILGTower.Algebra.PartialCoordinateFrame
open ILGTower.Algebra.SelectedParentNormalization
open ILGTower.Algebra.IntrinsicNormalizerTerm

universe u v w

local instance successorPropDecidable (p : Prop) : Decidable p := Classical.propDecidable p
local instance successorVertexDecidableEq (G : FiniteSimpleGraph) :
    DecidableEq G.Vertex := Classical.decEq _
local instance successorAdjDecidable (G : FiniteSimpleGraph) :
    DecidableRel G.graph.Adj := Classical.decRel _

variable {root : FiniteSimpleGraph.{u}} {G : FiniteSimpleGraph.{v}}
variable {K : FiniteSimpleGraph.{w}} {m : Nat} {old : FrameTerms m}
variable {S : G.Vertex → G.Vertex → Prop} {ep : PhysicalEndpointFrame.Terms}
variable (F : Frame root G m old) (E : PhysicalEndpointFrame.Frame G K S ep)

/-- The old tuple and root sorts as predicates on the current graph. -/
def TupleDomain (x : G.Vertex) : Prop := (F.tupleLabel x).isSome = true
def RootDomain (x : G.Vertex) : Prop := (F.rootLabel x).isSome = true

def Compatible (S : G.Vertex → G.Vertex → Prop) : Prop :=
  ∀ x y, S x y → TupleDomain F x ∧ RootDomain F y

theorem input_domains_disjoint (x : G.Vertex) :
    ¬ (TupleDomain F x ∧ RootDomain F x) := by
  rintro ⟨ht, hx⟩
  cases hT : F.tupleLabel x with
  | none => simp [TupleDomain, hT] at ht
  | some t =>
    cases hX : F.rootLabel x with
    | none => simp [RootDomain, hX] at hx
    | some a => exact F.domains_disjoint x t a hT hX

theorem selected_typed (hCompatible : Compatible F S) (p : K.Vertex)
    (hp : E.selected p) : TupleDomain F (E.left p) ∧ RootDomain F (E.right p) :=
  hCompatible _ _ (E.typed p hp)

theorem selected_labels (hCompatible : Compatible F S) (p : K.Vertex)
    (hp : E.selected p) :
    ∃ t x, F.tupleLabel (E.left p) = some t ∧ F.rootLabel (E.right p) = some x := by
  have h := selected_typed F E hCompatible p hp
  cases ht : F.tupleLabel (E.left p) with
  | none => simp [TupleDomain, ht] at h
  | some t =>
    cases hx : F.rootLabel (E.right p) with
    | none => simp [RootDomain, hx] at h
    | some x => exact ⟨t, x, rfl, rfl⟩

/-- The actual selected successor tuple; unselected rows carry no tuple. -/
def tupleLabel (p : K.Vertex) : Option (Fin (m + 1) → root.Vertex) :=
  if E.selected p then (F.tupleLabel (E.left p)).bind fun t ↦
    (F.rootLabel (E.right p)).map (Fin.snoc t) else none

/-- Every old root representative is copied into its full anchor fibre. -/
def rootLabel (p : K.Vertex) : Option root.Vertex := F.rootLabel (E.anchor p)

theorem tupleLabel_apply_of_selected (p : K.Vertex) (hp : E.selected p)
    (t : Fin m → root.Vertex) (x : root.Vertex)
    (ht : F.tupleLabel (E.left p) = some t)
    (hx : F.rootLabel (E.right p) = some x) :
    tupleLabel F E p = some (Fin.snoc t x) := by
  simp [tupleLabel, hp, ht, hx]

theorem rootLabel_surjective (x : root.Vertex) : ∃ p, rootLabel F E p = some x := by
  obtain ⟨a, ha⟩ := F.root_surjective x
  obtain ⟨p, hp⟩ := E.anchor_surjective a
  exact ⟨p, by simp [rootLabel, hp, ha]⟩

theorem tupleInputEquivalence :
    inputEquivalence (TupleDomain F) F.tupleLabel =
      optionMatrix F.tupleLabel F.tupleLabel (fun t s ↦ if t = s then 1 else 0) := by
  ext x y
  cases hx : F.tupleLabel x <;> cases hy : F.tupleLabel y <;>
    simp [inputEquivalence, TupleDomain, optionMatrix, hx, hy]

theorem rootInputEquivalence :
    inputEquivalence (RootDomain F) F.rootLabel =
      optionMatrix F.rootLabel F.rootLabel (fun x y ↦ if x = y then 1 else 0) := by
  ext x y
  cases hx : F.rootLabel x <;> cases hy : F.rootLabel y <;>
    simp [inputEquivalence, RootDomain, optionMatrix, hx, hy]

/-- Exact global tuple equality after the partial product, without requiring
that any other tuples have representatives. -/
theorem partialProduct_tupleEquality (hCompatible : Compatible F S) :
    partialProduct (domainMatrix E.selected)
      (BiBlockQuotient.inflate id E.anchor (endpointRow E.selected E.left E.right))
      (normalizer E.anchor)
      (inflate E.anchor (inputEquivalence (TupleDomain F) F.tupleLabel))
      (inflate E.anchor (inputEquivalence (RootDomain F) F.rootLabel)) =
      optionMatrix (tupleLabel F E) (tupleLabel F E)
        (fun t s ↦ if t = s then 1 else 0) := by
  ext p q
  rw [partialProduct_apply E.selected E.left E.right E.anchor E.anchor_surjective
    (TupleDomain F) (RootDomain F) F.tupleLabel F.rootLabel
    (selected_typed F E hCompatible) (input_domains_disjoint F)]
  by_cases hp : E.selected p
  · by_cases hq : E.selected q
    · obtain ⟨t, x, ht, hx⟩ := selected_labels F E hCompatible p hp
      obtain ⟨s, y, hs, hy⟩ := selected_labels F E hCompatible q hq
      simp [tupleLabel, optionMatrix, hp, hq, ht, hx, hs, hy, Fin.snoc_inj]
    · simp [tupleLabel, optionMatrix, hq]
  · simp [tupleLabel, optionMatrix, hp]

/-- The fresh coordinate incidence is complete over every representative of
its old root class on the same common anchor. -/
theorem freshCoordinate_matrix (hCompatible : Compatible F S) :
    BiBlockQuotient.inflate id E.anchor (endpointRow E.selected E.left E.right) *
        normalizer E.anchor *
          inflate E.anchor (inputEquivalence (RootDomain F) F.rootLabel) =
      optionMatrix (tupleLabel F E) (rootLabel F E)
        (fun t x ↦ if t (Fin.last m) = x then 1 else 0) := by
  ext p z
  rw [anchoredRightIncidence_apply E.selected E.left E.right E.anchor E.anchor_surjective
    (TupleDomain F) (RootDomain F) F.rootLabel
    (selected_typed F E hCompatible) (input_domains_disjoint F)]
  by_cases hp : E.selected p
  · obtain ⟨t, x, ht, hx⟩ := selected_labels F E hCompatible p hp
    cases hz : F.rootLabel (E.anchor z) <;>
      simp [tupleLabel, rootLabel, RootDomain, optionMatrix, hp, ht, hx, hz]
  · simp [tupleLabel, optionMatrix, hp]

/-- A genuine anchor representative of the selected left endpoint. -/
def leftAnchor (p : K.Vertex) : K.Vertex :=
  Classical.choose (E.anchor_surjective (E.left p))

theorem anchor_leftAnchor (p : K.Vertex) : E.anchor (leftAnchor E p) = E.left p :=
  Classical.choose_spec (E.anchor_surjective (E.left p))

def anchoredTupleDomain (p : K.Vertex) : Prop := TupleDomain F (E.anchor p)
def anchoredTupleLabel (p : K.Vertex) := F.tupleLabel (E.anchor p)

/-- The concrete complete left-parent incidence is the supported incidence
needed for partial-class normalization. -/
theorem leftIncidence_eq_selectedParentIncidence (hCompatible : Compatible F S) :
    BiBlockQuotient.inflate id E.anchor (endpointRow E.selected E.left E.right) *
        normalizer E.anchor *
          inflate E.anchor (inputEquivalence (TupleDomain F) F.tupleLabel) =
      selectedParentIncidence (anchoredTupleDomain F E) E.selected
        (anchoredTupleLabel F E) (leftAnchor E) := by
  ext p z
  rw [anchoredLeftIncidence_apply E.selected E.left E.right E.anchor E.anchor_surjective
    (TupleDomain F) (RootDomain F) F.tupleLabel
    (selected_typed F E hCompatible) (input_domains_disjoint F)]
  simp only [selectedParentIncidence, anchoredTupleDomain, anchoredTupleLabel,
    anchor_leftAnchor]

/-- Every old coordinate is inherited through its actual selected tuple
class.  No global surjectivity of the tuple labels is needed. -/
theorem inheritedCoordinate_matrix (hCompatible : Compatible F S) (i : Fin m) :
    (BiBlockQuotient.inflate id E.anchor (endpointRow E.selected E.left E.right) *
        normalizer E.anchor *
          inflate E.anchor (inputEquivalence (TupleDomain F) F.tupleLabel)) *
      partialNormalizer (anchoredTupleDomain F E) (anchoredTupleLabel F E) *
      inflate E.anchor (CoherentTerm.matrixEval G.graph.Adj (old.coordinate i)) =
    optionMatrix (tupleLabel F E) (rootLabel F E)
      (fun t x ↦ if t i.castSucc = x then 1 else 0) := by
  rw [leftIncidence_eq_selectedParentIncidence F E hCompatible]
  rw [selectedParentIncidence_mul_normalizer_mul
    (anchoredTupleDomain F E) E.selected (anchoredTupleLabel F E) (leftAnchor E)
    (fun p hp ↦ by
      simpa only [anchoredTupleDomain, anchor_leftAnchor] using
        (selected_typed F E hCompatible p hp).1)]
  · ext p z
    simp only [Matrix.of_apply, inflate_apply, F.coordinate_spec i,
      anchor_leftAnchor]
    by_cases hp : E.selected p
    · obtain ⟨t, x, ht, hx⟩ := selected_labels F E hCompatible p hp
      cases hz : F.rootLabel (E.anchor z) <;>
        simp [tupleLabel, rootLabel, optionMatrix, hp, ht, hx, hz]
    · simp [tupleLabel, optionMatrix, hp]
  · intro a a' _ha _ha' hEq z
    simp only [inflate_apply, F.coordinate_spec i, optionMatrix]
    change F.tupleLabel (E.anchor a) = F.tupleLabel (E.anchor a') at hEq
    rw [hEq]

/-- The old tuple equality on the anchor is the exact supported parabolic
whose intrinsic reciprocal normalizer occurs in coordinate inheritance. -/
theorem anchoredTupleEquivalence_eq_partialEquivalence :
    inflate E.anchor (inputEquivalence (TupleDomain F) F.tupleLabel) =
      partialEquivalence (anchoredTupleDomain F E) (anchoredTupleLabel F E) := by
  rfl

/-- A single chosen old endpoint pair gives precisely the prescribed tuple
extension, using actual coverage of the physical endpoint frame. -/
theorem tupleLabel_represents_extension
    (t : Fin (m + 1) → root.Vertex) (a b : G.Vertex)
    (ha : F.tupleLabel a = some (Fin.init t))
    (hb : F.rootLabel b = some (t (Fin.last m))) (hS : S a b) :
    ∃ p, tupleLabel F E p = some t := by
  obtain ⟨p, hp, hLeft, hRight⟩ := E.covers a b hS
  refine ⟨p, ?_⟩
  simp [tupleLabel, hp, hLeft, hRight, ha, hb]

theorem inflate_matrix (t : CoherentTerm) :
    CoherentTerm.matrixEval K.graph.Adj (ep.inflate t) =
      inflate E.anchor (CoherentTerm.matrixEval G.graph.Adj t) := by
  ext p q
  exact E.inflate_spec t p q

theorem domain_matrix :
    CoherentTerm.matrixEval K.graph.Adj ep.domain = domainMatrix E.selected := by
  ext p q
  rw [E.domain_spec]
  by_cases hpq : p = q <;> simp [domainMatrix, hpq]

theorem row_matrix :
    CoherentTerm.matrixEval K.graph.Adj ep.row =
      BiBlockQuotient.inflate id E.anchor (endpointRow E.selected E.left E.right) := by
  ext p z
  rw [E.row_spec]
  simp only [BiBlockQuotient.inflate, endpointRow, id_eq, eq_comm]
  rfl

theorem anchorNormalizer_matrix :
    CoherentTerm.matrixEval K.graph.Adj (normalizerTerm (ep.inflate .identity)) =
      normalizer E.anchor := by
  apply normalizerTerm_fullMatrix
  rw [inflate_matrix E, CoherentTerm.matrixEval_identity_eq_one]

theorem tupleNormalizer_matrix :
    CoherentTerm.matrixEval K.graph.Adj (normalizerTerm (ep.inflate old.tupleEq)) =
      partialNormalizer (anchoredTupleDomain F E) (anchoredTupleLabel F E) := by
  apply normalizerTerm_partialMatrix
  rw [inflate_matrix E, F.tupleEq_spec, ← tupleInputEquivalence F]
  exact anchoredTupleEquivalence_eq_partialEquivalence F E

/-- All new terms depend only on the two shared input syntaxes. -/
def successorTerms (old : FrameTerms m) (ep : PhysicalEndpointFrame.Terms) :
    FrameTerms (m + 1) where
  tupleEq := productTerm ep.domain ep.row (normalizerTerm (ep.inflate .identity))
    (ep.inflate old.tupleEq) (ep.inflate old.rootEq)
  rootEq := ep.inflate old.rootEq
  rootAdj := ep.inflate old.rootAdj
  coordinate := Fin.snoc (fun i ↦ .mul (.mul
    (incidenceTerm ep.row (normalizerTerm (ep.inflate .identity)) (ep.inflate old.tupleEq))
    (normalizerTerm (ep.inflate old.tupleEq))) (ep.inflate (old.coordinate i)))
    (incidenceTerm ep.row (normalizerTerm (ep.inflate .identity)) (ep.inflate old.rootEq))

theorem successorCoordinate_spec (hCompatible : Compatible F S) (i : Fin (m + 1)) :
    CoherentTerm.matrixEval K.graph.Adj ((successorTerms old ep).coordinate i) =
      optionMatrix (tupleLabel F E) (rootLabel F E)
        (fun t x ↦ if t i = x then 1 else 0) := by
  refine Fin.lastCases ?_ (fun j ↦ ?_) i
  · simp only [successorTerms, Fin.snoc_last]
    rw [incidenceTerm_matrix, row_matrix E, anchorNormalizer_matrix E,
      inflate_matrix E, F.rootEq_spec, ← rootInputEquivalence F]
    exact freshCoordinate_matrix F E hCompatible
  · simp only [successorTerms, Fin.snoc_castSucc]
    change (CoherentTerm.matrixEval K.graph.Adj
      (incidenceTerm ep.row (normalizerTerm (ep.inflate .identity)) (ep.inflate old.tupleEq)) *
      CoherentTerm.matrixEval K.graph.Adj (normalizerTerm (ep.inflate old.tupleEq))) *
      CoherentTerm.matrixEval K.graph.Adj (ep.inflate (old.coordinate j)) = _
    rw [incidenceTerm_matrix, row_matrix E, anchorNormalizer_matrix E,
      tupleNormalizer_matrix F E, inflate_matrix E, inflate_matrix E,
      F.tupleEq_spec, ← tupleInputEquivalence F]
    exact inheritedCoordinate_matrix F E hCompatible j

/-- A physical endpoint frame produces the complete next preframe, including
ordinary global coherent terms and the actual common-root cover. -/
def successorPreFrame (hCompatible : Compatible F S) :
    PreFrame root K (m + 1) (successorTerms old ep) where
  tupleLabel := tupleLabel F E
  rootLabel := rootLabel F E
  root_surjective := rootLabel_surjective F E
  tupleEq_spec := by
    change CoherentTerm.matrixEval K.graph.Adj
      (productTerm ep.domain ep.row (normalizerTerm (ep.inflate .identity))
        (ep.inflate old.tupleEq) (ep.inflate old.rootEq)) = _
    rw [productTerm_matrix, domain_matrix E, row_matrix E, anchorNormalizer_matrix E,
      inflate_matrix E, inflate_matrix E, F.tupleEq_spec, F.rootEq_spec,
      ← tupleInputEquivalence F, ← rootInputEquivalence F]
    exact partialProduct_tupleEquality F E hCompatible
  rootEq_spec := by
    change CoherentTerm.matrixEval K.graph.Adj (ep.inflate old.rootEq) = _
    rw [inflate_matrix E, F.rootEq_spec]
    rfl
  rootAdj_spec := by
    change CoherentTerm.matrixEval K.graph.Adj (ep.inflate old.rootAdj) = _
    rw [inflate_matrix E, F.rootAdj_spec]
    rfl
  coordinate_spec := successorCoordinate_spec F E hCompatible

/-- The concrete preframe preserves the chosen tuple extension. -/
theorem successorPreFrame_represents_extension (hCompatible : Compatible F S)
    (t : Fin (m + 1) → root.Vertex) (a b : G.Vertex)
    (ha : F.tupleLabel a = some (Fin.init t))
    (hb : F.rootLabel b = some (t (Fin.last m))) (hS : S a b) :
    (successorPreFrame F E hCompatible).Represents t :=
  tupleLabel_represents_extension F E t a b ha hb hS

end ILGTower.Algebra.PartialCoordinateSuccessor
