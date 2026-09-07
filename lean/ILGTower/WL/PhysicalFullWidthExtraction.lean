import ILGTower.Algebra.CoherentTerm
import ILGTower.Algebra.TupleBlockInflation
import ILGProof.PairRefinement.StablePairBridge
import ILGTower.Theorem.Statement

/-!
# Direct full-width extraction on physical carriers

The tuple compiler need not construct a coherent quotient or invoke a general
high-closure theorem.  A finite Hadamard expression in the physical equality
and adjacency cylinders selects one enumerating tuple's complete atomic type.
Stable pair equivalence preserves nonvanishing of this shared expression.
Any target witness consequently enumerates an isomorphic graph.

The compiler obligations stay explicit: a physical source representative of
the enumerating tuple, and shared coherent expressions with the advertised
coordinate entries on both carriers.  No full-width WL equivalence, quotient
color bijection, target surjectivity, or graph isomorphism is assumed.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGTower.PhysicalFullWidthExtraction

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.TupleBlockInflation

universe u v w z

local instance extractionPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-! ## One finite physical selector -/

/-- Finite Hadamard conjunction, with the all-ones matrix as empty product. -/
def hadamardTerms : List CoherentTerm → CoherentTerm
  | [] => .allOnes
  | t :: ts => .hadamard t (hadamardTerms ts)

theorem hadamardTerms_matrix_apply
    {A : Type*} [Fintype A] (adj : A → A → Prop)
    (ts : List CoherentTerm) (a b : A) :
    matrixEval adj (hadamardTerms ts) a b =
      (ts.map (fun t ↦ matrixEval adj t a b)).prod := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
      simp only [hadamardTerms, matrixEval, Matrix.hadamard_apply,
        List.map_cons, List.prod_cons, ih]

theorem hadamardTerms_ne_zero_iff
    {A : Type*} [Fintype A] (adj : A → A → Prop)
    (ts : List CoherentTerm) (a b : A) :
    matrixEval adj (hadamardTerms ts) a b ≠ 0 ↔
      ∀ t ∈ ts, matrixEval adj t a b ≠ 0 := by
  induction ts with
  | nil => simp [hadamardTerms, matrixEval, allOnesMatrix]
  | cons t ts ih =>
      simpa only [hadamardTerms, matrixEval, Matrix.hadamard_apply,
        mul_ne_zero_iff, List.forall_mem_cons] using
        and_congr_right (fun _ ↦ ih)

/-- Match a zero--one cylinder against the requested Boolean value. -/
def matchBit (p : Prop) (t : CoherentTerm) : CoherentTerm :=
  if p then t else .sub .allOnes t

theorem matchBit_matrix_apply
    {A : Type*} [Fintype A] (adj : A → A → Prop)
    (p q : Prop) (t : CoherentTerm) (a b : A)
    (ht : matrixEval adj t a b = if q then 1 else 0) :
    matrixEval adj (matchBit p t) a b = if (q ↔ p) then 1 else 0 := by
  classical
  by_cases hp : p <;> by_cases hq : q <;>
    simp [matchBit, matrixEval, ht, hp, hq, allOnesMatrix]

/-- The complete atomic-type selector for a prescribed source enumeration.
Every ordered coordinate pair is tested.  In particular the equality tests
with `i = j` force both target physical witnesses to represent the same tuple,
so no separately supplied same-tuple parabolic is necessary. -/
def atomicTypeTerm {n : Nat} {V : Type*}
    (G : SimpleGraph V) (enumeration : Fin n → V)
    (qEquality qAdjacency : Fin n → Fin n → CoherentTerm) : CoherentTerm :=
  hadamardTerms ((List.finRange n).flatMap fun i ↦
    (List.finRange n).map fun j ↦
      .hadamard (matchBit (i = j) (qEquality i j))
        (matchBit (G.Adj (enumeration i) (enumeration j))
          (qAdjacency i j)))

/-- Exact entry condition of the finite physical selector. -/
theorem atomicTypeTerm_ne_zero_iff
    {n : Nat} {V W A : Type*} [Fintype A]
    (G : SimpleGraph V) (H : SimpleGraph W)
    (enumeration : Fin n → V) (left right : Fin n → W)
    (adj : A → A → Prop)
    (qEquality qAdjacency : Fin n → Fin n → CoherentTerm)
    (a b : A)
    (hEquality : ∀ i j,
      matrixEval adj (qEquality i j) a b =
        if left i = right j then 1 else 0)
    (hAdjacency : ∀ i j,
      matrixEval adj (qAdjacency i j) a b =
        if H.Adj (left i) (right j) then 1 else 0) :
    matrixEval adj (atomicTypeTerm G enumeration qEquality qAdjacency) a b ≠ 0 ↔
      ∀ i j,
        (left i = right j ↔ i = j) ∧
        (H.Adj (left i) (right j) ↔
          G.Adj (enumeration i) (enumeration j)) := by
  classical
  rw [atomicTypeTerm, hadamardTerms_ne_zero_iff]
  constructor
  · intro h i j
    have hTerm := h _ (List.mem_flatMap.mpr
      ⟨i, List.mem_finRange i,
        List.mem_map.mpr ⟨j, List.mem_finRange j, rfl⟩⟩)
    change matrixEval adj (matchBit (i = j) (qEquality i j)) a b *
      matrixEval adj (matchBit (G.Adj (enumeration i) (enumeration j))
        (qAdjacency i j)) a b ≠ 0 at hTerm
    rw [matchBit_matrix_apply adj _ _ _ a b (hEquality i j)] at hTerm
    rw [matchBit_matrix_apply adj _ _ _ a b (hAdjacency i j)] at hTerm
    simpa [and_comm] using hTerm
  · intro h t ht
    obtain ⟨i, _hi, ht⟩ := List.mem_flatMap.mp ht
    obtain ⟨j, _hj, rfl⟩ := List.mem_map.mp ht
    change matrixEval adj (matchBit (i = j) (qEquality i j)) a b *
      matrixEval adj (matchBit (G.Adj (enumeration i) (enumeration j))
        (qAdjacency i j)) a b ≠ 0
    rw [matchBit_matrix_apply adj _ _ _ a b (hEquality i j),
      matchBit_matrix_apply adj _ _ _ a b (hAdjacency i j),
      if_pos (h i j).1, if_pos (h i j).2]
    norm_num

/-! ## Stable pair refinement preserves this concrete witness -/

/-- Shared coherent terms vanish simultaneously on pair-equivalent graphs.
This is derived from the checked stable-pair bridge, not assumed as a new
semantic notion of refinement. -/
theorem matrixEval_eq_zero_iff_of_pairEquivalent
    {A : Type w} {B : Type z} [Fintype A] [Fintype B]
    (X : SimpleGraph A) (Y : SimpleGraph B)
    (hPair : ExactGraphPairRefinementEquivalent X Y) (t : CoherentTerm) :
    matrixEval X.Adj t = 0 ↔ matrixEval Y.Adj t = 0 := by
  classical
  obtain ⟨e, bridge⟩ :=
    (exactGraphPairRefinementEquivalent_iff_basisAlgebraBridge X Y).mp hPair
  have hMap := CoherentTerm.BasisAlgebraBridge.map_eval bridge t
  let map := basisLinearEquiv
    (commonStablePartitionLeft (graphInitialColor X) (graphInitialColor Y))
    (commonStablePartitionRight (graphInitialColor X) (graphInitialColor Y)) e
  have hZero : map
      (eval (sourceEvaluationContext bridge) t) = 0 ↔
        eval (sourceEvaluationContext bridge) t = 0 :=
    map.map_eq_zero_iff
  change basisLinearEquiv _ _ e
    (eval (sourceEvaluationContext bridge) t) = 0 ↔ _ at hZero
  rw [hMap] at hZero
  have hLeft : eval (sourceEvaluationContext bridge) t = 0 ↔
      matrixEval X.Adj t = 0 := by
    rw [← eval_coe (sourceEvaluationContext bridge) t]
    exact Subtype.ext_iff
  have hRight : eval (targetEvaluationContext bridge) t = 0 ↔
      matrixEval Y.Adj t = 0 := by
    rw [← eval_coe (targetEvaluationContext bridge) t]
    exact Subtype.ext_iff
  exact hLeft.symm.trans (hZero.symm.trans hRight)

/-! ## Extraction without a coherent tuple quotient -/

/-- A physical source representative of an enumerating tuple and shared
coherent equality/adjacency cylinders suffice for graph isomorphism.

The target class map need not be surjective.  The proof produces its one
required enumerating class by transporting nonvanishing of an explicit finite
selector.  The source and target ambient carriers can be arbitrary finite
graphs, in particular the literal iterated-line graphs used by the compiler.
-/
theorem isomorphic_of_sharedPhysicalCylinderTerms
    {V : Type u} {W : Type v} [Fintype V] [Fintype W]
    {A : Type w} {B : Type z} [Fintype A] [Fintype B]
    (G : SimpleGraph V) (H : SimpleGraph W)
    (hcard : Fintype.card V = Fintype.card W)
    (X : SimpleGraph A) (Y : SimpleGraph B)
    (hPair : ExactGraphPairRefinementEquivalent X Y)
    (tupleClassG : A → Fin (Fintype.card V) → V)
    (tupleClassH : B → Fin (Fintype.card V) → W)
    (enumeration : Fin (Fintype.card V) ≃ V)
    (hRepresentative : ∃ a, tupleClassG a = enumeration)
    (qEquality qAdjacency :
      Fin (Fintype.card V) → Fin (Fintype.card V) → CoherentTerm)
    (hEqualityG : ∀ i j a b,
      matrixEval X.Adj (qEquality i j) a b =
        if tupleClassG a i = tupleClassG b j then 1 else 0)
    (hEqualityH : ∀ i j a b,
      matrixEval Y.Adj (qEquality i j) a b =
        if tupleClassH a i = tupleClassH b j then 1 else 0)
    (hAdjacencyG : ∀ i j a b,
      matrixEval X.Adj (qAdjacency i j) a b =
        if G.Adj (tupleClassG a i) (tupleClassG b j) then 1 else 0)
    (hAdjacencyH : ∀ i j a b,
      matrixEval Y.Adj (qAdjacency i j) a b =
        if H.Adj (tupleClassH a i) (tupleClassH b j) then 1 else 0) :
    Nonempty (G ≃g H) := by
  classical
  let t := atomicTypeTerm G enumeration qEquality qAdjacency
  obtain ⟨a, ha⟩ := hRepresentative
  have hSource : matrixEval X.Adj t a a ≠ 0 := by
    apply (atomicTypeTerm_ne_zero_iff G G enumeration
      (tupleClassG a) (tupleClassG a) X.Adj qEquality qAdjacency a a
      (fun i j ↦ hEqualityG i j a a) (fun i j ↦ hAdjacencyG i j a a)).mpr
    intro i j
    rw [ha]
    exact ⟨enumeration.injective.eq_iff, Iff.rfl⟩
  have hSourceMatrix : matrixEval X.Adj t ≠ 0 := by
    intro hz
    exact hSource (congrFun (congrFun hz a) a)
  have hTargetMatrix : matrixEval Y.Adj t ≠ 0 :=
    mt (matrixEval_eq_zero_iff_of_pairEquivalent X Y hPair t).mpr hSourceMatrix
  have hTargetEntry : ∃ b c, matrixEval Y.Adj t b c ≠ 0 := by
    by_contra h
    push Not at h
    apply hTargetMatrix
    ext b c
    exact h b c
  obtain ⟨b, c, hbc⟩ := hTargetEntry
  have hType := (atomicTypeTerm_ne_zero_iff G H enumeration
    (tupleClassH b) (tupleClassH c) Y.Adj qEquality qAdjacency b c
    (fun i j ↦ hEqualityH i j b c) (fun i j ↦ hAdjacencyH i j b c)).mp hbc
  have hSame : tupleClassH b = tupleClassH c := by
    funext i
    exact (hType i i).1.mpr rfl
  have hInjective : Function.Injective (tupleClassH b) := by
    intro i j hij
    apply (hType i j).1.mp
    rw [← congrFun hSame j]
    exact hij
  have hBijective : Function.Bijective (tupleClassH b) :=
    (Fintype.bijective_iff_injective_and_card (tupleClassH b)).mpr
      ⟨hInjective, by simpa using hcard⟩
  let enumerationH := Equiv.ofBijective (tupleClassH b) hBijective
  let vertexEquiv : V ≃ W := enumeration.symm.trans enumerationH
  refine ⟨{ toEquiv := vertexEquiv, map_rel_iff' := ?_ }⟩
  intro v v'
  have hAdj := (hType (enumeration.symm v) (enumeration.symm v')).2
  rw [← hSame] at hAdj
  simpa only [vertexEquiv, Equiv.trans_apply, enumerationH,
    Equiv.ofBijective_apply, Equiv.apply_symm_apply] using hAdj

/-- **Physical tuple-frame endpoint.** The selector is restricted by the
shared diagonal domain `Z_m = I ∘ E_m`.  Cylinder identities are required
only on the selected physical tuple domains, exactly as in the manuscript.
No claim about the unused part of either ambient line graph is needed.

Only one source enumerating tuple must be represented.  Nonzero transport
constructs an enumerating target tuple inside its actual selected domain.
Neither tuple class map is required to be surjective: partial products suffice.
In particular this endpoint needs neither a coherent quotient nor complete
tuple covers.
-/
theorem isomorphic_of_selectedPhysicalCylinderTerms
    {V : Type u} {W : Type v} [Fintype V] [Fintype W]
    {A : Type w} {B : Type z} [Fintype A] [Fintype B]
    (G : SimpleGraph V) (H : SimpleGraph W)
    (hcard : Fintype.card V = Fintype.card W)
    (X : SimpleGraph A) (Y : SimpleGraph B)
    (hPair : ExactGraphPairRefinementEquivalent X Y)
    (SelectedG : A → Prop) (SelectedH : B → Prop)
    (tupleClassG : {a // SelectedG a} → Fin (Fintype.card V) → V)
    (tupleClassH : {b // SelectedH b} → Fin (Fintype.card V) → W)
    (enumeration : Fin (Fintype.card V) ≃ V)
    (hRepresentative : ∃ a, tupleClassG a = enumeration)
    (qDomain : CoherentTerm)
    (qEquality qAdjacency :
      Fin (Fintype.card V) → Fin (Fintype.card V) → CoherentTerm)
    (hDomainG : ∀ a b, matrixEval X.Adj qDomain a b =
      if a = b ∧ SelectedG a then 1 else 0)
    (hDomainH : ∀ a b, matrixEval Y.Adj qDomain a b =
      if a = b ∧ SelectedH a then 1 else 0)
    (hEqualityG : ∀ i j (a b : {a // SelectedG a}),
      matrixEval X.Adj (qEquality i j) a.1 b.1 =
        if tupleClassG a i = tupleClassG b j then 1 else 0)
    (hEqualityH : ∀ i j (a b : {b // SelectedH b}),
      matrixEval Y.Adj (qEquality i j) a.1 b.1 =
        if tupleClassH a i = tupleClassH b j then 1 else 0)
    (hAdjacencyG : ∀ i j (a b : {a // SelectedG a}),
      matrixEval X.Adj (qAdjacency i j) a.1 b.1 =
        if G.Adj (tupleClassG a i) (tupleClassG b j) then 1 else 0)
    (hAdjacencyH : ∀ i j (a b : {b // SelectedH b}),
      matrixEval Y.Adj (qAdjacency i j) a.1 b.1 =
        if H.Adj (tupleClassH a i) (tupleClassH b j) then 1 else 0) :
    Nonempty (G ≃g H) := by
  classical
  let atomic := atomicTypeTerm G enumeration qEquality qAdjacency
  let t : CoherentTerm := .hadamard qDomain atomic
  obtain ⟨a, ha⟩ := hRepresentative
  have hSourceAtomic : matrixEval X.Adj atomic a.1 a.1 ≠ 0 := by
    apply (atomicTypeTerm_ne_zero_iff G G enumeration
      (tupleClassG a) (tupleClassG a) X.Adj qEquality qAdjacency a.1 a.1
      (fun i j ↦ hEqualityG i j a a) (fun i j ↦ hAdjacencyG i j a a)).mpr
    intro i j
    rw [ha]
    exact ⟨enumeration.injective.eq_iff, Iff.rfl⟩
  have hSource : matrixEval X.Adj t a.1 a.1 ≠ 0 := by
    change matrixEval X.Adj qDomain a.1 a.1 *
      matrixEval X.Adj atomic a.1 a.1 ≠ 0
    rw [hDomainG, if_pos ⟨rfl, a.2⟩, one_mul]
    exact hSourceAtomic
  have hSourceMatrix : matrixEval X.Adj t ≠ 0 := by
    intro hz
    exact hSource (congrFun (congrFun hz a.1) a.1)
  have hTargetMatrix : matrixEval Y.Adj t ≠ 0 :=
    mt (matrixEval_eq_zero_iff_of_pairEquivalent X Y hPair t).mpr hSourceMatrix
  have hTargetEntry : ∃ b c, matrixEval Y.Adj t b c ≠ 0 := by
    by_contra h
    push Not at h
    apply hTargetMatrix
    ext b c
    exact h b c
  obtain ⟨b, c, hbc⟩ := hTargetEntry
  change matrixEval Y.Adj qDomain b c * matrixEval Y.Adj atomic b c ≠ 0 at hbc
  obtain ⟨hDomain, hAtomic⟩ := mul_ne_zero_iff.mp hbc
  have hSelected : b = c ∧ SelectedH b := by
    rw [hDomainH] at hDomain
    simpa using hDomain
  obtain ⟨rfl, hb⟩ := hSelected
  let target : {b // SelectedH b} := ⟨b, hb⟩
  have hType := (atomicTypeTerm_ne_zero_iff G H enumeration
    (tupleClassH target) (tupleClassH target) Y.Adj qEquality qAdjacency b b
    (fun i j ↦ hEqualityH i j target target)
    (fun i j ↦ hAdjacencyH i j target target)).mp hAtomic
  have hInjective : Function.Injective (tupleClassH target) := by
    intro i j hij
    exact (hType i j).1.mp hij
  have hBijective : Function.Bijective (tupleClassH target) :=
    (Fintype.bijective_iff_injective_and_card (tupleClassH target)).mpr
      ⟨hInjective, by simpa using hcard⟩
  let enumerationH := Equiv.ofBijective (tupleClassH target) hBijective
  let vertexEquiv : V ≃ W := enumeration.symm.trans enumerationH
  refine ⟨{ toEquiv := vertexEquiv, map_rel_iff' := ?_ }⟩
  intro v v'
  have hAdj := (hType (enumeration.symm v) (enumeration.symm v')).2
  simpa only [vertexEquiv, Equiv.trans_apply, enumerationH,
    Equiv.ofBijective_apply, Equiv.apply_symm_apply] using hAdj

/-- Surjectivity of the source physical tuple cover supplies the only tuple
representative used by the preceding theorem. -/
theorem isomorphic_of_surjectivePhysicalCylinderTerms
    {V : Type u} {W : Type v} [Fintype V] [Fintype W]
    {A : Type w} {B : Type z} [Fintype A] [Fintype B]
    (G : SimpleGraph V) (H : SimpleGraph W)
    (hcard : Fintype.card V = Fintype.card W)
    (X : SimpleGraph A) (Y : SimpleGraph B)
    (hPair : ExactGraphPairRefinementEquivalent X Y)
    (tupleClassG : A → Fin (Fintype.card V) → V)
    (tupleClassH : B → Fin (Fintype.card V) → W)
    (hSurjective : Function.Surjective tupleClassG)
    (qEquality qAdjacency :
      Fin (Fintype.card V) → Fin (Fintype.card V) → CoherentTerm)
    (hEqualityG : ∀ i j a b,
      matrixEval X.Adj (qEquality i j) a b =
        if tupleClassG a i = tupleClassG b j then 1 else 0)
    (hEqualityH : ∀ i j a b,
      matrixEval Y.Adj (qEquality i j) a b =
        if tupleClassH a i = tupleClassH b j then 1 else 0)
    (hAdjacencyG : ∀ i j a b,
      matrixEval X.Adj (qAdjacency i j) a b =
        if G.Adj (tupleClassG a i) (tupleClassG b j) then 1 else 0)
    (hAdjacencyH : ∀ i j a b,
      matrixEval Y.Adj (qAdjacency i j) a b =
        if H.Adj (tupleClassH a i) (tupleClassH b j) then 1 else 0) :
    Nonempty (G ≃g H) := by
  classical
  exact isomorphic_of_sharedPhysicalCylinderTerms G H hcard X Y hPair
    tupleClassG tupleClassH (Fintype.equivFin V).symm
    (hSurjective (Fintype.equivFin V).symm) qEquality qAdjacency
    hEqualityG hEqualityH hAdjacencyG hAdjacencyH

end ILGTower.PhysicalFullWidthExtraction
