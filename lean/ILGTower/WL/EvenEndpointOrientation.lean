import ILGTower.Algebra.BiBlockNormalizedProduct
import ILGTower.Algebra.RootTermInflation
import ILGTower.WL.EvenEndpointQuotient

/-!
# Coherent orientation scores for even endpoint classes

The completed even endpoint quotient is intrinsically unordered.  The paper's
typed compiler orients a raw endpoint carrier by testing an oriented root-side
cross relation between its two endpoint blocks.  This file formalizes that
test at one fixed even depth.

The square coherent term below inserts both intrinsic root-fibre normalizers.
Its exact matrix is the diagonal of a literal quotient-level rectangular
Gram.  Consequently every basis-algebra bridge transports the orientation
score by syntax.  The semantic theorem evaluates the score on a saturated
history as the sum of the four ordered root-relation entries on its two
endpoints; no orientation is chosen by the endpoint quotient itself.

At depth zero the two geodesic endpoints coincide, so the disjoint typed-domain
hypotheses of the final selector theorem are inconsistent.  The theorem is
therefore a positive-depth carrier-selection tool, not a depth-zero base case.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointOrientation

open ILGProof.PairRefinement.StablePairPartition
open ILGProof.PairRefinement
open ILGTower.Algebra
open ILGTower.Algebra.BiBlockNormalizedProduct
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.RootTermInflation
open ILGTower.EvenEndpointIncidence
open ILGTower.EvenEndpointQuotient
open ILGTower.EvenHistoryWindows
open ILGTower.NestedCenterBlocks

universe u

local instance evenOrientationVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance evenOrientationAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- The coherent diagonal score used to orient an unordered endpoint carrier
with a root-side relation represented by `rootTerm`. -/
def endpointOrientationScoreTerm (m : Nat)
    (rootTerm : CoherentTerm) : CoherentTerm :=
  .hadamard .identity
    (.mul
      (.mul
        (.mul
          (.mul (endpointIncidenceTerm m) (rootNormalizerTerm m))
          (rootInflateTerm m rootTerm))
        (rootNormalizerTerm m))
      (.transpose (endpointIncidenceTerm m)))

/-- The zero--one carrier selector obtained by retaining score-one diagonal
entries.  It selects a carrier; it does not order the carrier's endpoints. -/
def endpointOrientationSelectorTerm (m : Nat)
    (rootTerm : CoherentTerm) : CoherentTerm :=
  CoherentTerm.valueSelector 1
    (endpointOrientationScoreTerm m rootTerm)

/-- Literal quotient-level Gram underlying the coherent orientation score. -/
noncomputable def endpointOrientationQuotientGram
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    Matrix (EndpointClass G m P) (EndpointClass G m P) ℝ :=
  endpointRootIncidence G m P *
    CoherentTerm.matrixEval G.graph.Adj rootTerm *
      (endpointRootIncidence G m P).transpose

/-- Exact normalized quotient semantics of the square coherent score. -/
theorem endpointOrientationScoreTerm_matrix
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointOrientationScoreTerm m rootTerm) =
      (1 : Matrix (EvenVertex G m) (EvenVertex G m) ℝ).hadamard
        (ILGTower.Algebra.BlockQuotient.inflate
          (endpointClassOf G m P)
          (endpointOrientationQuotientGram G m P rootTerm)) := by
  unfold endpointOrientationScoreTerm
  simp only [CoherentTerm.matrixEval]
  rw [show predicateMatrix
      (fun x y : EvenVertex G m ↦ x = y) =
        (1 : Matrix (EvenVertex G m) (EvenVertex G m) ℝ) from
    CoherentTerm.matrixEval_identity_eq_one
      (adjX := (evenGraph G m).Adj)]
  rw [rootNormalizerTerm_matrix G m P.minDegree]
  rw [rootInflateTerm_matrix G m P.minDegree]
  change (1 : Matrix (EvenVertex G m) (EvenVertex G m) ℝ).hadamard
      (endpointIncidenceMatrix G m * rootNormalizer G m *
          rootInflate G m (CoherentTerm.matrixEval G.graph.Adj rootTerm) *
        rootNormalizer G m * (endpointIncidenceMatrix G m).transpose) = _
  rw [← inflate_endpointRootIncidence G m P]
  unfold rootNormalizer rootInflate
  rw [inflate_sandwich_normalized
    (endpointClassOf G m P) (rootCenter G m)
    P.rootSurjectiveOfFive
    (endpointRootIncidence G m P)
    (CoherentTerm.matrixEval G.graph.Adj rootTerm)]
  rfl

/-- The coherent score vanishes off the literal ambient diagonal and on the
diagonal is exactly the quotient Gram score of the endpoint class. -/
theorem endpointOrientationScoreTerm_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (h k : EvenVertex G m) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointOrientationScoreTerm m rootTerm) h k =
      if h = k then
        endpointOrientationQuotientGram G m P rootTerm
          (endpointClassOf G m P h) (endpointClassOf G m P h)
      else 0 := by
  rw [endpointOrientationScoreTerm_matrix G m P rootTerm]
  by_cases hhk : h = k
  · subst k
    simp [Matrix.hadamard_apply]
  · simp [Matrix.hadamard_apply, hhk]

/-- On a saturated endpoint class, the quotient orientation score is the sum
of the four ordered root-relation entries on its two endpoints. -/
theorem endpointOrientationQuotientGram_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m) :
    endpointOrientationQuotientGram G m P rootTerm
        (endpointClassOf G m P h) (endpointClassOf G m P h) =
      CoherentTerm.matrixEval G.graph.Adj rootTerm x x +
      CoherentTerm.matrixEval G.graph.Adj rootTerm x y +
      CoherentTerm.matrixEval G.graph.Adj rootTerm y x +
      CoherentTerm.matrixEval G.graph.Adj rootTerm y y := by
  classical
  unfold endpointOrientationQuotientGram
  simp only [Matrix.mul_apply, Matrix.transpose_apply,
    endpointRootIncidence_apply_of_geodesic G m P h hx hy hDist,
    Finset.sum_add_distrib, add_mul, mul_add]
  simp only [ite_mul, mul_ite, Finset.sum_ite_eq', Finset.mem_univ,
    if_true, one_mul, zero_mul, mul_one, mul_zero]
  ring

/-! ## The typed cross-domain reduction -/

/-- A matrix is supported from the typed domain `A` to the typed domain
`B`. -/
def IsTypedCrossSupport {X : Type*} (A B : X → Prop)
    (M : Matrix X X ℝ) : Prop :=
  ∀ x y : X, M x y ≠ 0 → A x ∧ B y

/-- Two typed domains are physically disjoint. -/
def AreTypedDomainsDisjoint {X : Type*} (A B : X → Prop) : Prop :=
  ∀ x, ¬ (A x ∧ B x)

/-- If a relation is supported from `A` to a physically disjoint `B`, and a
saturated history has endpoints `x ∈ A` and `y ∈ B`, all four score
summands vanish except the intended ordered entry `S(x,y)`. -/
theorem endpointOrientationQuotientGram_eq_crossEntry_of_typed
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (A B : G.Vertex → Prop)
    (hSupport : IsTypedCrossSupport A B
      (CoherentTerm.matrixEval G.graph.Adj rootTerm))
    (hDisjoint : AreTypedDomainsDisjoint A B)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (hxA : A x) (_hyB : B y) :
    endpointOrientationQuotientGram G m P rootTerm
        (endpointClassOf G m P h) (endpointClassOf G m P h) =
      CoherentTerm.matrixEval G.graph.Adj rootTerm x y := by
  let S := CoherentTerm.matrixEval G.graph.Adj rootTerm
  have hxx : S x x = 0 := by
    by_contra hne
    exact hDisjoint x (hSupport x x hne)
  have hyx : S y x = 0 := by
    by_contra hne
    exact hDisjoint x ⟨hxA, (hSupport y x hne).2⟩
  have hyy : S y y = 0 := by
    by_contra hne
    exact hDisjoint y (hSupport y y hne)
  rw [endpointOrientationQuotientGram_apply_of_geodesic
    G m P rootTerm h hx hy hDist]
  change S x x + S x y + S y x + S y y = S x y
  simp [hxx, hyx, hyy]

/-- Exact positive-depth typed carrier-selection formula.  On a saturated row with its
endpoints in the two disjoint domains, the coherent score-one selector keeps
the row exactly when the oriented cross entry is one.  At `m = 0`, the
geodesic and disjoint-domain premises cannot simultaneously hold. -/
theorem endpointOrientationSelectorTerm_apply_of_typed_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (A B : G.Vertex → Prop)
    (hSupport : IsTypedCrossSupport A B
      (CoherentTerm.matrixEval G.graph.Adj rootTerm))
    (hDisjoint : AreTypedDomainsDisjoint A B)
    (h k : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (hxA : A x) (hyB : B y) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointOrientationSelectorTerm m rootTerm) h k =
      if h = k ∧
          CoherentTerm.matrixEval G.graph.Adj rootTerm x y = 1
      then 1 else 0 := by
  unfold endpointOrientationSelectorTerm CoherentTerm.valueSelector
  simp only [CoherentTerm.matrixEval]
  by_cases hhk : h = k
  · subst k
    rw [endpointOrientationScoreTerm_apply G m P rootTerm h h,
      if_pos rfl,
      endpointOrientationQuotientGram_eq_crossEntry_of_typed
        G m P rootTerm A B hSupport hDisjoint h hx hy hDist hxA hyB]
    simp
  · rw [endpointOrientationScoreTerm_apply G m P rootTerm h k,
      if_neg hhk]
    simp [hhk]

/-! ## Structural transport -/

universe v

variable {V Y C D : Type*}
variable [Fintype V] [Fintype Y] [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]
variable {S : StablePairPartition V C} {T : StablePairPartition Y D}
variable {adjV : V → V → Prop} {adjY : Y → Y → Prop}
variable {e : C ≃ D}

/-- A basis-algebra bridge transports the entire normalized orientation
score, including both fibre normalizers and the root relation term. -/
theorem BasisAlgebraBridge.map_endpointOrientationScoreTerm
    (B : BasisAlgebraBridge S T adjV adjY e)
    (m : Nat) (rootTerm : CoherentTerm) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (endpointOrientationScoreTerm m rootTerm)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (endpointOrientationScoreTerm m rootTerm) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B
    (endpointOrientationScoreTerm m rootTerm)

/-- The score-one carrier selector is transported by the same single bridge. -/
theorem BasisAlgebraBridge.map_endpointOrientationSelectorTerm
    (B : BasisAlgebraBridge S T adjV adjY e)
    (m : Nat) (rootTerm : CoherentTerm) :
    basisLinearEquiv S T e
        (CoherentTerm.eval (CoherentTerm.sourceEvaluationContext B)
          (endpointOrientationSelectorTerm m rootTerm)) =
      CoherentTerm.eval (CoherentTerm.targetEvaluationContext B)
        (endpointOrientationSelectorTerm m rootTerm) :=
  CoherentTerm.BasisAlgebraBridge.map_eval B
    (endpointOrientationSelectorTerm m rootTerm)

end ILGTower.EvenEndpointOrientation
