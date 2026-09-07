import ILGTower.WL.EvenEndpointOrientation
import ILGTower.WL.OddEndpointQuotient

/-!
# Quotient-level orientation scores for odd endpoint classes

The odd endpoint incidence currently exists as an exact rectangular semantic
matrix, not as a square coherent term.  We can nevertheless complete the
representative-independent quotient calculation: sandwiching any root-side
relation between the actual odd endpoint/root incidence and its transpose
gives the same four-entry endpoint score, and typed disjoint support reduces
that score to the intended ordered cross entry.

Unlike the even construction, this module deliberately claims no
`BasisAlgebraBridge` transport.  Such a theorem requires the still-missing
coherent odd-to-even anchor (or equivalent rectangular provenance), not just
the existing semantic quotient incidence.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddEndpointOrientation

open ILGTower.Algebra
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.EvenEndpointOrientation
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointQuotient
open ILGTower.OddShortestPathSelector

universe u

local instance oddOrientationVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance oddOrientationAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

/-- Literal odd endpoint-class Gram against a root coherent term. -/
noncomputable def oddEndpointOrientationQuotientGram
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    Matrix (OddEndpointClass G m) (OddEndpointClass G m) ℝ :=
  oddEndpointRootIncidence G m P *
    CoherentTerm.matrixEval G.graph.Adj rootTerm *
      (oddEndpointRootIncidence G m P).transpose

/-- The zero--one diagonal selector on actual odd endpoint classes.  This is
semantic quotient data, not yet a square coherent term. -/
noncomputable def oddEndpointOrientationClassSelector
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) :
    Matrix (OddEndpointClass G m) (OddEndpointClass G m) ℝ :=
  fun q r ↦
    if q = r ∧ oddEndpointOrientationQuotientGram G m P rootTerm q q = 1
    then 1 else 0

/-- A saturated odd class has the same four-entry ordered endpoint score as
the even quotient construction. -/
theorem oddEndpointOrientationQuotientGram_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1) :
    oddEndpointOrientationQuotientGram G m P rootTerm
        (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) =
      CoherentTerm.matrixEval G.graph.Adj rootTerm x x +
      CoherentTerm.matrixEval G.graph.Adj rootTerm x y +
      CoherentTerm.matrixEval G.graph.Adj rootTerm y x +
      CoherentTerm.matrixEval G.graph.Adj rootTerm y y := by
  classical
  unfold oddEndpointOrientationQuotientGram
  simp only [Matrix.mul_apply, Matrix.transpose_apply,
    oddEndpointRootIncidence_apply_of_geodesic G m P h hx hy hDist,
    ILGTower.EvenEndpointGeodesicSemantics.endpointIndicator,
    Finset.sum_add_distrib, add_mul, mul_add]
  simp only [ite_mul, mul_ite, Finset.sum_ite_eq', Finset.mem_univ,
    if_true, one_mul, zero_mul, mul_one, mul_zero]
  ring

/-- Typed disjoint support reduces the odd quotient score to the intended
ordered root entry. -/
theorem oddEndpointOrientationQuotientGram_eq_crossEntry_of_typed
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (A B : G.Vertex → Prop)
    (hSupport : IsTypedCrossSupport A B
      (CoherentTerm.matrixEval G.graph.Adj rootTerm))
    (hDisjoint : AreTypedDomainsDisjoint A B)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hxA : A x) (_hyB : B y) :
    oddEndpointOrientationQuotientGram G m P rootTerm
        (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) =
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
  rw [oddEndpointOrientationQuotientGram_apply_of_geodesic
    G m P rootTerm h hx hy hDist]
  change S x x + S x y + S y x + S y y = S x y
  simp [hxx, hyx, hyy]

/-- Exact odd typed carrier-selection formula on the actual quotient. -/
theorem oddEndpointOrientationClassSelector_apply_of_typed_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (rootTerm : CoherentTerm) (A B : G.Vertex → Prop)
    (hSupport : IsTypedCrossSupport A B
      (CoherentTerm.matrixEval G.graph.Adj rootTerm))
    (hDisjoint : AreTypedDomainsDisjoint A B)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (hxA : A x) (hyB : B y) :
    oddEndpointOrientationClassSelector G m P rootTerm
        (oddEndpointClassOf G m h) (oddEndpointClassOf G m h) =
      if CoherentTerm.matrixEval G.graph.Adj rootTerm x y = 1
      then 1 else 0 := by
  unfold oddEndpointOrientationClassSelector
  rw [oddEndpointOrientationQuotientGram_eq_crossEntry_of_typed
    G m P rootTerm A B hSupport hDisjoint h hx hy hDist hxA hyB]
  simp

end ILGTower.OddEndpointOrientation
