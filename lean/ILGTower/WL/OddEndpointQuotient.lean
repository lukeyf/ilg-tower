import ILGTower.Algebra.BiBlockQuotient
import ILGTower.WL.OddEndpointIncidence

/-!
# The odd completed-endpoint/root quotient

This module descends the checked saturated odd endpoint incidence to actual
quotient carriers.  Rows are classes of the graph-only equivalence
`CompletedOddSameEndpoints`; columns are root vertices, represented by the
surjective recursive map `rootCenter` from the even parent carrier.

The quotient incidence is conditional only on the displayed degree-five
prefix used by the checked odd endpoint-row semantics.  A separate theorem
identifies the supplied coherent odd parabolic with the inflated identity on
this quotient, retaining all of that theorem's line-prefix and supplied-term
hypotheses.  Nothing here asserts rectangular transport, orientation, or the
existence of the supplied coherent terms.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.OddEndpointQuotient

open scoped BigOperators

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockQuotient
open ILGTower.Algebra.CoherentTerm
open ILGTower.Algebra.DistanceTerm
open ILGTower.Algebra.ForwardIncidence
open ILGTower.Algebra.OddForwardAncestry
open ILGTower.EvenEndpointGeodesicSemantics
open ILGTower.NestedCenterBlocks
open ILGTower.OddEndpointGram
open ILGTower.OddEndpointIncidence
open ILGTower.OddEndpointParabolic
open ILGTower.OddShortestPathSelector

universe u

local instance oddQuotientVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance oddQuotientAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

local instance oddQuotientPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The completed odd endpoint equivalence as a Lean setoid. -/
def oddEndpointSetoid (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Setoid (OddVertex G m) :=
  Setoid.mk (CompletedOddSameEndpoints G m)
    (completedOddSameEndpoints_equivalence G m)

/-- The finite carrier of completed odd endpoint classes. -/
def OddEndpointClass (G : FiniteSimpleGraph.{u}) (m : Nat) : Type u :=
  Quotient (oddEndpointSetoid G m)

noncomputable instance oddEndpointClassFinite
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Finite (OddEndpointClass G m) :=
  Finite.of_surjective
    (Quotient.mk (oddEndpointSetoid G m)) Quotient.mk_surjective

noncomputable instance oddEndpointClassFintype
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Fintype (OddEndpointClass G m) :=
  Fintype.ofFinite _

noncomputable instance oddEndpointClassDecidableEq
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    DecidableEq (OddEndpointClass G m) :=
  Classical.decEq _

/-- Send an odd history to its completed endpoint class. -/
def oddEndpointClassOf (G : FiniteSimpleGraph.{u}) (m : Nat) :
    OddVertex G m → OddEndpointClass G m :=
  Quotient.mk (oddEndpointSetoid G m)

theorem oddEndpointClassOf_surjective
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Function.Surjective (oddEndpointClassOf G m) :=
  Quotient.mk_surjective

/-- Quotient equality is exactly completed equality of odd endpoint pairs. -/
@[simp]
theorem oddEndpointClassOf_eq_iff
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h k : OddVertex G m) :
    oddEndpointClassOf G m h = oddEndpointClassOf G m k ↔
      CompletedOddSameEndpoints G m h k := by
  exact Quotient.eq

/-- The checked odd row constancy packaged for two-sided descent. -/
theorem oddEndpointIncidenceMatrix_rowConstant
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    RowConstant (oddEndpointClassOf G m)
      (oddEndpointIncidenceMatrix G m) := by
  intro h k hClass z
  apply oddEndpointIncidenceMatrix_row_const G m P
  exact (oddEndpointClassOf_eq_iff G m h k).1 hClass

/-- The checked same-root column constancy packaged for two-sided descent. -/
theorem oddEndpointIncidenceMatrix_columnConstant
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    ColumnConstant (rootCenter G m)
      (oddEndpointIncidenceMatrix G m) := by
  intro h z w hRoot
  exact oddEndpointIncidenceMatrix_column_const G m P h hRoot

/-- The actual descended incidence from odd endpoint classes to root
vertices. -/
noncomputable def oddEndpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Matrix (OddEndpointClass G m) G.Vertex ℝ :=
  quotientRecover (oddEndpointClassOf G m)
    (oddEndpointClassOf_surjective G m)
    (rootCenter G m) P.rootSurjectiveOfFive
    (oddEndpointIncidenceMatrix G m)

/-- Two-sided inflation of the odd quotient incidence is exactly the masked
ambient odd incidence. -/
theorem inflate_oddEndpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    inflate (oddEndpointClassOf G m) (rootCenter G m)
        (oddEndpointRootIncidence G m P) =
      oddEndpointIncidenceMatrix G m := by
  exact inflate_quotientRecover_of_constant
    (oddEndpointClassOf G m) (oddEndpointClassOf_surjective G m)
    (rootCenter G m) P.rootSurjectiveOfFive
    (oddEndpointIncidenceMatrix G m)
    (oddEndpointIncidenceMatrix_rowConstant G m P)
    (oddEndpointIncidenceMatrix_columnConstant G m P)

/-- The quotient incidence is uniquely characterized by its ambient
inflation. -/
theorem oddEndpointRootIncidence_unique
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (Q : Matrix (OddEndpointClass G m) G.Vertex ℝ)
    (hQ : inflate (oddEndpointClassOf G m) (rootCenter G m) Q =
      oddEndpointIncidenceMatrix G m) :
    Q = oddEndpointRootIncidence G m P := by
  apply inflate_injective
    (oddEndpointClassOf G m) (oddEndpointClassOf_surjective G m)
    (rootCenter G m) P.rootSurjectiveOfFive
  exact hQ.trans (inflate_oddEndpointRootIncidence G m P).symm

/-- Evaluation on quotient images agrees with the checked ambient matrix. -/
theorem oddEndpointRootIncidence_apply_mk_rootCenter
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) (z : EvenVertex G m) :
    oddEndpointRootIncidence G m P (oddEndpointClassOf G m h)
        (rootCenter G m z) =
      oddEndpointIncidenceMatrix G m h z := by
  have hMatrix := congrFun
    (congrFun (inflate_oddEndpointRootIncidence G m P) h) z
  exact hMatrix

/-- A saturated odd quotient row is exactly the two endpoint indicators. -/
theorem oddEndpointRootIncidence_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) {x y : G.Vertex}
    (hx : x ∈ oddRootSupport G m h)
    (hy : y ∈ oddRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m + 1)
    (v : G.Vertex) :
    oddEndpointRootIncidence G m P (oddEndpointClassOf G m h) v =
      endpointIndicator x y v := by
  obtain ⟨z, hz⟩ := P.rootSurjectiveOfFive v
  rw [← hz, oddEndpointRootIncidence_apply_mk_rootCenter]
  exact oddEndpointIncidenceMatrix_apply_of_geodesic
    G m P h hx hy hDist z

/-- Nonsaturated odd singleton classes have zero root incidence. -/
theorem oddEndpointRootIncidence_apply_of_not_isOddSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) (hNotSat : ¬ IsOddSaturated G m h)
    (v : G.Vertex) :
    oddEndpointRootIncidence G m P (oddEndpointClassOf G m h) v = 0 := by
  obtain ⟨z, hz⟩ := P.rootSurjectiveOfFive v
  rw [← hz, oddEndpointRootIncidence_apply_mk_rootCenter]
  exact oddEndpointIncidenceMatrix_apply_of_not_isOddSaturated
    G m h hNotSat z

/-- On the genuine root quotient, each saturated odd row has total mass two
and each nonsaturated row has mass zero. -/
theorem sum_oddEndpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : OddVertex G m) :
    (∑ v : G.Vertex,
        oddEndpointRootIncidence G m P (oddEndpointClassOf G m h) v) =
      if IsOddSaturated G m h then 2 else 0 := by
  calc
    (∑ v : G.Vertex,
        oddEndpointRootIncidence G m P (oddEndpointClassOf G m h) v) =
        ∑ z : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
            oddEndpointRootIncidence G m P (oddEndpointClassOf G m h)
              (rootCenter G m z) := by
      exact (sum_normalized_pullback (rootCenter G m)
        P.rootSurjectiveOfFive
        (oddEndpointRootIncidence G m P
          (oddEndpointClassOf G m h))).symm
    _ = ∑ z : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
            oddEndpointIncidenceMatrix G m h z := by
      apply Finset.sum_congr rfl
      intro z _hz
      rw [oddEndpointRootIncidence_apply_mk_rootCenter]
    _ = if IsOddSaturated G m h then 2 else 0 :=
      oddEndpointIncidenceMatrix_normalized_rowSum G m P h

/-! ## The conditional coherent parabolic is this quotient identity -/

/-- The inflated identity on actual odd endpoint classes. -/
noncomputable def oddEndpointClassParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    Matrix (OddVertex G m) (OddVertex G m) ℝ :=
  ILGTower.Algebra.BlockQuotient.inflate (oddEndpointClassOf G m)
    (1 : Matrix (OddEndpointClass G m) (OddEndpointClass G m) ℝ)

@[simp]
theorem oddEndpointClassParabolic_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (h k : OddVertex G m) :
    oddEndpointClassParabolic G m h k =
      if CompletedOddSameEndpoints G m h k then 1 else 0 := by
  rw [oddEndpointClassParabolic,
    ILGTower.Algebra.BlockQuotient.inflate_one_apply]
  simp only [oddEndpointClassOf_eq_iff]

/-- The graph-only completed relation matrix is the inflated quotient
identity. -/
theorem predicateMatrix_completedOddSameEndpoints_eq_classParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) :
    predicateMatrix (CompletedOddSameEndpoints G m) =
      oddEndpointClassParabolic G m := by
  ext h k
  simp [predicateMatrix]

/-- Under exactly the supplied-term and prefix hypotheses of the checked odd
parabolic theorem, that coherent matrix is the identity inflated from the
actual odd endpoint quotient. -/
theorem oddEndpointParabolicTerm_matrix_eq_classParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat)
    (Pline : Prefix G.lineGraph m 5) (Peven : Prefix G m 5)
    (qDist qGram : CoherentTerm)
    (hqDist : CoherentTerm.matrixEval G.graph.lineGraph.Adj qDist =
      forwardIncidenceLift G.graph
        (predicateMatrix (Exact G.graph (2 * m + 1))))
    (hqGram : CoherentTerm.matrixEval (oddGraph G m).Adj qGram =
      oddEndpointGramMatrix G m) :
    CoherentTerm.matrixEval (oddGraph G m).Adj
        (oddEndpointParabolicTerm m qDist qGram) =
      oddEndpointClassParabolic G m := by
  rw [oddEndpointParabolicTerm_matrix
    G m Pline Peven qDist qGram hqDist hqGram]
  exact predicateMatrix_completedOddSameEndpoints_eq_classParabolic G m

end ILGTower.OddEndpointQuotient
