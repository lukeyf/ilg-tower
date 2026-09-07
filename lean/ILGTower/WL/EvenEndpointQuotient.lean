import ILGTower.Algebra.BiBlockQuotient
import ILGTower.WL.EvenEndpointIncidence

/-!
# The even endpoint/root incidence on actual quotient carriers

`EvenEndpointIncidence` proves that the square ambient incidence matrix is
constant on completed endpoint classes in its row coordinate and on nested
same-root classes in its column coordinate.  This module performs the quotient
descent that those constancy statements permit.

The row carrier is the quotient by `CompletedSameEndpoints`.  The column
quotient is represented canonically by the root vertex itself, using the
surjective map `rootCenter`.  The descended rectangular matrix inflates back
to the checked ambient incidence matrix, is unique with that property, and
has exactly the expected two-endpoint row semantics.  No orientation of an
unordered endpoint class is chosen.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.EvenEndpointQuotient

open scoped BigOperators

open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra
open ILGTower.Algebra.BlockQuotient
open ILGTower.Algebra.BiBlockQuotient
open ILGTower.EvenEndpointIncidence
open ILGTower.EvenEndpointParabolic
open ILGTower.EvenHistoryWindows
open ILGTower.EvenShortestPathSelector
open ILGTower.NestedCenterBlocks

universe u

local instance endpointQuotientVertexDecidableEq
    (G : FiniteSimpleGraph.{u}) : DecidableEq G.Vertex :=
  Classical.decEq _

local instance endpointQuotientAdjDecidable
    (G : FiniteSimpleGraph.{u}) : DecidableRel G.graph.Adj :=
  Classical.decRel _

local instance endpointQuotientPropDecidable (p : Prop) : Decidable p :=
  Classical.propDecidable p

/-- The checked completed-endpoint equivalence as a Lean setoid. -/
def endpointSetoid (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) : Setoid (EvenVertex G m) :=
  Setoid.mk (CompletedSameEndpoints G m)
    (completedSameEndpoints_equivalence G m P)

/-- The actual finite carrier of completed unordered-endpoint classes. -/
def EndpointClass (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) : Type u :=
  Quotient (endpointSetoid G m P)

noncomputable instance endpointClassFinite
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Finite (EndpointClass G m P) :=
  Finite.of_surjective
    (Quotient.mk (endpointSetoid G m P)) Quotient.mk_surjective

noncomputable instance endpointClassFintype
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Fintype (EndpointClass G m P) :=
  Fintype.ofFinite _

noncomputable instance endpointClassDecidableEq
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    DecidableEq (EndpointClass G m P) :=
  Classical.decEq _

/-- Send an even history to its completed endpoint class. -/
def endpointClassOf (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) : EvenVertex G m → EndpointClass G m P :=
  Quotient.mk (endpointSetoid G m P)

theorem endpointClassOf_surjective (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) :
    Function.Surjective (endpointClassOf G m P) :=
  Quotient.mk_surjective

/-- Equality in the quotient is exactly the checked completed-endpoint
relation. -/
@[simp]
theorem endpointClassOf_eq_iff (G : FiniteSimpleGraph.{u}) (m : Nat)
    (P : Prefix G m 5) (h k : EvenVertex G m) :
    endpointClassOf G m P h = endpointClassOf G m P k ↔
      CompletedSameEndpoints G m h k := by
  exact Quotient.eq

/-- The already proved row constancy, packaged for two-sided quotient
descent. -/
theorem endpointIncidenceMatrix_rowConstant
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    RowConstant (endpointClassOf G m P)
      (endpointIncidenceMatrix G m) := by
  intro h k hClass z
  apply endpointIncidenceMatrix_row_const G m P
  exact (endpointClassOf_eq_iff G m P h k).1 hClass

/-- The already proved same-root column constancy, with root vertices as the
canonical column quotient. -/
theorem endpointIncidenceMatrix_columnConstant
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    ColumnConstant (rootCenter G m)
      (endpointIncidenceMatrix G m) := by
  intro h z w hRoot
  exact endpointIncidenceMatrix_column_const G m P h hRoot

/-- The descended rectangular incidence from completed endpoint classes to
root vertices.  It is recovered canonically from the ambient square matrix;
the following theorems show that the choice of representatives disappears. -/
noncomputable def endpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Matrix (EndpointClass G m P) G.Vertex ℝ :=
  quotientRecover (endpointClassOf G m P)
    (endpointClassOf_surjective G m P)
    (rootCenter G m) P.rootSurjectiveOfFive
    (endpointIncidenceMatrix G m)

/-- Inflating the descended endpoint/root incidence recovers the exact
ambient incidence matrix. -/
theorem inflate_endpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    inflate (endpointClassOf G m P) (rootCenter G m)
        (endpointRootIncidence G m P) =
      endpointIncidenceMatrix G m := by
  exact inflate_quotientRecover_of_constant
    (endpointClassOf G m P) (endpointClassOf_surjective G m P)
    (rootCenter G m) P.rootSurjectiveOfFive
    (endpointIncidenceMatrix G m)
    (endpointIncidenceMatrix_rowConstant G m P)
    (endpointIncidenceMatrix_columnConstant G m P)

/-- The descended matrix is the unique matrix on endpoint classes and root
vertices whose two-sided inflation is the checked ambient incidence. -/
theorem endpointRootIncidence_unique
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (Q : Matrix (EndpointClass G m P) G.Vertex ℝ)
    (hQ : inflate (endpointClassOf G m P) (rootCenter G m) Q =
      endpointIncidenceMatrix G m) :
    Q = endpointRootIncidence G m P := by
  apply inflate_injective
    (endpointClassOf G m P) (endpointClassOf_surjective G m P)
    (rootCenter G m) P.rootSurjectiveOfFive
  exact hQ.trans (inflate_endpointRootIncidence G m P).symm

/-- Evaluation on quotient images agrees with evaluation of the ambient
matrix on any history in the row class and any history above the root
column. -/
theorem endpointRootIncidence_apply_mk_rootCenter
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h z : EvenVertex G m) :
    endpointRootIncidence G m P (endpointClassOf G m P h)
        (rootCenter G m z) =
      endpointIncidenceMatrix G m h z := by
  have hMatrix := congrFun
    (congrFun (inflate_endpointRootIncidence G m P) h) z
  exact hMatrix

/-- A saturated endpoint class has precisely its two root endpoints as its
quotient incidence row, with multiplicity retained when they coincide. -/
theorem endpointRootIncidence_apply_of_geodesic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) {x y : G.Vertex}
    (hx : x ∈ evenRootSupport G m h)
    (hy : y ∈ evenRootSupport G m h)
    (hDist : G.graph.dist x y = 2 * m)
    (v : G.Vertex) :
    endpointRootIncidence G m P (endpointClassOf G m P h) v =
      (if v = x then 1 else 0) + (if v = y then 1 else 0) := by
  obtain ⟨z, hz⟩ := P.rootSurjectiveOfFive v
  rw [← hz, endpointRootIncidence_apply_mk_rootCenter]
  exact endpointIncidenceMatrix_apply_of_geodesic
    G m P h hx hy hDist z

/-- Nonsaturated singleton endpoint classes have the zero root-incidence
row. -/
theorem endpointRootIncidence_apply_of_not_isSaturated
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) (hNotSat : ¬ IsSaturated G m h)
    (v : G.Vertex) :
    endpointRootIncidence G m P (endpointClassOf G m P h) v = 0 := by
  obtain ⟨z, hz⟩ := P.rootSurjectiveOfFive v
  rw [← hz, endpointRootIncidence_apply_mk_rootCenter]
  exact endpointIncidenceMatrix_apply_of_not_isSaturated
    G m P h hNotSat z

/-- Summing on the genuine root quotient counts the two endpoints exactly
once.  This is the quotient-level form of the normalized ambient row sum. -/
theorem sum_endpointRootIncidence
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h : EvenVertex G m) :
    (∑ v : G.Vertex,
        endpointRootIncidence G m P (endpointClassOf G m P h) v) =
      if IsSaturated G m h then 2 else 0 := by
  calc
    (∑ v : G.Vertex,
        endpointRootIncidence G m P (endpointClassOf G m P h) v) =
        ∑ z : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
            endpointRootIncidence G m P (endpointClassOf G m P h)
              (rootCenter G m z) := by
      exact (sum_normalized_pullback (rootCenter G m)
        P.rootSurjectiveOfFive
        (endpointRootIncidence G m P (endpointClassOf G m P h))).symm
    _ = ∑ z : EvenVertex G m,
          (fiberSize (rootCenter G m) (rootCenter G m z) : ℝ)⁻¹ *
            endpointIncidenceMatrix G m h z := by
      apply Finset.sum_congr rfl
      intro z _hz
      rw [endpointRootIncidence_apply_mk_rootCenter]
    _ = if IsSaturated G m h then 2 else 0 :=
      endpointIncidenceMatrix_normalized_rowSum G m P h

/-! ## The coherent parabolic is this quotient identity -/

/-- The inflated identity on actual completed even endpoint classes. -/
noncomputable def endpointClassParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    Matrix (EvenVertex G m) (EvenVertex G m) ℝ :=
  ILGTower.Algebra.BlockQuotient.inflate (endpointClassOf G m P)
    (1 : Matrix (EndpointClass G m P) (EndpointClass G m P) ℝ)

@[simp]
theorem endpointClassParabolic_apply
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5)
    (h k : EvenVertex G m) :
    endpointClassParabolic G m P h k =
      if CompletedSameEndpoints G m h k then 1 else 0 := by
  rw [endpointClassParabolic,
    ILGTower.Algebra.BlockQuotient.inflate_one_apply]
  simp only [endpointClassOf_eq_iff]

/-- The completed-endpoint predicate matrix is the identity inflated from
the actual quotient carrier. -/
theorem predicateMatrix_completedSameEndpoints_eq_classParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    predicateMatrix (CompletedSameEndpoints G m) =
      endpointClassParabolic G m P := by
  ext h k
  simp [predicateMatrix]

/-- The checked even endpoint parabolic is precisely the identity inflated
from the actual completed-endpoint quotient. -/
theorem endpointParabolicTerm_matrix_eq_classParabolic
    (G : FiniteSimpleGraph.{u}) (m : Nat) (P : Prefix G m 5) :
    CoherentTerm.matrixEval (evenGraph G m).Adj
        (endpointParabolicTerm m) =
      endpointClassParabolic G m P := by
  rw [endpointParabolicTerm_matrix G m P]
  exact predicateMatrix_completedSameEndpoints_eq_classParabolic G m P

end ILGTower.EvenEndpointQuotient
