import ILGProof.PairRefinement.Bridge

/-!
# Operation-preserving form of the stable-pair bridge

This file packages the basis-preserving map from Appendix A.1 with every
operation that the paper requires it to preserve.  It also proves the converse:
the operation laws recover the intersection numbers, the initial equality and
adjacency classes, coordinate reversal, and the relation-size histogram.

No refinement equivalence is defined here.  The recovered information is kept
as explicit stable-color transport data.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement
namespace StablePairPartition

variable {X Y C D : Type*}
variable [Fintype X] [Fintype Y]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- The paper's algebra bridge for a prescribed bijection of stable colors.

The underlying linear equivalence is the canonical `basisLinearEquiv P Q e`;
therefore carrying relation `rho` to relation `e rho` is not an additional
field.  Equality, adjacency, and coordinate-swap compatibility are recorded
explicitly so that the named coherent elements really are `I`, the adjacency
matrix, and matrix transpose, respectively. -/
structure BasisAlgebraBridge
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (adjX : X -> X -> Prop) (adjY : Y -> Y -> Prop)
    (e : C ≃ D) : Prop where
  equalityCompatibleP : EqualityCompatible P
  equalityCompatibleQ : EqualityCompatible Q
  adjacencyCompatibleP : AdjacencyCompatible P adjX
  adjacencyCompatibleQ : AdjacencyCompatible Q adjY
  swapCompatibleP : SwapCompatible P
  swapCompatibleQ : SwapCompatible Q
  map_identity :
    basisLinearEquiv P Q e (P.coherentPredicate fun x y => x = y) =
      Q.coherentPredicate (fun x y => x = y)
  map_allOnes :
    basisLinearEquiv P Q e P.coherentAllOnes = Q.coherentAllOnes
  map_adjacency :
    basisLinearEquiv P Q e (P.coherentPredicate adjX) =
      Q.coherentPredicate adjY
  map_transpose : forall M : P.coherentAlgebra,
    basisLinearEquiv P Q e (P.coherentTranspose swapCompatibleP M) =
      Q.coherentTranspose swapCompatibleQ (basisLinearEquiv P Q e M)
  map_mul : forall M N : P.coherentAlgebra,
    basisLinearEquiv P Q e (P.coherentMultiplication M N) =
      Q.coherentMultiplication (basisLinearEquiv P Q e M)
        (basisLinearEquiv P Q e N)
  map_hadamard : forall M N : P.coherentAlgebra,
    basisLinearEquiv P Q e (P.coherentHadamard M N) =
      Q.coherentHadamard (basisLinearEquiv P Q e M)
        (basisLinearEquiv P Q e N)
  map_trace : forall M : P.coherentAlgebra,
    Q.coherentTrace (basisLinearEquiv P Q e M) = P.coherentTrace M

namespace BasisAlgebraBridge

variable {P : StablePairPartition X C} {Q : StablePairPartition Y D}
variable {adjX : X -> X -> Prop} {adjY : Y -> Y -> Prop}
variable {e : C ≃ D}

/-- Algebraic stable-color data and its initial/swap/size transports produce
the full operation-preserving bridge asserted in Appendix A.1. -/
theorem ofAlgebraicColorEquiv
    (E : AlgebraicColorEquiv P Q)
    (hColor : E.colorEquiv = e)
    (hEq : EqualityTransport E)
    (hAdj : AdjacencyTransport E adjX adjY)
    (hSwap : SwapTransport E)
    (hSize : RelationSizeTransport E) :
    BasisAlgebraBridge P Q adjX adjY e := by
  classical
  subst e
  refine
    { equalityCompatibleP := hEq.left_compatible
      equalityCompatibleQ := hEq.right_compatible
      adjacencyCompatibleP := hAdj.left_compatible
      adjacencyCompatibleQ := hAdj.right_compatible
      swapCompatibleP := hSwap.left_compatible
      swapCompatibleQ := hSwap.right_compatible
      map_identity := ?_
      map_allOnes := ?_
      map_adjacency := ?_
      map_transpose := ?_
      map_mul := ?_
      map_hadamard := ?_
      map_trace := ?_ }
  · simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_predicate
        (fun x y : X => x = y) (fun x y : Y => x = y) hEq
  · simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_allOnes
  · simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_predicate adjX adjY hAdj
  · intro M
    simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_transpose hSwap M
  · intro M N
    simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_mul M N
  · intro M N
    simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_hadamard M N
  · intro M
    simpa [AlgebraicColorEquiv.coherentLinearEquiv] using
      E.coherentLinearEquiv_trace hEq hSize M

/-- Multiplicativity of the canonical basis map recovers every intersection
number. -/
theorem intersectionNumber_eq
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho sigma tau : C) :
    Q.intersectionNumber (e rho) (e sigma) (e tau) =
      P.intersectionNumber rho sigma tau := by
  apply (preservesBasisMultiplication_iff_intersectionNumbers P Q e).mp
  intro alpha beta
  simpa using B.map_mul
    (P.relationMatrixBasis alpha) (P.relationMatrixBasis beta)

/-- The algebraic color equivalence recovered from multiplication. -/
noncomputable def toAlgebraicColorEquiv
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    AlgebraicColorEquiv P Q where
  colorEquiv := e
  intersectionNumber_eq := B.intersectionNumber_eq

private theorem predicate_representative_iff_of_map
    (q : X -> X -> Prop) (r : Y -> Y -> Prop)
    (hMap : basisLinearEquiv P Q e (P.coherentPredicate q) =
      Q.coherentPredicate r) (rho : C) :
    q (P.representative rho).1 (P.representative rho).2 ↔
      r (Q.representative (e rho)).1 (Q.representative (e rho)).2 := by
  classical
  have hCoeff := congrArg
    (fun M : Q.coherentAlgebra => Q.relationMatrixBasis.repr M (e rho)) hMap
  simp only [coherentPredicate, map_sum, map_smul,
    basisLinearEquiv_relationMatrixBasis, Module.Basis.repr_self,
    Finsupp.coe_finsetSum, Finsupp.coe_smul, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul, Finsupp.single_apply] at hCoeff
  simp only [mul_ite, mul_one, mul_zero] at hCoeff
  have hIndicator :
      (@ite Real
          (q (P.representative rho).1 (P.representative rho).2)
          (Classical.propDecidable _) 1 0) =
        (@ite Real
          (r (Q.representative (e rho)).1 (Q.representative (e rho)).2)
          (Classical.propDecidable _) 1 0) := by
    simpa using hCoeff
  by_cases hq : q (P.representative rho).1 (P.representative rho).2 <;>
    by_cases hr : r (Q.representative (e rho)).1
      (Q.representative (e rho)).2 <;> simp_all

/-- Preservation of `I` recovers transport of the equality color classes. -/
theorem equalityRepresentative_iff
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    (P.representative rho).1 = (P.representative rho).2 ↔
      (Q.representative (e rho)).1 = (Q.representative (e rho)).2 :=
  predicate_representative_iff_of_map
    (fun x y : X => x = y) (fun x y : Y => x = y) B.map_identity rho

/-- Preservation of the adjacency matrix recovers transport of the adjacency
color classes. -/
theorem adjacencyRepresentative_iff
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    adjX (P.representative rho).1 (P.representative rho).2 ↔
      adjY (Q.representative (e rho)).1
        (Q.representative (e rho)).2 :=
  predicate_representative_iff_of_map adjX adjY B.map_adjacency rho

/-- Preservation of transpose recovers the transported coordinate-reversal
permutation of stable colors. -/
theorem swappedColor_eq
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    e (P.swappedColor rho) = Q.swappedColor (e rho) := by
  have h := B.map_transpose (P.relationMatrixBasis rho)
  simp only [coherentTranspose_relationMatrixBasis,
    basisLinearEquiv_relationMatrixBasis] at h
  exact Q.relationMatrixBasis.injective h

/-- Preservation of trace, multiplication, and transpose recovers the support
size of every stable relation from `trace (R_rho R_rho^T)`. -/
theorem relationSize_eq
    (B : BasisAlgebraBridge P Q adjX adjY e) (rho : C) :
    Q.relationSize (e rho) = P.relationSize rho := by
  let RP := P.relationMatrixBasis rho
  let RQ := Q.relationMatrixBasis (e rho)
  let gramP := P.coherentMultiplication RP
    (P.coherentTranspose B.swapCompatibleP RP)
  have hGram : basisLinearEquiv P Q e gramP =
      Q.coherentMultiplication RQ
        (Q.coherentTranspose B.swapCompatibleQ RQ) := by
    calc
      basisLinearEquiv P Q e gramP =
          Q.coherentMultiplication (basisLinearEquiv P Q e RP)
            (basisLinearEquiv P Q e
              (P.coherentTranspose B.swapCompatibleP RP)) :=
        B.map_mul RP (P.coherentTranspose B.swapCompatibleP RP)
      _ = Q.coherentMultiplication RQ
            (Q.coherentTranspose B.swapCompatibleQ RQ) := by
        rw [B.map_transpose]
        simp [RP, RQ]
  have hTrace := B.map_trace gramP
  rw [hGram] at hTrace
  dsimp [coherentTrace, coherentMultiplication, coherentTranspose,
    gramP, RP, RQ] at hTrace
  have hMatrixTrace : Matrix.trace
        (Q.relationMatrixReal (e rho) *
          Matrix.transpose (Q.relationMatrixReal (e rho))) =
      Matrix.trace
        (P.relationMatrixReal rho *
          Matrix.transpose (P.relationMatrixReal rho)) := by
    simpa only [relationMatrixBasis_apply_coe] using hTrace
  have hReal : (Q.relationSize (e rho) : Real) =
      (P.relationSize rho : Real) := by
    rw [← Q.trace_relationMatrixReal_mul_transpose,
      ← P.trace_relationMatrixReal_mul_transpose]
    exact hMatrixTrace
  exact_mod_cast hReal

/-- The explicit transport package recovered from an operation bridge.  It
deliberately records stable-color data rather than declaring any refinement
equivalence by algebraic fiat. -/
structure RecoveredData
    (P : StablePairPartition X C) (Q : StablePairPartition Y D)
    (adjX : X -> X -> Prop) (adjY : Y -> Y -> Prop)
    (e : C ≃ D) : Prop where
  intersectionNumber_eq : forall rho sigma tau : C,
    Q.intersectionNumber (e rho) (e sigma) (e tau) =
      P.intersectionNumber rho sigma tau
  equalityRepresentative_iff : forall rho : C,
    (P.representative rho).1 = (P.representative rho).2 ↔
      (Q.representative (e rho)).1 = (Q.representative (e rho)).2
  adjacencyRepresentative_iff : forall rho : C,
    adjX (P.representative rho).1 (P.representative rho).2 ↔
      adjY (Q.representative (e rho)).1
        (Q.representative (e rho)).2
  swappedColor_eq : forall rho : C,
    e (P.swappedColor rho) = Q.swappedColor (e rho)
  relationSize_eq : forall rho : C,
    Q.relationSize (e rho) = P.relationSize rho

/-- Collect all data recovered from the operation laws. -/
theorem recoveredData
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    RecoveredData P Q adjX adjY e where
  intersectionNumber_eq := B.intersectionNumber_eq
  equalityRepresentative_iff := B.equalityRepresentative_iff
  adjacencyRepresentative_iff := B.adjacencyRepresentative_iff
  swappedColor_eq := B.swappedColor_eq
  relationSize_eq := B.relationSize_eq

/-- The recovered equality representative condition, together with the
compatibility supplied by the bridge, is the original equality transport. -/
theorem toEqualityTransport
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    EqualityTransport B.toAlgebraicColorEquiv where
  left_compatible := B.equalityCompatibleP
  right_compatible := B.equalityCompatibleQ
  representative_iff := B.equalityRepresentative_iff

/-- The recovered adjacency representative condition is the original
adjacency transport. -/
theorem toAdjacencyTransport
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    AdjacencyTransport B.toAlgebraicColorEquiv adjX adjY where
  left_compatible := B.adjacencyCompatibleP
  right_compatible := B.adjacencyCompatibleQ
  representative_iff := B.adjacencyRepresentative_iff

/-- The recovered swap permutation is the original swap transport. -/
theorem toSwapTransport
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    SwapTransport B.toAlgebraicColorEquiv where
  left_compatible := B.swapCompatibleP
  right_compatible := B.swapCompatibleQ
  swappedColor_eq := B.swappedColor_eq

/-- The recovered support histogram is the original relation-size transport. -/
theorem toRelationSizeTransport
    (B : BasisAlgebraBridge P Q adjX adjY e) :
    RelationSizeTransport B.toAlgebraicColorEquiv := B.relationSize_eq

end BasisAlgebraBridge
end StablePairPartition
end ILGProof.PairRefinement
