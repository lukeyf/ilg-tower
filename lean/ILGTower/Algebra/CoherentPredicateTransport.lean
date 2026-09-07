import ILGProof.PairRefinement.AlgebraTransportRecovery

/-!
# Recovering predicate transport from coherent-element transport

A future tuple-quotient bridge should prove that its matrix map carries each
coordinate predicate element to the matching predicate element.  It should
not need to postulate a separate equivalence on arbitrarily chosen
representatives.  This module provides that generic adapter.

Compatibility of each predicate with its stable partition remains explicit:
without it, a representative-selected coherent sum need not equal the literal
predicate matrix on all pairs.  Given compatibility and equality of the two
transported coherent elements, equality of their basis coefficients recovers
the representative equivalence required by `PredicateTransport`.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

noncomputable section

namespace ILGTower.Algebra.CoherentPredicateTransport

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v w z

variable {A : Type u} {B : Type v} {C : Type w} {D : Type z}
variable [Fintype A] [Fintype B]
variable [Fintype C] [Fintype D]
variable [DecidableEq C] [DecidableEq D]

/-- Equality of the canonical transported coherent predicate elements
recovers the full `PredicateTransport` package.  In particular, the
representative clause is a consequence of the matrix-map equality, not an
additional quotient-representative hypothesis. -/
theorem predicateTransport_of_coherentLinearEquiv_map
    (P : StablePairPartition A C) (Q : StablePairPartition B D)
    (E : AlgebraicColorEquiv P Q)
    (q : A → A → Prop) (r : B → B → Prop)
    (hq : PairPredicateCompatible P q)
    (hr : PairPredicateCompatible Q r)
    (hMap : E.coherentLinearEquiv (P.coherentPredicate q) =
      Q.coherentPredicate r) :
    PredicateTransport E q r := by
  refine
    { left_compatible := hq
      right_compatible := hr
      representative_iff := ?_ }
  intro rho
  apply predicateRepresentative_iff_of_basisLinearEquiv_map
    P Q E.colorEquiv q r
  · simpa [AlgebraicColorEquiv.coherentLinearEquiv] using hMap

/-- Raw matrix form of
`predicateTransport_of_coherentLinearEquiv_map`.  This is convenient when a
bridge theorem states that the transported element's ambient matrix is the
literal target predicate matrix. -/
theorem predicateTransport_of_coherentLinearEquiv_matrix_eq
    (P : StablePairPartition A C) (Q : StablePairPartition B D)
    (E : AlgebraicColorEquiv P Q)
    (q : A → A → Prop) (r : B → B → Prop)
    (hq : PairPredicateCompatible P q)
    (hr : PairPredicateCompatible Q r)
    (hMap :
      ((E.coherentLinearEquiv (P.coherentPredicate q) : Q.coherentAlgebra) :
          Matrix B B ℝ) = predicateMatrix r) :
    PredicateTransport E q r := by
  apply predicateTransport_of_coherentLinearEquiv_map P Q E q r hq hr
  apply Subtype.ext
  rw [Q.coherentPredicate_coe r hr]
  exact hMap

end ILGTower.Algebra.CoherentPredicateTransport
