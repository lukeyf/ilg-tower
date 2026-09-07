import ILGTower.Algebra.CoherentPredicateTransport
import ILGTower.WL.FullWidthCylinderExtraction

/-!
# Full-width extraction from transported coherent cylinder elements

`FullWidthCylinderExtraction` deliberately takes semantic
`PredicateTransport` data.  A tuple-frame compiler will more naturally
produce coherent-algebra identities saying that every equality and adjacency
cylinder element is carried to its target counterpart.  This module is the
adapter between those two interfaces.

Compatibility with the source and target stable pair partitions is explicit:
without it, a representative-selected coherent sum need not be the literal
predicate matrix.  Equal cardinality is also retained as a premise of the
final extraction theorem.  In particular, no cardinality conclusion is
silently inferred from an algebraic color equivalence.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.FullWidthCylinderExtraction

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.TupleBlockInflation
open ILGTower.Algebra.CoherentPredicateTransport

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y]

/-- Coherent-element form of transported full-width cylinder data.  Each
coordinate predicate is compatible with its stable pair partition, and the
one algebraic color equivalence transports its canonical coherent element. -/
structure CoherentCylinderTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q) : Prop where
  equalityCompatibleP : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible P
      (fun left right ↦ left i = right j)
  equalityCompatibleQ : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible Q
      (fun left right ↦ left i = right j)
  equalityMap : ∀ i j : Fin (Fintype.card X),
    E.coherentLinearEquiv
        (P.coherentPredicate (fun left right ↦ left i = right j)) =
      Q.coherentPredicate (fun left right ↦ left i = right j)
  adjacencyCompatibleP : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible P
      (fun left right ↦ G.Adj (left i) (right j))
  adjacencyCompatibleQ : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible Q
      (fun left right ↦ H.Adj (left i) (right j))
  adjacencyMap : ∀ i j : Fin (Fintype.card X),
    E.coherentLinearEquiv
        (P.coherentPredicate
          (fun left right ↦ G.Adj (left i) (right j))) =
      Q.coherentPredicate
        (fun left right ↦ H.Adj (left i) (right j))

/-- Transported coherent cylinder elements yield the semantic cylinder
transport package used by full-width extraction. -/
theorem cylinderTransport_of_coherentCylinderTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q)
    (T : CoherentCylinderTransport G H P Q E) :
    CylinderTransport G H P Q E := by
  constructor
  · intro i j
    exact predicateTransport_of_coherentLinearEquiv_map
      P Q E
      (fun left right ↦ left i = right j)
      (fun left right ↦ left i = right j)
      (T.equalityCompatibleP i j)
      (T.equalityCompatibleQ i j)
      (T.equalityMap i j)
  · intro i j
    exact predicateTransport_of_coherentLinearEquiv_map
      P Q E
      (fun left right ↦ G.Adj (left i) (right j))
      (fun left right ↦ H.Adj (left i) (right j))
      (T.adjacencyCompatibleP i j)
      (T.adjacencyCompatibleQ i j)
      (T.adjacencyMap i j)

/-- Equal-order finite graphs are isomorphic once all full-width equality and
adjacency cylinder elements are transported by one algebraic color
equivalence.  This theorem also covers the empty case: equal cardinality then
forces both vertex types to be empty, and the extracted equivalence is the
unique empty equivalence. -/
theorem isomorphic_of_coherentCylinderTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q)
    (T : CoherentCylinderTransport G H P Q E) :
    Nonempty (G ≃g H) := by
  exact isomorphic_of_cylinderTransport G H hcard P Q E
    (cylinderTransport_of_coherentCylinderTransport G H P Q E T)

/-- Raw ambient-matrix form of coherent cylinder transport.  This is useful
when a tuple-frame bridge realizes transported coherent elements directly as
0--1 predicate matrices. -/
structure CoherentCylinderMatrixTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q) : Prop where
  equalityCompatibleP : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible P
      (fun left right ↦ left i = right j)
  equalityCompatibleQ : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible Q
      (fun left right ↦ left i = right j)
  equalityMatrixMap : ∀ i j : Fin (Fintype.card X),
    ((E.coherentLinearEquiv
        (P.coherentPredicate (fun left right ↦ left i = right j)) :
          Q.coherentAlgebra) :
        Matrix (TupleCarrier (Fintype.card X) Y)
          (TupleCarrier (Fintype.card X) Y) ℝ) =
      predicateMatrix (fun left right ↦ left i = right j)
  adjacencyCompatibleP : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible P
      (fun left right ↦ G.Adj (left i) (right j))
  adjacencyCompatibleQ : ∀ i j : Fin (Fintype.card X),
    PairPredicateCompatible Q
      (fun left right ↦ H.Adj (left i) (right j))
  adjacencyMatrixMap : ∀ i j : Fin (Fintype.card X),
    ((E.coherentLinearEquiv
        (P.coherentPredicate
          (fun left right ↦ G.Adj (left i) (right j))) :
          Q.coherentAlgebra) :
        Matrix (TupleCarrier (Fintype.card X) Y)
          (TupleCarrier (Fintype.card X) Y) ℝ) =
      predicateMatrix
        (fun left right ↦ H.Adj (left i) (right j))

/-- Raw predicate-matrix identities yield semantic cylinder transport. -/
theorem cylinderTransport_of_coherentCylinderMatrixTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q)
    (T : CoherentCylinderMatrixTransport G H P Q E) :
    CylinderTransport G H P Q E := by
  constructor
  · intro i j
    exact predicateTransport_of_coherentLinearEquiv_matrix_eq
      P Q E
      (fun left right ↦ left i = right j)
      (fun left right ↦ left i = right j)
      (T.equalityCompatibleP i j)
      (T.equalityCompatibleQ i j)
      (T.equalityMatrixMap i j)
  · intro i j
    exact predicateTransport_of_coherentLinearEquiv_matrix_eq
      P Q E
      (fun left right ↦ G.Adj (left i) (right j))
      (fun left right ↦ H.Adj (left i) (right j))
      (T.adjacencyCompatibleP i j)
      (T.adjacencyCompatibleQ i j)
      (T.adjacencyMatrixMap i j)

/-- Matrix-level cylinder identities imply graph isomorphism under the same
honest equal-cardinality premise used by semantic full-width extraction. -/
theorem isomorphic_of_coherentCylinderMatrixTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q)
    (T : CoherentCylinderMatrixTransport G H P Q E) :
    Nonempty (G ≃g H) := by
  exact isomorphic_of_cylinderTransport G H hcard P Q E
    (cylinderTransport_of_coherentCylinderMatrixTransport G H P Q E T)

end ILGTower.FullWidthCylinderExtraction
