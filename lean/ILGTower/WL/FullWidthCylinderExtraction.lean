import ILGTower.Algebra.TupleBlockInflation
import ILGTower.Graph.IteratedLineGraph
import ILGProof.PairRefinement.Bridge

/-!
# Full-width extraction from transported coordinate cylinders

At the final tuple-frame stage, the tower compiler is meant to produce an
algebraic color equivalence on two full-width tuple carriers that transports
every cross-coordinate equality and adjacency cylinder.  This module proves
the finite extraction step from exactly that data.

Choose the source tuple that enumerates every source vertex.  Its transported
diagonal color has a target representative pair.  The equality cylinders make
that pair diagonal and make its first tuple injective; equal finite orders make
the tuple bijective.  The adjacency cylinders then show that this bijection is
a graph isomorphism.

No tuple frame, quotient bridge, or cylinder transport is constructed here.
Those remain explicit inputs rather than hidden high-closure assumptions.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.FullWidthCylinderExtraction

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition
open ILGTower.Algebra.TupleBlockInflation

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y]

/-- The exact output needed from a transported full-width tuple frame:
all cross-coordinate equality and graph-adjacency predicates are transported
by one algebraic equivalence of tuple-pair colors. -/
structure CylinderTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q) : Prop where
  equalityCoordinate : ∀ i j : Fin (Fintype.card X),
    PredicateTransport E
      (fun left right ↦ left i = right j)
      (fun left right ↦ left i = right j)
  adjacencyCoordinate : ∀ i j : Fin (Fintype.card X),
    PredicateTransport E
      (fun left right ↦ G.Adj (left i) (right j))
      (fun left right ↦ H.Adj (left i) (right j))

/-- Predicate transport can be evaluated at an arbitrary source pair and the
chosen representative of its transported color. -/
private theorem predicateTransport_actual_iff_targetRepresentative
    {A B C D : Type*} [Fintype A] [Fintype B]
    [DecidableEq C] [DecidableEq D]
    {P : StablePairPartition A C} {Q : StablePairPartition B D}
    {E : AlgebraicColorEquiv P Q}
    {q : A → A → Prop} {r : B → B → Prop}
    (T : PredicateTransport E q r) (a b : A) :
    q a b ↔
      r (Q.representative (E.colorEquiv (P.color a b))).1
        (Q.representative (E.colorEquiv (P.color a b))).2 := by
  exact
    (T.left_compatible.iff_of_color_eq
      (P.color_representative (P.color a b)).symm).trans
      (T.representative_iff (P.color a b))

/-- **Specialized finite high-closure extraction.**  Equal graph orders and
transport of all full-width equality/adjacency cylinders determine a graph
isomorphism. -/
theorem isomorphic_of_cylinderTransport
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (hcard : Fintype.card X = Fintype.card Y)
    {C D : Type*} [Fintype C] [Fintype D]
    [DecidableEq C] [DecidableEq D]
    (P : StablePairPartition (TupleCarrier (Fintype.card X) X) C)
    (Q : StablePairPartition (TupleCarrier (Fintype.card X) Y) D)
    (E : AlgebraicColorEquiv P Q)
    (T : CylinderTransport G H P Q E) :
    Nonempty (G ≃g H) := by
  classical
  let enumerateX : Fin (Fintype.card X) ≃ X :=
    (Fintype.equivFin X).symm
  let sourceTuple : TupleCarrier (Fintype.card X) X :=
    fun i ↦ enumerateX i
  let targetPair :=
    Q.representative (E.colorEquiv (P.color sourceTuple sourceTuple))
  let targetTuple : TupleCarrier (Fintype.card X) Y := targetPair.1
  have hTargetPair : targetPair.1 = targetPair.2 := by
    funext i
    have hEq :=
      predicateTransport_actual_iff_targetRepresentative
        (T.equalityCoordinate i i) sourceTuple sourceTuple
    exact hEq.mp rfl
  have hTargetTupleInjective : Function.Injective targetTuple := by
    intro i j hij
    apply enumerateX.injective
    have hEq :=
      predicateTransport_actual_iff_targetRepresentative
        (T.equalityCoordinate i j) sourceTuple sourceTuple
    apply hEq.mpr
    change targetPair.1 i = targetPair.2 j
    rw [← hTargetPair]
    exact hij
  have hTargetTupleBijective : Function.Bijective targetTuple :=
    (Fintype.bijective_iff_injective_and_card targetTuple).2
      ⟨hTargetTupleInjective, by simpa using hcard⟩
  let enumerateY : Fin (Fintype.card X) ≃ Y :=
    Equiv.ofBijective targetTuple hTargetTupleBijective
  let vertexEquiv : X ≃ Y := enumerateX.symm.trans enumerateY
  refine ⟨{
    toEquiv := vertexEquiv
    map_rel_iff' := ?_
  }⟩
  intro x y
  let i : Fin (Fintype.card X) := enumerateX.symm x
  let j : Fin (Fintype.card X) := enumerateX.symm y
  have hAdj := predicateTransport_actual_iff_targetRepresentative
    (T.adjacencyCoordinate i j) sourceTuple sourceTuple
  have hSourceI : sourceTuple i = x := by
    simp [sourceTuple, i, enumerateX]
  have hSourceJ : sourceTuple j = y := by
    simp [sourceTuple, j, enumerateX]
  have hTargetI : vertexEquiv x = targetPair.1 i := by
    simp [vertexEquiv, enumerateY, targetTuple, i]
  have hTargetJ : vertexEquiv y = targetPair.2 j := by
    rw [← hTargetPair]
    simp [vertexEquiv, enumerateY, targetTuple, j]
  simpa only [hSourceI, hSourceJ, hTargetI, hTargetJ] using hAdj.symm

end ILGTower.FullWidthCylinderExtraction
