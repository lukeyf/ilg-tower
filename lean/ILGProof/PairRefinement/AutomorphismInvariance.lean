import ILGProof.PairRefinement.IsoInvariance
import ILGProof.PairRefinement.BridgeForward

/-!
# Automorphism invariance at a common stable round

Exact joint pair refinement is equivariant under graph isomorphism at every
round.  This file specializes that fact to the common stable partitions used
by backward transfer.  In particular, a graph automorphism fixes the stable
color of every ordered pair after applying the automorphism to both entries.
-/

set_option autoImplicit false

namespace ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y]

/-- An automorphism of the left graph preserves every color in the common
stable partition chosen for a pair of graphs. -/
theorem commonStablePartitionLeft_color_automorphism
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G ≃g G) (x y : X) :
    (commonStablePartitionLeft
        (graphInitialColor G) (graphInitialColor H)).color (e x) (e y) =
      (commonStablePartitionLeft
        (graphInitialColor G) (graphInitialColor H)).color x y := by
  apply Subtype.ext
  exact iteratedExactRefinement_equiv e.toEquiv
    (graphInitialColor G) (graphInitialColor G)
    (graphInitialColor_iso e)
    (commonStabilizationRound
      (graphInitialColor G) (graphInitialColor H)) x y

/-- An automorphism of the right graph preserves every color in the common
stable partition chosen for a pair of graphs. -/
theorem commonStablePartitionRight_color_automorphism
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : H ≃g H) (x y : Y) :
    (commonStablePartitionRight
        (graphInitialColor G) (graphInitialColor H)).color (e x) (e y) =
      (commonStablePartitionRight
        (graphInitialColor G) (graphInitialColor H)).color x y := by
  apply Subtype.ext
  exact iteratedExactRefinement_equiv e.toEquiv
    (graphInitialColor H) (graphInitialColor H)
    (graphInitialColor_iso e)
    (commonStabilizationRound
      (graphInitialColor G) (graphInitialColor H)) x y

/-- In particular, an automorphism preserves the diagonal stable color of
each vertex. -/
theorem commonStablePartitionLeft_diagonalColor_automorphism
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : G ≃g G) (x : X) :
    (commonStablePartitionLeft
        (graphInitialColor G) (graphInitialColor H)).color (e x) (e x) =
      (commonStablePartitionLeft
        (graphInitialColor G) (graphInitialColor H)).color x x :=
  commonStablePartitionLeft_color_automorphism G H e x x

/-- Right-side diagonal counterpart. -/
theorem commonStablePartitionRight_diagonalColor_automorphism
    (G : SimpleGraph X) (H : SimpleGraph Y)
    (e : H ≃g H) (x : Y) :
    (commonStablePartitionRight
        (graphInitialColor G) (graphInitialColor H)).color (e x) (e x) =
      (commonStablePartitionRight
        (graphInitialColor G) (graphInitialColor H)).color x x :=
  commonStablePartitionRight_color_automorphism G H e x x

end ILGProof.PairRefinement
