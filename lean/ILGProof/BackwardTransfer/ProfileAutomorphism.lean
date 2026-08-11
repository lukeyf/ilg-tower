import ILGProof.BackwardTransfer.RootProfiles
import ILGProof.BackwardTransfer.LineBridge
import ILGProof.PairRefinement.AutomorphismInvariance

/-!
# Root-profile invariance under automorphisms

A root automorphism induces an automorphism of its line graph.  Stable line
colors are automorphism invariant, so the induced permutation of root edges
preserves every diagonal edge fiber and hence every coordinate of the root
star profile.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement
open ILGProof.PairRefinement.StablePairPartition

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- A root automorphism preserves the diagonal stable line color of every
root edge on the left side of the canonical common partition. -/
theorem linePartitionG_vertexColor_automorphism
    (e : G ≃g G) (edge : G.edgeSet) :
    (LinePartitionG G H).vertexColor (e.mapEdgeSet edge) =
      (LinePartitionG G H).vertexColor edge := by
  change
    (LinePartitionG G H).color (e.lineGraph edge) (e.lineGraph edge) =
      (LinePartitionG G H).color edge edge
  exact
    commonStablePartitionLeft_diagonalColor_automorphism
      G.lineGraph H.lineGraph e.lineGraph edge

/-- Right-side counterpart. -/
theorem linePartitionH_vertexColor_automorphism
    (e : H ≃g H) (edge : H.edgeSet) :
    (LinePartitionH G H).vertexColor (e.mapEdgeSet edge) =
      (LinePartitionH G H).vertexColor edge := by
  change
    (LinePartitionH G H).color (e.lineGraph edge) (e.lineGraph edge) =
      (LinePartitionH G H).color edge edge
  exact
    commonStablePartitionRight_diagonalColor_automorphism
      G.lineGraph H.lineGraph e.lineGraph edge

/-- A root automorphism preserves every coordinate of the left root's star
profile. -/
theorem starProfile_linePartitionG_automorphism
    (e : G ≃g G) (x : X)
    (alpha : FiberColor (LinePartitionG G H)) :
    starProfile G (LinePartitionG G H) (e x) alpha =
      starProfile G (LinePartitionG G H) x alpha := by
  classical
  unfold starProfile edgeFiber
  symm
  apply Finset.card_equiv e.mapEdgeSet
  intro edge
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hfiber, hx⟩
    refine ⟨?_, ?_⟩
    · rw [linePartitionG_vertexColor_automorphism G H e edge]
      exact hfiber
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hx
  · rintro ⟨hfiber, hx⟩
    refine ⟨?_, ?_⟩
    · rw [linePartitionG_vertexColor_automorphism G H e edge] at hfiber
      exact hfiber
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hx

/-- A root automorphism preserves every coordinate of the right root's star
profile. -/
theorem starProfile_linePartitionH_automorphism
    (e : H ≃g H) (x : Y)
    (alpha : FiberColor (LinePartitionH G H)) :
    starProfile H (LinePartitionH G H) (e x) alpha =
      starProfile H (LinePartitionH G H) x alpha := by
  classical
  unfold starProfile edgeFiber
  symm
  apply Finset.card_equiv e.mapEdgeSet
  intro edge
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hfiber, hx⟩
    refine ⟨?_, ?_⟩
    · rw [linePartitionH_vertexColor_automorphism G H e edge]
      exact hfiber
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hx
  · rintro ⟨hfiber, hx⟩
    refine ⟨?_, ?_⟩
    · rw [linePartitionH_vertexColor_automorphism G H e edge] at hfiber
      exact hfiber
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hx

end ILGProof.BackwardTransfer
