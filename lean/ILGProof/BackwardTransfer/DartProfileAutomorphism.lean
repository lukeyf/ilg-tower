import ILGProof.BackwardTransfer.K4Exhaustion
import ILGProof.BackwardTransfer.DartProfileRecovery

/-!
# Dart-profile invariance under root automorphisms

A root automorphism maps the endpoint wing of a root edge bijectively onto
the corresponding endpoint wing of the image edge.  Stable pair colors of
the line graph are automorphism invariant, so every dart-profile coordinate
is preserved.  The exhausted-`K₄` corollaries specialize this to the swap of
the two endpoints of one displayed edge.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer

open ILGProof.PairRefinement

universe u v

variable {X : Type u} {Y : Type v}
variable [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
variable (G : SimpleGraph X) (H : SimpleGraph Y)
variable [DecidableRel G.Adj] [DecidableRel H.Adj]

/-- A left-root automorphism preserves every coordinate of a dart profile. -/
theorem dartProfile_linePartitionG_automorphism
    (e : G ≃g G) (u : X) (edge : G.edgeSet) :
    dartProfile G (LinePartitionG G H) (e u) (e.mapEdgeSet edge) =
      dartProfile G (LinePartitionG G H) u edge := by
  classical
  funext rho
  unfold dartProfile
  symm
  apply Finset.card_equiv e.mapEdgeSet
  intro other
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hne, hu, hcolor⟩
    refine ⟨?_, ?_, ?_⟩
    · exact fun h => hne (e.mapEdgeSet.injective h)
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hu
    · change (commonStablePartitionLeft
          (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)).color
        (e.lineGraph edge) (e.lineGraph other) = rho
      rw [commonStablePartitionLeft_color_automorphism
        G.lineGraph H.lineGraph e.lineGraph edge other]
      exact hcolor
  · rintro ⟨hne, hu, hcolor⟩
    refine ⟨?_, ?_, ?_⟩
    · intro h
      subst other
      exact hne rfl
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hu
    · change (commonStablePartitionLeft
          (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)).color
        edge other = rho
      exact (commonStablePartitionLeft_color_automorphism
        G.lineGraph H.lineGraph e.lineGraph edge other).symm.trans hcolor

/-- Right-root counterpart of dart-profile automorphism invariance. -/
theorem dartProfile_linePartitionH_automorphism
    (e : H ≃g H) (u : Y) (edge : H.edgeSet) :
    dartProfile H (LinePartitionH G H) (e u) (e.mapEdgeSet edge) =
      dartProfile H (LinePartitionH G H) u edge := by
  classical
  funext rho
  unfold dartProfile
  symm
  apply Finset.card_equiv e.mapEdgeSet
  intro other
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hne, hu, hcolor⟩
    refine ⟨?_, ?_, ?_⟩
    · exact fun h => hne (e.mapEdgeSet.injective h)
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hu
    · change (commonStablePartitionRight
          (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)).color
        (e.lineGraph edge) (e.lineGraph other) = rho
      rw [commonStablePartitionRight_color_automorphism
        G.lineGraph H.lineGraph e.lineGraph edge other]
      exact hcolor
  · rintro ⟨hne, hu, hcolor⟩
    refine ⟨?_, ?_, ?_⟩
    · intro h
      subst other
      exact hne rfl
    · simpa [SimpleGraph.Iso.mapEdgeSet] using hu
    · change (commonStablePartitionRight
          (graphInitialColor G.lineGraph) (graphInitialColor H.lineGraph)).color
        edge other = rho
      exact (commonStablePartitionRight_color_automorphism
        G.lineGraph H.lineGraph e.lineGraph edge other).symm.trans hcolor

namespace ExhaustedK4Configuration

variable {G} {H} {a b c d : X} {p q r s : Y}

/-- The `K₄` swap fixes the unordered edge `ab`. -/
theorem swapAB_mapEdgeSet_ab
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    (C.swapAB hconnected).mapEdgeSet
        (⟨s(a, b), C.ab⟩ : G.edgeSet) =
      (⟨s(a, b), C.ab⟩ : G.edgeSet) := by
  apply Subtype.ext
  change s(C.swapAB hconnected a, C.swapAB hconnected b) = s(a, b)
  rw [C.swapAB_apply_a hconnected, C.swapAB_apply_b hconnected]
  exact Sym2.eq_swap

/-- In an exhausted left-root `K₄`, the two darts of the displayed edge
`ab` have equal profiles. -/
theorem dartProfile_linePartitionG_a_eq_b_on_ab
    (H : SimpleGraph Y) [DecidableRel H.Adj]
    (C : ExhaustedK4Configuration G a b c d)
    (hconnected : G.Connected) :
    dartProfile G (LinePartitionG G H) a (⟨s(a, b), C.ab⟩ : G.edgeSet) =
      dartProfile G (LinePartitionG G H) b
        (⟨s(a, b), C.ab⟩ : G.edgeSet) := by
  have h := dartProfile_linePartitionG_automorphism G H
    (C.swapAB hconnected) a (⟨s(a, b), C.ab⟩ : G.edgeSet)
  rw [C.swapAB_apply_a hconnected, C.swapAB_mapEdgeSet_ab hconnected] at h
  exact h.symm

/-- Right-root exhausted-`K₄` counterpart. -/
theorem dartProfile_linePartitionH_a_eq_b_on_ab
    (G : SimpleGraph X) [DecidableRel G.Adj]
    (C : ExhaustedK4Configuration H p q r s)
    (hconnected : H.Connected) :
    dartProfile H (LinePartitionH G H) p (⟨s(p, q), C.ab⟩ : H.edgeSet) =
      dartProfile H (LinePartitionH G H) q
        (⟨s(p, q), C.ab⟩ : H.edgeSet) := by
  have h := dartProfile_linePartitionH_automorphism G H
    (C.swapAB hconnected) p (⟨s(p, q), C.ab⟩ : H.edgeSet)
  rw [C.swapAB_apply_a hconnected, C.swapAB_mapEdgeSet_ab hconnected] at h
  exact h.symm

end ExhaustedK4Configuration

end ILGProof.BackwardTransfer
