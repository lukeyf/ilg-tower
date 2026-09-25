import ILGProof.BackwardTransfer.Theorem1ThreeWL
import ILGTower.Graph.IteratedLineGraph

/-!
# Formal target and checked backward-transfer interface

This module gives the unrestricted Line-WL Tower result a precise Lean type.
The target is deliberately a `def`, not an asserted theorem.  The module also
adapts the already checked one-step backward-transfer theorem to the packaged
line-tower representation and proves elementary cumulative/depth lemmas.
-/

set_option autoImplicit false

namespace ILGTower

open ILGProof.BackwardTransfer ILGProof.Framework ILGProof.PairRefinement

universe u v w

/-- Stable paper-3-WL equivalence, in the shared exact-signature encoding
whose equivalence to all-round tuple refinement is proved in `ILGProof`. -/
def ThreeWLEquivalent (G : FiniteSimpleGraph.{u})
    (H : FiniteSimpleGraph.{v}) : Prop :=
  StableGraphTupleRefinementEquivalent (k := 3) G.graph H.graph

namespace ThreeWLEquivalent

/-- Graph isomorphism implies paper-3-WL equivalence.  Keeping this adapter
at the packaged-graph level avoids repeatedly unpacking exact pair
refinement when component carriers are reindexed by graph isomorphisms. -/
theorem of_iso {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (e : G.graph ≃g H.graph) : ThreeWLEquivalent G H := by
  unfold ThreeWLEquivalent
  rw [stableGraphTupleRefinementEquivalent_iff_exact]
  exact tupleThreeEquivalent_of_pairRefinementEquivalent
    (exactGraphPairRefinementEquivalent_of_iso e)

theorem refl (G : FiniteSimpleGraph.{u}) : ThreeWLEquivalent G G := by
  unfold ThreeWLEquivalent
  exact ⟨0, fun _ ↦ rfl⟩

theorem symm {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    (h : ThreeWLEquivalent G H) : ThreeWLEquivalent H G := by
  unfold ThreeWLEquivalent at h ⊢
  rcases h with ⟨T, hT⟩
  exact ⟨T, fun d ↦ (hT d).symm⟩

theorem trans {G : FiniteSimpleGraph.{u}} {H : FiniteSimpleGraph.{v}}
    {K : FiniteSimpleGraph.{w}}
    (hGH : ThreeWLEquivalent G H) (hHK : ThreeWLEquivalent H K) :
    ThreeWLEquivalent G K := by
  unfold ThreeWLEquivalent at hGH hHK ⊢
  rw [stableGraphTupleRefinementEquivalent_iff_exact] at hGH hHK ⊢
  exact fun t ↦ (hGH t).trans (hHK t)

end ThreeWLEquivalent

/-- Paper-3-WL equivalence at exactly line depth `r`. -/
noncomputable def LevelThreeWLEquivalent (r : Nat)
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ThreeWLEquivalent (G.iteratedLineGraph r) (H.iteratedLineGraph r)

/-- The safe computational signature through line depth `R`. -/
noncomputable def CumulativeThreeWLEquivalent (R : Nat)
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ∀ r, r ≤ R → LevelThreeWLEquivalent r G H

/-- Indistinguishability by paper-3-WL at every finite line depth. -/
noncomputable def AllDepthThreeWLEquivalent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ∀ r, LevelThreeWLEquivalent r G H

/-- **Formal target statement.** Every pair of finite simple graphs that is
paper-3-WL equivalent at every finite line depth is isomorphic.

This declaration only defines the proposition to be proved.  It does not
assert the proposition and introduces no axiom. -/
noncomputable def LineWLTowerStatement : Prop :=
  ∀ (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}),
    AllDepthThreeWLEquivalent G H → G.Isomorphic H

@[simp]
theorem levelThreeWLEquivalent_zero
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    LevelThreeWLEquivalent 0 G H ↔ ThreeWLEquivalent G H := by
  rfl

theorem allDepthThreeWLEquivalent_iff_all_cumulative
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    AllDepthThreeWLEquivalent G H ↔
      ∀ R, CumulativeThreeWLEquivalent R G H := by
  constructor
  · intro h R r _hr
    exact h r
  · intro h r
    exact h r r (Nat.le_refl r)

/-- Checked adapter to the backward-transfer theorem of Yang (2026): on connected
Whitney-general roots, paper-3-WL equivalence of the line graphs implies
paper-3-WL equivalence of the roots. -/
theorem threeWLEquivalent_of_lineGraph_of_whitneyGeneral
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hG : WhitneyGeneral G.graph) (hH : WhitneyGeneral H.graph)
    (hLine : ThreeWLEquivalent G.lineGraph H.lineGraph) :
    ThreeWLEquivalent G H := by
  classical
  have hFintypeG : FiniteSimpleGraph.instFintypeVertex G.lineGraph =
      G.graph.fintypeEdgeSet :=
    Subsingleton.elim _ _
  have hFintypeH : FiniteSimpleGraph.instFintypeVertex H.lineGraph =
      H.graph.fintypeEdgeSet :=
    Subsingleton.elim _ _
  unfold ThreeWLEquivalent at hLine ⊢
  rw [hFintypeG, hFintypeH] at hLine
  exact backwardTransfer_stableSeparateCoordinateThreeWL
    G.graph H.graph hG hH (by
      simpa only [FiniteSimpleGraph.lineGraph] using hLine)

/-- One checked backward step at an arbitrary level of the line tower. -/
theorem levelThreeWLEquivalent_of_succ_of_whitneyGeneral
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (r : Nat)
    (hG : WhitneyGeneral (G.iteratedLineGraph r).graph)
    (hH : WhitneyGeneral (H.iteratedLineGraph r).graph)
    (hSucc : LevelThreeWLEquivalent (r + 1) G H) :
    LevelThreeWLEquivalent r G H := by
  exact threeWLEquivalent_of_lineGraph_of_whitneyGeneral
    (G.iteratedLineGraph r) (H.iteratedLineGraph r) hG hH hSucc

/-- Iterating the checked backward step recovers root paper-3-WL equivalence
whenever every earlier level is Whitney-general.  This is a useful verified
subtheorem, but it is weaker than `LineWLTowerStatement`: its conclusion is
root WL equivalence, not graph isomorphism. -/
theorem threeWLEquivalent_of_level_of_all_whitneyGeneral
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat)
    (hGeneral : ∀ r, r < R →
      WhitneyGeneral (G.iteratedLineGraph r).graph ∧
        WhitneyGeneral (H.iteratedLineGraph r).graph)
    (hLevel : LevelThreeWLEquivalent R G H) :
    ThreeWLEquivalent G H := by
  induction R with
  | zero => simpa using hLevel
  | succ R ih =>
      apply ih
      · intro r hr
        exact hGeneral r (Nat.lt_trans hr (Nat.lt_succ_self R))
      · exact levelThreeWLEquivalent_of_succ_of_whitneyGeneral
          G H R (hGeneral R (Nat.lt_succ_self R)).1
          (hGeneral R (Nat.lt_succ_self R)).2 hLevel

end ILGTower
