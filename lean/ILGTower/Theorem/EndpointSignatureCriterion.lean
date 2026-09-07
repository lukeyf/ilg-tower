import ILGTower.Theorem.EndpointSignatureReduction
import ILGTower.Graph.PathLineExtinction
import ILGTower.Graph.LineGraphClawFree

/-!
# Unconditional endpoint signature criterion

The all-graph one-step theorem repairs exactly isolates and claws.  The
path-extinction law reads every positive-depth isolate count from the root;
line graphs have no claw components.  Together these discharge the explicit
descent premise of `EndpointSignatureReduction` for every finite graph pair.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.EndpointSignatureCriterion

open EndpointSignatureReduction AllGraphBackwardTransfer
open PathLineExtinction LineGraphClawFree

universe u v

/-- The concrete loss ledger suffices at every step, with no assumed
backward-descent principle. -/
theorem lossResolvedTowerDescent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    LossResolvedTowerDescent G H := by
  intro n hLoss hLine
  cases n with
  | zero =>
      exact threeWLEquivalent_of_line_and_loss_counts G H hLine hLoss.1 hLoss.2
  | succ n =>
      apply threeWLEquivalent_of_line_and_loss_counts
        (G.iteratedLineGraph (n + 1)) (H.iteratedLineGraph (n + 1)) hLine
      · rw [isolateMultiplicity_at_depth, isolateMultiplicity_at_depth]
        exact hLoss
      · rw [clawComponentMultiplicity_iteratedLineGraph_succ_eq_zero,
          clawComponentMultiplicity_iteratedLineGraph_succ_eq_zero]

/-- **One top-level WL run plus the root loss ledger.**  For arbitrary
finite simple graphs, the top signature and root path/claw counts induce
exactly the same equivalence relation as the complete finite tower prefix. -/
theorem cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat) :
    CumulativeThreeWLEquivalent R G H ↔
      LevelThreeWLEquivalent R G H ∧ RootLossLedger R G H :=
  EndpointSignatureReduction.cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger
    G H (lossResolvedTowerDescent G H) R

/-- The retained root signature itself supplies every later loss count. -/
theorem rootAnchoredTowerDescent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) :
    RootAnchoredTowerDescent G H := by
  intro n hRoot hTop
  apply lossResolvedTowerDescent G H n _ hTop
  exact towerStepLossAgreement_of_rootLossLedger G H (n + 1) n
    (rootLossLedger_of_levelZero G H (n + 1) hRoot) (Nat.lt_succ_self n)

/-- **Root and top endpoints.**  Root and top stable paper-3-WL signatures
recover the entire intervening finite tower, on all finite simple graphs. -/
theorem cumulativeThreeWLEquivalent_iff_root_and_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) (R : Nat) :
    CumulativeThreeWLEquivalent R G H ↔
      LevelThreeWLEquivalent 0 G H ∧ LevelThreeWLEquivalent R G H :=
  EndpointSignatureReduction.cumulativeThreeWLEquivalent_iff_root_and_top
    G H (rootAnchoredTowerDescent G H) R

end ILGTower.EndpointSignatureCriterion
