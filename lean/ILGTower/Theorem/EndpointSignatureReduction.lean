import ILGTower.Theorem.Statement
import ILGTower.WL.ExceptionalComponentMultiplicity
import ILGTower.WL.PathComponentMultiplicity

/-!
# Endpoint-only cumulative-signature bookkeeping

This module isolates the exact logical reduction behind an endpoint-only
tower readout.  If equality at the anchor level, together with equality one
level above `n`, always repairs the possible loss at level `n`, then the
anchor and the highest signature imply every signature between them.

For the graph application, the intended anchor is depth zero.  The all-graph
one-step criterion says that positive-depth descent can fail only through
components that disappear, while root paper-3-WL fixes their path-component
multiplicities.  That graph-specific discharge is deliberately exposed as
`RootAnchoredTowerDescent`; no backward theorem is hidden here.
-/

set_option autoImplicit false

noncomputable section

namespace ILGTower.EndpointSignatureReduction

universe u v

/-! ## Abstract endpoint reduction -/

/-- A proposition sequence descends when its zeroth member is retained as an
anchor: the anchor and level `n+1` recover level `n`. -/
def AnchorDescending (P : Nat → Prop) : Prop :=
  ∀ n, P 0 → P (n + 1) → P n

/-- Under anchored descent, the zeroth and highest propositions imply the
entire finite prefix. -/
theorem all_le_of_anchor_and_top
    (P : Nat → Prop) (hDescending : AnchorDescending P) :
    ∀ R, P 0 → P R → ∀ n, n ≤ R → P n := by
  intro R
  induction R with
  | zero =>
      intro h0 _hTop n hn
      have hn0 : n = 0 := by omega
      simpa only [hn0] using h0
  | succ R ih =>
      intro h0 hTop n hn
      by_cases hTopLevel : n = R + 1
      · simpa only [hTopLevel] using hTop
      · have hPrevious : P R := hDescending R h0 hTop
        exact ih h0 hPrevious n (by omega)

/-- Exact endpoint characterization of an anchored finite prefix. -/
theorem all_le_iff_anchor_and_top
    (P : Nat → Prop) (hDescending : AnchorDescending P) (R : Nat) :
    (∀ n, n ≤ R → P n) ↔ P 0 ∧ P R := by
  constructor
  · intro h
    exact ⟨h 0 (Nat.zero_le R), h R (Nat.le_refl R)⟩
  · rintro ⟨h0, hR⟩
    exact all_le_of_anchor_and_top P hDescending R h0 hR

/-- A proposition sequence descends when an explicit loss certificate for
step `n` and level `n+1` recover level `n`. -/
def LossResolvedDescending (P Loss : Nat → Prop) : Prop :=
  ∀ n, Loss n → P (n + 1) → P n

/-- The top proposition and a finite ledger resolving every lower loss imply
the entire prefix. -/
theorem all_le_of_top_and_lossLedger
    (P Loss : Nat → Prop)
    (hDescending : LossResolvedDescending P Loss) :
    ∀ R, P R → (∀ n, n < R → Loss n) → ∀ n, n ≤ R → P n := by
  intro R
  induction R with
  | zero =>
      intro hTop _hLoss n hn
      have hn0 : n = 0 := by omega
      simpa only [hn0] using hTop
  | succ R ih =>
      intro hTop hLoss n hn
      by_cases hTopLevel : n = R + 1
      · simpa only [hTopLevel] using hTop
      · have hPrevious : P R :=
          hDescending R (hLoss R (Nat.lt_succ_self R)) hTop
        exact ih hPrevious
          (fun k hk ↦ hLoss k (Nat.lt_trans hk (Nat.lt_succ_self R)))
          n (by omega)

/-! ## Tower specializations -/

/-- Root-anchored descent for one graph pair.  This is the precise local
statement supplied by the all-graph one-step criterion once the root-fixed
path multiplicities are available. -/
def RootAnchoredTowerDescent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ∀ n,
    LevelThreeWLEquivalent 0 G H →
    LevelThreeWLEquivalent (n + 1) G H →
    LevelThreeWLEquivalent n G H

/-- If root-anchored descent holds, the root and top signatures are exactly
equivalent to the full cumulative signature through that top depth. -/
theorem cumulativeThreeWLEquivalent_iff_root_and_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hDescending : RootAnchoredTowerDescent G H) (R : Nat) :
    CumulativeThreeWLEquivalent R G H ↔
      LevelThreeWLEquivalent 0 G H ∧
        LevelThreeWLEquivalent R G H := by
  exact all_le_iff_anchor_and_top
    (fun n ↦ LevelThreeWLEquivalent n G H) hDescending R

/-- The analogous anchor at depth one.  This can recover every positive
depth, but says nothing about the root signature. -/
def FirstLineAnchoredTowerDescent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ∀ n,
    LevelThreeWLEquivalent 1 G H →
    LevelThreeWLEquivalent (n + 2) G H →
    LevelThreeWLEquivalent (n + 1) G H

/-- With first-line anchored descent, the depth-one and top signatures
recover exactly the positive-depth part of the cumulative signature. -/
theorem positivePrefix_iff_first_and_top
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hDescending : FirstLineAnchoredTowerDescent G H)
    (R : Nat) (hR : 1 ≤ R) :
    (∀ n, 1 ≤ n → n ≤ R → LevelThreeWLEquivalent n G H) ↔
      LevelThreeWLEquivalent 1 G H ∧
        LevelThreeWLEquivalent R G H := by
  let P : Nat → Prop := fun n ↦ LevelThreeWLEquivalent (n + 1) G H
  have hPDescending : AnchorDescending P := by
    intro n hFirst hTop
    exact hDescending n hFirst hTop
  constructor
  · intro h
    exact ⟨h 1 (Nat.le_refl 1) hR,
      h R hR (Nat.le_refl R)⟩
  · rintro ⟨hFirst, hTop⟩
    have hTop' : P (R - 1) := by
      change LevelThreeWLEquivalent (R - 1 + 1) G H
      simpa only [Nat.sub_add_cancel hR] using hTop
    have hAll := all_le_of_anchor_and_top
      P hPDescending (R - 1) hFirst hTop'
    intro n hn1 hnR
    have hAt := hAll (n - 1) (by omega)
    change LevelThreeWLEquivalent (n - 1 + 1) G H at hAt
    simpa only [Nat.sub_add_cancel hn1] using hAt

/-! ## The graph-specific loss ledger -/

open ILGTower.ExceptionalComponentMultiplicity
open ILGTower.PathComponentMultiplicity

/-- The cheap root-side ledger through depth `R`: the claw-component count
and the multiplicity of every path `P_m` for `1 ≤ m ≤ R`. -/
def RootLossLedger
    (R : Nat) (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  clawComponentMultiplicity G = clawComponentMultiplicity H ∧
    ∀ m, 1 ≤ m → m ≤ R →
      pathComponentMultiplicity G m = pathComponentMultiplicity H m

/-- The exact information needed to repair one backward step.  At the root
this is equality of isolates (`P₁`) and claws.  At positive step `n+1`, line
graphs have no claw components and only the root `P_(n+2)` multiplicity can
be lost. -/
def TowerStepLossAgreement
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Nat → Prop
  | 0 =>
      pathComponentMultiplicity G 1 = pathComponentMultiplicity H 1 ∧
        clawComponentMultiplicity G = clawComponentMultiplicity H
  | n + 1 =>
      pathComponentMultiplicity G (n + 2) =
        pathComponentMultiplicity H (n + 2)

/-- The all-graph one-step criterion, packaged only in the direction needed
by endpoint compression.  It remains an explicit premise until that
criterion's path-extinction form is fully formalized in Lean. -/
def LossResolvedTowerDescent
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v}) : Prop :=
  ∀ n,
    TowerStepLossAgreement G H n →
    LevelThreeWLEquivalent (n + 1) G H →
    LevelThreeWLEquivalent n G H

/-- Root paper-3-WL supplies the entire finite loss ledger: the checked
component matching and nonprolific rigidity preserve every path multiplicity
and the claw multiplicity, including repeated components. -/
theorem rootLossLedger_of_levelZero
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (R : Nat) (hRoot : LevelThreeWLEquivalent 0 G H) :
    RootLossLedger R G H := by
  have hThree : ThreeWLEquivalent G H :=
    (levelThreeWLEquivalent_zero G H).1 hRoot
  refine ⟨clawComponentMultiplicity_eq_of_threeWLEquivalent hThree,
    ?_⟩
  intro m hm _hmR
  exact pathComponentMultiplicity_eq_of_threeWLEquivalent hThree m hm

/-- A ledger through `R` supplies every step certificate strictly below
`R`. -/
theorem towerStepLossAgreement_of_rootLossLedger
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (R n : Nat) (hLedger : RootLossLedger R G H) (hn : n < R) :
    TowerStepLossAgreement G H n := by
  cases n with
  | zero =>
      exact ⟨hLedger.2 1 (Nat.le_refl 1) (by omega), hLedger.1⟩
  | succ n =>
      exact hLedger.2 (n + 2) (by omega) (by omega)

/-- **Single top-level paper-3-WL run.**  Assuming the loss-resolved form of
the all-graph one-step criterion, the full cumulative equality partition
through depth `R` is exactly the top paper-3-WL signature together with the
linear-time root loss ledger. -/
theorem cumulativeThreeWLEquivalent_iff_top_and_rootLossLedger
    (G : FiniteSimpleGraph.{u}) (H : FiniteSimpleGraph.{v})
    (hDescending : LossResolvedTowerDescent G H)
    (R : Nat) :
    CumulativeThreeWLEquivalent R G H ↔
      LevelThreeWLEquivalent R G H ∧ RootLossLedger R G H := by
  constructor
  · intro hCumulative
    exact ⟨hCumulative R (Nat.le_refl R),
      rootLossLedger_of_levelZero G H R
        (hCumulative 0 (Nat.zero_le R))⟩
  · rintro ⟨hTop, hLedger⟩
    apply all_le_of_top_and_lossLedger
      (fun n ↦ LevelThreeWLEquivalent n G H)
      (TowerStepLossAgreement G H) hDescending R hTop
    intro n hn
    exact towerStepLossAgreement_of_rootLossLedger
      G H R n hLedger hn

end ILGTower.EndpointSignatureReduction
