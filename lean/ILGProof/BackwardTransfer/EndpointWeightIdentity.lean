import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Finite endpoint-weight identities for diagonal extraction

This file isolates the finite bookkeeping used in the diagonal-extraction
lemma.  At a fixed root
vertex and inside a fixed diagonal edge fiber, every incident edge presents
one endpoint dart profile.  A summand whose value is determined by that
profile can therefore be grouped by dart type.

For an unequal fiber there are exactly two types.  Their multiplicities are
recovered from the unsigned row sum `Delta` and signed row sum `Sigma` by

`nPlus = (Delta + Sigma) / 2` and
`nMinus = (Delta - Sigma) / 2`.

The statements below are deliberately graph-free.  The later root-algebra
proof only has to instantiate `edges` with the edges of one fiber incident
with the chosen root vertex.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

noncomputable section

namespace ILGProof.BackwardTransfer
namespace EndpointWeightIdentity

open scoped BigOperators

variable {Edge Dart : Type*}
variable [DecidableEq Edge] [DecidableEq Dart]

/-- The edges of a fixed fiber that are incident with the selected root
vertex.  Keeping this elementary filter explicit makes the connection with
an unsigned incidence row transparent. -/
def fiberIncidentEdges
    (fiber : Finset Edge) (incident : Edge → Prop) : Finset Edge := by
  classical
  exact fiber.filter incident

@[simp]
theorem mem_fiberIncidentEdges
    (fiber : Finset Edge) (incident : Edge → Prop) (edge : Edge) :
    edge ∈ fiberIncidentEdges fiber incident ↔
      edge ∈ fiber ∧ incident edge := by
  classical
  simp [fiberIncidentEdges]

/-- The number of selected incident edges presenting a given dart type. -/
def dartTypeCount
    (edges : Finset Edge) (dart : Edge → Dart) (profile : Dart) : Nat :=
  (edges.filter fun edge => dart edge = profile).card

/-- The unsigned incidence-row sum on the selected incident edges. -/
def unsignedEndpointCount (edges : Finset Edge) : Real :=
  ∑ _edge ∈ edges, (1 : Real)

/-- The signed incidence-row sum obtained by declaring `positive` to have
sign `+1` and the other endpoint type to have sign `-1`. -/
def signedEndpointImbalance
    (edges : Finset Edge) (dart : Edge → Dart) (positive : Dart) : Real :=
  ∑ edge ∈ edges, if dart edge = positive then (1 : Real) else -1

/-- A generic endpoint sum whose edge weight depends only on the presented
dart type. -/
def weightedEndpointSum
    (edges : Finset Edge) (dart : Edge → Dart)
    (coefficient : Dart → Real) : Real :=
  ∑ edge ∈ edges, coefficient (dart edge)

@[simp]
theorem unsignedEndpointCount_eq_card (edges : Finset Edge) :
    unsignedEndpointCount edges = (edges.card : Real) := by
  simp [unsignedEndpointCount]

/-- If the fiber has one endpoint dart type, every profile-determined
weight is one scalar times the unsigned row sum.  This is the equal-fiber
branch in the proof of diagonal extraction. -/
theorem weightedEndpointSum_eq_single_type
    (edges : Finset Edge) (dart : Edge → Dart)
    (coefficient : Dart → Real) (profile : Dart)
    (hType : ∀ edge ∈ edges, dart edge = profile) :
    weightedEndpointSum edges dart coefficient =
      unsignedEndpointCount edges * coefficient profile := by
  classical
  unfold weightedEndpointSum unsignedEndpointCount
  calc
    ∑ edge ∈ edges, coefficient (dart edge) =
        ∑ _edge ∈ edges, coefficient profile := by
      apply Finset.sum_congr rfl
      intro edge hedge
      rw [hType edge hedge]
    _ = (∑ _edge ∈ edges, (1 : Real)) * coefficient profile := by
      simp

/-- Partition a profile-determined endpoint sum into its two dart types.
The hypothesis says that these are the only types occurring at the selected
vertex in the selected fiber. -/
theorem weightedEndpointSum_eq_two_types
    (edges : Finset Edge) (dart : Edge → Dart)
    (coefficient : Dart → Real) {positive negative : Dart}
    (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    weightedEndpointSum edges dart coefficient =
      (dartTypeCount edges dart positive : Real) * coefficient positive +
      (dartTypeCount edges dart negative : Real) * coefficient negative := by
  classical
  let positiveEdges := edges.filter fun edge => dart edge = positive
  let negativeEdges := edges.filter fun edge => dart edge = negative
  have hcomplement :
      edges.filter (fun edge => ¬dart edge = positive) = negativeEdges := by
    ext edge
    simp only [Finset.mem_filter, negativeEdges]
    constructor
    · rintro ⟨hedge, hnot⟩
      exact ⟨hedge, (hTypes edge hedge).resolve_left hnot⟩
    · rintro ⟨hedge, hnegative⟩
      exact ⟨hedge, fun hpositive => hne (hpositive.symm.trans hnegative)⟩
  have hpositiveWeight :
      ∑ edge ∈ positiveEdges, coefficient (dart edge) =
        (positiveEdges.card : Real) * coefficient positive := by
    calc
      ∑ edge ∈ positiveEdges, coefficient (dart edge) =
          ∑ _edge ∈ positiveEdges, coefficient positive := by
        apply Finset.sum_congr rfl
        intro edge hedge
        rw [(Finset.mem_filter.mp hedge).2]
      _ = (positiveEdges.card : Real) * coefficient positive := by simp
  have hnegativeWeight :
      ∑ edge ∈ negativeEdges, coefficient (dart edge) =
        (negativeEdges.card : Real) * coefficient negative := by
    calc
      ∑ edge ∈ negativeEdges, coefficient (dart edge) =
          ∑ _edge ∈ negativeEdges, coefficient negative := by
        apply Finset.sum_congr rfl
        intro edge hedge
        rw [(Finset.mem_filter.mp hedge).2]
      _ = (negativeEdges.card : Real) * coefficient negative := by simp
  calc
    weightedEndpointSum edges dart coefficient =
        ∑ edge ∈ edges, coefficient (dart edge) := rfl
    _ = (∑ edge ∈ positiveEdges, coefficient (dart edge)) +
        ∑ edge ∈ edges.filter (fun edge => ¬dart edge = positive),
          coefficient (dart edge) := by
      exact (Finset.sum_filter_add_sum_filter_not
        edges (fun edge => dart edge = positive)
          (fun edge => coefficient (dart edge))).symm
    _ = (∑ edge ∈ positiveEdges, coefficient (dart edge)) +
        ∑ edge ∈ negativeEdges, coefficient (dart edge) := by
      rw [hcomplement]
    _ = (positiveEdges.card : Real) * coefficient positive +
        (negativeEdges.card : Real) * coefficient negative := by
      rw [hpositiveWeight, hnegativeWeight]
    _ = (dartTypeCount edges dart positive : Real) * coefficient positive +
        (dartTypeCount edges dart negative : Real) * coefficient negative := by
      rfl

/-- The unsigned row sum is the sum of the two dart-type multiplicities. -/
theorem unsignedEndpointCount_eq_add_typeCounts
    (edges : Finset Edge) (dart : Edge → Dart)
    {positive negative : Dart} (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    unsignedEndpointCount edges =
      (dartTypeCount edges dart positive : Real) +
      (dartTypeCount edges dart negative : Real) := by
  have h := weightedEndpointSum_eq_two_types edges dart
    (fun _ => (1 : Real)) hne hTypes
  simpa [weightedEndpointSum, unsignedEndpointCount] using h

/-- The signed row sum is the positive multiplicity minus the negative
multiplicity. -/
theorem signedEndpointImbalance_eq_sub_typeCounts
    (edges : Finset Edge) (dart : Edge → Dart)
    {positive negative : Dart} (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    signedEndpointImbalance edges dart positive =
      (dartTypeCount edges dart positive : Real) -
      (dartTypeCount edges dart negative : Real) := by
  have h := weightedEndpointSum_eq_two_types edges dart
    (fun profile => if profile = positive then (1 : Real) else -1)
    hne hTypes
  rw [sub_eq_add_neg]
  simpa [weightedEndpointSum, signedEndpointImbalance, hne, hne.symm] using h

/-- The `+` dart count is the `Delta+Sigma` average. -/
theorem positiveTypeCount_eq_delta_sigma_average
    (edges : Finset Edge) (dart : Edge → Dart)
    {positive negative : Dart} (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    (dartTypeCount edges dart positive : Real) =
      (unsignedEndpointCount edges +
        signedEndpointImbalance edges dart positive) / 2 := by
  rw [unsignedEndpointCount_eq_add_typeCounts edges dart hne hTypes,
    signedEndpointImbalance_eq_sub_typeCounts edges dart hne hTypes]
  linarith

/-- The `-` dart count is the `Delta-Sigma` average. -/
theorem negativeTypeCount_eq_delta_sigma_average
    (edges : Finset Edge) (dart : Edge → Dart)
    {positive negative : Dart} (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    (dartTypeCount edges dart negative : Real) =
      (unsignedEndpointCount edges -
        signedEndpointImbalance edges dart positive) / 2 := by
  rw [unsignedEndpointCount_eq_add_typeCounts edges dart hne hTypes,
    signedEndpointImbalance_eq_sub_typeCounts edges dart hne hTypes]
  linarith

/-- Final two-type form used in diagonal extraction: every endpoint weight is a linear
combination of the unsigned fiber count `Delta` and the signed imbalance
`Sigma`. -/
theorem weightedEndpointSum_eq_delta_sigma_average
    (edges : Finset Edge) (dart : Edge → Dart)
    (coefficient : Dart → Real) {positive negative : Dart}
    (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ edges,
      dart edge = positive ∨ dart edge = negative) :
    weightedEndpointSum edges dart coefficient =
      ((unsignedEndpointCount edges +
          signedEndpointImbalance edges dart positive) / 2) *
            coefficient positive +
      ((unsignedEndpointCount edges -
          signedEndpointImbalance edges dart positive) / 2) *
            coefficient negative := by
  rw [weightedEndpointSum_eq_two_types edges dart coefficient hne hTypes,
    positiveTypeCount_eq_delta_sigma_average edges dart hne hTypes,
    negativeTypeCount_eq_delta_sigma_average edges dart hne hTypes]

/-- The same identity with the selected edges written explicitly as the
incident part of a fixed edge fiber. -/
theorem fiberIncident_weightedSum_eq_delta_sigma_average
    (fiber : Finset Edge) (incident : Edge → Prop)
    (dart : Edge → Dart) (coefficient : Dart → Real)
    {positive negative : Dart} (hne : positive ≠ negative)
    (hTypes : ∀ edge ∈ fiber, incident edge →
      dart edge = positive ∨ dart edge = negative) :
    weightedEndpointSum (fiberIncidentEdges fiber incident) dart coefficient =
      ((unsignedEndpointCount (fiberIncidentEdges fiber incident) +
          signedEndpointImbalance (fiberIncidentEdges fiber incident)
            dart positive) / 2) * coefficient positive +
      ((unsignedEndpointCount (fiberIncidentEdges fiber incident) -
          signedEndpointImbalance (fiberIncidentEdges fiber incident)
            dart positive) / 2) * coefficient negative := by
  classical
  apply weightedEndpointSum_eq_delta_sigma_average _ _ _ hne
  intro edge hedge
  exact hTypes edge (mem_fiberIncidentEdges _ _ _ |>.mp hedge).1
    (mem_fiberIncidentEdges _ _ _ |>.mp hedge).2

end EndpointWeightIdentity
end ILGProof.BackwardTransfer
