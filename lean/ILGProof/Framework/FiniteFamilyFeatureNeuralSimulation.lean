import ILGProof.Framework.FiniteFamilyNeuralSimulation
import ILGProof.Framework.GlobalEdgeFeatureGNN

/-!
# Finite-family simulation with the paper's augmented message interface

The finite-family lower bound constructs an exact message from simultaneous
replacement tuple states.  The paper's global-edge layer additionally passes
the replacement feature and its relation codes.  This module proves the
literal interface bridge: lift the exact shared message by projection to the
tuple-state component, so the augmented layer realizes the same next exact
state on every member of the finite family.
-/

set_option autoImplicit false
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace ILGProof.Framework

universe u v w

/-- At every layer of the fixed-depth finite-family construction, one shared
message and update realize the next exact state through the paper's
feature- and relation-augmented global-edge interface.  The witnessing
message may ignore the redundant auxiliary inputs and use their tuple-state
component. -/
theorem exists_finiteDepthFamilyExactFeatureRelationLayer
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    {Label Relation : Type*}
    (initial : forall i, Tuple r (X i) -> C)
    (label : forall i, X i -> Label)
    (relation : forall i, X i -> X i -> Relation)
    (t : Fin depth) :
    exists message :
        (Fin r -> (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
          (FiniteDepthFamilyTokenCoordinate initial depth -> Real),
      exists update :
          (FiniteDepthFamilyStateCoordinate initial depth -> Real) ->
          (FiniteDepthFamilyTokenCoordinate initial depth -> Real) ->
          (FiniteDepthFamilyStateCoordinate initial depth -> Real),
        forall i tuple,
          abstractFeatureRelationGlobalStateLayer
              (finiteDepthFamilyExactState initial
                ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
              (label i) (relation i)
              (fun input => message input.1)
              (fun messages => messages.sum) update tuple =
            finiteDepthFamilyExactState initial
              ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ i tuple := by
  classical
  obtain ⟨message, update, hlayer⟩ :=
    exists_finiteDepthFamilyExactAbstractLayer initial t
  refine ⟨message, update, ?_⟩
  intro i tuple
  rw [← hlayer i tuple]
  unfold abstractFeatureRelationGlobalStateLayer abstractGlobalStateLayer
  congr 2
  unfold featureRelationAugmentedReplacementMultiset
    featureRelationAugmentedReplacementToken
    simultaneousReplacementMultiset
  simp only [Multiset.map_map]
  rfl

/-- Fixed-depth semantic lower bound in the paper's literal augmented layer
interface: every layer has family-shared message and update functions with
ordinary sum aggregation, and the family-shared final readout has exactly
the discrete tuple-color histogram equality classes. -/
theorem finiteFamily_fixedDepth_featureRelation_semanticNeuralSimulation
    {I : Type w} {X : I -> Type u} {C : Type v} {r depth : Nat}
    [Fintype I] [forall i, Fintype (X i)]
    {Label Relation : Type*}
    (initial : forall i, Tuple r (X i) -> C)
    (label : forall i, X i -> Label)
    (relation : forall i, X i -> X i -> Relation) :
    (forall t : Fin depth,
      exists message :
          (Fin r ->
            (FiniteDepthFamilyStateCoordinate initial depth -> Real)) ->
            (FiniteDepthFamilyTokenCoordinate initial depth -> Real),
        exists update :
            (FiniteDepthFamilyStateCoordinate initial depth -> Real) ->
            (FiniteDepthFamilyTokenCoordinate initial depth -> Real) ->
            (FiniteDepthFamilyStateCoordinate initial depth -> Real),
          forall i tuple,
            abstractFeatureRelationGlobalStateLayer
                (finiteDepthFamilyExactState initial
                  ⟨t.1, Nat.lt_trans t.2 (Nat.lt_succ_self depth)⟩ i)
                (label i) (relation i)
                (fun input => message input.1)
                (fun messages => messages.sum) update tuple =
              finiteDepthFamilyExactState initial
                ⟨Nat.succ t.1, Nat.succ_lt_succ t.2⟩ i tuple) ∧
      (forall t : Fin (depth + 1), forall i j,
        finiteDepthFamilyExactReadout initial t i =
            finiteDepthFamilyExactReadout initial t j ↔
          tupleColorSignature
              (iteratedExactFolkloreRefinement (initial i) t.1) =
            tupleColorSignature
              (iteratedExactFolkloreRefinement (initial j) t.1)) := by
  constructor
  · exact fun t =>
      exists_finiteDepthFamilyExactFeatureRelationLayer
        initial label relation t
  · exact fun t i j =>
      finiteDepthFamilyExactReadout_eq_iff_signature_eq initial t i j

end ILGProof.Framework
