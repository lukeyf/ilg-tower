import ILGProof.Framework.FiniteFamilyFeatureNeuralSimulation
import ILGProof.Framework.FiniteFamilyNeuralSimulation
import ILGProof.Framework.GlobalEdgeFeatureGNN
import ILGProof.Framework.GlobalEdgeGNN
import ILGProof.Framework.GlobalEdgeRelationCodes

/-!
# Paper result: expressivity of global-edge ILG-`k`-GNN

This declaration-free facade collects the lower- and upper-bound
formalizations supporting `prop:expressivity`.

## Constructive lower bound

`ILGProof.Framework.FiniteFamilyNeuralSimulation` constructs shared finite
real state and replacement-token coordinate spaces, injective summed one-hot
messages, shared pure updates, and an exact finite-dimensional graph readout
over any fixed-depth finite family.  Its headline declaration is
`finiteFamily_fixedDepth_semanticNeuralSimulation`.

`ILGProof.Framework.FiniteFamilyFeatureNeuralSimulation` lifts the
construction to the paper's feature- and relation-augmented message
interface.  The principal declarations are
`exists_finiteDepthFamilyExactFeatureRelationLayer` and
`finiteFamily_fixedDepth_featureRelation_semanticNeuralSimulation`.

## Converse upper bound

`ILGProof.Framework.GlobalEdgeGNN` proves that shared simultaneous-
replacement state runs factor through exact refinement histories and that
equal histories force equal invariant graph readouts.  In the feature-aware
paper interface, `ILGProof.Framework.GlobalEdgeFeatureGNN` provides:

* `jointFeatureRelationGlobalStateRun_factorsThrough`;
* `featuredGlobalEdge_realizedOneHot_eq_iff_augmentedUpdate_eq`;
* `featuredGlobalEdgeEquivalent_implies_combinedReadout_eq`;
* the corresponding pair-state compatibility wrappers.

`ILGProof.Framework.GlobalEdgeRelationCodes` separately identifies the
relation-code-augmented update with its exact discrete token.

## Formal scope

The lower bound is semantic and finite-family/fixed-depth: it constructs
shared finite-dimensional real coordinate spaces and pure functions with
exact summed aggregation.  It does not claim a literal ReLU/MLP realization
or a single fixed width uniform over unbounded inputs.  The upper bound is
feature- and relation-aware for every tuple arity `r >= 2`, corresponding to
the paper's `k = r + 1 >= 3`.
-/
