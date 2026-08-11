import ILGProof.Framework.DirectILG
import ILGProof.Framework.GlobalEdge
import ILGProof.Framework.ILGOneGNN
import ILGProof.Framework.ILGOneWL
import ILGProof.PairRefinement.ArityShift
import ILGProof.PairRefinement.FolkloreTwoBridge

/-!
# Paper results: ILG and line-graph correspondences

This declaration-free facade collects the formal results behind the paper's
definition and correspondence section.  The theorem names below are the
stable pointers from the printed claims to their implementations.

## `lem:ilg1gnn-linegraph-mpnn`

The paper's lemma that ILG-`1`-GNN is exactly an MPNN on the line graph is
formalized layer-by-layer and at graph readout level in
`ILGProof.Framework.ILGOneGNN`:

* `ILGProof.Framework.rootEdgeILGStep_eq_lineMPNNStep`;
* `ILGProof.Framework.rootEdgeILGRun_eq_lineMPNNRun`;
* `ILGProof.Framework.rootEdgeILG_readout_eq_lineMPNN`.

## `prop:ilg-kwl`

The neighbor-refinement branch at `k = 1` is formalized in
`ILGProof.Framework.ILGOneWL` by
`directILGOneColor_eq_lineGraph`,
`directILGOneSignature_eq_lineGraph`, and
`directILGOneEquivalent_iff_lineGraph`.

The direct tuple branch used by the paper at `k >= 2` is formalized in
`ILGProof.Framework.DirectILG` by
`directILGAtomicColor_eq_lineGraph`, `directILGColor_eq_lineGraph`,
`directILGSignature_eq_lineGraph`, and
`directILGEquivalent_iff_lineGraph`.

## `cor:global-edge-fwl`

For every tuple arity, `ILGProof.Framework.GlobalEdge` proves exact equality
between global-edge ILG refinement and folklore simultaneous-replacement
refinement on the line graph.  Its graph-level statement is
`globalEdgeILGEquivalent_iff_lineGraphFolklore`.

For the paper's central `k = 3` case, the pair-state specialization is
`globalEdgeILGThreeEquivalent_iff_lineGraphPairRefinement`.  The convention
bridge to generic exact arity-`2` folklore refinement is
`ILGProof.PairRefinement.exactGraphPairRefinementEquivalent_iff_exactGraphTwoFolkloreEquivalent`,
and the internally proved graph-level `3`-WL / pair-refinement arity shift is
`ILGProof.PairRefinement.exactGraphTupleThreeEquivalent_iff_pairRefinementEquivalent`.

The development therefore kernel-checks the literal separate-coordinate
claim at `k = 3`.  For arbitrary `k`, it kernel-checks the exact
global-edge/folklore recurrence identity; the final generic
`k`-WL / `(k - 1)`-FWL arity-shift theorem used in the printed corollary is
the externally cited standard result rather than a theorem generalized to
all arities in this Lean project.
-/
