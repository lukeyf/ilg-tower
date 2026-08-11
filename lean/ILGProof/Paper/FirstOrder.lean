import ILGProof.Framework.FirstOrderHierarchy
import ILGProof.VertexRefinement.EqualOrderWitness
import ILGProof.VertexRefinement.LineGraphForward

/-!
# Paper results: the first-order comparison

This declaration-free facade collects the exact `1`-WL development and the
paper's equal-order counterexample.

## `prop:forward-transfer`

The universal implication

`G ≡₁ H -> L(G) ≡₁ L(H)`

is `ILGProof.VertexRefinement.graphOneWLEquivalent_lineGraph_of_graphOneWLEquivalent`
in `ILGProof.VertexRefinement.LineGraphForward`.  Its proof constructs and
matches the supported equitable cells induced on the two line graphs.

## `prop:first-order-loss`

The eight-vertex equal-order witness is defined and checked in
`ILGProof.VertexRefinement.EqualOrderWitness`.  The headline declaration is
`ILGProof.VertexRefinement.equalOrder_first_order_backward_failure`.
The same module also exposes the exact root inequivalence, Whitney-general
certificates, line-cell sizes, literal common equitable quotients, and
all-round line-graph equivalence used to assemble that proposition.

## `cor:first-order-equiv`

The paper's strict `k = 1` comparison is packaged in
`ILGProof.Framework.FirstOrderHierarchy` as:

* `directILGOneEquivalent_of_graphOneWLEquivalent`, the universal direction;
* `equalOrder_directILGOne_strict_witness`, the strict witness.

These declarations, together with the exact ILG-`1`/line-graph
correspondence in `ILGProof.Paper.Correspondences`, kernel-check the `k = 1`
part of the corollary.  The printed `k = 2` consequence additionally uses
the standard externally cited equivalence in graph-distinguishing power
between `1`-WL and `2`-WL; that reduction is not separately generalized and
packaged in this Lean project.
-/
