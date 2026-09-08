# CPU implementation of exact finite-round execution

The three selected encoders now have a common finite-round execution engine.
It evaluates the existing weights and equations on structural pair classes,
with exact integer multiplicities and a bounded replacement workspace in
forward and backward. A separate analytic compiler executes the first
interaction round of the largest regular r=3 BREC carriers without expanding
their pair domains.

These are two complementary capabilities. Full finite-layer execution is
available when its complete plan can be prepared. The large-carrier analytic
compiler currently supplies **one round only**. A five-layer encoder rejects
that one-round plan instead of treating it as a complete computation.
Later-round implicit compilation, the fully fused Fourier schedule, and GPU
memory/reliability verification remain outstanding.

## Implemented execution

[`finite_round_executor.py`](../src/ilg_tower/neural/finite_round_executor.py)
consumes the existing PPGN++, G²N² and native joint modules. It introduces no
trainable parameters and does not change the original parameter names or
readout definitions. It supports every configured interaction round, all- or
last-layer readouts, optional LayerNorm and existing checkpoint policies.

PPGN++ retains its transpose-aware left map and separate diagonal/off-diagonal
maps. Each map runs only on selected class rows. Empty selections still
participate in autograd, preserving zero gradients for their parameters;
silently producing an absent gradient could alter optimizer behavior.

G²N² keeps node and pair memories separate. Its matrix-vector branch uses
old pair states and the old replacement node's class, and its node skip maps
the new diagonal classes back to their old diagonal classes. Both updates
therefore consume exactly the original old memories.

The native joint encoder supports the original nonlinear token sum and the
two-product sine identity. `joint_execution="auto"` selects the identity only
when the actual message activation is the supported Sine module. The token
path retains the nonlinearity before the weighted replacement sum. Both
paths include the message's second bias once per replacement vertex.

The weighted contraction saves the two class-feature arrays and integer
indices. It regenerates token tiles during backward, accumulating each input
slot's adjoint with the exact multiplicity. Supported nonlinearities are
the audited deterministic ReLU, GELU, SiLU, tanh and sine modules. Stochastic
or stateful arbitrary activation modules are not accepted by this primitive.
Its custom reverse supports first-order derivatives; double backward is not
part of this implementation.

Weighted pair readouts avoid full masked pair-feature copies. Native joint
readouts apply their nonlinear MLP before pooling; their tile intermediates
are checkpointed. The joint encoder's zero output on an empty carrier is
preserved, while the other two retain their biased head behavior.

This engine still retains the class activations required by ordinary
autograd/checkpoint dependencies. It does not yet achieve the constant-count
full-state ledger in the
[Fourier scheduling design](EXECUTOR_SCHEDULING_ANALYSIS.md). Integer plan
metadata is currently resident on the model device, and all layers' metadata
contributes to its storage cost.

## Two preparation routes

[`finite_round_plan.py`](../src/ilg_tower/neural/finite_round_plan.py) provides
a bounded exact reference compiler. It interns complete integer histograms,
audits transpose and endpoint maps on every pair, and prepares all requested
rounds. Initial partitions contain only occurring atomic relations. Resource
guards limit carrier order, cumulative retained tokens and live signature
entries; a resource refusal is not a nonseparation result.

This reference compiler still uses two quadratic color matrices transiently
and visits every replacement for every target pair. It discards previous
matrices by default. `retain_audit_colors=True` deliberately retains them for
small reference checks; these audit matrices are never moved to the model
device. Its entry-count guards are not a process-RSS guarantee.

[`regular_line_prefix.py`](../src/ilg_tower/neural/regular_line_prefix.py)
implements the analytic first-round route for regular roots at r=3. Let
K=L(G), with degree vector d, adjacency A, and C=A². It counts the necessary
chosen four-edge patterns by exact formulas. For example, the path of four
edges has count

\[
\sum_{a<b} C_{ab}\left[
(d_a-1-A_{ab})(d_b-1-A_{ab})-(C_{ab}-1)\right].
\]

Choose the two neighbors a,b of its unique middle vertex. The two degree
factors choose outer endpoints, excluding the middle and the opposite arm;
the final subtraction removes coinciding outer endpoints. This counts each
chosen undirected path once, even if the host has unselected chords.

The analogous exact star, extended-star, paw and four-cycle formulas give
the first-round class weights and transition rows. Preparation uses one
checked integer adjacency square on K and quadratic counting. An integer
overflow guard precedes the NumPy arithmetic; final class/readout weights
are Python integers and must fit the runtime metadata type before conversion.
No pairs of L²(G) or L³(G) are enumerated.

[`finite_line_backend.py`](../src/ilg_tower/neural/finite_line_backend.py)
binds these plans to the existing universal adapter. The prepared backend
carries the labelled root digest and requested depth. The three encoder
`forward` methods dispatch to finite-round execution without wrapping or
renaming their parameters. For example, on a small carrier:

```python
from ilg_tower import index_graph
from ilg_tower.neural import (
    PPGNPlusPlusEncoder, UniversalLineAdapter, build_finite_line_backend,
)

graph = index_graph([(0, 1), (1, 2), (2, 0)], nodes=range(3))
encoder = PPGNPlusPlusEncoder(hidden_dim=32, layers=5)
model = UniversalLineAdapter(encoder, depth=3, mode="general")
root = build_finite_line_backend(graph, depth=0, layers=5)
top = build_finite_line_backend(graph, depth=3, layers=5)
model(graph, top, root_backend=root).square().sum().backward()
```

The factory chooses the analytic route only for a regular root at depth three
with exactly one requested interaction round. Other requests use the guarded
reference compiler. Intermediate endpoint sizes are checked before allocation,
including the final carrier order before constructing its parent. A large
five-round request therefore fails explicitly when its reference plan exceeds
the resource limits; it never substitutes the analytic one-round prefix.

## Retained all-pair first-round census

The [CPU receipt](../publication/evidence/finite_round_cpu_v1/regular_prefix_brec.json)
examines both graph sides of all 400 pinned BREC pairs. It records unsupported
irregular roots explicitly and retains each successful plan's integer counts,
runtime metadata size, preparation time and first-layer numerical checks.

| Quantity | Observed scope/result |
| --- | --- |
| Graph sides examined | 800 |
| Regular sides compiled | 288 |
| Irregular sides outside this compiler | 512 |
| Largest top carrier order | 1,562,085 vertices |
| First-round classes | 282 sides have 8; 6 sides have 4 |
| Largest runtime first-round plan | 1,928 bytes |
| Largest estimated NumPy preparation payload | 14,809,104 bytes |
| First-layer forward/backward checks | 864, covering all three models on every compiled side |
| Feature profile for these checks | Width 32, FP64, LayerNorm; original ReLU PPGN++/G²N² and native sine5 joint |
| Largest returned first-layer pair/node arrays | 2,304 bytes in total |

The 2,304-byte number is only the returned pair/node feature storage. It
excludes parameters, intermediate activations, metadata and the Python/Torch
process. The preparation figure is a source-derived NumPy payload bound;
process lifetime RSS high-water marks are recorded separately. Neither is a
GPU peak measurement.

The models are constructed with five interaction layers. These probes execute
only their actual first layer and apply a deterministic local cotangent to
exercise its reverse pass. They do not execute the graph head, later layers,
contrastive loss or optimizer. All returned states and active parameter
gradients are finite. This does not establish graph separation, complete
training, or a BREC score.

## Correctness evidence and remaining limits

The focused tests compare complete three-layer encoders and all parameter
gradients against dense execution. They include unequal branch widths,
ReLU/sine5, both normalization choices, all/last readouts, checkpointing,
evaluation/inference modes and joint residuals. Additional layerwise tests use
arbitrary asymmetric class states and nonconstant G²N² node states, expanding
them back to dense arrays for an independent comparison.

Preparation tests compare full replacement histograms and class maps against
literal refinement, including rounds whose pair and diagonal partitions grow.
The analytic compiler is independently checked against chosen-edge pattern
enumeration and explicit r3 carriers. Integration checks execute each model
using an analytic one-round plan and compare its output and gradients with
the corresponding dense one-layer model. Saved-tensor checks confirm that
the contraction retains class inputs rather than nonlinear token tiles.

Numerical tolerances and actual scopes remain explicit in the tests. These
checks do not prove bitwise equality, preservation of historical globally
sorted reductions, large-argument sine stability, or the final BREC
reliability decision. The primary finite-round gradient tests use FP64;
CUDA tests are skipped on this CPU host.

The retained combined validation has **292 passing tests and three CUDA
skips**. A separate review caught an in-place activation edge case in the
recomputed reverse pass; the contraction now rejects in-place activations,
with focused ReLU and SiLU regression coverage.

The next essential step is to compile later-round class predicates and
transitions without a quadratic carrier matrix. The first-layer census does
not bound those later classes. The 512 irregular sides also require a more
general implicit preparation route. Until those programs and their sizes are
known, this implementation does not establish full fixed-r3 feasibility.

## Reproduce

```sh
PYTHONPATH=src python -m pytest -q \
  tests/test_finite_round_executor.py tests/test_finite_round_plan.py \
  tests/test_regular_line_prefix.py tests/test_finite_line_backend.py \
  tests/test_neural_backbones.py \
  tests/test_joint_ilg3.py

PYTHONPATH=src python -m experiments.neural.probe_finite_round_cpu \
  --all-regular --output results/finite_round_cpu/regular_prefix_brec.json
```

The BREC probe requires the pinned local artifact used by the existing
runners. It verifies that artifact's SHA-256 before loading it. Source hashes,
package versions, timing scope and resource-estimate scope are retained in
the output. No rental machine is started by these commands.
