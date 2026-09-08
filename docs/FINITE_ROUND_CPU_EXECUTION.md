# CPU implementation of exact finite-round execution

The three selected encoders now have a common finite-round execution engine.
It evaluates the existing weights and equations on structural pair classes,
with exact integer multiplicities and a bounded replacement workspace in
forward and backward. Analytic counting executes the first interaction round
of every r=3 BREC carrier without expanding its pair domain. A bounded
streaming compiler also prepares two complete rounds for small regular roots.
Final-layer execution can now consume repeatable target batches directly,
pool them, and replay them for gradients without retaining final pair states.
For regular roots, an analytic two-interaction route supplies those batches
without constructing the second-round partition.

Full finite-layer execution is available when its complete plan can be
prepared. Analytic global class counting supplies the first round; the regular
second-round query source supplies a second update at quadratic target cost.
A four- or five-layer encoder rejects a shorter plan/source combination
instead of treating it as a complete computation.
Efficient complete later-round access, the fully fused Fourier schedule, and GPU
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

### Final-layer streaming

[`streamed_final.py`](../src/ilg_tower/neural/streamed_final.py) reuses the same
three layer implementations on a bounded set of final targets. Each target
has its complete replacement histogram and exact multiplicity. The routine
finishes the update and LayerNorm before pooling. For the native joint model,
its nonlinear pair readout remains before the sum; the graph head executes
once on the completed summary. G²N² updates/pools vertices only on diagonal
targets, with their vertex multiplicities.

A custom first-order reverse pass saves the prefix pair/node states and final
module parameters. It replays one target batch, computes its VJPs, and adds
them to prefix/parameter gradient accumulators. It retains no final feature
array or per-batch forward tape. Prefix activations, gradient accumulators,
prefix metadata and the current batch still cost memory. Source enumeration
is repeated during backward. This is the implemented final reduction, not a
complete bounded-memory implementation of all preceding layers.

With `execute_finite_round(..., final_source=source)`, the supplied plan covers
exactly the first L−1 updates and the source supplies the final one. A source
must enumerate every target exactly with the correct histogram and weights;
aggregate pair and diagonal multiplicities are checked. Retaining a full
final-state trace is incompatible with this path. Autocast and higher
derivatives are outside the audited contract. Frozen parameters are included
in version checks, and empty structural branches retain zero gradients.

## Preparation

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

The general first-round compiler in
[`irregular_line_prefix.py`](../src/ilg_tower/neural/irregular_line_prefix.py)
conditions the same counting argument on endpoint degrees. Its complete
signature is `(atomic relation, source degree, target degree, common neighbors)`.
Neighbor-degree and degree-colored common-neighbor histograms on K aggregate
the five chosen-edge patterns. The numerous nonadjacent pairs with zero common
neighbors are counted by subtraction. This supports disconnected roots and
isolates without a top pair matrix. Exact formulas and collision corrections
are in [the derivation](IRREGULAR_LINE_PREFIX_ANALYSIS.md).

[`regular_second_plan.py`](../src/ilg_tower/neural/regular_second_plan.py)
uses the [second-round query](REGULAR_SECOND_ROUND_QUERY.md) to prepare exactly
two rounds for regular roots. It streams target pairs and interns their full
integer histograms, checking node and transpose maps. It stores no top
pair-color matrix and enumerates no replacement carrier, but still makes N²
target queries. A query-count guard therefore refuses the largest cases before
matrix preparation. This is a bounded reference route, not the missing
large-carrier class-counting algorithm.

[`regular_second_tiles.py`](../src/ilg_tower/neural/regular_second_tiles.py)
adds vectorized exact second-round queries on selected aligned or Cartesian
targets. It uses the compact disjoint formula and the existing overlap query.
Integer unranking generates requested wedge coordinates without storing the
top vertex list. The fixed eight first-color slots include absent colors;
the prefix-slot map selects the actual occupied namespace.

[`regular_second_stream.py`](../src/ilg_tower/neural/regular_second_stream.py)
turns these queries into repeatable final target batches. The factory option
`stream_final=True` currently supports **regular roots, r=3, L=2**. It retains
only the first-round plan and prepares each second-layer batch on demand.
The total N² target work is checked before query preparation, and batch/NumPy
conversion limits are checked before target-index allocation. This removes
the full second-round plan, but does not remove quadratic total query work.
It is not silently substituted for a model with four or five updates.

```python
top = build_finite_line_backend(
    graph, depth=3, layers=2, stream_final=True,
    final_pair_chunk_size=1024, max_target_pairs=100_000,
)
encoder = PPGNPlusPlusEncoder(hidden_dim=32, layers=2).double()
encoder(top).square().sum().backward()
```

The final reduction itself is also checked on complete three-, four- and
five-update encoders using small literal prefix/source fixtures. These
fixtures verify the layer schedule and gradients; they are not a large-graph
implicit source for the missing later rounds.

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

At depth three, the factory uses analytic counts for one round, or the bounded
two-round route for regular roots. Other requests use the guarded reference
compiler. Intermediate endpoint sizes are checked before allocation, including
the final carrier order before constructing its parent. A large five-round
request fails explicitly when its reference plan exceeds the resource limits;
it never substitutes a shorter prefix.

## Retained all-pair first-round census

The [combined CPU receipt](../publication/evidence/finite_round_cpu_v2/)
covers both graph sides of all 400 pinned BREC pairs, using the regular and
degree-conditioned compilers. It retains every plan's integer counts, runtime
metadata size, preparation time and first-layer numerical checks.

| Quantity | Observed scope/result |
| --- | --- |
| Graph sides examined | 800 |
| Graph sides compiled | All 800: 288 regular, 512 irregular |
| Largest top carrier order | 1,562,085 vertices |
| Largest first-round class count | 4,949, on pair 161 side 1 |
| Largest runtime first-round plan | 1,159,288 bytes |
| Largest estimated NumPy preparation payload | 35,813,016 bytes |
| First-layer forward/backward checks | 2,400, covering all three models on every side |
| Feature profile for these checks | Width 32, FP64, LayerNorm, sine5 in all three models |
| Largest returned first-layer pair/node arrays | 1,274,368 bytes in total |

The 1,274,368-byte number is only the returned pair/node feature storage. It
excludes parameters, intermediate activations, metadata and the Python/Torch
process. The preparation figure is a source-derived NumPy payload bound;
process lifetime RSS high-water marks are recorded separately. Neither is a
GPU peak measurement.

Pair 345's 109,156-vertex carrier has 543 first-round classes; pair 352's
93,478-vertex carrier has 1,599. The sine5 PPGN++ and G²N² configurations replace
their ReLU modules explicitly; the native joint model uses its existing sine
option. These are execution checks of those fixed configurations, not a claim
that changing activation preserves a previously trained ReLU model.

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

The retained combined validation has **422 passing tests and three CUDA
skips**. A separate review caught an in-place activation edge case in the
recomputed reverse pass; the contraction now rejects in-place activations,
with focused ReLU and SiLU regression coverage.

The subsequent streamed-final validation covers **639 passing CPU cases and
six CUDA skips**, across the combined regression and the additional four-update
cases. This includes all parameter/prefix-input gradients, frozen parameters,
repeat backward, strict pair replay, analytic source integration and preflight
guards. Saved-tensor checks verify the absence of final-state/per-batch forward
tapes. The [new evidence](../publication/evidence/streamed_final_cpu_v1/README.md)
separately records FP32 sine sensitivity and CPU query/fragment timings.
FP64 equation/gradient agreement must not be presented as FP32 numerical
reliability or a large-GPU peak measurement.

The bounded two-round query still visits all targets, and the first-layer
census does not bound later classes. Subsequent
[CPU growth checks](../publication/evidence/diagonal_growth_v1/README.md) now
rule out retaining complete fourth/fifth-round class states on the hard cases:
for pair 146 side 1, the fourth-round partition is already discrete. This
changes the next step from building a larger complete class compiler to
analyzing the cost of generating later tiles on demand from a compact prefix.
Full fixed-r3 feasibility remains unestablished.

## Reproduce

```sh
PYTHONPATH=src python -m pytest -q \
  tests/test_finite_round_executor.py tests/test_finite_round_plan.py \
  tests/test_regular_line_prefix.py tests/test_finite_line_backend.py \
  tests/test_irregular_line_prefix.py tests/test_irregular_prefix_execution.py \
  tests/test_regular_second_plan.py \
  tests/test_neural_backbones.py \
  tests/test_joint_ilg3.py

PYTHONPATH=src python -m experiments.neural.probe_finite_round_cpu \
  --all-regular --sine-backbones --output results/finite_round_cpu/regular_sine5_brec.json

PYTHONPATH=src python -m experiments.neural.probe_irregular_prefix_cpu \
  --all-irregular --output results/finite_round_cpu/irregular_sine5_brec.json.gz
```

The BREC probe requires the pinned local artifact used by the existing
runners. It verifies that artifact's SHA-256 before loading it. Source hashes,
package versions, timing scope and resource-estimate scope are retained in
the output. No rental machine is started by these commands.
