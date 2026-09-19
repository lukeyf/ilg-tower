# 3-WL in Depth: Universal Graph Identification via Iterated Line Graph Transformation

This repository contains the theory, exact evidence and graph-learning code for
iterated line-graph adapters. The manuscript is in
`../ilg-tower-iclr-paper`.

For every non-isomorphic finite simple graph pair, combining 3-WL on the
original graphs and on a sufficiently deep line iterate separates the pair.
No uniform finite depth suffices, and every additional depth strictly
increases the root-plus-top encoder family's expressivity. Here 3-WL follows
Yang (2026)'s convention: joint ordered-pair refinement, or 2-FWL.

The **universal adapter** applies an existing backbone to `G` and `L^r(G)` and
concatenates their outputs. On connected graphs, the final output plus the
original vertex count suffices. That scalar handles the Whitney ambiguity and
short paths that vanish under iteration. These are family-level expressivity
statements, not guarantees about every trained finite network.

## Graph-learning implementation

- Paper-equation PPGN++ and G²N² encoders, sharing the same matrix interface.
- General root-plus-top and connected final-plus-order adapters.
- Dense reference execution and exact weighted orbital execution, including
  streamed custom backward and optional layer checkpointing.
- Optional real Fourier products for verified commuting-involution actions,
  preserving the same spatial network and first-order gradients.
- Reproducible BREC training and resource tooling, with independent relabeling
  controls, source manifests and explicit failure outcomes.
- Preferred 40 GB / hard 80 GB device budgets. Preflight estimates are distinct
  from measured CUDA peaks; local validation uses CPU, with CUDA tests ready.

The exact cumulative BREC profile through depths 0–6 is
**270, 359, 360, 399, 399, 399, 400**. The last pair's depth-six minimum uses
lower and upper certificates; its billion-vertex sixth line graph was not
directly refined. Completed **untrained** neural evaluations give cumulative
coverage through depth three of **399/400 for PPGN++ and native ILG**, and
**384/400 for G²N²**. Lower depths use ten seeds; depth three uses seed 100.
Native initialization is reference-scaled through depth two and unscaled at
depth three. Each counted separation passes its own isomorphic control.
These are assigned-depth results, not all 400 pairs evaluated at every depth;
no neural depth-six result is reported. The
[experiment readiness record](docs/EXPERIMENT_EVIDENCE_READINESS_20260919.md)
links the results, exact configurations, reproduction commands and archive
status. Earlier training and GPU probes remain separate in the
[evidence index](publication/evidence/README.md).

The [exact executor design](docs/SPACE_EFFICIENT_EXECUTOR_DESIGN.md) formulates
finite-round compression, sine-message matrix products and streamed reverse
execution for the three selected models. The
[CPU implementation](docs/FINITE_ROUND_CPU_EXECUTION.md) now executes complete
models on bounded finite-round plans and compiles the first layer of all 800
BREC graph sides analytically. A bounded regular two-round compiler avoids the
top pair-color matrix. Efficient complete later-round preparation and full
fixed-r3 feasibility for all 400 pairs remain open. The first-required-depth
experiment is complete through depth three, including the 39-pair CFI cohort.

```bash
python -m pip install -e '.[dev,orbital]'
```

Run from this editable checkout: optional orbital preparation uses repository
experiment helpers. See [the backbone audit](docs/BACKBONE_IMPLEMENTATIONS.md)
and [the BREC/CUDA runbook](docs/BREC_NEURAL_RUNBOOK.md) for source pins,
configuration and execution. Earlier exploratory models below remain available;
the new reference models are `PPGNPlusPlusEncoder` and `G2N2Encoder`.
The [release validation record](docs/RELEASE_VALIDATION_2026-09-08.md) separates
passing neural/package checks from known failures in older exploratory tests.

```python
from ilg_tower import index_graph
from ilg_tower.neural import (
    PPGNPlusPlusEncoder,
    UniversalLineAdapter,
    build_line_backend,
)

graph = index_graph([(0, 1), (1, 2), (2, 0)], nodes=range(3))
root = build_line_backend(graph, depth=0, kind="dense")
top = build_line_backend(graph, depth=2, kind="dense")
model = UniversalLineAdapter(PPGNPlusPlusEncoder(), depth=2, mode="general")
z = model(graph, top, root_backend=root)
z.square().sum().backward()
```

## Proof and cost scope

Lean checks the closed high-degree coordinate construction and all-graph
endpoint criterion. Unrestricted completeness retains the cited eventual-growth
and connected Whitney theorems as explicit arguments; the counting-logic/CFI
lower bound is not claimed as a completed Lean proof. New adapter-family and
finite regrouping modules state their premises explicitly. See
[the formalization](lean/README.md) and [the declaration index](lean/TOWER_THEOREM_INDEX.md).

Fixed depth and bounded root degree preserve linear carrier order, but the
constant grows rapidly. Cubic CFI families can require linear line depth and
literal carrier size `2^{Ω(n²)}`. Exact class compression can reduce neural
feature storage dramatically; preparation and replacement work remain costs.
See [the theory](docs/THEORY.md) and [complexity analysis](docs/COMPLEXITY.md).

## Exact comparison

```python
from ilg_tower import compare_ilg_endpoint

left = [(0, 1), (1, 2), (2, 0)]  # triangle
right = [(0, 1), (0, 2), (0, 3)]  # claw

result = compare_ilg_endpoint(
    left,
    right,
    left_nodes=range(4),  # retain the triangle's isolate
    right_nodes=range(4),
    paper_k=3,
    max_depth=2,
)
assert result.distinguished
assert result.ledger_distinguished
assert result.wl_depths == ()  # the unequal ledgers short-circuit at the root
```

For a requested positive depth $R$, the ledger records claw components and
the multiplicities of $P_1,\ldots,P_R$.  If the two ledgers match, the
executor represents the top vertices by the edge rows of $L^{R-1}(G)$ and
runs stable paper-3 WL exactly once at depth $R$.  It does not materialize the
top edge table.  If the ledgers differ, it returns before any line construction
or WL call.  This computes the same distinguishing partition as the complete
stable history but deliberately does not report the first separating depth.
Use `compare_ilg_tower(..., early_stop=False)` when that history is required.

The reduction is proved only for stable paper-3 WL.  The endpoint API rejects
other dimensions and has no finite-round option; resource-limit failures raise
an exception rather than being reported as equivalence.

Paper-3 refinement now uses an exact adaptive coherent kernel.  When the
incoming color palette is small it forms the complete joint color-pair count
table by matrix multiplication; otherwise it uses exact sorted multisets.
The two representations are bijective and are tested under round-by-round
backend switching.  Every output record names the selected route.  See
[the coherent/GEMM contract](docs/COHERENT_GEMM.md) for the proof, guards,
benchmark protocol, and neural interpretation.

The CLI consumes graph JSON files of the form
`{"nodes": [...], "edges": [[u,v], ...]}`:

```bash
ilg-tower growth graph.json --depth 3 --paper-k 3
ilg-tower compare left.json right.json --depth 2
ilg-tower compare left.json right.json --depth 2 --signature cumulative
ilg-tower compare left.json right.json --pair-kernel adaptive --count-color-limit 8 \
  --max-signature-bytes 536870912 --memory-budget-mb 2048
```

## Optional cumulative neural baseline

```python
from ilg_tower import index_graph
from ilg_tower.neural import CumulativeILG3Model, uncolored_level_inputs

graph = index_graph([(0, 1), (1, 2), (2, 3)], nodes=range(4))
levels = uncolored_level_inputs(graph, max_depth=2)

model = CumulativeILG3Model(
    object_dim=1,
    hidden_dim=32,
    output_dim=16,
    max_depth=2,
    refinement_layers=5,
    backend="factored",  # exact recurrence optimization
)
embedding = model(levels)
```

Available pair backends:

- `factored`: output/gradient-equivalent affine factorization of the current
  unrestricted joint-message model, reducing the leading width factor from
  $O(N^3h^2)$ to $O(N^2h^2+N^3h)$;
- `bilinear`: PPGN-style channelwise matrix multiplication with the
  architecture-family 3-WL guarantee and optimized GEMM execution.

The optional `CoherentCountLayer` exposes the uncompressed `C+C^2`
old-color/count signature of one pair-2-FWL round from one-hot color channels.
It is a protected bounded-domain simulation primitive, not a claim that an
arbitrary learned projection is injective or that the default finite-width
model is itself an exact WL oracle. Exact two-graph use additionally requires
aligned input channels, one shared next-color namespace, and direct comparison
of the protected certificate (or a proved-injective certificate head).

These are distinct model families. The bilinear backend cannot inherit a
score obtained by the frozen exact-MLP model without rerunning the benchmark.

## BREC

For the current three-model learned experiment, use the
[minimum-depth training runner](docs/BREC_MINIMUM_DEPTH_EXPERIMENT.md).
It assigns each pair exactly once per model and seed at its certified line
depth (270/89/1/39 pairs at r=0/1/2/3), with resumable training, independent
reliability checks and measured results only. Its separate `--experiment baseline`
mode evaluates all 400 pairs at r=0 with native output heads for all three models.
The commands below also include
older exact and exploratory workflows.

Download `Non-GNNs/brec_nonGNN.npy` from the official
[BREC repository](https://github.com/GraphPKU/BREC) to
`.cache/brec/brec_nonGNN.npy`. The loader requires SHA-256

```text
f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208
```

Then run:

```bash
python -m experiments.brec.audit_growth --config configs/brec_growth.toml
python -m experiments.brec.run_exact --config configs/brec_exact.toml
python -m experiments.brec.audit_kernel_parity --config configs/brec_kernel_parity.toml
python -m experiments.neural.plan --config configs/brec_neural_optimized.toml
python -m experiments.neural.run_brec --config configs/brec_neural_optimized.toml \
  --pair-index 0 --seed 400 --device cpu
python -m experiments.scaling.run_coherent --config configs/coherent_scaling.toml
```

The legacy manifest records the user-verified 359/400 result from the prior
implementation; it is evidence metadata, not a runnable reproduction claim.
The optimized configuration remains exploratory until it earns an independently
reproduced score. Its resumable runner now trains a fresh model per pair and
seed, consumes the pair-specific longest feasible cumulative prefix, and uses
the release-style same-graph reliability control. It deliberately enables the
configured covariance ridge (the public BREC evaluator leaves that optional
line disabled), so this is not a byte-for-byte reproduction protocol. It does
not inherit the legacy score or invent an unstated cross-seed headline rule.
The persistent exact-color quotient remains future work.

Retained, content-addressed development evidence lives under
[`publication/evidence`](publication/evidence/README.md): the full 800-graph
growth audit, the bounded 24-pair/72-depth count-versus-multiset parity audit,
the machine-local coherent crossover grid, and the exact pair-354
minimum-depth-six certificate.  The latter binds the complete depth-five
Duplicator witness to the exact-positive depth-six coherent macro separator;
it is not a full sixth-carrier execution or a scalability result.  These
records bind the pinned BREC digest, configuration, runtime, and source
manifest; rerun them before a release after any covered source changes.

See [experiments/README.md](experiments/README.md) for provenance and resume
semantics.

## Development

```bash
python -m pip install -e '.[dev,neural]'
python -m pytest
python -m ruff check .
```

[`requirements/reproduction-py312.txt`](requirements/reproduction-py312.txt)
records the dependency versions used for the retained 2026-08-12 development
evidence. The package metadata intentionally keeps portable lower bounds;
platform-specific Torch wheels may differ.

No generated datasets, checkpoints, ordinary result directories, or external
BREC artifact are committed. The small content-addressed audit records under
`publication/evidence/` are the deliberate publication exception.
