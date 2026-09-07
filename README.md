# ILG Tower

Exact endpoint theory and algorithms for iterated-line-graph depth versus
Weisfeiler--Leman dimension.

This repository implements the exact line-depth invariant

$$
\operatorname{ILG}^{r}\text{-}k\operatorname{WL}(G)
=
k\operatorname{WL}(L^r(G)),
$$

and, for stable paper-3 WL, its theorem-equivalent endpoint executor.  The
executor compares the root loss ledger with one requested top signature,
without running WL at intermediate depths.  The full cumulative executor is
retained as validation and diagnostic infrastructure.

## Main result and computational verdict

The manuscript's **Line-WL Tower Theorem** says that two finite simple graphs are
isomorphic if their iterated line graphs are paper-3-WL equivalent at every
depth. Here paper 3-WL means ordered-pair 2-FWL, equivalently the usual
3-WL-level pair mechanism used by PPGN.

The Lean development has checked the growing compiler foundation, including
the new fixed-depth odd endpoint compiler from a root residual context and
odd-depth 3-WL equivalence.  The unrestricted tower implication itself remains
a target proposition until the oriented tuple-frame and global reduction are
kernel-checked; see [the Lean status](lean/README.md).

The computational conclusion is deliberately conditional:

- for bounded-degree inputs and a small fixed $r$, the transformed order
  remains $O_r(n)$, so the pair model retains $O_r(n^2)$ state and
  $O_r(n^3)$ replacement work;
- root paper-$k$-WL uses $n^{k-1}$ tuple states and $n^k$ replacement
  work;
- line depth can therefore be a cheaper expressivity axis at shallow depth,
  but measured execution/scaling claims in this package stop at depth one and
  the method is **not** uniformly cheaper;
- cubic CFI families can require $\Omega(n)$ line depth, where a literal
  line tower reaches $2^{\Omega(n^2)}$ vertices, worse than the
  $2^{\Theta(n\log n)}$ tuple scale of worst-case linear-dimensional root
  WL.

See the [theorem scope and conventions](docs/THEORY.md) and the
[full complexity and literature analysis](docs/COMPLEXITY.md).

## What is implemented

- a stable paper-3 ledger-plus-top endpoint comparison;
- a cumulative-history executor for theorem validation and per-depth audits;
- endpoint-native line graphs with exact pre-allocation limits;
- collision-safe exact-depth joint paper-$k$-WL for $k\ge3$;
- exact growth and tuple-resource forecasts;
- resumable content-addressed experiment records with source provenance;
- optional neural baselines: an exact affine factorization of the paper-3
  recurrence, a PPGN/2-FGNN-style matrix-product layer, and an exploratory
  cumulative readout;
- pinned BREC growth and exact-oracle audits, plus exploratory neural and
  scaling runners.

The exact oracle supports arbitrary paper $k$. The optional neural baseline
currently specializes to paper $k=3$; higher-$k$ neural tensors are left as
an explicit future baseline rather than hidden behind an impractical generic
implementation.

## Installation

```bash
python -m pip install -e '.[dev]'
```

For the neural model:

```bash
python -m pip install -e '.[dev,neural]'
```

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
and the machine-local coherent crossover grid. These records bind the pinned
BREC digest, configuration, runtime, and source manifest; rerun them before a
release after any covered source changes.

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
