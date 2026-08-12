# Experiments

All experiment outputs are content-addressed and bind the source files,
configuration, runtime, and external dataset digest used to produce them.
Datasets, checkpoints, and ordinary result directories are not committed;
the small release-facing audit records under `publication/evidence/` are the
deliberate exception.

The `experiments/` modules and `configs/` files are checkout-only research
assets. They are intentionally not included in the installable wheel, whose
package discovery is restricted to `src/`; run the commands below from a
repository checkout after installing the project environment.

## BREC artifact

Download `Non-GNNs/brec_nonGNN.npy` from the official
[GraphPKU/BREC](https://github.com/GraphPKU/BREC) repository and install it at
`.cache/brec/brec_nonGNN.npy`. Every production loader requires SHA-256

```text
f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208
```

The main benchmark is rows 0--399. Rows 400--799 are the release reliability
data and are never silently counted as extra non-isomorphic pairs.

## Deterministic experiments

Audit graph growth and compare the materialized costs of paper 3-, 4-, and
5-WL before starting refinement:

```bash
python -m experiments.brec.audit_growth --config configs/brec_growth.toml
```

Run the cumulative exact ILG tower, resuming from one atomic record per pair:

```bash
python -m experiments.brec.run_exact --config configs/brec_exact.toml
```

Audit the count/multiset kernels under four round schedules on the pinned,
bounded 24-pair depth-0/1/2 selection:

```bash
python -m experiments.brec.audit_kernel_parity \
  --config configs/brec_kernel_parity.toml
```

This optional audit requires the external artifact. The retained development
record at
[`publication/evidence/brec_kernel_parity_v1.json`](../publication/evidence/brec_kernel_parity_v1.json)
passed all 72 depth records, with 24/24 pairs fully checked and no backend
substitution. Its source manifest describes the exact checkpoint tested;
rerun the audit after covered source changes.

For array jobs, add `--pair-index INDEX`. For one-process diagnostics, add
`--workers 1`. `--signature exact-depth` evaluates only the deepest level;
`cumulative` is the safe general-simple-graph signature because it retains
root isolates and earlier Whitney-exception information.

## Neural experiment contracts

`configs/brec_neural_legacy_manifest.toml` records the user-verified 359/400
exact-MLP, float64, one-line-step result from the prior repository. It is
deliberately non-runnable because the exact-color quotient and legacy training
executor have not been ported. `configs/brec_neural_optimized.toml` is a
runnable exploratory contract for the implemented bilinear backend. It retains
float64 loss and test statistics, enables cumulative adaptive depth, and must
earn its own BREC result rather than inheriting the historical score.

Validate the runnable optimized protocol and preflight every requested depth
against actual BREC graph sizes before model allocation. The planner
deliberately rejects the legacy evidence manifest because its executor has not
been ported:

```bash
python -m experiments.neural.plan \
  --config configs/brec_neural_optimized.toml
```

Run one or more exploratory pair/seed cells with the same allocation contract:

```bash
python -m experiments.neural.run_brec \
  --config configs/brec_neural_optimized.toml \
  --pair-index 0 --seed 400 --device cpu
```

The runner writes one atomic cell per fresh model and an aggregate after every
attempt. Each record binds the configuration, source, pinned artifact, exact
pair, selected depth, runtime contract, relabel seeds, and seed-2022
same-graph reliability control. It deliberately enables the configured
covariance ridge, unlike the public evaluator's default path; this makes the
invariant model's singular-covariance case defined, but also makes the contract
release-style rather than byte-identical. The current schema intentionally
leaves cross-seed aggregation undefined, so the runner reports per-seed
outcomes and does not manufacture a headline score or inherit the legacy
359/400 value.

## Synthetic scaling

The graph-family benchmark contrasts bounded-degree paths/cycles/prisms with
hub-heavy stars and dense complete graphs. It reports line construction time,
tuple states, replacement messages, and effective root-size exponents:

```bash
python -m experiments.scaling.run_growth --config configs/scaling.toml
```

The neural microbenchmark compares the exact-factorized layer against a
vectorized literal evaluator with identical weights at small order, and times
the PPGN/GEMM backend separately:

```bash
python -m experiments.scaling.run_neural --config configs/neural_scaling.toml
```

The two neural backends are different model families, so their wall times are
a systems comparison rather than an expressivity or accuracy comparison.

Calibrate the exact paper-3 count-table route against the collision-free
multiset route on the current machine:

```bash
python -m experiments.scaling.run_coherent \
  --config configs/coherent_scaling.toml
```

Every grid point is checked for equality of the resulting joint partition
before its timing is recorded. The recommended threshold in the output is
hardware-specific calibration data, not a complexity theorem.
