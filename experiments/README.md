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

### Exact BREC depth ledger and pair 354

The audited minimum-depth ledger is regenerated from completed exact records:

```bash
python -m experiments.brec.build_min_depth_ledger
```

It rejects finite-round or fingerprint equality as lower-bound evidence.  The
current record has exact minima for 399 pairs; pair 354 alone has the exact
lower bound `r >= 4`, from stable pair refinement on its depth-three line
graph.

Pair 354 has a separate, resource-bounded depth-four path.  First generate
the exact full-automorphism action and point-orbit artifacts; the default is a
preflight and execution must be requested explicitly:

```bash
python -m experiments.brec.audit_pair354_full_aut_burnside \
  --execute --max-rss-mb 640 \
  --max-burnside-payload-mb 256 \
  --max-compact-build-payload-mb 256
```

Then preflight or explicitly evaluate the fixed treewidth-two `Q4`
homomorphism witness:

```bash
python -m experiments.brec.evaluate_pair354_q4_full_aut \
  --evaluate \
  --r3-lower-bound \
    results/brec_exact_aligned_stability_pair354_r3/pair_000354.json
```

The evaluator consumes only the audited orbit artifacts, runs the two mates
in separate RSS-watched processes, and never materializes a depth-four pair
table.  Unequal exact modular residues certify separation by pair 2-FWL at
depth four; equal residues are explicitly inconclusive.  See
[`docs/PAIR354_R4_OPTIMIZATION.md`](../docs/PAIR354_R4_OPTIMIZATION.md) for the
mathematical circuit, resource barriers, and optimization ladder.

The complete first canonical pair-refinement round on `L^4` can also be
preflighted or evaluated from the same full-automorphism artifacts:

```bash
python -m experiments.brec.evaluate_pair354_first_round_full_aut --evaluate
```

This runner compares a joint literal signature table, not local color IDs.
It evaluates one complete row per point-orbit representative, weights by the
exact orbit size, and runs the two sides sequentially under a strict
sub-GiB envelope.  The audited pair-354 result has equal first-round
histograms; this rules out separation in round one only and makes no claim
about later rounds.

The compiled 32-member path--Hadamard witness bank uses the exact native
`p=524287` backend by default.  Preflight is the default; evaluation is
explicit:

```bash
python -m experiments.brec.evaluate_pair354_phc_witness_bank --evaluate
```

The native library is built once in an isolated monitored process group,
content-addressed, and privately verified by each sequential side worker.
Every native contribution is normalized to the same canonical `uint64`
receipt used by the NumPy/SciPy oracle.  The audited pair-354 run found no
mismatch among the 32 explicit treewidth-two witnesses.

The retained rooted contributions admit an exact, graph-free closure under
one-point unions of two through four bank members:

```bash
python -m experiments.brec.evaluate_pair354_rooted_gluing_closure --evaluate
```

This checks another 58,872 explicit treewidth-two witnesses.  The current
pair-354 closure also has equal residues and is therefore inconclusive.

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
