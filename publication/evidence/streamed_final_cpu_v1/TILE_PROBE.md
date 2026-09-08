# Bounded exact second-round CPU tile probe

The retained [receipt](tile_probe.json) measures exact queries on both sides of
BREC pairs 146, 360 and 363. It also measures selected second-layer neural
outputs and vector–Jacobian products (VJPs). It does **not** execute a complete
graph, score a BREC pair, measure a GPU, or estimate training time.

Reproduce from the repository root, using a new output path because the runner
refuses to overwrite existing receipts:

```sh
PYTHONPATH=src:. python experiments/neural/probe_regular_second_tiles.py --neural \
  --output /tmp/regular-second-tiles-new.json
```

The retained run took 42.61 seconds on macOS 26.6.2 / ARM, Python 3.12.4,
NumPy 2.5.0; neural operations used one PyTorch CPU thread. The receipt records
the exact environment, pinned BREC artifact digest, seed 20260908, and hashes
of 27 source files. Git HEAD was `67beee0d9343fa4daa81c9a05f86db7e90376e3b`,
with the new implementation identified by those source hashes. The run was
repeated after the final source freeze; all retained source hashes match the
implementation at that point. Exact tile and neural output/VJP hashes also
matched the preceding run.

## Exact query timings

Each size/stratum uses one excluded warmup and three timed evaluations of the
same targets. The table gives the median. Preparation is measured once per
graph; CPU and filesystem caches were not explicitly flushed. Target creation,
hashing and extra transpose checks are outside the query timer.

Uniform targets are independent, uniformly sampled ordered vertex pairs of
the implicit top graph, with replacement. The separate stress stratum has
near-equal numbers of diagonal pairs, adjacent pairs sharing their wedge
center and one arm, and nonadjacent pairs sharing their center but neither
arm. Every stress target exercises the overlap fallback; it is deliberately
unrepresentative of the uniform distribution.

| Pair / side | Preparation (s) | Uniform, 1,024 targets (µs/target) | Uniform, 8,192 targets (µs/target) | Stress, 8,192 targets (µs/target) |
|---|---:|---:|---:|---:|
| 146 / 0 | 0.0294 | 4.16 | 5.60 | 137.81 |
| 146 / 1 | 0.0302 | 6.53 | 6.41 | 136.82 |
| 360 / 0 | 0.7621 | 1.96 | 2.37 | 133.78 |
| 360 / 1 | 0.7329 | 2.43 | 2.59 | 134.36 |
| 363 / 0 | 0.7323 | 2.37 | 2.76 | 134.22 |
| 363 / 1 | 0.7367 | 2.65 | 2.51 | 135.44 |

The 1,024-target stress medians were 133.13–138.35 µs/target. Among the
8,192-target uniform samples, 146 had 211/240 overlapping coordinate triples;
360 had 58/66, and 363 had 75/59. This distribution helps explain why the
smaller top graph has slower uniform queries: more sampled targets enter the
nonvectorized overlap route. This is an interpretation of the observed
stratum counts, not a separate controlled performance experiment.

All 24 query rows passed nonnegativity, exact histogram mass equal to the top
order, deterministic integer output hashes across repeats, and a 32-target
transpose check. Input and output hashes are retained. These consistency
checks complement the implementation's separate literal correctness tests;
mass conservation alone is not a proof of the histogram formula.

## Memory scope

All values below use decimal MB. The query objects store matrices on
`K=L(root)`, neighbor ranks and the analytic first-round prefix. They do not
store all top vertices, a top pair matrix, or a second-round class namespace.

| Pair(s) | Top order | Resident NumPy payload (MB) | Preparation payload bound (MB) | 1,024-target query payload bound (MB) | 8,192-target query payload bound (MB) |
|---|---:|---:|---:|---:|---:|
| 146 | 176,715 | 1.674 | 3.363 | 4.041 | 20.556 |
| 360, 363 | 1,562,085 | 14.727 | 29.102 | 17.095 | 33.610 |

Query bounds include the resident arrays and returned histograms. They exclude
caller-owned target arrays: 0.049 MB for 1,024 targets or 0.393 MB for 8,192.
The returned 8,192-target tile itself occupies 4.202 MB and is already included
in the bound. NumPy bounds do not measure Python objects, allocator retention,
temporary library internals, or total process memory.

The maximum observed query-stage process RSS and cumulative OS high-water
were both 354.62 MB. With the neural probes included, the largest current RSS
snapshot and cumulative high-water were both 468.06 MB. These are
process-wide observations from one serial run, including imports, input data,
preceding allocations, and PyTorch. They are not isolated per-tile memory
peaks or a measured GPU requirement. Snapshots and high-water readings are
taken consecutively, not atomically.

## Selected neural second-layer execution

On pair 363, side 0, both target sizes and both strata were evaluated using
the existing PPGN++, G²N² and joint ILG-3 encoders at width 32, FP64, sine
frequency 5, and LayerNorm. Native channel defaults were retained; the joint
model used its sine-product identity. Each model's unchanged initialization
and exact first layer produced the actual retained prefix states. All eight
first-round pair classes were present; G²N² had one prefix node class.

The VJP includes every second-layer parameter and the retained prefix
pair/node leaves. It does not include the first-layer parameter chain or a
graph pool/readout. A bounded target batch is passed directly to the layer;
it is never misrepresented as a complete final source. Parameters are hashed
before/after and remain unchanged. Outputs and VJPs were finite and identical
across repeats on this machine; this is an execution observation, not a new
floating-point equivalence proof or BREC reliability result.

The following are medians of three repetitions after one warmup for 8,192
targets. Sparse metadata construction is outside the forward/VJP timers.

| Model | Uniform forward (ms) | Uniform VJP (ms) | Stress forward (ms) | Stress VJP (ms) |
|---|---:|---:|---:|---:|
| PPGN++ | 21.40 | 34.62 | 20.94 | 33.29 |
| G²N² | 24.06 | 36.34 | 27.62 | 41.39 |
| Joint ILG-3 | 40.68 | 68.97 | 36.03 | 59.90 |

The uniform batch contains 169,061 sparse replacement tokens; the stress
batch contains 153,691. Query plus sparse conversion took 29–36 ms for
the uniform batch and 1.13–1.24 s for the stress batch, so the overlap query
dominates that deliberately adverse stratum. Full 1,024-target timings,
warmups, raw repetitions, parameter/prefix/output hashes and VJP magnitude
checks are retained in the receipt.

These measurements show that exact second-round target queries and local
neural derivatives can be evaluated in small bounded working space. A
complete ordered-pair pass still has 31,228,191,225 targets for pair 146 and
2,440,109,547,225 targets for pairs 360/363. None of those complete passes was
attempted, and these sampled timings are not converted into a full-pass or
training ETA. Later retained states, deeper execution, FP32 sine phase
sensitivity, and BREC separation remain separate issues.
