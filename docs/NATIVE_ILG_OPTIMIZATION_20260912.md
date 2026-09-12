# Native ILG: composed message mixing on the A800

This is a bounded optimization study, not the full 39-pair BREC experiment.
The implementation is committed at `2e502cc`. It changes only the streamed
native ILG path; the frozen v7 implementation remains the comparison source.
Both use width 16, five layers, FP64, sin(5x), and the native readout.
The [measurement summary](../publication/evidence/native_ilg_optimization_20260912/summary.json)
retains all timing alternatives, both full-control pilots, numerical comparisons
and the verified archive hash.

## Algebra and validation

For each product stripe p, the previous executor applied W to the message and
then U to incorporate it into the update. The executor now forms C = UW once
per layer execution and evaluates Cp. There is no intervening nonlinearity.
All original parameters, the N times message-bias contribution, update bias,
residual and normalization are retained. No composed weight survives a call
or an optimizer update.

Backward accumulates the small matrix adjoint
`dC += preactivation_adjoint.T @ product` over row tiles and product stripes,
then propagates it into U and W once. Product adjoints use C directly. This
preserves the real-valued equations and their derivatives; reassociation can
change floating-point results, especially in deep sine networks.

The local layer/regression run passed 121 tests, an independent encoder/storage
check passed 27 tests, and both actual CUDA FP64 dense/Fourier full-encoder
output and all-parameter-gradient tests passed. Tests cover frozen parameters,
unequal widths, absent message bias, empty graphs, residuals, LayerNorm,
accumulation across backward calls, and recomputation after parameter changes.

## Largest-case timing and memory

Pair 345 has 109,156 vertices at depth three. These are complete single-view
forwards on the same A800 80GB, using row tiles of 524,288 and reference-order
1024 conditioning. The performance seed policy constructs the model once;
scored BREC pilots use the separately declared preceding-model construction.
The retained state dictionaries are identical across matched timing variants.
Memory uses decimal GB, not GiB.

| Execution | Channel tile | Seconds/view | Peak reserved GB |
|---|---:|---:|---:|
| Previous native | 1 | 104.31 | 47.78 |
| Composed native | 1 | 96.66 | 47.78 |
| Composed native | 2 | 119.32 | 54.10 |
| Previous native, earlier probe | 4 | 82.70 | 66.15 |
| Composed native | 4 | 81.17 | 66.15 |

The matched narrow-channel forward was about 7.3% faster. The roughly 2%
difference between wider-channel measurements is modest and lacks repeated
timing statistics. Two-channel execution was slower and is not recommended
from these measurements. Narrow-channel native execution uses less memory
than the previously reported 48.54GB G²N² measurement, but remains slower than
its 50.37s forward. The previous native memory gap primarily reflected wider
product workspace; this change does not reduce the two persistent pair states.

The large reduction in arithmetic inside message mixing did not translate into
a large overall speedup. The remaining computation still includes two sine
products per message channel, their Fourier transforms, route construction,
and nonlinear readouts. These measurements do not establish native ILG as the
fastest backbone.

For one seed and 128 independent views per scored pair, the existing compressed
work-scaling scenarios give approximately 13.9–18.6h for all 39 pairs at
channel 1, or 11.7–15.6h at channel 4. Preparation and artifact I/O are additional;
these are projections, not measured full-benchmark times or deadline bounds.

## Numerical limits

The largest-case output changed substantially under reassociation, despite
identical weights and successful small-graph parity checks. Consequently,
capacity/timing success alone is insufficient to endorse numerical reliability.
Preserve the complete main and own-control cohorts and retain all failed
diagnostics. Neither the implementation change nor these timings establish
39/39 neural recovery.

The subsequent four-view largest-pair diagnostic was encouraging: its main
embedding difference had norm 0.09608, versus 1.05e-9 for its own isomorphic
relabelings. A separately executed repeat of the same main0 input under the
composed channel-1 schedule was bitwise identical. All four views took 385.47s
and reserved 47.78GB. This is a numerical diagnostic with one main and one
own comparison, not the complete 32-plus-32-comparison BREC test. In particular,
large differences between execution schedules should not be confused with
the observed within-schedule relabeling noise.

On pair 320 without conditioning, the composed channel-1 model passed the
full 128-view test with main T² 4.904e19 and own-control T² 1.0247. Evaluation
took 150.14s, compared with the earlier channel-4 pilot's 77.14s under the old
source. That comparison changes both execution choices: it illustrates that
the low-memory schedule should not be assumed fastest on smaller graphs.

The reference-1024 pair-320 pilot also passed all 128 views: main T² 7.100e13,
own-control T² 0.7863, evaluation 141.45s. These two successful development
pilots do not certify the largest graphs.

A complete two-graph forward/backward/Adam probe on pair 320 also completed:
18.82s total (2.23s forward, 16.49s backward, 0.095s Adam), reserving 0.491GB.
This verifies the small-case optimizer path; it is neither a full logical BREC
batch nor a largest-case training-capacity measurement.

The next structural optimization to investigate is an exact first-layer
specialization using the nine ordered atomic-relation combinations. It could
avoid the first layer's repeated learned products, but was not implemented or
timed in this pass. It should be considered separately from reduced message
width or changed nonlinearities, which alter the finite model.

## Boundary for subsequent optimization

Native ILG may receive explicitly documented model-specific changes. For the
other backbones, structural preprocessing, exact execution schedules and memory
reuse should preserve the declared architecture, parameters, nonlinearities,
normalization, loss and evaluation protocol. The current FP64/sin(5x) setups
are declared variants of the published backbones; they should not be described
as identical to published ReLU configurations. Original PPGN has no compressed
depth-three implementation in this runner and is separate remaining work.
