# A800 feasibility and optimization assessment

This pass concerns execution feasibility, not a completed BREC experiment.
The user explicitly deferred the full benchmark. The compressed runner covers
native ILG, PPGN++, and G²N²; original PPGN is a separate implementation and is
not covered by these measurements.

The [measurement summary](../publication/evidence/a800_optimization_20260912/summary.json)
retains all nine development pilot outcomes, the timing alternatives, receipt
hashes and hashes of the verified source/results archives. Runnable worker
source is committed at502625a; the full benchmark remains deferred.

The target is one seed on the 39 CFI pairs assigned depth three, using width16,
five layers, FP64, sin(5x), and the native 16-dimensional output. A scored cell
retains all32 main comparisons and all32 of its own reliability comparisons:
128 independently executed stored graph views. Keep the raw GPU RPC/T² rule,
threshold72.34, finite statistics, own-control requirement, and existing
comparison between main and control statistics. No theoretical score or reused
embedding substitutes for a neural evaluation.

## What is established

Largest pair345 has109,156 vertices after three line transformations. Measured
complete forwards fit one A80080GB at width16 and FP64. The pair-state executor
uses exact symmetry structure rather than materializing every dense vertex
pair. Its Fourier products and multiplicity-weighted readout preserve the real
model equations but do not reproduce the rounding of sorted dense reductions.
Small dense/Fourier output and parameter-gradient parity checks have passed.

The retained low-cost changes are bounded tensor lifetimes, structural metadata
reuse, independent inference tiles, and an optional PPGN++ inference producer
cache. That cache retains channel1 arithmetic, was checked bitwise on small
CUDA cases, and is disabled during gradient execution. Larger row/channel
tiles preserve the real equations but may change rounding; a timing improvement
alone is not a reliability result. No precision or width reduction is needed
for the measured untrained forwards.

Explicit `--untrained` execution removes Adam, backward replay and training
forwards. It retains the declared seeded initialization, all evaluation views,
weights, source/config bindings and raw embeddings. Completed cells can be
reused under identical bindings; an interrupted evaluation restarts that cell.
The implementation is committed at502625a, with32 targeted runner tests passed
both locally and on the A800.

## Numerical conditioning is not an exact execution optimization

Fixed-cell branch/head scaling preserves the parameterized model family but
changes the initialized function and subsequent optimization. It must be
declared separately from exact memory scheduling.

The reference128 untrained pilot passed pair333 for all three models but failed
pair320 for all three, with valid own controls. Removing that scaling while
retaining seed100, FP64, sin5 and all128 views recovered pair320:

| Backbone | Main T² | Own-control T² | Result |
|---|---:|---:|---|
| G²N² |3.0436e10|1.2917|Pass|
| PPGN++ |9.2122e20|1.8838|Pass|
| Native ILG |1.5812e20|0.9962|Pass|

These are development pilots, not evidence for recovery of all39 pairs.
Earlier largest-case G²N² diagnostics exposed substantial rounding amplification
in the unscaled sine network. Stronger scaling reduced numerical amplification
but could suppress the separation signal. Therefore neither an unscaled nor a
uniform reference128 full-cohort configuration is certified by this pass.

## Runtime and storage scope

These are the fastest observed largest-case forwards, with GB in decimal
bytes/1e9. They include one complete independently executed graph view, not a
training step. Timed models use the single-construction performance seed policy;
scored pilots use the runner's preceding-model construction policy. Do not
merge their separation evidence.

| Backbone | Row/channel tile | Seconds/view | Peak reserved GB | All39 evaluation-only scenarios |
|---|---:|---:|---:|---:|
| G²N² |1,048,576 /1|50.375|48.54|7.3–9.7h|
| PPGN++ |1,048,576 /4|104.882|69.07|15.1–20.2h|
| Native ILG |524,288 /4|82.701|66.16|11.9–15.9h|

G²N² previously took60.237s/view on the four-view anchor; increasing the row
tile first gave52.480s, then50.375s without increasing its peak reservation.
PPGN++ previously took108.485s at row524,288; the new single-view measurement
is about3% lower, a modest difference without repeated timing statistics.
The larger ILG tile took87.064s and offered no speed improvement, so retain
524,288. The optional exact channel1 PPGN++ producer cache took121.176s and
70.56GB at row524,288; it remains an alternative when retaining narrow-channel
arithmetic matters more than the fastest observed schedule.

All three models sequentially occupy one A800 for approximately34.3–45.8h
of evaluation under these scenarios, plus preparation. The one-day target is
per model, not for the entire three-model study. Four largest-case timings and
three full-control conditioning diagnostics completed in the final bounded
pass. The lower-depth V100 work was already complete and preserved separately.

Cost forecasts use the actual compressed product work and stored pair states,
not dense N³ scaling. Relative to345, their cohort sums are4.0552 and5.4186.
For a measured single-view time t, evaluation-only scenarios are
`128 * t * (4.0552 to 5.4186) / 3600` hours. They are two work-scaling scenarios,
not confidence bounds. Preparation, relabel transport, small-kernel overhead,
and artifact writing are additional. A second large-pair timing and cold-cache
preparation remain unmeasured. No firm24-hour wall-clock guarantee is claimed.

All78 uncompressed structural plans require more than55.5GB, exceeding this
rental's50GB scratch. Process the selected models for one pair before evicting
only its regenerable plans. Retain results, weights, embeddings and provenance.
Lossless ZIP compression is accepted by the existing loader and was verified
on a small plan; its largest/full-cohort storage reduction remains unmeasured.

The next experiment should first validate a declared numerical configuration
on a large case with its full own controls. Do not launch all39 merely because
the tensors fit or extrapolated forward cost is below one day. Keep trained
lower-depth results and untrained depth-three results explicitly distinguished
in the paper. The finite-width model's success remains empirical.
