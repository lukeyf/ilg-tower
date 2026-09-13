# Native ILG nonseparation: initialization and readout diagnostics

This is a separate development study on the two native r=3 negatives, pairs
337 and 340. The original seed-100 benchmark remains 37/39, including both
negative results. No production result, backbone or running PPGN++ worker is
changed by this study. The final requested constraint is sin(5x) throughout.

## Question and controls

The native profile used FP64, width 16, five interaction layers, no hidden
normalization, parameter-free output LayerNorm, and reference-order 1024
initialization conditioning. It retained nonlinear readouts of initialization
and every interaction layer. Adapter “top-only” refers to line depth, not the
last neural layer.

Both negative cells have valid own controls. Their graph contrast is at the
relabeling noise floor, rather than close to the separation threshold:

| Pair | Original main T² | Original own T² | Mean graph difference | Own paired-difference RMS |
|---|---:|---:|---:|---:|
| 337 | 1.22269 | 0.90213 | 1.15e-10 | 6.15e-10 |
| 340 | 1.28326 | 0.73535 | 5.32e-11 | 4.32e-10 |

The archived weights, embeddings and cohort hashes verify. The exact ledger
contains positive separating certificates by refinement round 4 for both pairs;
these are upper bounds, not claims about the first separating round. Increasing
depth is therefore not an established remedy for a missing refinement round.

All matched seed-100 probes load the actual archived weights. Recreating the
same seed on another CPU platform does not guarantee bitwise-identical normal
initialization. Conditioning is reversed by exact powers of two before applying
the declared alternative. Changes of seed are retained as separate probes.

## What changed during optimization

The original encoder commit `aec2115` already pooled all pairs together, used
constant object features, and had no separate transpose-state or diagonal branch.
The later changes to `joint_ilg3.py` only added execution dispatch; `layers.py`
is unchanged. These architectural choices were not removed by optimization.

The message-matrix composition (`2e502cc`) and atomic/operand optimizations
(`520d317`) preserve real-valued equations, with different floating-point
association. Parameter conditioning (`cf7bcc1`, exposed in `9465b86`) has a
different scope: it preserves the parameterized function class but changes the
particular initialized function used by an untrained experiment.

For pair 340, reference 1024 scales message-second weights and biases by 1/16 and
the graph head's first weight by 1/256. Pair 337 uses 1/64 and 1/4096. These factors
affect sine preactivations throughout the network. They are not just output
rescalings. Successes elsewhere in a scaling bucket cannot rule out an effect
on a particular difficult pair.

## Bounded screening

Reduced-cohort screens use four independently evaluated main graphs and four
own-control graphs. They are diagnostics, not BREC passes; their rank-deficient
T² values must not be compared as if they were full 32-comparison tests.

On pair 340, seeds 200/300, hidden LayerNorm, preserved-prefix four/six layers,
and stronger downward conditioning did not expose clear graph contrast. Earlier
frequency probes were exploratory; they were discontinued when the user fixed
sin(5x). All attempts, including stopped cells, are preserved.

With sin(5x), disabling the atomic first layer and reusable sine operands leaves
both pairs at the noise floor. This checks those two shortcuts, not every earlier
floating-point reassociation.

Undoing all initialization conditioning exposes strong contrast with the same
underlying random weights and original readout:

| Pair | Unscaled mean graph difference | Own paired-difference RMS | Scope |
|---|---:|---:|---|
| 337 | 3.97 | 1.11e-6 | Eight independently executed graphs |
| 340 | 6.51 | 1.39e-7 | Eight independently executed graphs |

Reference 4096 also exposes pair 340, but is insufficient for pair 337. This is a
direct matched-weight intervention; comparing the distribution of successes
across size buckets is not an equivalent causal test.

The readout diagnostic shares each graph's unchanged recurrence among four
16-output heads: original, diagonal-only, replacing the constant object slot
with the final learned diagonal summary, and split diagonal/off-diagonal
pooling. Diagonal multiplicities are checked against point-orbit sizes. The
split head retains the original off-diagonal/object weights and output layer,
and adds one declared fixed-seed diagonal weight block before sin(5x). These
are architecture diagnostics, not equivalent execution schedules.

None of these readout screens rescues either pair under the original scaled
recurrence. Diagonal-only main and own contrasts are both zero. The original
readout collected by the diagnostic matches the earlier baseline bitwise on
pair 340. This rules out those particular readout changes as an effective remedy
for this profile; it does not establish that every possible readout is equivalent.

A selective intervention on pair 340 isolates the conditioning effect:

| Changed parameters only | Mean main difference | Own paired-difference RMS |
|---|---:|---:|
| Restore message-second weights and biases | 5.81 | 3.92e-10 |
| Restore graph-head first weight | 6.78e-8 | 1.21e-7 |

Restoring message initialization exposes the contrast while retaining the
original head conditioning. Restoring only the head does not. This is a direct
matched-weight comparison, with sin(5x), architecture and executor fixed.

## Full confirmation and reporting boundary

Full confirmations use sin(5x), seed 100, width 16, five layers and unscaled
initialization on 337/340, with 338/339 as previously separated controls. Every
head receives 64 independently evaluated main graphs and 64 independently
evaluated own-control graphs. Statistics use CUDA FP64, the raw BREC
pseudoinverse covariance calculation, threshold 72.34 and the original
main/own closeness check. No ridge, substituted score, or changed label enters
the test.

Testing stopped at the user's request on 2026-09-13. Pair 337 stopped after
53 of 128 graph evaluations, before completing its main or own cohort. Its
promising small-screen contrast is not a full BREC confirmation. All diagnostic
workers, queues and the bounded study watcher are stopped. Completed full
controls are:

| Pair | Unscaled main T² | Unscaled own T² | Messages restored, head conditioned: main T² | Own T² |
|---|---:|---:|---:|---:|
| 340, original miss | 3.65e17 | 0.8272 | 1.16e22 | 0.8097 |
| 338, positive control | 2.87e17 | 0.3933 | 2.50e22 | 0.3180 |
| 339, positive control | 1.37e18 | 0.8446 | 2.36e22 | 1.0397 |

Every completed cell in this table passes the full criteria. Larger T² values
are not an accuracy ranking: covariance near the numerical noise floor can produce very
large statistics. The relevant evidence is main/own separation under the same
fixed criterion.

The message-only correction uses the full unscaled parents' saved summaries.
Their recurrence is identical; only the final head differs. Before changing that
head, the audit reproduces all 128 original normalized embeddings bitwise on
CUDA, evaluating each vector separately. It then restores the original head
weight factor and computes the full main and own statistics. No graph execution
is fabricated or counted twice. Parent weights, cohorts, summaries and embeddings
are checked against hashes and recorded in each derived result.

A successful development test does not retroactively turn the original 37/39
result into 39/39. A common final protocol must be fixed and evaluated across
the cohort before replacing the paper table.

For a straightforward rerun with the existing canonical runner, retain
sin(5x), FP64, width 16, five layers and the optimized executor, and omit
`--scale-reference-order 1024` to use unscaled initialization. Use a new output
directory: the changed function must not resume into the old scaled results.
The finer message-only correction is implemented in the diagnostic tools;
it is not a new production-runner option. It retains the original head
conditioning and is supported by the matched pair 340 intervention and the
three completed full controls, but pair 337 remains unconfirmed for it.

## Matched execution cost

Pair 340 was timed using the same stored graph, archived seed 100 weights,
FP64/sin(5x), width 16 and five layers. Three warmup forwards precede six
balanced permutations of the three profiles, giving six timed forwards per
profile. CUDA synchronization brackets each forward. PPGN++ and the pair 337
confirmation share the GPU, so these are matched shared-device measurements,
not isolated throughput guarantees.

| Profile | Median seconds/graph | Mean seconds/graph | Peak allocated GB |
|---|---:|---:|---:|
| Original scaled | 4.542 | 4.485 | 1.954 |
| Messages restored, head conditioned | 4.789 | 4.780 | 1.954 |
| Fully unscaled | 4.614 | 4.473 | 1.954 |

Peak allocated memory is identical at the reported precision. Median differences
are approximately +5.4% and +1.6%, respectively; the fully unscaled mean is
slightly lower than the baseline.
This short shared-device probe does not establish a consistent speed penalty.
The profiles use the same tensor shapes and executor. Parameter magnitudes
change; tensor-operation counts do not. The speed probe reuses one graph explicitly
for timing and makes no separation claim.

## Code and evidence

- `experiments/neural/probe_native_nonseparation.py`: anchored parameter,
  activation, depth and execution probes; optional full controls.
- `experiments/neural/native_readout_diagnostics.py`: pooled diagonal collection
  around the unchanged recurrence, with scoped hooks and bounded storage.
- `experiments/neural/probe_native_readouts.py`: shared-forward readout study
  with independent main/own cohorts, source hashes, weights and embeddings.
- `experiments/neural/rescore_native_head.py`: exact baseline replay followed by
  the isolated head correction on full independently evaluated cohorts.
- `experiments/neural/probe_native_scaling_speed.py`: balanced matched timing
  of the three scaling profiles; explicitly a shared-GPU speed test.
- Twenty-six focused tests verify parameter anchoring, shared-weight comparisons,
  dense/Fourier forward parity, diagonal multiplicities, readout invariance,
  split-head algebra, unchanged baseline/RNG/parameters, full-cohort provenance,
  exact head replay and rejection of tampered parent artifacts.

The workspace evidence is in
`../reproductions/native-nonseparation-study-20260913/`. Executed remote source
snapshots are retained there separately from subsequent local formatting.
The tracked `publication/evidence/native_ilg_nonseparation_20260913/results.json`
contains all 31 completed result records, their artifact verification manifest,
and the final stop receipt. Partial and discontinued experiments are preserved
in the local archives and are not counted as completed results.
The only live rental used for this study is the existing PPGN++ A800 on port 50639;
its original experiment and shutdown policy continue independently.
