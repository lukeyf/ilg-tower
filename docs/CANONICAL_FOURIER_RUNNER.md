# Official-cohort BREC at line depth three

For the measured A800 resource envelope, numerical pilot failures and current
limits on a full-cohort claim, see
[the optimization assessment](A800_OPTIMIZATION_20260912.md). Execution capacity
does not establish recovery of every theoretical separation.
The [native ILG follow-up](NATIVE_ILG_OPTIMIZATION_20260912.md) records the
composed message maps, their backward validation and subsequent numerical probes.

`experiments.neural.run_canonical_fourier` runs PPGN++, G²N² and native joint
ILG on the 39 CFI pairs assigned depth three: 320–353 and 355–359. It uses the
same stored `brec_v3.npy` cohorts as the canonical dense workers: 32 alternating
main comparisons and each pair's own 32 reliability comparisons. The pinned
`brec_nonGNN.npy` supplies only the indexed roots needed to verify the existing
Fourier coordinate plans.

Each encoder retains its native 16-output top-layer head, width 16, five
layers, FP64, sin(5x), and preceding-model construction sequence. PPGN++ and
G²N² retain hidden LayerNorm. Joint ILG has no hidden normalization and uses
parameter-free output LayerNorm with epsilon 1e-5. Training retains Adam
1e-4/1e-4, 32-graph logical batches, 20 maximum epochs, and mean cosine-loss
early stopping at 0.2. Each comparison backpropagates immediately; parameter
gradients accumulate over 16 comparisons before Adam.

The numerical profile is **`fourier-products-weighted-readout-v1`**. Existing
Fourier products and multiplicity-weighted pooling preserve the real model
equations. They do not reproduce floating-point sorted dense sums. In
particular, this worker must not be labeled as the sorted-readout ILG arm.
Compare its observed separation and reliability with the selected dense arm.

For each stored graph, nauty recovers a root permutation and the worker checks
the complete mapped edge set. The permutation determines an independently
executed Fourier coordinate view. Two structural plans can be reused across
all relabelings; embeddings and learned activations are not reused. No color,
orbit identifier, graph label or isomorphism answer is fed to the model.

From the repository root, after CUDA parity and capacity checks:

```sh
PYTHONPATH=src:. python -m experiments.neural.run_canonical_fourier \
  --model jointilg3 --pairs 333 --seed 100 \
  --data /path/to/brec_v3.npy --artifact /path/to/brec_nonGNN.npy \
  --cache .cache/canonical-fourier --out results/canonical-r3-joint-s100
```

Use `--model ppgnpp` or `--model g2n2` with a separate output directory.
Omitting `--pairs` selects all 39 pairs. The default device is CUDA, with no
automatic CPU fallback. Explicit `--device cpu --epochs 1 --relabelings 2`
is a local smoke test, recorded as noncanonical. Canonical PPGN is not an
available model in this worker.

Resume using the identical command and source/runtime. Each completed logical
optimizer batch saves model, Adam, scheduler, RNG and cursor atomically in
`pairNNN/progress.pt`. Work after the most recent saved batch is replayed after
interruption. A completed result is skipped only after its binding and saved
artifact hashes match. `--stop-after-steps 1` exercises interruption after one
additional optimizer step; omit that flag when resuming normal execution.

`pairNNN/live.json` reports preparation phases, completed training comparisons,
the most recent checkpoint, and individual evaluation graphs. The final
`result.json` records both raw same-device RPC statistics, each pair's own
reliability decision, covariance diagnostics, timing and CUDA peaks. Retained
embeddings, model weights and verified cohort permutations are hash-bound.
No ridge, alternative covariance rule, best-epoch selection or imputed oracle
success changes the raw benchmark result.

## Untrained evaluation

Add `--untrained` to evaluate the initialized FP64 sin(5x) encoder without
training. The same seed and preceding-model construction sequence select the
initial parameters. Optional fixed-cell scaling and evaluation execution options
remain available. All 64 stored main graphs and all 64 own-reliability graphs
execute independently, followed by the unchanged raw RPC statistic and control.
This measures untrained separation; it is not the canonical trained BREC protocol.

Use a separate output directory, for example:

```sh
PYTHONPATH=src:. python -m experiments.neural.run_canonical_fourier \
  --model jointilg3 --pairs 333 --seed 100 --untrained \
  --data /path/to/brec_v3.npy --artifact /path/to/brec_nonGNN.npy \
  --cache .cache/canonical-fourier --out results/untrained-r3-joint-s100
```

Untrained mode requires the full 32 comparisons per cohort. Omit training
schedule options (`--epochs`, `--training-relabelings`, `--stop-after-steps`).
No optimizer, backward pass, scheduler or training checkpoint is created.
The profile and result record `training_mode: untrained`, zero epochs and
optimizer steps, zero training time, an empty loss history and a null last loss.
The saved weights are the evaluated initialized weights.

An interrupted untrained cell restarts its evaluation from the same initialized
parameters. Valid completed cells are skipped after checking their binding and
artifact hashes. Trained and untrained output bindings cannot be mixed, and an
unexpected training checkpoint is rejected. No embeddings are imputed on resume.

## Prespecified training-relabeling ablation

`--training-relabelings 2` reduces training to comparisons 0 and 16, one from
each original logical batch. Four selects 0, 8, 16 and 24; eight and sixteen
use the corresponding equally spaced indices. Each batch averages its
selected losses and gradients, and **both Adam updates remain in every
production epoch**. Early stopping uses the average selected training loss;
no evaluation statistic selects an epoch or training comparison.

The default `--relabelings 32` remains unchanged: all 64 stored main graphs
and all 64 own-reliability graphs execute independently for final evaluation.
Reduced training is recorded as a noncanonical training schedule even though
the full raw BREC evaluation remains. This is a training ablation: permutation
equivariance makes relabeling gradients redundant over exact arithmetic, but
finite-precision trajectories can differ, so separation must be measured.

Omitting `--training-relabelings` retains every available training comparison
and the preceding execution order. This also preserves the smaller, explicitly
noncanonical CPU smoke schedules. The effective training count and selected
indices bind checkpoints and results; changing them requires a new output
directory. Optimizer-boundary resumption works for both schedules.

## Evaluation tiles

`--evaluation-row-chunk-size` changes only the final evaluation row tile;
omitting it uses the training `--row-chunk-size`. The optional
`--evaluation-channel-chunk-size` accepts 1,2 or4 and defaults to1. Training
continues to use its original row tile and one channel. Evaluation wraps the
same trained encoder and parameter objects, without reconstruction or
reinitialization. All64 main and64 own-control graphs still execute independently.

The effective evaluation tiles are recorded in the profile, checkpoint and
result binding. The defaults preserve the previous execution order and outputs.
Larger tiles preserve the real equations but can change floating-point reduction
order, so measure separation and own reliability under the declared setting.
Choose tiles before the run; changing them requires a separate output binding,
and evaluation scores never select training epochs.

An 80-billion-byte allocator cap is active by default. The row tile is
131,072; Fourier tiles contain 4,194,304 entries and one product channel.
Planning estimates precede training. `--allow-estimate-over-budget` permits a
deliberate CUDA measurement past that estimate while retaining the actual
allocator cap. The preflight estimate uses training tiles and does not bound
the peak of wider inference tiles. The allocator cap and recorded peak cover
the entire invocation, including evaluation. A complete hard-case GPU measurement is still required; local
correctness and the earlier four-layer receipts do not establish a five-layer
fit.

## Structural execution optimizations

Diagonal masks use the fixed equality indices directly. Native ILG retains
one execution-local `uint8` atomic-code array, built a tile at a time, to avoid
reconstructing and transferring the same relation labels in every sine
channel. The cache is capped at 160 million bytes per graph; larger states
use the original tiled lookup. Two simultaneously active graph contexts
reserve two caches. No learned states, predictions, or caches are shared
between cohort executions. Supported compressed undirected graphs have
identical atomic labels on a pair and its reverse; the generic dense path
still supports asymmetric user-supplied labels.

Products executed without gradients release their two transformed operands
before the inverse transform. The gradient-enabled product retains the
original adjoint. These changes preserve floating-point arithmetic order;
tests compare cached/uncached relabelled outputs and parameter gradients
bitwise and check inference product equality and temporary-buffer lifetimes.
Their speed and largest-case capacity still require measurement on CUDA.

Structural cache files include compiler/backend source hashes. Changes to those
sources need a new cache directory; worker-only evaluation options can reuse
unchanged structural plans. Do not rewrite cache provenance to bypass validation.
Full-cohort runs must also bound regenerable cache disk
use while retaining all learned results and evidence.

## Optional PPGN++ inference producer cache

`--evaluation-cache-ppgn-producers` computes each left/right producer's hidden
MLP once per row tile and caches its projected channels. Projections, products
and additions retain the original one-channel order. Once both producer caches
exist, the inference-owned input can become the pointwise update accumulator.
This removes repeated hidden-MLP work while retaining the same parameters and
equations. It requires one-channel PPGN++ evaluation and is disabled by default.

Each graph executes independently. No learned cache survives a forward. Training
and backward prefix replay use the original schedule: an already-live adjoint
would otherwise increase their peak memory. Uniform hidden-width inference holds
three full feature arrays; the first layer additionally retains its three-channel
atomic input. Product stripes, metadata and workspace must be added to this
count. The allocator cap and complete GPU peak measurement remain necessary.

## Native ILG inference optimizations

`--evaluation-atomic-first-layer` evaluates the first native layer using nine
exact relation-pair counts derived from line-graph endpoints. GPU row tiles
avoid full initial hidden states and first-layer Fourier products, and populate
the existing bounded relation-code cache. It requires a Fourier relabel view
of a line graph and preserves every original parameter and readout.

`--evaluation-cache-joint-operands` reuses each route for sine and cosine,
retaining two additional channel stripes. Both flags are native-inference-only;
training and gradient replay keep their ordinary schedule. Tiny projected
relation tables are shared within each layer execution in both paths.

See [the measured native ablation](NATIVE_ILG_STRUCTURAL_OPTIMIZATION_20260912.md)
for the selected channel1 profile, memory tradeoff, numerical controls and
remaining validation scope. These options preserve real equations but do not
make the old and new executor bitwise identical in general. Every stored
main/control graph still receives an independent forward.

## Optional conditioning for large carriers

`--scale-reference-order 1024` selects a separate initialization and optimization
profile. For each trained cell, let N be the larger of the two carrier orders
and fix s to the largest power of two at most min(1, 1024/N). The same s applies
to both graphs and every main and own-control relabeling. Whole parameter
tensors producing replacement sums/products are initialized at s times their
ordinary value; the first graph-head weight is initialized at s² times its
ordinary value. Their Adam learning rates receive the corresponding factors.
Biases that contribute to replacement sums are included. The cell record lists
every affected parameter and factor.

These nonzero scalings retain the original network function class. They change
the starting weights and training trajectory; they are not an exact executor
optimization for the previous weights. Adam epsilon and weight decay retain
their existing values. Scaling only gradients would not implement this rule.
Carriers up to the reference order use the original initialization and single
optimizer group without any tensor writes. Evaluation still executes all 128
stored views. This profile is experimental until those reliability controls
and the learned separation results have been measured.
