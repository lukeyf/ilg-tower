# Official-cohort BREC at line depth three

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

An 80-billion-byte allocator cap is active by default. The row tile is
131,072; Fourier tiles contain 4,194,304 entries and one product channel.
Planning estimates precede training. `--allow-estimate-over-budget` permits a
deliberate CUDA measurement past that estimate while retaining the actual
allocator cap. A complete hard-case GPU measurement is still required; local
correctness and the earlier four-layer receipts do not establish a five-layer
fit.
