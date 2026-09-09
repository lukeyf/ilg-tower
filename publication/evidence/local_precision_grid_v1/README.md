# Local width and precision comparison

This is a controlled selected-pair experiment, not a full BREC score. The
experiment uses pair 333, whose retained exact minimum line depth is three.
Depth two is the negative control. All indices are zero based.

All eight cells completed 20 epochs and 40 optimizer updates. Both FP64 widths
separate at depth three; neither FP32 width does. All four depth-two controls
remain unseparated, and all eight reliability tests pass.

| Width | Model/state precision | Depth-two main Q | Depth-three main Q | Depth-three separated | Depth-three training |
|---:|---|---:|---:|---|---:|
| 16 | FP32 | 0.612 | 2.013 | No | 196 s |
| 16 | FP64 | 0.744 | 4.778e11 | Yes | 327 s |
| 32 | FP32 | 1.759 | 1.364 | No | 336 s |
| 32 | FP64 | 1.128 | 2.431e10 | Yes | 697 s |

The main threshold is 72.34; reliability Q lies between 0.50 and 1.25. Computing
the statistic in common FP64 from the same saved embeddings preserves all
eight verdicts. The FP32 failure therefore cannot be repaired by promoting only
the statistic. It is accompanied by large variation across graph relabelings:
at depth three, relative graph gap versus maximum relabeling variation is
0.139 versus 0.754 for width 16 FP32, and 0.181 versus 0.948 for width 32 FP32.
For FP64 those quantities are 0.930 versus 2.22e-5 at width 16, and 0.843 versus
6.30e-5 at width 32. Fresh dense FP64 evaluation preserves the large graph gaps.

These results favor width 16 FP64 as the first practical candidate for further
testing. This conclusion is limited to one pair, seed, activation, and backbone.
The numerical audit's stricter 1e-10 relabeling tolerance is not met, and some
four-permutation depth-two audits trigger its 1e-8 mean-gap alarm on differences
of approximately 1e-8, below their own relabeling variation. Those alarms are
retained separately; no depth-two cell passes the actual BREC statistic.

The complete grid took 2,172 seconds of summed cell wall time, including plan
preparation, inference, checkpoint writing, and the dense audits. These CPU
timings are not GPU runtime or memory estimates. `integrity.json` confirms all
eight checkpoint hashes, receipt hashes, model tensor dtypes, matched initial
values, matched relabeling cohorts, and archived source hashes.

The model is PPGN++ with the general root-plus-top adapter, four layers,
LayerNorm, and `sin(5*x)` in all 25 pointwise and graph-head MLP activations.
Widths 16 and 32 are crossed with full FP32 and full FP64 model/state precision.
The small cosine loss is FP64 for every cell. Parameter values are initialized
in FP32 and promoted unchanged for FP64, and the receipt records their common
FP64 value hash. Seed 100 and all relabeling streams are shared across cells.

Every cell uses the existing runner's complete schedule: 32 relabelings, a
32-graph effective batch, up to 20 epochs, Adam at 0.0001 with weight decay
0.0001, and the existing 0.2 early-stop threshold. Raw RPC and its independent
same-graph reliability cohort use the pinned BREC formula. The raw statistic
retains the embedding dtype, as in the existing runner. Ridge diagnostics are
retained separately and do not define success.

Training uses the existing exact Fourier representation on CPU with two Torch
threads. Checkpointing is disabled because these small carriers fit locally;
this does not change the model or objective. No new streaming executor is used
for these reference training runs. Every completed checkpoint is separately
evaluated with dense FP64 execution on four fresh permutations per graph.
That audit is a numerical diagnostic, not a second BREC score.

`summary.json` and the individual cell receipts hold the outcomes, timings,
full predictions, precision metadata, and numerical diagnostics. The trained
`.pt` files must be loaded with sine5 activation; their factory metadata names
`experiments.neural.local_precision_grid.make_sine_model`. Loading these weights
into the old runner's default ReLU model would evaluate a different model.

The first worker imported the pre-integration runner while other agents were
adding native activation and streaming configuration fields. Its actual loaded
sources were frozen before those edits in `loaded_sources.tar.gz`, with hashes
in `loaded_source_manifest.json`. Receipt and checkpoint source metadata are
bound to that snapshot. `provenance_rebinding.json` records the metadata-only
correction from completion-time hashes; trained tensor values were unchanged.
The current comparison script now captures its source manifest at import time.

Reproduce a fresh run from the repository root with:

```sh
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m \
  experiments.neural.local_precision_grid --output-dir PATH_TO_NEW_OUTPUT
```

The command refuses to overwrite existing receipts or checkpoints. Its default
per-cell limit is 1,200 seconds. Timeouts remain explicit in the planned grid
and do not receive a separation verdict.
