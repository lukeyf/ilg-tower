# Local streaming executor and precision verification

9 September 2026. This report records the local CPU implementation and
verification. Subsequent CUDA measurements and the updated execution settings
are recorded in [GPU validation](STREAMING_EXECUTOR_GPU_VALIDATION.md).

The channel-streaming executor now supports PPGN++, G²N² and the native sine
ILG^r-3-GNN, with the existing root/top adapter. It keeps the chosen graph,
weights, width, neural depth, normalization and readout equations. Backward
reconstructs layer inputs instead of storing a full pair-state checkpoint for
every layer. The separate precision experiment tests whether numerical precision
or width is the more useful next investment on a small BREC depth-three case.

## Implementation

The public interface is `StreamingEncoder(existing_encoder, ...)`, or
`execute_streaming(existing_encoder, backend, ...)`. The original model remains
available through the wrapper's `encoder` attribute; its parameters are not
reinitialized or replaced.

- [streaming_ops.py](../src/ilg_tower/neural/streaming_ops.py) provides row-tiled
  structural indices, exact weighted pooling and adjoints, and channel-stripe
  products using the existing dense, orbital or Fourier backend.
- [streaming_executor.py](../src/ilg_tower/neural/streaming_executor.py) provides
  the PPGN++ layer and whole-encoder replay, including all-layer readouts,
  nonlinear joint readouts, initialization gradients and parameter accumulation.
- [streaming_extra_layers.py](../src/ilg_tower/neural/streaming_extra_layers.py)
  provides G²N² and native joint layer execution and VJPs. The joint route uses
  the exact sine addition identity to replace its three-index nonlinear message
  aggregation by two pair-matrix products. The original message bias contributes
  N times, and residuals and normalization are preserved.

For uniform hidden widths, forward keeps two full pair arrays. Local reverse
and prefix reconstruction keep three. A caller-owned incoming gradient is
recycled only after every use of its old contents. Pointwise autograd records
one row tile; product autograd records one channel stripe. No full learned pair
state survives the encoder forward. Small summaries and parameter references
remain. Prefix reconstruction has a quadratic dependence on neural layer count
in its repeated work, trading time for memory.

The executor supports first-order training. Autocast, dropout and batch
normalization are rejected; replay assumes unchanged deterministic modules.
Changing a trainable or frozen parameter, or replacing a parameter between
forward and backward, is rejected. Unused branches return zero parameter
gradients, preserving the canonical optimizer's weight-decay behavior.

The native joint Fourier route is now implemented for its single-hidden-layer
sine message. An arbitrary nonlinear message MLP cannot use that identity. The
general line adapter still owns line transformation and root protection; this
executor does not add class IDs or graph-family features to the model.

## Memory evidence and revised projection

The [CPU storage audit](../publication/evidence/streaming_executor_cpu_v1/memory.json)
tracks distinct tensor storage lifetimes, including aliases. It verifies at
most two full pair states during forward and three during reverse/prefix replay
for the tested uniform-width cases. No full pair state remains after forward.

| CPU case, width 16 FP64 | Streamed live tensor peak | Canonical live tensor peak |
| --- | ---: | ---: |
| PPGN++, N=48, four layers, sine5 | 1.62 MB | 23.82 MB |
| G²N², N=24, three layers | 0.48 MB | 2.93 MB |
| Native sine joint, N=24, three layers | 0.39 MB | 6.73 MB |

These are dispatched CPU tensor storage observations, excluding pre-existing
parameters/graph metadata, hidden BLAS workspace and allocator caching. They
are not process-memory or GPU measurements, and these small examples do not
predict a fixed GPU speedup.

The implementation intentionally reuses the existing tested contraction VJP.
This is simpler than implementing new in-place Fourier transforms, but needs
more stripe scratch than the earlier four-stripe design. Its planning proxy
reserves three full states, ten product stripes, and the backend workspace
(including four additional packed stripes for Fourier), plus node/tile buffers
and small summaries. For pair 345, q=150,770,480, stripe width one and row tile
4,096, the [original CPU projection](../publication/evidence/streaming_executor_cpu_v1/p345_memory_projection.json)
is:

| Model/state setting | One-graph array proxy |
| --- | ---: |
| Width 16 FP32 | 37.69 GB |
| **Width 16 FP64** | **75.38 GB** |
| Width 32 FP32 | 66.66 GB |
| Width 32 FP64 | 133.32 GB |

GB means 10^9 bytes. The proxy applies to the runner's uniform-width models;
custom branch or hidden widths need separate accounting. Parameters and Adam
storage are added by the runner's pair preflight. This historical projection
predates the resident CUDA metadata cache and the larger GPU row tile. See
[GPU validation](STREAMING_EXECUTOR_GPU_VALIDATION.md) for the subsequent
complete-step measurements; this CPU proxy is not a measured allocator bound.

## Numerical interpretation

Exactness here means equality of the real-valued recurrence and its chain rule.
Different summation and channel accumulation orders need not yield bitwise
identical floating-point values. The tight small-graph tests check every input
and parameter gradient, including unequal orbit sizes/stabilizers, independent
branch widths, frozen parameters, empty carriers, and nonlinear readouts.

The wider N=48 PPGN++ sine5/LayerNorm storage case exposes numerical sensitivity:
layer-output differences grow from roughly 1e-13 to 4e-9; the pooled sine head
amplifies them to 8.94e-7. The complete gradient relative L2 discrepancy is
1.24e-6, with a largest reference gradient of 1.49e9. The audit retains this
finding rather than claiming universal numerical agreement from tiny tests.
BREC separation must be assessed together with same-graph relabeling reliability.

The [controlled precision grid](../publication/evidence/local_precision_grid_v1/summary.json)
uses pair 333 at r=3 and its r=2 negative control, widths 16/32, and full FP32/FP64
model/state storage. Every cell uses sine5 in all pointwise/head MLPs, LayerNorm,
four layers, 32 relabelings, up to 20 epochs and the existing BREC RPC/reliability
criteria. The loss uses FP64 in both precision settings. Initial parameter
values are identical within each width. This is a one-pair, one-seed comparison,
not a claim of learned 399/400.

The four r=3 runs give the following result. Main RPC must exceed 72.34 and
the reliability RPC must remain below it.

| Width | Precision | Main RPC | Reliability RPC | r=3 outcome |
| --- | --- | ---: | ---: | --- |
| 16 | FP32 | 2.01 | 0.50 | Fails separation |
| **16** | **FP64** | **4.78e11** | **0.82** | **Separates reliably** |
| 32 | FP32 | 1.36 | 0.72 | Fails separation |
| 32 | FP64 | 2.43e10 | 1.25 | Separates reliably |

All four r=2 controls correctly remain unseparated and pass reliability.
Recomputing only the statistic in FP64 from the saved embeddings preserves
all eight verdicts; the FP32 problem is not repaired by that final promotion.

On this control, increasing width does not fix the FP32 problem. Width 16 FP64
is the better first GPU candidate: it separates reliably with half the pair
state of width 32 FP64. The large RPC values should not be interpreted as a
general ranking of model quality. A fresh dense FP64 audit of each r=3
checkpoint confirms a graph difference, including when evaluating the weights
trained in FP32. This points to numerical execution as a bottleneck on this
case. It does not establish that FP64 or width 16 suffices for the remaining
BREC pairs. The strict auxiliary numerical tolerances are reported independently;
exceeding them is not itself a failed standard BREC test.

The new executor also preserves the learned width-16 FP64 checkpoint's decisions
on all 32 main and reliability relabelings: r=3 separates reliably and r=2 is
a reliable negative. At r=3 its relative graph difference is 0.93033 versus
relabeling variation 2.96e-5. These are
[fixed-weight inference checks](../publication/evidence/streaming_executor_cpu_v1/README.md),
not a separate training run. Streamed inference took about six times longer
than canonical execution on this small CPU case with one-channel stripes;
the memory reduction has a real recomputation/dispatch cost. Large GPU
throughput cannot be inferred from that ratio.

Local validation includes 291 passing integration/parity checks (two CUDA-only
checks skipped), followed by 92 passing targeted checks after the final review
edits and six passing storage-lifetime checks on the final implementation.
These suites overlap; their counts should not be added. All three backbones
also complete small FP64 sine5 optimizer steps through the ordinary BREC runner,
with and without pair-gradient replay, and their checkpoints reload. Full BREC
training in this local comparison used the canonical Fourier executor; the
streamed executor's trained-checkpoint comparison above is inference-only.

## Running the implementation

Both the existing training and cost runners expose `--execution streaming`,
`--activation-name sine`, `--activation-frequency 5`,
`--streaming-row-chunk-size` and `--streaming-channel-chunk-size`. Canonical
ReLU execution remains the default. Streaming owns its layer-recomputation
schedule, so `checkpoint_layers` does not add resident layer checkpoints.
Saved configurations and source manifests identify the selected executor.

The bounded pair-345 GPU cost run uses these settings:

```sh
PYTHONPATH=src python -m experiments.neural.benchmark_backbones \
  --pair-indices 345 --depths 3 --backbones ppgnpp \
  --backends fourier --device cuda --dtype float64 --loss-dtype float64 \
  --hidden-dim 16 --layers 4 --normalization layernorm \
  --execution streaming --activation-name sine --activation-frequency 5 \
  --streaming-row-chunk-size 1048576 --streaming-channel-chunk-size 1 \
  --fourier-transform-chunk-entries 4194304 --fourier-product-channel-chunk 1 \
  --max-orbitals 160000000 --cpu-plan-gb 64 \
  --preferred-device-gb 80 --hard-device-gb 96 --warmup 0 --repeats 1 \
  --output results/p345-streaming-fp64-cost.json
```

The same flags are available for G²N² and joint ILG-GNN. Outer pair-gradient
replay is omitted: the streaming encoder already releases its large forward
states, and an extra replay adds work and an unnecessarily strict repeated
forward equality check. This command is a
complete-step capacity probe, not the full relabeling/training schedule. The
existing CUDA allocator cap remains enforced. Long-run structural-plan cache
reuse/I/O is still a separate practical issue; the executor does not remove
the runner's duplicated per-relabeling plan files.
The suggested GPU row tile is larger than the 4,096-row local-checkpoint setting
to reduce small-kernel dispatch; its additional tile reserve must be included
in the reported preflight estimate. Tile choices preserve the real equations
but remain part of the declared numerical execution configuration.

The learned cumulative 399 target remains experimental. In particular, four
earlier pairs require five refinement rounds at r=1; recovering them there
requires sufficient neural depth, or explicitly trying a higher line depth.
The new executor does not change that [finite-round ceiling](DEPTH1_FOUR_LAYER_CEILING.md).
