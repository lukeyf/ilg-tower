# CPU storage audit of whole-encoder streaming

`memory.json` records distinct live CPU tensor storage at PyTorch operator
boundaries. The tracer in `tests/test_streaming_memory.py` uses C++ storage weak
references to track lifetime and deduplicate aliases. Pre-existing parameters
and graph metadata are excluded; newly allocated parameter gradients, row
tiles, summaries, and product stripes are included. These measurements do not
include allocator caching or hidden BLAS workspace and are **not CUDA peaks**.

All cases use width 16, FP64 states and LayerNorm. The graphs are cycles used
for execution and storage audits, not BREC separation experiments.

| Model | Nodes | Neural layers | Activation | Streamed peak bytes | Canonical peak bytes |
|---|---:|---:|---|---:|---:|
| PPGN++ | 24 | 1 | ReLU | 293,936 | 1,030,288 |
| PPGN++ | 24 | 2 | ReLU | 417,136 | 2,087,296 |
| PPGN++ | 24 | 4 | ReLU | 503,664 | 4,200,704 |
| PPGN++ | 48 | 4 | sin(5x) | 1,615,856 | 23,823,872 |
| G²N² | 24 | 3 | ReLU | 482,272 | 2,928,424 |
| Joint ILG-GNN | 24 | 3 | sin(5x) | 391,440 | 6,726,208 |

For each model, forward retained no full pair state for backward. Increasing
neural depth from one to four did not exceed two simultaneous full pair
states in forward or three in reverse/reconstruction. The named equal-width
buffers are input, update accumulator, and incoming/recycled input adjoint.
Channel stripes, row tiles, small summaries, node arrays, and parameter
adjoints must still be budgeted separately. This supports the allocation
schedule; it does not establish a large-graph GPU fit.

ReLU PPGN++ outputs agree to 2.85e-14 and parameter gradients to 1.11e-9 maximum
absolute error. G²N²'s relative gradient L2 discrepancy is 1.80e-15; the joint
sine model's is 4.30e-9. The larger PPGN++ sine case illustrates an important
numerical limitation: despite FP64 and LayerNorm, reassociated arithmetic
produces output discrepancy 8.94e-7 and gradient relative L2 discrepancy
1.25e-6. Its largest canonical gradient is 1.49e9. Layer output discrepancies
grow from 9.75e-14 to 4.30e-9, then the pooled sine head amplifies them. Exact
real-arithmetic equivalence therefore does not guarantee identical training
trajectories in a poorly conditioned finite-precision sine network.

The receipt records source hashes at the beginning and end of each audit.
The initial PPGN++ audit overlaps a source update to `streaming_executor.py`;
that change is explicitly listed rather than presenting the initial receipt
as a run of the final source. The complete six-case storage test suite also
passed after the review edits. The additional G²N²/joint source hashes are
recorded separately.

Validation: `python -m pytest tests/test_streaming_memory.py -q` (six tests),
plus the structural and whole-model parity suites maintained separately.

## Fixed trained checkpoint verification on BREC pair 333

`compare_checkpoint.py` evaluates the retained width-16 FP64 PPGN++ sin(5x)
checkpoints using both executors with **identical learned weights, identical
Fourier plans, and all 32 main/reliability relabelings**. The original checkpoint
configuration omitted activation fields; the script restores the explicitly
attested all-MLP sine activation before loading the weights. LayerNorm and the
general root-plus-top adapter are retained. This is inference verification,
with no retraining or aggregate benchmark claim.

| Depth | Executor | Main RPC | Reliability RPC | Standard decision | Relative graph gap | Relabeling noise |
|---|---|---:|---:|---|---:|---:|
| 2 | Canonical | 0.7441 | 0.6586 | No separation; reliable | 2.83e-9 | 6.44e-8 |
| 2 | Streamed | 0.5330 | 1.3084 | No separation; reliable | 3.70e-9 | 9.80e-8 |
| 3 | Canonical | 4.778e11 | 0.8215 | Separated and reliable | 0.930363 | 2.22e-5 |
| 3 | Streamed | 6.087e11 | 0.6479 | Separated and reliable | 0.930326 | 2.96e-5 |

The standard RPC threshold is 72.34. Both executors preserve the positive
depth-3 outcome and the depth-2 negative control. Output trajectories are not
bitwise identical: the maximum coordinate difference is 8.38e-5 at depth 3
and 1.66e-7 at depth 2. The depth-3 separation remains far above the observed
relabeling variation. The receipts retain those variations rather than
presenting FP64 as eliminating numerical sensitivity.

The complete comparisons took 121.2 seconds at depth 3 and 38.8 seconds at
depth 2 on two CPU threads. For 128 graph evaluations, streamed inference took
102.5/32.8 seconds versus canonical 17.4/4.8 seconds (depth 3/depth 2).
Single-channel replay trades computation and dispatch overhead for memory;
these CPU timings do not predict large-graph GPU throughput.

Both source manifests and checkpoint hashes remained unchanged during each
comparison. The learned values have a separate metadata-independent digest.
Reproduction from the repository root:

```bash
PYTHONPATH=src:. python publication/evidence/streaming_executor_cpu_v1/compare_checkpoint.py \
  publication/evidence/local_precision_grid_v1/p333-r3-ppgnpp-h16-float64-sin5.pt \
  publication/evidence/local_precision_grid_v1/p333-r2-ppgnpp-h16-float64-sin5.pt \
  --output-dir /tmp/ilg-streaming-checkpoint-audit
```

Choose an unused output directory; existing receipts are not overwritten.

The final PPGN++ implementation computes diagonal/off-diagonal row selectors
from CPU metadata and transfers ordered integer indices. Its repeated layer
loops therefore avoid Boolean GPU indexing and scalar `mask.any()` checks.
This removes an obvious synchronization source; a GPU speedup is not measured.
The updated executor passed 50 parity/ownership/selection tests. The complete
checkpoint comparisons were then repeated on one CPU thread and retained in
`integer_selection/`: every output coordinate, for both executors and all 128
graphs at each depth, is **bitwise identical to the preceding receipts**.
The final source and checkpoint hashes are stable within those runs. The
earlier receipts remain retained as historical evidence of their own sources.
