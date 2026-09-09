# Streaming executor: GPU validation

For the subsequent five-layer, minimum-depth training protocol and shared
relabeling plans, see the [current experiment runbook](BREC_MINIMUM_DEPTH_EXPERIMENT.md).
The measurements and limitations below describe the earlier four-layer code;
they are not measurements of the new runner.

**Bounded capacity study, 9 September 2026: G²N² completed the hard-case step; PPGN++ was interrupted; the native joint probe was stopped at the user's request before its backward measurement.**

On BREC pair 345 at line depth 3, the optimized G²N² executor completed a two-graph loss, backward pass, and Adam step in **876.924 seconds (14.62 minutes)**, using **72.258 GB peak allocated / 73.608 GB peak reserved**. This establishes one complete step on the rented RTX PRO 6000 under a 96 GB allocator cap, with FP64, width 16, four layers, sin(5x), and LayerNorm. At the user's request, the remaining joint-model check is a short memory probe, not a full training step. This study does not establish full BREC training feasibility or a separation score.

## Reproducible configuration

[Environment](../publication/evidence/streaming_gpu_pro96_v1/remote/environment.json) and [exact commands](../publication/evidence/streaming_gpu_pro96_v1/plan-cached-v1.json) are retained. The completed optimized run uses source **`4cb031f`**, committed and pushed: fixed Fourier metadata is cached on CUDA, with its persistent storage included in memory estimates. The [cached-source.patch](../publication/evidence/streaming_gpu_pro96_v1/cached-source.patch) contains the three production-file changes; [cached-source-manifest.json](../publication/evidence/streaming_gpu_pro96_v1/cached-source-manifest.json) lists hashes for those files and two test files. The earlier baseline was `b0674ed`; the architecture and numerical precision are unchanged. The table below describes the original host and complete-step protocol; the relocated partial probe has its own configuration below.

| Item | Setting |
| --- | --- |
| Device | NVIDIA RTX PRO 6000 Blackwell Server Edition, capability 12.0 |
| Physical memory | 101,973,950,464 bytes = 94.97 GiB |
| Allocator cap | 96,000,000,000 bytes = 89.41 GiB |
| Runtime | Python 3.12.3; PyTorch 2.12.1+cu130; CUDA 13.0 |
| Adapter | General root-and-top; line depth 3 |
| Model | Width 16; four neural layers; sin(5x); LayerNorm |
| Precision | FP64 parameters, graph states, and loss |
| Execution | Streaming; no outer pair gradient replay |
| Tiles | 1,048,576 rows; one channel; 4,194,304 Fourier entries; one product channel |
| Cost protocol | Zero warmups; one complete step |
| Resource guards | 64 GB CPU-plan allowance; 160 million orbitals; 100 GB host-RSS limit; 1,800-second process timeout |

The dataset SHA-256 is `f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208`. Completed cell receipts bind the actual source manifest and full configuration; the short commit alone does not replace those hashes.

The optimized results below were checked directly against the retained [pair-333 receipt](../publication/evidence/streaming_gpu_pro96_v1/cached/p333-smoke-cached-v1.json), [pair-345 G²N² receipt](../publication/evidence/streaming_gpu_pro96_v1/cached/p345-g2n2-cached-v1.json), and [queue snapshot](../publication/evidence/streaming_gpu_pro96_v1/cached/queue-cached-v1.json). Both completed receipts bind source-manifest SHA-256 `eb203fb8dc0d87d846143158fa4ff1dcc47ac95c5c2502f40c29ab869f545e27`. Their content hashes are respectively `7b082ac39f1fe4ee5643ff940c5d082d113b6e0a53649447c96444ad71e39446` and `73dc7dd4d77166da7f65c5cca6b20068ae0c04b2122c488175f1fee179d82524`. The queue snapshot and unfinished logs remain provisional.

## Completed checks and cost results

The [cached CUDA validation](../publication/evidence/streaming_gpu_pro96_v1/cached/cached-cuda-validation.log) passed **15 checks in 4.06 seconds**, including metadata handling and complete encoder output/parameter-gradient comparisons. The local regression run passed **156 checks with two skips**. Earlier [baseline regression](../publication/evidence/streaming_gpu_pro96_v1/remote/tests.log) and [CUDA parity](../publication/evidence/streaming_gpu_pro96_v1/remote/cuda-parity.log) logs retain 164 and six passing checks, respectively. These are different test selections, not additive counts of unique tests. Small-graph parity checks establish their tested numerical scope, not equality of every large-graph computation.

| Backbone | Pair 333 step (s) | Pair 333 allocated / reserved (MiB) | Pair 345 step (s) | Pair 345 allocated / reserved (GB) |
| --- | ---: | ---: | ---: | ---: |
| PPGN++ | 3.599 | 101.31 / 112 | Interrupted; no complete step | Unmeasured through completion |
| G²N² | 1.771 | 97.74 / 110 | 876.924 | 72.258 / 73.608 |
| Native joint ILG³-3-GNN | 5.131 | 87.31 / 108 | Outside partial-probe scope | See prefix-only result below |

Here GB means 10⁹ bytes and MiB means 2²⁰ bytes. Both pair-333 and pair-345 optimized cells use the same tile configuration above. For the completed G²N² hard case:

| Phase or measurement | Result |
| --- | ---: |
| Preparation, including structural plan/cache work | 583.07783 s |
| Two-graph forward and loss | 142.30616 s |
| Backward, including streaming recomputation | 734.56950 s |
| Adam | 0.04829 s |
| Complete compute step | 876.92395 s |
| Total reported cell elapsed | 1,461.027 s |
| Peak allocated | 72,257,848,320 bytes |
| Peak reserved | 73,607,938,048 bytes |
| Sampled device-wide peak | 74,309,435,392 bytes |
| Resident CUDA metadata across the pair | 2,693,640,752 bytes |

The metadata figure is part of the implementation's resident memory accounting, not an additional amount to add to the observed peak. Preparation is separate from compute time; it must be included when estimating a fresh pair's end-to-end cost.

## Relocated joint-model memory probe

Before shutdown, the final local selection passed **151 checks in 11.27 s**.
On the RTX 6000D, the [final CUDA checks](../publication/evidence/streaming_gpu_pro96_v1/cached/final-cuda-validation.log)
passed **15 checks in 3.79 s**, including complete small-model outputs and
parameter gradients. These verify the tested numerical cases, not full BREC
separation or the large joint-model training peak.

The PPGN++ pair-345 process was interrupted by the machine move after **1,591.59498 seconds**. Its sampled device peak was **73,927,753,728 bytes (73.928 GB)**, but it produced no completed cost receipt. This is an interruption, not a completed fit or an observed OOM.

The subsequent native joint-model probe runs on a different host, reported as **RTX 6000D**, with **89,173,131,264 bytes (83.05 GiB)** of PyTorch-visible device memory. Its allocator cap is **80,000,000,000 bytes (74.51 GiB)**. It retains production source `4cb031f`, pair 345 at line depth 3, FP64, width 16, four layers, sin(5x), LayerNorm, and the same row/channel/Fourier tiles. Because the hardware changed, its runtime is not a matched comparison with the original PRO 6000 measurements.

The [standalone probe driver](../publication/evidence/streaming_gpu_pro96_v1/joint_partial_probe.py) and [exact probe plan](../publication/evidence/streaming_gpu_pro96_v1/plan-joint-partial80.json) define the stopping rule. The driver runs the unchanged model and intercepts `extra.product_vjp`. It stops **immediately after the first large product VJP returns**, for the backend with 150,770,480 pair states. This includes that product's backward work, but not the whole joint-layer VJP, the remaining channels/layers, or Adam. The driver records its own SHA-256 in the receipt.

The plan uses `--measure-over-estimate` to bypass the conservative array estimate while retaining the actual 80 GB allocator cap. A separate **900-second external time guard** bounds the process. Reaching the intended endpoint produces status `partial_memory_probe`; an OOM, other failure, or external timeout must be reported as its actual outcome instead.

| Joint prefix measurement | Result |
| --- | --- |
| Final outcome and reached endpoint | User-requested stop; no large-layer backward milestone recorded |
| Peak allocated / reserved through stop | Unavailable: no final cost-cell receipt |
| Sampled device peak | 49,684,676,608 bytes (49.685 GB) |
| Elapsed time until queue cleanup completed | 404.755 s |

The [stop request](../publication/evidence/streaming_gpu_pro96_v1/cached/user-stop-joint-partial80.json)
and [final queue](../publication/evidence/streaming_gpu_pro96_v1/cached/queue-joint-partial80.json)
record the controller's SIGTERM. The queue labels this interruption
`monitor_error`; it was a requested stop, not a model failure or OOM. The GPU
was checked idle after cleanup. Neither planned backward milestone was reached,
and no optimizer step completed.

The observed prefix peak is a **lower bound on the complete-step peak**, not
evidence that joint-model training fits in 80 GB. No further training was run
after the user's stop request; small correctness tests were run before pushing
the code and shutting down the rental.

## Retained limitations

The original uncached G²N² pair-345 attempt reached the external time guard at **1,805.143 seconds**, without a complete-step receipt; its sampled device peak was **71.889 GB**. See [queue-v4.json](../publication/evidence/streaming_gpu_pro96_v1/remote/queue-v4.json). An unfinished run supplies neither a completed memory-fit result nor a matched step time, so it does not support a precise speedup ratio for caching.

The original [pair-333 outer-replay run](../publication/evidence/streaming_gpu_pro96_v1/remote/p333-smoke.json) also retains G²N²'s strict repetition failure: `pair replay embedding changed; forwards must be deterministic and stateless`. The current protocol disables that redundant outer replay while preserving the encoder's own recomputation. Successful cost steps do not retrospectively diagnose that failure.

Each completed cost cell measures **one two-graph loss and one optimizer step**, not a nominal BREC batch or epoch; the joint partial probe deliberately stops earlier. With zero warmups and one repeat, complete-step timings include first-step initialization and are not steady-state throughput estimates. PyTorch peaks cover the measured process's allocator; device-wide samples are a different metric and may miss brief peaks. Full-training accumulation, relabelings, evaluation, other graph pairs, and complete hard-case steps for PPGN++ and the joint model remain unverified. These measurements contain no learned RPC/BREC result, no learned 399/400 claim, and no complete 39-pair or 400-pair feasibility claim.

## Conditional next hardware choice

### Full-protocol runtime extrapolation

The current training runner processes 32 paired relabelings per epoch in two
batches of 16 comparisons. Each comparison runs backward immediately, then
releases its outputs; only parameter gradients accumulate until Adam. Thus a
batch does not retain 16 large graph-state tapes. Reliability graphs are used
for final inference, not a separate training run. See
[training and evaluation](../experiments/neural/train_brec.py#L686).

Let F and B be the measured two-graph forward and backward times, O the Adam
time, and E the number of completed epochs. The compute-only extrapolation is
32E(F+B) + 2EO + 64F, including inference on 128 final graphs. For the completed
G²N² pair-345 cell this gives **158.42 hours (6.60 days)** at 20 epochs for one
seed. Stopping after the first epoch would give **10.32 hours**. These are
conditional projections from one cold cost sample, not observed training
durations or a benchmark-wide ETA.

Real wall time also includes structural preparation and repeated plan loading.
The cost cell retains its prepared backends, whereas the current training
store reloads each graph backend when requested. At 20 epochs that means
1,408 graph backend loads after preflight (1,280 training and 128 evaluation),
with device metadata recreated for each new backend. Its separate preflight
visits 128 relabeled graphs. This I/O cost needs measurement or plan reuse
before an economical full hard-case run can be claimed.

### A100 80 GB

**An A100 80 GB is a plausible next FP64 rental if a matched complete-step probe confirms its memory margin and rental price is competitive.** NVIDIA specifies 9.7 TFLOPS FP64, 19.5 TFLOPS FP64 Tensor Core throughput, and 1,935 GB/s (PCIe) or 2,039 GB/s (SXM) memory bandwidth. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/). The tested RTX PRO 6000 Server Edition is specified at 1,597 GB/s. [NVIDIA RTX PRO 6000 Server specifications](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/).

This recommendation is an inference from the FP64 workload and the completed G²N² memory measurement. A100 capacity, library workspaces, and complete hard-case steps for the other backbones still need direct confirmation before a full-training recommendation. The current conservative G²N² preflight estimates **86.766 GB**, above an 80 GB cap; a trial therefore needs an explicitly bounded measurement configuration or a justified estimate refinement while retaining the actual allocator cap. This estimate is not a measured 80 GB failure. Tensor Core peak rates do not guarantee that these contractions use that execution path; CPU preparation, transfer, indexing, and recomputation also contribute. No speedup or cost-saving factor is established by these specifications.

The raw commands, logs, interrupted outcomes, and completed measurements are
retained in [the evidence directory](../publication/evidence/streaming_gpu_pro96_v1/).
No full hard-case completion is inferred from an interrupted run.
