# Neural BREC runs with a shared line-graph adapter

The new runner fits PPGN++ and G2N2 on the same prescribed line depths. It uses
the paper-defined implementations in `src/ilg_tower/neural/backbones.py` and
the unchanged `UniversalLineAdapter`; see `BACKBONE_IMPLEMENTATIONS.md` for
equations, initialization, pooling and model-family qualifications. This is
working training code, not a completed BREC experiment. A targeted AutoDL A800
pilot now validates CUDA execution and selected trained comparisons; full
benchmark scores remain unmeasured. The
[GPU validation report](AUTODL_VALIDATION_2026-09-08.md) records measured peaks,
and the [storage audit](AUTODL_R3_MEMORY_BOUNDARY.md) explains why all 400 pairs
at exactly depth three cannot fit 80 GB with the current pair-orbit execution.

## What is being tested

Each seed, graph pair, backbone and depth gets a fresh model. As in BREC's RPC
evaluation, training and separation testing use the same pair's relabeling
cohort. This measures the ability to fit a distinguishing invariant for that
pair; it is **not** held-out graph classification or transfer to unseen pairs.
An independent same-graph cohort checks reliability under vertex relabeling.

**The default four-layer models cannot reach 359/400 at line depth one.**
Their true-separation count is at most **355/400**, regardless of width or
training: pairs 275, 280, 282 and 298 require a fifth refinement round on both
adapter branches. The [finite-layer proof](DEPTH1_FOUR_LAYER_CEILING.md) gives
the exact evidence. Five interaction layers are necessary for these four
pairs, but are not sufficient to guarantee separation. Completed five-layer
controls on pairs 282 and 298, with both backbones at width 32 and seed 100,
still showed only rounding-scale gaps in saved-weight float64 replay. See the
[verification report](ILG3_359_VERIFICATION_2026-09-08.md). A full four-layer
sweep measures that declared configuration; it cannot reproduce the stable
359-pair result.

The default general adapter returns `[encoder(G), encoder(L^r(G))]`, with shared
weights and eight outputs per branch, hence 16 outputs for RPC. At depth zero
the encoder runs once and its output is repeated: the 16-vector has at most
eight independent coordinates. This is a controlled adapter ablation with a
fixed 16-dimensional output, not a native 16-output PPGN++/G2N2 reproduction.
Do not silently compare its rank or capacity to that different baseline.

The optional connected adapter has 15 learned outputs and appends exact root
order, giving 16 outputs. It rejects disconnected or empty roots. When the
paired root orders agree, the protected coordinate is omitted **only from the
cosine training loss** so it does not dominate the cosine. Inference and RPC
retain all 16 coordinates. This makes the covariance singular in that
coordinate, which is recorded. Connected/general mode comparisons have
different head widths and should not be described as parameter-matched.

Atomic graph features are identity, adjacency and distinct nonadjacency. There
are no vertex IDs, random node features, orbit IDs as features, stable-WL
colors, or previously computed separation answers in the learned input.
Orbital execution uses automorphisms only to compress a matrix computation
that is identical to dense execution in exact arithmetic. Preparation cost
must be included when discussing efficiency.

## Pinned protocol

The reference is the [official BREC PPGN evaluator at commit
d09e8c349a8bbc0882d2932f7b37b2726f576ce9](https://github.com/GraphPKU/BREC/blob/d09e8c349a8bbc0882d2932f7b37b2726f576ce9/ProvablyPowerfulGraphNetworks_torch/main_scripts/test_BREC.py).
The benchmark motivation and RPC protocol are described in the [BREC
paper](https://arxiv.org/html/2304.07702v4).

Result provenance distinguishes the upstream evaluator from the ILG implementation.
`brec_protocol_commit` identifies this pinned BREC revision; the older
`source_commit` field is retained as an alias with the same meaning. It does
**not** identify the ILG checkout or deployment revision. `source_manifest`
records hashes of the actual ILG source files used by each command. For archive
deployments, retain the exported ILG commit and any applied patch in the
deployment receipt alongside these file hashes. The runners do not infer an
ILG revision by searching parent directories for a Git repository.

| Setting | Default |
|---|---|
| Relabelings | 32 independent G/H permutation pairs |
| Output dimension | 16 |
| Model initialization | Fresh for each pair and seed |
| Training | Up to 20 epochs, fixed permutation order |
| Graph batch | 32 graphs = 16 pairs per optimizer step |
| Optimizer | Adam, learning rate 1e-4, weight decay 1e-4 |
| Adam details | betas (0.9, 0.999), epsilon 1e-8, coupled L2 decay |
| Objective | CosineEmbeddingLoss, target -1, margin 0, mean reduction |
| Early stopping | Epoch mean loss below 0.2 |
| Scheduler | ReduceLROnPlateau, factor 0.1, patience 10, relative threshold 1e-4 |
| Seeds | 100, 200, ..., 1000 |
| Backbone | Four layers; hidden width 32 (64 is also configurable) |
| Normalization | LayerNorm; `--normalization none` selects the cited reference |
| Checkpointing | Enabled; non-reentrant layer checkpointing |
| Floating point | float32, no mixed precision; CUDA TF32 disabled |

Sixteen pair losses are accumulated before one optimizer step. No graph batch
is held in device memory. Because the supplied networks have no batch-coupled
normalization or stochastic layers, dividing each loss by the pair batch size
gives the same gradient as the corresponding mean batch objective, up to
floating-point summation. At the canonical setting this gives two optimizer
steps per epoch. Reduced smoke cohorts use their actual last-batch size.

The runner uses fresh, reproducible uniform permutations, generated by four
independent streams for training G/H and reliability G/G. It does not force
unique permutations or include an artificial identity copy; repetition is
possible, particularly for small graphs. Seeds and permutation checksums are
recorded, and the same cohorts are reused across depths/backbones. Reliability
selects one member of the current main pair using the official Python
seed-2022 side-selection sequence. The second half of `brec_nonGNN.npy` is not
index-aligned with the first half and is not used as a paired reliability row.
Per-cell model seeds are SHA-derived from the run seed and pair index, making
execution independent of job order. This differs from consuming one long RNG
stream through the official evaluator; results are not bitwise reproductions
of its serialized data or initializations.

## Raw RPC and the separate ridge diagnostic

For q paired outputs, put the difference vectors in columns of D and use the
unbiased sample covariance S. The pinned implementation is

\[
Q=\bar D^\top\operatorname{pinv}(S)\bar D.
\]

There is **no q multiplier**, no L2 output normalization, and no covariance
ridge. Raw statistics are computed on CPU in the embedding dtype using
`torch.linalg.pinv` defaults, including the dtype-dependent tolerance; the
reference evaluator computes on its selected device. The numeric threshold
is 72.34. Separation also requires that main and reliability statistics are
not close under the official `atol=1e-6, rtol=1e-5` rule. Reliability requires
its statistic to be below 72.34. A pass is the intersection of separation and
reliability, not a subtraction of unrelated failure counts. The same numeric
threshold at a reduced q or changed output dimension is a smoke diagnostic,
not a calibrated benchmark score.

**An exactly invariant deterministic encoder has zero covariance.** The raw
pseudoinverse statistic is then zero even when its two graph means differ.
The runner records zero/nonzero means, covariance rank and norm, and explicit
degeneracy status. It neither adds noise nor relabels this case as a raw pass.
Rank deficiency alone does not invalidate the pseudoinverse formula; it must
be reported so that a score driven by rounding is not confused with a
mathematical expressivity certificate.

A separate diagnostic computes

\[
Q_\lambda=\bar D^\top(S+\lambda I)^{-1}\bar D,\qquad\lambda=10^{-7},
\]

using float64 covariance and `torch.linalg.solve`. Float64 avoids immediately
rounding a small ridge away in typical float32 covariance matrices. The
numeric threshold 72.34 is reused only as a declared diagnostic; it has not
been calibrated for this statistic. Failed solves are recorded separately and
do not erase a valid raw result. **Ridge counts are not standard BREC RPC
scores.** Store and inspect both rather than silently substituting one for the
other. All small graph embeddings are retained in each result so statistics
can be independently recomputed. They contain no benchmark labels as model
inputs.

## Run commands

Use an editable checkout with NumPy, PyTorch, NetworkX and pynauty installed.
Install the server's appropriate CUDA-enabled PyTorch build, then run
`python -m pip install -e '.[dev,orbital]'` from the checkout. Verify
`python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'`
before the CUDA smoke. The local CPU validation cannot certify a server's
driver, CUDA runtime or available device memory.
The known BREC artifact must already be at `.cache/brec/brec_nonGNN.npy`, or
pass `--artifact PATH`. The runner verifies its SHA-256
`f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208`
before loading the pinned object array. It does not load arbitrary pickles.

On a fresh server, obtain that exact artifact from the pinned official revision:

```sh
mkdir -p .cache/brec
curl --fail --location \
  https://raw.githubusercontent.com/GraphPKU/BREC/d09e8c349a8bbc0882d2932f7b37b2726f576ce9/Non-GNNs/brec_nonGNN.npy \
  --output .cache/brec/brec_nonGNN.npy
```

The URL and expected digest were verified on 8 September 2026. Each runner
verifies the digest again before interpreting the array.

Start with an actual small BREC cell on the intended CUDA host:

```sh
python -m experiments.neural.train_brec \
  --output-dir results/neural/cuda-smoke \
  --pair-indices 0 --depths 0 1 --seeds 100 \
  --backbones ppgnpp g2n2 --relabelings 2 --epochs 1 --layers 1
```

For a CPU smoke, append `--device cpu --backend dense --dtype float64`.
Reduced smoke results are automatically marked as a noncanonical schedule.
Successful completion verifies execution only, not CUDA coverage, training
quality or benchmark accuracy. Full default experiments are:

```sh
python -m experiments.neural.train_brec \
  --output-dir results/neural/general-h32 \
  --cache-dir .cache/neural-matrix-backends
```

The default practical pilot uses LayerNorm float32. To retain the cited
unnormalized architecture, use `--normalization none --dtype float64` for the
first large-carrier pilot. A bounded CPU stability check of four layers at
width 32 on `L^2(K12)` and `L^2(K14)` (660 and 1,092 vertices) found nonfinite
gradients for unnormalized float32 PPGN++; unnormalized float64 and LayerNorm
float32 completed for both backbones. Unnormalized float32 PPGN++ also produced
nonfinite outputs at depth 3 (12,540 and 25,116 vertices). The depth-3 stress
budget expired before completing the other variants, so it provides no
stability conclusion about them. These are numerical smoke checks, not
expressivity results or a guarantee for other graphs, seeds or widths.

Report LayerNorm explicitly as a normalization variant. The paper's separate
normalization lemma preserves the model-family expressivity argument through
constant-norm codes and anchor coordinates, with sufficient channel count and
MLP capacity. It does not promise that the default width-32 fitted model
distinguishes every theoretically separable pair. The
runner rejects nonfinite embeddings, gradients and parameters. It also rejects
overflow of the cosine norm product even when individual embedding coordinates
are finite, rather than accepting a misleading zero loss as convergence.
Float64 doubles state storage and may still overflow at sufficient scale; keep
both the numerical and memory failure records.

For verified CFI cycle-flip actions, `--backend fourier` replaces positive-depth
orbital matrix products by the equivalent character-space products. Root
branches and depth-zero baselines use dense execution. The model equations and
learned input features remain the same. The Fourier factory checks that the
provided generators are commuting involutions and graph automorphisms, and the
BREC helper binds them to the stored canonical root coordinates. Unsupported
pairs fail explicitly; this option is not a generic preprocessing method for
all 400 graphs. Each sampled permutation transports the generators by
`p g p^-1`; using canonical generators unchanged on relabeled graphs is
incorrect. Generator matrices are execution metadata, never neural features.

`--fourier-transform-chunk-entries` (default 65,536) and
`--fourier-product-channel-chunk` (default 4) bound Fourier workspaces. Cached
plans bind the indexed graph, depth, generator data and compiler version;
cache hits are reported. Fourier speedups do not remove the storage of all
required compressed pair states or guarantee that every depth fits the budget.
The shipped generator manifest is
`publication/evidence/brec_cfi_backbone_manifest_v2.json`;
its checksum and canonical-coordinate graph binding are verified. A reduced
manifest-backed CPU smoke completed for both backbones on BREC pair 320 at
depth 1; this establishes execution on that input, not benchmark accuracy.

A bounded **candidate for measurement**, not a previously completed run, is
BREC 324 at depth three with width eight on an 80 GB CUDA device:

```bash
PYTHONPATH=src:. python -m experiments.neural.train_brec \
  --backend fourier --device cuda --pair-indices 324 --depths 3 \
  --backbones ppgnpp --seeds 100 --hidden-dim 8 --layers 4 \
  --checkpoint-layers --normalization layernorm \
  --max-orbitals 60000000 --cpu-plan-gb 16 \
  --preferred-device-gb 40 --hard-device-gb 80 \
  --cache-dir .cache/neural-fourier-324 \
  --output-dir results/neural-fourier-324-candidate
```

The current two-graph GPU activation proxy is about 71.31 GB, excluding
context/fragmentation and other unmodelled allocations. Both CPU plans are
estimated at about 8.6 GB combined, so the default 8 GB CPU-plan guard would
reject this run; `--cpu-plan-gb 16` is required here. Repeated permutation plans
can also produce substantial preprocessing and disk-I/O costs. No runtime,
measured peak or successful learning result is promised for this candidate.
See `docs/FOURIER_NEURAL_EXECUTION.md` for the arithmetic and memory derivation.

This requests both backbones, all 400 pairs, depths 0--3 and ten seeds: 32,000
fresh-model cells. It is a substantial run, not a promised two-week runtime.
Use `--pair-indices`, `--depths`, `--backbones` and `--seeds` to shard jobs into
distinct output directories. Depths above 3 are accepted with the same guards.
Use `--hidden-dim 64` for a width check (other positive widths are accepted);
report parameter counts from each
cell. Default head widths stay fixed. Use `--orbital-preparation predecessor`
only as an explicitly recorded alternative to root-lifted orbital preparation.

Each finished or failed cell is written atomically with a content hash, exact
root digests, source-file hashes, configuration and runtime. A summary and
completion percentage update after every cell. `--resume` reuses existing
cells only when their content hash, dataset, roots, source, configuration,
budgets and Torch version match. It retains failed/resource-limited records;
use a new output directory for retries with different settings. Without
`--resume`, existing cell outputs are never overwritten.

Completed trained models also have an atomic `.pt` checkpoint containing a
CPU state dictionary, model configuration, source hashes, pair roots and model
seed. Its SHA-256 is recorded in the JSON and checked on resume. Load it with
`torch.load(path, map_location="cpu", weights_only=True)`, reconstruct with
`make_model(BrecTrainingConfig(**saved["config"]))` after changing `device` if
needed, and call `load_state_dict(saved["state_dict"])`. Optimizer state is not
saved: resume reuses complete cells, not partially completed epochs.

## Cost and reporting

Default budgets are a preferred 40 GB and a hard 80 GB of device memory,
8 GB of simultaneously retained CPU plans, and explicit line-carrier size
limits. They are configurable in decimal GB. With checkpointing, preflight
sums all graph branches' retained layer inputs and readout masks, takes the
largest single active layer/recomputation workspace, and adds a
parameters/gradients/Adam reserve. Only one layer is actively recomputed at a
time. Without checkpointing it sums the conservative full-backward estimates.
These estimates are conservative proxies, not
allocator guarantees. CUDA OOM, explicit budget failures and nonfinite
optimization states receive failed/resource-limited status and cannot count
as successful graph distinctions.

On CUDA the runner also sets PyTorch's per-process allocator fraction to the
smaller of the hard budget and total device capacity before model creation,
and rejects a cell whose measured allocated or reserved peak exceeds its
hard budget. The previous fraction is restored where PyTorch exposes its
getter. This controls the PyTorch allocator, not memory owned by other
processes or external CUDA libraries. `--max-orbitals` and
`--replacement-chunk-size` expose the compressed-state and product-workspace
limits; increasing a state cap does not override the memory budget.

Backend construction and cache reads are timed, and checksummed CPU plans are
shared across seeds and backbones. Only current pair plans are resident;
training accesses their disk cache repeatedly. Root and line graphs use the
same backend primitives. Every result contains separate preprocessing,
training, inference and statistic times; total backend access time overlaps
those phases and must not be added again. End-to-end elapsed time includes
all phases. CUDA allocated/reserved peaks are measured when CUDA runs; they
are null on CPU and are never replaced by estimated peaks.

Report coverage and failed cells alongside each depth/backbone/seed score.
The aggregate JSON is a progress total across declared cells, not a graph
accuracy obtained by pooling different models or depths. For the paper,
report per-configuration, per-seed counts and ten-seed mean/standard deviation
with all reliability failures; retain resource failures in the planned
denominator. Separate new distinctions on the 130 root-3-WL-hard pairs from
realization of the 270 root-3-WL-separable pairs. Use the exact certificate
audit to establish those cohorts, not the neural run's success or failure.
Include preparation and training costs, and keep dense/orbital parity checks
beside any compression efficiency claims. Expressivity of a model family
does not guarantee success of four layers at width 32 or a trained parameter
setting, nor monotone trained scores with increasing line depth.

Unit tests run both backbones through actual tiny CPU optimization with dense
and orbital execution, verify gradient accumulation, independent relabeling
and preserved isolates, test cache corruption and memory failures, and compare
raw/ridge statistics to explicit formulas. These tests establish the runner's
contracts; the full ten-seed CUDA experiment remains to be performed.

The separate cost runner measures matched dense/orbital implementations:

```sh
python -m experiments.neural.benchmark_backbones \
  --output results/neural/cost-dense-orbital.json \
  --pair-indices 0 110 354 356 359 --depths 0 1 2 3 \
  --backends dense orbital --warmup 1 --repeats 3
```

Run the optional Fourier comparison first on a small supported case:

```sh
python -m experiments.neural.benchmark_backbones \
  --output results/neural/cost-fourier-smoke.json \
  --pair-indices 320 --depths 1 --hidden-dim 4 --layers 1 \
  --backends dense orbital fourier --warmup 1 --repeats 3
```

The cost run reports initialization outputs for parity, root-action and plan
preparation, cache hits, forward/backward/Adam times, and measured allocated
and reserved CUDA peaks. Neural timings exclude preparation; end-to-end costs
include it. Use new output files for cold- versus warm-cache studies and report
which was used. A cost run does not produce a BREC discrimination score.

Build per-configuration, per-seed tables from retained training cells:

```sh
python -m experiments.neural.summarize_brec results/neural/general-h32 \
  --output results/neural/reports/general-h32.json \
  --markdown results/neural/reports/general-h32.md
```

The default declared grid is all 400 pairs, depths 0–3 and ten seeds. For a
small pilot pass the same `--pair-indices`, `--depths` and `--seeds` used for
training. The reporter validates content hashes and dataset/source receipts,
rejects duplicate cells and keeps incompatible configurations, software or
resource budgets separate. It reports fixed-depth and cumulative raw RPC,
separate ridge observations, root-hard gains, resource failures and missing
prefixes. Across-seed summaries are pending until the declared grid completes.
`--config PATH` can declare an entirely unmeasured training configuration;
use a JSON serialization of `dataclasses.asdict(BrecTrainingConfig(...))`.
