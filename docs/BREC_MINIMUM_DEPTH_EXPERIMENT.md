# BREC training at the required line depth

For the ordered rental checks, production commands, monitoring, recovery and
final reporting procedure, follow the [experiment execution plan](EXPERIMENT_EXECUTION_PLAN.md).

The production entry point is `experiments.neural.run_min_depth_brec`. Each
model trains a fresh network for each pair and seed. In the default
`--experiment assigned-depth` mode, training occurs **only at that pair's
certified minimum line depth**. It never reruns an already assigned pair at a
higher depth, escalates after a learned failure, or counts a theoretical
certificate as a learned success.

The separate `--experiment baseline` mode runs **all 400 pairs at r=0** for
each backbone, including pair 354. It supplies the unaugmented controls and
has the same optimizer-batch checkpoints, resume checks and measured-only
reporting as the assigned-depth experiment. `--max-depth` applies only to the
assigned-depth mode; it does not filter baseline pairs.

| Assigned line depth | Pairs | Cohort |
| --- | ---: | --- |
| 0 | 270 | Already accessible at the root |
| 1 | 89 | 50 SRGs, 20 four-vertex-condition graphs, 19 distance-regular graphs |
| 2 | 1 | Pair 380 |
| 3 | 39 | CFI pairs 320–359, excluding 354 |
| Outside the experiment | 1 | Pair 354; certified minimum depth 6 |

These assignments come from the portable, content-checked
[schedule](../publication/evidence/brec_min_depth_schedule_v1.json), bound to
the existing minimum-depth ledger and pinned BREC artifact. Pair indices are
zero-based. The theoretical capacity through depth 3 is 399/400; the runner
starts with **zero measured passes**.

This is an **oracle-assigned depth experiment**, not four complete fixed-depth
benchmarks or a deployable learned depth selector. The report gives separate
assigned-cohort results and a total out of 400, leaving pair 354 without
credit. A compact second table breaks results down into Basic, Regular,
Extension and CFI. It reports means and sample standard deviations only for
complete declared seed sets. Missing, resource-limited and failed measurements
remain explicit. Small-sample smoke runs are labelled noncanonical.

## Fixed training profile

| Choice | Default |
| --- | --- |
| Backbones | PPGN++, G²N², native joint ILG^r-3-GNN |
| Adapter | Shared root-and-top in assigned-depth mode; native root in baseline mode |
| Width / layers | 16 / 5 |
| Activation / normalization | sin(5x) / LayerNorm |
| Precision | FP64 model states, parameters and loss; TF32 disabled |
| Seeds | 100, 200, …, 1000 |
| Training | At most 20 epochs, 32 paired relabelings, 32-graph logical batches |
| Evaluation | 32 relabelings per side for separation and same-graph reliability |
| Optimizer | Adam, learning rate 0.0001, weight decay 0.0001; plateau scheduler |
| Execution | Streamed recomputation; dense at r≤2, exact Fourier algebra at r=3 |
| Tiles | 131,072 rows, one channel, 4,194,304 Fourier entries |
| Limits | 80 GB CUDA allocator budget, 64 GB retained CPU-plan budget |

Five neural layers remove a known finite-round obstruction: root-level pairs
263, 275, 280, 282, 290 and 298 need five certified refinement rounds. Moving
them to a higher line depth would change this experiment. Assigned-depth mode rejects
a layer count below the selected certificates' round bounds. This check does
not guarantee that finite-width training learns every exact distinction.

Losses are accumulated one graph pair at a time and backpropagated immediately;
the 32-graph batch does not retain 32 large activation tapes. Adam steps after
16 comparisons. Final separation and reliability both use the unregularized
RPC decision; a ridge statistic is retained only as a diagnostic. Each actual
relabeling is evaluated independently. No predictions or learned graph states
are shared across relabelings.

## Prepare and run

Use an editable checkout with the server's CUDA-enabled PyTorch build:

```sh
python -m pip install -e '.[all,dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The local validation runtime is PyTorch 2.12.1 on CPU. The previous GPU checks
used 2.12.1+cu130. The runner records the actual runtime and requires the same
PyTorch version when resuming. Obtain the pinned BREC file using the
[existing download instructions](BREC_NEURAL_RUNBOOK.md#run-commands).
The default location is `.cache/brec/brec_nonGNN.npy`; `--artifact PATH` accepts
another location and still verifies the file hash.

For a full r=0 baseline on all three backbones, run:

```sh
python -u -m experiments.neural.run_min_depth_brec \
  --experiment baseline --output-dir results/brec-root-baseline-v1
```

This schedules **12,000 cells**: 400 pairs × 3 models × 10 seeds. Add
`--backbones ppgnpp` for PPGN++ only, or `--plan-only` to inspect the plan without
training. Resume by repeating the same command with `--resume`. Keep baseline
and assigned-depth outputs in different directories; their configurations and
results cannot be mixed.

The baseline uses a native 16-dimensional root embedding. It retains width
16, five layers, sin(5x), LayerNorm, FP64 and the same BREC training/RPC schedule
as the augmented experiment. It is a baseline of these configured backbones,
not a reproduction of each paper's published hyperparameters. The general
adapter instead has a shared eight-output encoder on the root and top branch;
at r=0 it duplicates that vector. Thus the native baseline and adapter control
have different readout parameter counts, which the receipts record. The
baseline report provides one r=0 score column and the BREC section breakdown.

Create and inspect the full plan before renting a GPU; this needs no CUDA:

```sh
python -m experiments.neural.run_min_depth_brec \
  --output-dir results/brec-min-depth-local-preview --plan-only
```

The full plan has **11,970 training cells**: 399 pairs × 3 models × 10 seeds.
The local plan is for inspection. Generate the production plan in the final
server environment: a CPU-only Torch version and its CUDA build have different
runtime bindings. On the A800, first verify complete small-graph forward and
backward parity:

```sh
python -m pytest -q tests/test_streaming_cuda.py tests/test_fourier_cuda_metadata.py
```

Then use a separate output for the largest assigned pair. Keep the full model
width, precision and five layers, but use two comparisons and one epoch for a
bounded capacity check of all three backbones:

```sh
python -u -m experiments.neural.run_min_depth_brec \
  --output-dir results/brec-min-depth-p345-a800 \
  --pair-indices 345 --seeds 100 \
  --epochs 1 --relabelings 2 --batch-graphs 2
```

This diagnostic exercises complete optimizer steps and inference, but its
small-sample RPC decisions are not benchmark results. It can still be long:
the previous four-layer G²N² hard-case step on another GPU took 14.6 minutes.
Optimizer-batch checkpoints make interruption resumable. Check all three
completed memory receipts before committing to the full queue; then verify a
full-protocol training cell. No A800 full-benchmark ETA has yet been measured.

Create the production plan on the server, then start the complete experiment:

```sh
python -m experiments.neural.run_min_depth_brec \
  --output-dir results/brec-min-depth-v1 --plan-only
python -u -m experiments.neural.run_min_depth_brec \
  --output-dir results/brec-min-depth-v1 --resume
```

Repeat the same command after interruption. For a changed configuration, use
a new output directory; the runner refuses to mix source, dataset, depth,
seed, model or runtime changes into an existing plan. `--resume --retry-failed`
starts a new attempt for failed/resource-limited cells while preserving their
old receipts. Completed cells, including completed nonseparations, are retained.
A retry uses the same assigned depth and training configuration.

Only one process should write a given output directory. Separate jobs have
separate disposable cache namespaces. Plans for a pair are reused across its
models and seeds, then deleted after the pair finishes; `--keep-plans` retains
them. Learned checkpoints and results are never part of this cleanup.

Each cell has a `binding.json`, atomic optimizer/RNG checkpoint `progress.pt`,
live `progress.json`, final model weights `model.pt`, and a hashed `result.json`.
The output root holds the plan, `summary.json` and `report.md`. Repeating the
matching command with `--resume --plan-only` refreshes the report from retained
receipts without training. Progress is printed after each optimizer batch and
as a processed-cell percentage. Timing in a resumed receipt covers its current
invocation; it is not a cumulative wall-time estimate.

## Exact structural reuse and memory

For the verified CFI action A = F₂^β, write each point orbit as A/Hᵢ. A root
permutation lifts through every line-graph level. If its newly labelled orbit
representative has displacement sᵢ, the corresponding pair feature transforms
as

```text
(T_s X)_ij([a]) = X_ij([a + s_i + s_j]),   [a] in A/(H_i + H_j).
```

This coordinate change preserves multiplication, transpose, diagonal
selection, pointwise learned maps and invariant readouts. Consequently all
three encoders preserve their mathematical outputs and parameter derivatives.
Two base algebras and their structural CUDA caches serve all the pair's
relabelings; each relabeling supplies its own transported atomic inputs.
Small-graph tests compare outputs and parameter derivatives with independently
rebuilt Fourier plans and the unchanged dense encoders.

This is an exact change of coordinates over the reals, with no sparsification
or precision reduction. Floating-point summation order can differ from
independently rebuilding the point-orbit enumeration. The runner therefore
retains actual cohort predictions and raw covariance-degeneracy diagnostics.

The [capacity audit](../publication/evidence/min_depth_runner_v1/fourier_capacity.json)
verifies all 78 root actions for the 39 assigned depth-three pairs. Pair 345
remains the largest: 109,156 carrier vertices and 150,770,480 pair states per
side. Its two base CPU plans need about 22.8 GB; all 128 permutation views add
about 229 MB, plus small family metadata. The 64 GB CPU-plan cap counts retained
arrays, not construction temporaries or total process RAM. Prefer at least
96 GB host RAM for the first rental.

The current worst two-graph planning estimate is **79.133 GB**, including
shared CUDA metadata. Reducing the row tile from 1,048,576 to 131,072 saves
temporary workspace without changing width, precision or model equations.
This estimate is not an observed A800 peak. The allocator cap remains active;
resource errors produce an explicit unscored receipt. The optional
`--allow-estimate-over-budget` flag bypasses only the planning estimate and is
reserved for deliberate CUDA probes; it is off in the full experiment.

See the [earlier GPU evidence](STREAMING_EXECUTOR_GPU_VALIDATION.md) for the
completed four-layer G²N² step and the interrupted other-model probes. Complete
five-layer A800 training and learned BREC scores remain to be measured.

## Local verification

The [root-baseline validation](../publication/evidence/root_baseline_runner_v1/validation.json)
adds 240 passing regression tests, the complete 12,000-cell plan, and nine
successful real-data CPU cells: all three models on pairs 0, 345 and 354 at
r=0. These baseline smoke cells retain width 16 and five layers but use one
epoch and two relabelings; they are not benchmark scores. Repeating the run
with `--resume` preserved all nine completed receipts. Native root outputs and
parameter gradients were checked against the independent canonical encoders.

The [final regression receipt](../publication/evidence/min_depth_runner_v1/local_validation.json)
for the preceding assigned-depth version records **454 passing tests and 12 CUDA skips**,
plus a checked full production
plan. Three independent reviews covered depth assignment/reporting, exact
relabel transport and plan lifetimes, and interrupted optimizer-state recovery.
Resume checks matched uninterrupted CPU weights and predictions exactly for
all three models, including final short batches and early stopping.

Twelve [real-data smoke cells](../publication/evidence/min_depth_runner_v1/cpu_smoke.json)
also completed: all three models on pairs 0, 110,
380 and 333, assigned respectively to depths 0, 1, 2 and 3. These retained five
layers, FP64 and sin(5x), but used width 3, one epoch and two relabelings to
check the full training/evaluation path locally. Their RPC flags are diagnostic
and provide no standard-schedule BREC score. Together the cells took 268.566
seconds on the local CPU.
