# BREC experiment execution plan

For the user's reduced run with one seed, four relabelings and reused native
root controls, apply the [9 September run amendment](BREC_FOUR_RELABEL_RUN.md).
The full protocol below remains the reference for the original experiment.

This is the operational handoff for the experiment agent. Execute the existing
implementation and preserve its protocol. Read this file and
[the runner reference](BREC_MINIMUM_DEPTH_EXPERIMENT.md) first. Revisit model
code only to diagnose a concrete failure. No new architecture, benchmark,
paper rewrite or speculative optimization is part of this run.

## 1. Objective and frozen implementation

Produce measured BREC results and costs for **PPGN++, G²N² and native joint
ILG^r-3-GNN**, using one A800 80 GB at a time. Two experiments are required:

| Experiment | Coverage per model and seed | Adapter | Cells over 10 seeds and 3 models |
| --- | --- | --- | ---: |
| `baseline` | All 400 pairs at r=0, including pair 354 | Native 16-output root encoder | 12,000 |
| `assigned-depth` | Each of 399 pairs at its certified minimum line depth | Shared root-and-top encoder, eight outputs per branch | 11,970 |

The assigned cohorts are **270 at r=0; 89 at r=1; pair 380 at r=2; 39 at r=3**.
The r=3 cohort is pairs 320–359 except 354. All 50 SRGs, all 20
four-vertex-condition pairs and 19 distance-regular pairs belong at r=1.
The remaining distance-regular pair, 380, belongs at r=2. **Never run the r=1
groups at r=2/3 or any distance-regular pair at r=3 in the assigned experiment.**
Pair 354 is excluded there because its certified
minimum is r=6; it remains included in the baseline. Indices are zero-based.

Implementation release: **`776cb9c8b6811cb9927c5f728d240a9ad8c9ce5d`**.
Its runner source-manifest SHA-256 is
`8f8b36544db69e7add9fffba5263d89b31c8e3ba901adc5374da85c544b36846`.
A later documentation-only commit is acceptable if this source hash matches.
Local evidence: 240 regression tests and nine native-baseline CPU smoke cells;
the preceding assigned-depth implementation also has its retained tests and
12 real-data CPU smoke cells. **Complete five-layer A800 peaks and BREC scores
have not yet been measured.**

Use these fixed settings in both production experiments:

| Setting | Value |
| --- | --- |
| Hidden width / neural layers | 16 / 5 |
| Activation / normalization | sin(5x) / LayerNorm |
| Model, states and loss | FP64; no mixed precision; TF32 disabled |
| Output dimension | 16; native baseline head versus concatenated adapter branches |
| Seeds | 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000 |
| Relabelings | 32 per main side and 32 per reliability side |
| Training | Up to 20 epochs; cosine embedding loss, target −1, margin 0 |
| Logical batch | 32 graphs = 16 pair comparisons per optimizer step |
| Adam | Learning rate 1e−4, weight decay 1e−4 |
| Scheduler / early stopping | Existing ReduceLROnPlateau; epoch mean loss <0.2 |
| Evaluation | Existing raw RPC and reliability decision, threshold 72.34 |
| Executor | Streaming; dense at r≤2, exact Fourier algebra at r=3 |
| Row tile / channel stripe | 131,072 / 1 |
| Fourier tile / product channels | 4,194,304 entries / 1 |
| Budgets | 80,000,000,000 CUDA allocator bytes; 64,000,000,000 retained CPU-plan bytes |

Five layers are intentional: some root-level positive cases need five exact
refinement rounds. Do not substitute a deeper line graph for missing neural
layers. The theoretical 399/400 capacity is a comparison target, not a learned
score or a condition that training must be forced to satisfy.

## 2. Prepare the newly supplied rental

Wait for the user's **current** machine connection. Do not reuse old SSH
endpoints or put credentials in this repository. Verify the actual GPU model,
visible memory and existing processes before allocating. Run one experiment
process on the GPU; do not overlap baseline, assigned, tests or cost probes.

Use a clean checkout/export of the frozen release on persistent storage, such
as `/root/autodl-tmp/ilg-tower`. If GitHub access is unavailable on the rental,
export that commit locally with `git archive`, transfer it, and verify the
archive checksum. Do not copy unrelated uncommitted research files.

Use a CUDA-enabled PyTorch build compatible with the driver. Earlier GPU tests
used **2.12.1+cu130**; prefer that tested build when supported. Do not upgrade a
working CUDA environment blindly. After installation, freeze the environment
for the entire study. Resume requires the same exact Torch version and source.
The local `2.12.1` CPU build and `2.12.1+cu130` are different resume bindings.

From the server checkout:

```bash
python -m pip install -e '.[all,dev]'
mkdir -p results/operations
python -m pip freeze > results/operations/packages.txt
nvidia-smi -q > results/operations/gpu-environment.txt
python - <<'PY'
import torch
from experiments.neural.run_min_depth_brec import runner_sources
assert torch.cuda.is_available(), 'CUDA must be available'
assert runner_sources()['sha256'] == '8f8b36544db69e7add9fffba5263d89b31c8e3ba901adc5374da85c544b36846'
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0))
print('Visible bytes:', torch.cuda.get_device_properties(0).total_memory)
PY
```

Retain the output, Python version, source commit/archive checksum and actual
source manifest. Prefer at least 96 GB host RAM. The 64 GB plan budget excludes
construction temporaries and is not a bound on total process RAM.

The dataset must be `.cache/brec/brec_nonGNN.npy` with SHA-256
`f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208`.
Use the pinned download instructions in the runner reference if missing.
Every runner verifies this hash before loading. Verify the file before moving
on; do not use a similarly named BREC variant.

Use Bash for the following array commands. Recreate this array after opening
a new shell. Keep thread settings consistent and record them:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ILG_RUN=(python -u -m experiments.neural.run_min_depth_brec
  --device cuda --hidden-dim 16 --layers 5
  --row-chunk-size 131072 --hard-device-gb 80 --cpu-plan-gb 64)
```

Use persistent terminal sessions so an SSH disconnection does not terminate
training. Save each exact command, UTC start/end, exit status and console log.
Save monitoring logs outside disposable `.cache` directories. Record device
memory and process state periodically, without retaining huge repeated dumps.

## 3. Run the checks before the long queue

These gates test execution; **a completed cell need not separate its graphs
to pass an execution gate**. A learned nonseparation is a valid measurement.

### A. CUDA correctness

```bash
python -m pytest -q tests/test_streaming_cuda.py \
  tests/test_fourier_cuda_metadata.py tests/test_universal_adapter.py \
  tests/test_train_brec.py tests/test_min_depth_runner.py
```

Require passing tests and actual CUDA execution of the GPU tests. A skip
because CUDA is unavailable is not a pass. Keep the log. Do not proceed past a
numerical parity or gradient failure by loosening tolerances.

### B. Small complete training paths

```bash
"${ILG_RUN[@]}" --experiment baseline \
  --output-dir results/pilot-baseline \
  --pair-indices 0 345 354 --seeds 100 \
  --epochs 1 --relabelings 2 --batch-graphs 2

"${ILG_RUN[@]}" --experiment assigned-depth \
  --output-dir results/pilot-assigned-small \
  --pair-indices 0 110 380 333 --seeds 100 \
  --epochs 1 --relabelings 2 --batch-graphs 2
```

Require all nine baseline and all twelve assigned cells to have
`status="completed"`, finite outputs/gradients, optimizer steps, model
checkpoints and both main/reliability evaluation records. Verify assigned
depths are 0/1/2/3 for pairs 0/110/380/333. Inspect same-graph reliability and
covariance diagnostics, but do not tune the model to make smoke RPC pass.
Two-relabeling results are **not benchmark scores**.

### C. Hard-case memory

```bash
"${ILG_RUN[@]}" --experiment assigned-depth \
  --output-dir results/pilot-assigned-hard \
  --pair-indices 345 352 --seeds 100 \
  --epochs 1 --relabelings 2 --batch-graphs 2
```

This checks all three models on the largest pair-state case and the next
largest. Pair 345 has 150,770,480 pair states per side at r=3. Its current
worst planning estimate is **79.133 GB**, which is not a measured fit. The old
four-layer G²N² step used 72.258 GB allocated /73.608 GB reserved on another
GPU; the other old hard-case probes were incomplete. Do not use those prefix
measurements as completed five-layer A800 evidence.

Require complete forward, backward, Adam and final inference for all six
cells. Record `cuda_peak_allocated_bytes`, `cuda_peak_reserved_bytes`, device
memory samples and host RSS. Allocated and reserved peaks must stay within
the configured 80 billion bytes, and execution must fit the actual device.
Also record preparation, training and inference times separately.

If memory fails, follow section 6. Do not launch thousands of cells behind a
known hard-case failure. A short successful probe reduces risk; it does not
guarantee every subsequent epoch avoids fragmentation or other runtime issues.

### D. Full relabeling/batch protocol and resume

Run one manageable r=3 pair with the full production training settings:

```bash
"${ILG_RUN[@]}" --experiment assigned-depth \
  --output-dir results/pilot-full-protocol \
  --pair-indices 333 --seeds 100
```

This uses all three models, 32 relabelings, 32-graph batches and at most 20
epochs. Early stopping is permitted. Exercise an interruption/resume after a
saved optimizer batch, using Ctrl-C once and then the identical command with
`--resume`. Verify `resumed_optimizer_steps` and the final records. Local
tests already verified exact CPU resumption; this checks the rented runtime.
Do not interrupt during structural compilation merely to test checkpoints.

Keep this pilot in its own directory. Its measurements are legitimate
single-pair observations but are not inserted into another plan's results.

## 4. Execute the two production studies

After the gates pass, create the plans **on the final server environment**:

```bash
"${ILG_RUN[@]}" --experiment baseline \
  --output-dir results/brec-root-baseline-v1 --plan-only
"${ILG_RUN[@]}" --experiment assigned-depth \
  --output-dir results/brec-assigned-depth-v1 --plan-only
```

Verify baseline has 12,000 cells and no exclusions; assigned has 11,970 cells,
the 270/89/1/39 per-seed/per-model allocation, and only pair 354 excluded.
Both plans must contain all three models and all ten prescribed seeds.

Execute sequentially, with a separate log for each process invocation:

```bash
"${ILG_RUN[@]}" --experiment baseline \
  --output-dir results/brec-root-baseline-v1 --resume

"${ILG_RUN[@]}" --experiment assigned-depth \
  --output-dir results/brec-assigned-depth-v1 --resume
```

The default runner processes each pair across its models/seeds before moving
on, allowing structural plan reuse. Do not change pair order, seed membership
or model selection inside a saved plan. Do not add higher-depth SRG/DR/4-vertex
runs. Do not silently replace native baseline r=0 results with the general
adapter's r=0 results: their output heads differ.

If the user changes budget or priorities, pause with checkpoints and report
which measurements remain. Do not disguise a shortened study as the original
ten-seed experiment. Additional independent shards require explicit coverage
validation during analysis; this plan does not require sharding.

## 5. Monitoring and ETA

Keep monitoring cheap: inspect small `progress.json` files, new log lines and
GPU samples. Do not repeatedly reread the paper, entire source tree or all
receipts during an unchanged training cycle. Use bounded waits and follow the
host's communication cadence. Report material changes promptly.

A useful update contains: experiment; current model/pair/depth/seed; saved
optimizer steps; completed/failed/resource-limited cells; latest measured
memory; and an ETA range with its basis. The printed progress percentage is
**processed cells, not successful separations**, and it is not proportional
to wall time because a few CFI cases dominate cost.

Estimate current-cell time from observed batch durations and remaining work.
At the full protocol there are two optimizer steps per epoch and at most 40
steps, followed by 128 graph evaluations. Keep preparation and inference in
the estimate. Use the hard pilots to identify the expensive cases; revise the
benchmark estimate as actual complete cells become available. Do not multiply
the average of easy pairs by 23,970, or infer A800 speed from advertised FP64
TFLOPS. State uncertainty due to early stopping and uneven graph sizes.

`training_seconds`, `elapsed_seconds` and CUDA peaks in a resumed final receipt
cover its **current invocation**, not all work before resumption. Use process
start/end logs for cumulative time and rental cost. Report GB as 10^9 bytes
and GiB as 2^30; keep allocator and device-wide measurements distinct.

## 6. Failure and recovery rules

| Event | Action |
| --- | --- |
| SSH disconnect / process interrupted | Reconnect to the persistent session; if stopped, repeat exactly the same command with `--resume`. |
| Interruption before first saved batch | Repeat preparation and that unfinished work; no training checkpoint exists yet. |
| Interruption during final inference | Resume the saved trained state; final inference may restart. |
| Completed but nonseparating/unreliable cell | Retain it as measured; do not retry for a better result or escalate line depth. |
| Recorded transient failed/resource-limited cell | Resolve the cause. `--resume --retry-failed` creates a fresh attempt with the same configuration; previous attempts remain. |
| Different source/Torch/configuration on resume | Restore the matching environment or use a new output directory. Never edit hashes or bindings to bypass rejection. |
| CUDA OOM or preflight budget rejection | Preserve the receipt; diagnose allocation versus estimate, device sharing and host memory before repeating. |
| Nonfinite outputs/gradients or parity failure | Preserve logs and stop the affected production launch for a focused code review. Do not count it as a graph result. |

For a genuine memory problem, the first allowed storage adjustment is a common
row tile of **65,536**, then **32,768** if necessary. Use a new pilot output
directory for each configuration and repeat the hard checks for all three
models. Change the array's `--row-chunk-size` only before freezing production
plans; use the same final profile throughout both studies. Row tiling preserves
the mathematical equations, but numerical reductions need not be bitwise
identical. Record the chosen tile and recheck numerical tests.

Do not silently change width, layers, precision, activation, training epochs,
sample count, output heads or scoring to make a run fit or pass. If smaller
tiles still fail, report the measured boundary and request a research decision
before changing those choices. Keep `--allow-estimate-over-budget` off for
production. Distinguish an estimate rejection from an observed OOM.

A focused bug fix is permitted when necessary to make the authorized run
correct. Test and review it, commit/push it, and start newly bound plans where
the source changes. Preserve old attempts rather than modifying their
provenance. Avoid undertaking another open-ended executor redesign.

## 7. Scores, recovered pairs and cost analysis

Every **(backbone, pair, depth, seed)** must pass its own BREC reliability
control before receiving separation credit, in both studies. Evaluate two
independent sets of 32 relabelings of the same graph selected from that pair
by the pinned BREC rule. Use the cell's own trained checkpoint in evaluation
mode, with the same adapter, depth, executor and precision as its main test;
do not train a separate model for the control. Permutation cohorts may be
shared reproducibly across configurations, but predictions, reliability
statistics and pass flags must be evaluated separately for each cell. Never
reuse a baseline's control outcome for an augmented model or another seed.

The pinned raw rule requires the main statistic to exceed 72.34, the
same-graph reliability statistic to be below 72.34, and the two statistics
not to be close under the existing comparison tolerances. An apparent
separation with a failed, missing or nonfinite reliability result receives
**no credit**. Preserve both statistics and the cohort provenance in each
receipt, and report reliability failures, including rejected apparent
separations, by backbone and depth. Apply this per-cell gate before computing
baseline scores, recoveries or losses; subtracting an aggregate failure count
is not a substitute.

These sampled controls detect spurious separation of isomorphic inputs;
they do not prove a zero false-positive rate. Keep that distinction explicit
when presenting measured neural results alongside exact WL certificates.
Do not change the primary control rule or add noise to obtain a pass.

Use the final **latest valid attempt per planned cell**. A pass requires
`status="completed"` and all three raw flags: `passed`, `separated`, `reliable`.
Never count a certificate, missing job, resource failure or ridge diagnostic.
Exactly invariant outputs can produce zero covariance and a raw RPC of zero;
record that degeneracy rather than adding noise or changing the statistic.

The runner writes separate `summary.json` and `report.md` files. Refresh them
without training by repeating the matching command with `--resume --plan-only`.
Require all planned cells to complete before presenting a final score. If
coverage remains incomplete, explicitly report pending/error counts instead.

Compare baseline and assigned results by **(backbone, seed, pair)** on the
common 399 pairs. On jointly completed measurements, count:

- Recovered: baseline raw pass is false, assigned raw pass is true.
- Lost: baseline raw pass is true, assigned raw pass is false.
- Retained: both pass; neither passes raw RPC: both raw pass flags are false.

Also disclose reliability failures separately. Group recoveries by the
assigned r=0/1/2/3 cohorts and by BREC category. On the common 399 pairs,
`delta = recovered - lost`. A difference between the displayed /400 totals
also subtracts any baseline pass on the excluded pair 354. Do not conflate
these two deltas. Compute mean and sample SD across complete seeds; do not
take a union or best seed. Compute SD of paired deltas from the per-seed
deltas themselves, not by subtracting two SDs.

For a concise paper table, use one row per model: native baseline /400,
assigned /400, recovered counts at r=1/2/3, and lost count on the common set.
Keep r=0 changes and the four BREC paper categories in a companion table or
appendix. Retain full per-seed/per-pair tables as artifacts. Label the higher
depth columns as **new recoveries in assigned cohorts**, never full r=1/2/3
benchmark scores.

The native baseline has a 16-output head; the general adapter has a shared
eight-output head on each branch. Their readout parameter counts differ.
Report them and inspect r=0 changes; do not attribute an r=0 head effect to a
line transformation. These are configured sin(5x)/FP64 backbone baselines,
not claimed reproductions of each original paper's hyperparameters. The prior
ILG-WL 359/400 came from a different untrained evaluation and is not a matched
measured baseline for this study.

For cost reporting, use the actual training receipts and process logs:
preparation time, training time/epochs, inference time, allocated/reserved
peak, device, precision, width, layers, parameter counts and graph/backend
sizes. Include representative pairs 110 (r=1), 380 (r=2), 333 (small r=3),
345 and 352 (large r=3), and the native root controls where useful. Aggregate
costs only from compatible configurations and distinguish resumed runs. A
complete training cost is different from a single comparison/optimizer step.
The legacy cost CLI has other defaults and a fixed-depth Cartesian grid;
do not launch its defaults as part of this plan.

## 8. Preserve results and end the rental

Back up both complete production output directories and the pilot/operations
records to local persistent storage. Preserve `plan.json`, every attempt's
binding, progress/model checkpoints and result, summaries, console logs,
environment and device-monitoring records. Keep full model checkpoints so
predictions can be replayed. Structural `.cache` files are optional and can be
rebuilt. Never delete results to save space without a verified backup.

Verify file counts/checksums and read representative restored checkpoints
before shutdown. Commit/push source fixes and compact validation evidence;
keep large generated checkpoints outside Git. Do not overwrite the paper with
guessed results or a partially completed score.

The user has requested shutdown after experiments to save money. When the
authorized work is complete, or the user pauses it, stop only this job's
processes and shut down the **verified current rental instance** using its
supported control. Verify provider shutdown/billing state when accessible;
SSH becoming unreachable alone is not proof that billing stopped. Do not
reuse a historical process ID or another machine's shutdown command. If
blocked with no useful work remaining, preserve state and follow the user's
shutdown preference rather than leaving an expensive idle rental running.

Final delivery: measured coverage and scores with uncertainty, recovered/lost
tables, per-cell main/control statistics and reliability failures, actual
memory and runtime/cost results, unresolved failures, source and
environment identifiers, artifact locations, and shutdown status. Make clear
which findings are measurements and which remain theoretical expectations.
