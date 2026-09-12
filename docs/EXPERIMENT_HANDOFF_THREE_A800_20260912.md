# Handoff: complete the BREC experiments on three A800 rentals

You are taking over experiment execution for the ILG-tower paper. Work autonomously, reuse the completed evidence, and orchestrate three A800 80GB machines concurrently. I will provide fresh SSH endpoints and credentials. Prepare locally while waiting; do not contact old rental endpoints or start billable resources yourself.

The research aim is to measure whether iterated line graphs improve the realized expressivity of three backbones: native ILG-3-GNN, PPGN++, and G²N². The theoretical reference is a target to test, not a result to assume. Keep external backbone equations intact. The adaptor changes the carrier graph; the compressed executor changes how the chosen backbone is evaluated. Native ILG has its own specialized execution optimizations.

## Scope and machine ownership

Assign one worker/agent and one GPU queue to each machine, with a single coordinating agent responsible for the full experiment:

| Machine | Backbone / runner name | New work |
|---|---|---|
| A | Native ILG / `jointilg3` | Matching full400 root control if still missing;39 depth-three cells |
| B | PPGN++ / `ppgnpp` |39 depth-three cells |
| C | G²N² / `g2n2` |39 depth-three cells |

The primary target is **one complete common seed,100**, consistent with the previous bounded execution plan. Preserve the existing ten-seed lower-depth evidence separately. Do not automatically multiply this new run by ten seeds. Original PPGN is a different, fourth backbone and is outside this assignment; its compressed depth-three runner is not implemented.

Only evaluate each assigned positive cohort at its required depth. The exact reference is270 root-separable pairs;89 additional pairs at r=1; DR pair380 at r=2;39 additional CFI pairs at r=3. The r=3 IDs are **320–353 and355–359 inclusive**. Pair354 requires r=6: exclude it from this r=3 cohort, retain it in full400 root controls, and never claim400/400 from this experiment.

Aim for at most approximately24 hours per model for the r=3 evaluation. This is a working resource target, not established performance. If a model cannot meet it with valid separation and reliability, stop its expensive queue, preserve the evidence, and report the actual limitation. Do not spend days training blindly to force399/400.

## Read these sources first

Workspace: `/Users/luke/Interests/ILG`. Code repository: `/Users/luke/Interests/ILG/ilg-tower`.

Verified Git remote: `git@github.com:lukeyf/ilg-tower.git`. Handoff branch: `session/v100-ilg-normalization-20260912`, pushed through `825c0a0`; native optimization code is in `520d317`. Inspect current status before editing and preserve newer work. Freeze and record the actual deployed source and runtime.

Read these repository documents in this order:

1. `docs/CANONICAL_FOURIER_RUNNER.md`
2. `docs/NATIVE_ILG_STRUCTURAL_OPTIMIZATION_20260912.md`
3. `docs/A800_OPTIMIZATION_20260912.md`

Then read these local evidence sources:

- `/Users/luke/Interests/ILG/reproductions/ilg-final-brec-20260912/reuse-inventory.json` and `reuse-inventory.md`.
- `/Users/luke/Interests/ILG/reproductions/ilg-final-brec-20260912/v100-final-audit.json`.
- `/Users/luke/Interests/ILG/reproductions/native-ilg-structural-20260912/STATUS.md` and its preserved results/source archive.
- Historical lower-depth results: `/Users/luke/Interests/ILG/reproductions/ilg-training-diagnosis-20260911/snapshot/brec-canonical/results`.

**This handoff supersedes older execution defaults:** no four-comparison final evaluation, no general8+8-output root/top head, no automatic ten-seed expansion, and no old instruction to keep the experiment optimization-only once I supply these new rentals. Use top-only native16-output heads. Those experiments do not empirically validate the separate general-graph root/top adaptor.

## Reuse ledger and remaining controls

Audit the saved receipts before scheduling:

- PPGN++ and G²N² each already have full400 root controls and all assigned r=1/r=2 increments across ten seeds, under the FP64/sin5 profile: **270 →359 →360** in each seed. Reuse seed100 for the common-seed comparison. Do not rerun these completed cohorts merely because the code is newer.
- Current native normalization has **359/400 at r=1 and a passing DR380 at r=2**, with all401 own controls valid, at seed100. These were trained results with sine-factorized products and sorted readout. Older native normalization profiles cannot fill gaps in this configuration.
- A complete matching native r=0 control has not been located. Search once, then fill this gap on machine A if needed. The current `run_canonical_ilg.py` accepts only depths1/2: do not pretend the Fourier r=3 worker provides this control. Make the smallest reviewed extension to run the same native16-output backbone on the root, preserving its normalization, initialization sequence, evaluation and training schedule. Test depth0 carrier construction and regression of existing depths before launch. Include all400 pairs and their own controls.
- No full39 r=3 neural cohort is complete. Full pair320 development cells and small pilots exist; largest-pair capacity probes are not full benchmark results.

Maintain separate identifiers for source, runtime, seed, model, depth, training policy, numerical profile and output head. Reference historical evidence without rewriting its provenance to satisfy a new runner's resume checks. Report imported evidence's verification limits.

## Mandatory evaluation rules

Every scored cell uses **32 main comparisons and32 of that pair's own reliability comparisons**, meaning **128 independently executed stored graph views**. Use the pinned `brec_v3.npy` cohorts and verify their hashes. The pinned `brec_nonGNN.npy` is for verified structural preparation only.

Preserve the runner's raw same-device RPC/T² calculation: finite statistics, main T²>72.34, own-control T²<72.34, and the retained main/control `torch.isclose` criterion with `atol=1e-6` and its existing defaults. Do not change covariance inversion, add ridge, round statistics, alter thresholds or substitute another pair's reliability control. A pass requires both separation and reliability.

Keep all64 main and64 own embeddings, evaluated weights, cohort mappings, timing, memory, diagnostics, source/config/data bindings and failures. Reuse only structural plans across relabelings; every graph view needs its own neural forward. Never copy representative embeddings, expose oracle/orbit labels as learned input, infer a pass from a certificate, or report a four-view diagnostic as a scored cell.

Do not choose per-pair seeds, scales or checkpoints by the final T² score. Ordinary nonseparations remain results. If development changes the protocol, retain the failed variant, freeze a new declared profile, and report it separately. Development pairs are development evidence, not untouched validation.

## Numerical configuration and launch gate

The established capacity measurements use width16, five layers, FP64 and sin(5x), with16 outputs. PPGN++/G²N² retain hidden LayerNorm. Native ILG uses no hidden normalization and parameter-free output LayerNorm, epsilon1e-5. These are declared variants, not the published ReLU configurations.

Start r=3 with **untrained evaluation**, using the runner's `--untrained` mode and seed100. This avoids backward/replay and preserves full BREC-style evaluation. It is not canonical trained BREC. Existing lower-depth results were trained; show the depth-dependent policy explicitly and do not describe the combined evidence as one unchanged training configuration. Matching root controls support each backbone comparison, but do not isolate the additional training/conditioning change at r=3. Preserve this limitation in the paper table caption/report.

Use the existing development results to limit new tuning. Native reference-order1024 has passed a full pair320 control with the optimized executor. Reference128 failed pair320 for all three models; unscaled pair320 passed all three, but unscaled largest-case G²N² showed numerical amplification. No full largest-pair reliability result has certified a universal conditioning choice.

For each model, first declare a candidate profile. Reference1024 is the best-supported starting candidate for native ILG; inspect the external-model diagnostics before choosing theirs. At most a small, documented comparison on existing development cases should precede freezing one reference rule per model. Fixed-cell scaling changes initialized weights and optimization, even though it preserves the function class; it is not an exact execution optimization. Never pick a reference separately for each pair from its observed separation.

Before the remaining queue, require small dense/compressed CUDA parity and a full128-view main/own evaluation on largest pair345 under the actual scoring initialization sequence. Reuse compatible small development gates where their provenance permits. Time actual relabeled views on a second large pair,352, to calibrate the forecast. Do these three models' gates concurrently. A successful production-profile gate can count toward that model's39 cells if its binding is compatible; do not recompute it unnecessarily.

If the gate reveals unreliable controls, nonfinite values or loss of separation signal, pause only that model's queue and diagnose. Keep healthy machines working. Do not launch all39 simply because memory fits. A training fallback needs a bounded small-case test and an actual large-case forward/backward capacity/time measurement; inference-only optimizations do not prove training fits. Report the revised ETA before committing to a costly fallback.

## Measured execution starting points

These are A80080GB measurements on largest pair345, with109,156 carrier vertices. GB is decimal reserved memory. Forecasts are for one untrained seed and128 views per cell; add preparation, transport and artifact overhead.

| Model | Evaluation row/channel tiles | Time per largest view | Peak GB |39-pair compute forecast |
|---|---|---:|---:|---:|
| Native ILG |524288 /1; atomic first layer and operand reuse |42.2s mean of four views |50.2 |6.1–8.1h |
| PPGN++ |1048576 /4 |104.9s |69.1 |15.1–20.2h |
| G²N² |1048576 /1 |50.4s |48.5 |7.3–9.7h |

Use `experiments.neural.run_canonical_fourier` with `PYTHONPATH=src:.`; inspect its help and runbook before constructing commands. Omit `--pairs` to select all39, or pass explicit integer IDs for staged scheduling. Common choices are `--seed 100 --untrained --relabelings 32 --hard-device-gb 80`, verified data/artifact/cache paths, and a fresh output directory per frozen model/profile.

- Native: `--row-chunk-size 524288 --evaluation-row-chunk-size 524288 --evaluation-channel-chunk-size 1 --evaluation-atomic-first-layer --evaluation-cache-joint-operands`. Add `--scale-reference-order 1024` for that declared profile. Omitting operand reuse is a measured lower-memory alternative:44.9s/view and47.8GB.
- PPGN++: evaluation rows1048576, channels4. Do not enable `--evaluation-cache-ppgn-producers` with channels4; its supported alternative is channel1 and was slower in the probe.
- G²N²: evaluation rows1048576, channels1.

Retain the allocator cap. The planning estimate can be conservative; `--allow-estimate-over-budget` allows a deliberate measured run while keeping the actual cap. Use it only after matching the capacity evidence to the configuration. Neither row tiling nor exact-real-arithmetic compression guarantees identical floating-point outputs.

The latest native atomic path and sine-operand cache are inference-only. The final A800 gate passed161 tests, including count identities, dense/Fourier outputs and parameter gradients, relabeling, buffer lifetimes and runner protocol. Run a focused deployment CUDA gate; do not repeat the whole optimization investigation without new evidence of a problem.

## Orchestration, progress and recovery

Before launch, record endpoint→hostname→GPU UUID→model ownership. Verify actual A800 memory, CPU RAM, available disk, CUDA/PyTorch compatibility, dependencies and dataset integrity. Previous A800 probes used PyTorch2.12.1+cu130; historical V100 evidence used2.5.1+cu124. Record the actual environment and do not claim cross-runtime identity. Deploy frozen source without credentials or Mac metadata files.

Prepare all three machines concurrently. Run one large GPU worker per device. Do not place competing large cells on one GPU to chase utilization. Short CPU preparation or small jobs may overlap only with bounded, measured memory. Keep a simple durable supervisor, per-model logs and a central manifest; avoid building a new scheduling framework.

All78 uncompressed structural plans exceed55.5GB. Inspect each machine's storage and process/cache one pair at a time if necessary. Evict only verified regenerable plans after that pair is safely complete. Never evict results, weights, embeddings or unfinished checkpoints. Preserve compiler hashes rather than bypassing cache validation.

Maintain a five-minute progress cadence using compact status reads. Report, per machine: model, current pair/depth/phase, completed/required cells and percentage, reliable passes/nonseparations/control failures, memory/utilization, elapsed time and remaining ETA. Include overall completion and any unexpected event. Counts should distinguish reused work from newly completed work; ETA must account for unequal pair costs. Use recorded live phases and completed comparable cells, not a linear extrapolation from tiny pairs. Avoid token-heavy polling or repeating unchanged logs between ticks.

Respond promptly to OOM, disk pressure, stalls, nonfinite values, reliability failures, unexpected theoretical violations or systematic expected-positive failures. A single ordinary nonseparation is not permission to reroll weights. Stop the affected queue when diagnosis is necessary, preserve the failed state, and apply only justified, reviewed fixes. Continue independent healthy work.

The Fourier worker resumes completed cells only under matching source/runtime/config/artifact bindings. Trained mode checkpoints at logical optimizer boundaries; untrained mode restarts an interrupted cell's evaluation and reuses valid completed cells. Do not change options in an existing output directory or edit bindings to force reuse. Keep a manifest of attempts, interruptions and actual rental time so restarted work is included in cost.

## Deliverables and safe shutdown

Keep code fixes reviewed, tested, committed and pushed to the verified repository. Keep large/private raw results in the local evidence archive; commit concise summaries, manifests and reproduction instructions, without credentials.

Produce a machine-readable per-cell ledger and a succinct paper-ready table: full root baseline, added reliable separations at r=1/r=2/r=3, cumulative observed total, and category detail in a companion table. Separate missing/resource-failed cells, genuine nonseparations and unreliable cells. State seed count, training policy, numeric variants and top-only scope. Report performance with measured preprocessing/evaluation/training time and peak memory; distinguish forecasts from measurements. Do not pool best cells across seeds/configurations into a claimed complete-seed score.

Back up completed results incrementally to the local workspace. At completion, copy all remaining receipts, source/environment manifests, evaluated weights and embeddings; verify checksums, coverage and readability. Save a concise handoff of any unresolved scientific or implementation limitation.

**Shutdown is authorized and expected without another confirmation.** Close each rental as soon as its assigned work is complete, or safely stopped with a documented blocker; do not leave the faster machines idle waiting for PPGN++. Confirm the target hostname/GPU UUID, ensure no unrelated job is active, and preserve/checksum evidence before shutdown. Use AutoDL's actual supported shutdown mechanism, record its receipt, and verify the stopped state where available. A disconnected SSH session alone does not prove billing stopped.

Make closure durable: arrange for the supervisor to finalize outputs and request shutdown when its bounded queue finishes, independent of whether the conversational agent happens to be awake. Coordinate this with verified backup. If backup cannot complete, keep outputs in confirmed persistent storage, report the issue, and avoid either deleting the sole copy or silently leaving a paid GPU idle indefinitely. At approximately24 hours per model, safely stop and preserve unfinished work rather than entering an unbounded extension.

End with measured scores and coverage, total time/cost where the rental rate is known, artifact/code locations, any remaining gap, and explicit shutdown status for all three machines. Success means a correct, reproducible experiment and honest results—not forcing the theoretical ceiling into the table.
