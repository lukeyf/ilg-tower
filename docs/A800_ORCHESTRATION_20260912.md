# A800 execution takeover, 12 September 2026

The three original endpoints became unreachable during takeover. No queue was
restarted and no shutdown was issued by this task. The controller below is
locally tested; deployment, GPU throughput comparisons and shutdown execution
still require a live endpoint. Local evidence and status are in
`../reproductions/three-a800-orchestration-20260912/` from the repository root.

## Scientific state

Retain the original seed100, width16, five-layer, FP64/sin5, top-only r3
profiles and all32 main plus32 own comparisons. PPGN++ and native ILG had no
failed completed cells at the last snapshot. Native uses reference-order1024;
the external backbones were unscaled. G2 pair324 failed separation with main
T2=0.807305 and own T2=0.782161. Its saved embeddings have severe variation
across isomorphic relabelings. Hold that profile for diagnosis; do not erase
the failure, silently retune its weights or count a replacement profile as
the same run. The original queues had not completed the largest345 gate.

Matching native root controls remain missing. The separate
`experiments.neural.run_canonical_ilg_root` entry point accepts depth0 while
preserving the original runner's remaining executable code. Use its usual
`norm-fast-sorted-readout` arm, seed100, all400 pairs and a fresh output/cache.
It is trained evidence, unlike the untrained r3 arm. Runtime/source differences
remain explicit. Do not change the original imported runner: that would break
the frozen r3 resume bindings.

## Choose scheduling by measured throughput

Large-view reserved footprints were approximately50GB native,69GB PPGN++,
and49GB G2. Two largest jobs cannot safely overlap on one80GB device. One
machine can run them sequentially, but this alone does not remove utilization
gaps or establish lower GPU-hours. Keep separate useful large workers when
available; shut down machines without a validated useful queue.

The next low-cost comparison is identical view execution at default,4 and1
CPU threads, retaining outputs and numerical differences. The stopped G2
runtime reported56 intra-op and56 inter-op threads. No thread-speedup has yet
been measured. A native root control has at most198 vertices and may be a
small companion job, but first measure its peak and aggregate throughput
alone versus overlapped. Record execution environment choices; do not infer
success from a higher instantaneous utilization percentage.

## External supervisor

Run `python -m experiments.neural.supervise_fourier CONFIG.json` from the
frozen source directory with `PYTHONPATH=src:.`. Copy only the new supervisor
into that directory; preserve all source files listed in the output binding.
The supervisor does not adopt existing workers: first verify their identity,
preserve a completed-pair boundary and stop the previous queue. Copy its
external launch log into `out/supervision/` for archival. Ensure a single
coordinator owns the machine.

CONFIG is a JSON object with these fields:

| Field | Value |
|---|---|
| `argv` | Actual original Python/module/argument list, with no shell interpolation |
| `cwd`, `out`, `cache` | Absolute frozen source, existing output and structural-cache directories |
| `model`, `pairs` | The bound model and39 IDs320–353,355–359 |
| `expected_binding` | Exact contents of the existing `out/binding.json` |
| `expected_hostname`, `expected_gpu_uuid` | Freshly verified machine/device identities |
| `original_start_unix`, `max_hours` | Actual original queue start and24-hour total cap |
| `archive_dir` | Separate confirmed persistent directory for verified result copies |
| `env` | Declared environment overrides; include `PYTHONPATH: "src:."` |
| `shutdown_argv` | Optional explicit command list, e.g. `["shutdown", "-h", "now"]` |

The controller validates source and results, schedules345 then352 before
remaining cells, launches one pair per subprocess, and stops on a failed
control/separation, exception, STOP marker or original deadline. It keeps
completed files and reuses only compatible cells. A STOP file in
`out/supervision/` interrupts the current cell and archives partial evidence;
an interrupted untrained cell must repeat its evaluation on resume.

Cache preparation targets25GiB, reserves10GiB free plus11GiB for the next
pair, and evicts only recognized plans tied to artifact-verified completed
roots. The measured largest pair occupies10.0GiB across two5.0GiB files;
atomic writes need temporary space. Unknown or unfinished plans are preserved.
A conservative preflight may stop for explicit review rather than delete
unverified files. `--cpu-plan-gb` is not a disk-cache limit.

## Backup, progress and closure

Read `out/supervision/status.json` and the worker's current `live.json` for
five-minute reports. Include completed/39, passes versus failures, current
pair/cohort/view, utilization, memory, and a cost-weighted ETA. Never extrapolate
the entire queue from small-pair timings. Back up completed artifacts locally
during the run.

At completion or stop the controller copies all output evidence to
`archive_dir`, verifies every file and writes a SHA256 manifest. Its
`READY_FOR_SHUTDOWN.json` identifies that archive and manifest digest. Copy
the archive locally, independently verify every file against `SHA256.json`,
then write the exact manifest digest into `out/supervision/BACKUP_OK`.
Only then does the configured shutdown run, after fresh identity and idle
checks. The marker is archive-specific; never acknowledge a partial copy.

An explicit `allow_persistent_only_shutdown: true` may be used only after
confirming the archive disk survives machine shutdown. With
`persistent_backup_grace_seconds: 600`, a verified persistent archive can close
the rental after ten minutes without a local acknowledgment (or sooner at
the original deadline). This fallback is off by default. It does not establish
an off-machine backup. Record the shutdown command receipt and check the
provider's stopped state; connection refusal alone cannot prove who stopped
a rental or whether billing ended.

The supervisor is not a benchmark result or a throughput optimization. Keep
the deployment manifest, interrupted attempts and actual rental time with
the final scientific ledger.
