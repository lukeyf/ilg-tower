# A800 execution takeover, 12 September 2026

The endpoints recovered and the PPGN++ and native ILG queues are supervised
on ports50639 and46836. Four and ten completed r3 passes, respectively, were
preserved. Both queues are evaluating pair345 before continuing to352 and
the remaining pairs. Native now has its GPU exclusively; the remaining root
controls run alongside PPGN++. G2 port36763 became reachable again at19:45UTC
with GPU-b6e85f39-99af-ed83-e3f0-89e83ef49c01 and is assigned isolated numerical
diagnosis. Its original eight results are preserved. An earlier shutdown call
failed with ENOEXEC, followed by connection refusal; this did not establish
the provider's stopped state.
Local evidence and current status are in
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

Matching native root controls are now finishing alongside PPGN++. The separate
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
CPU threads, retaining outputs and numerical differences. This comparison is
complete: four threads reduced native time per probed view from18.19 to14.36s
and PPGN++ from38.029 to36.610s. Repeated identical probe inputs produced
bitwise-identical predictions in those two models. G2 improved from20.92 to
17.51s, but failed numerical stability and cannot be described as equivalent.
All probes used pair324; these are local throughput measurements.

The native root control has at most198 vertices. Its largest capacity probe
reserved0.277GB. Running the full control alongside native r3 yielded97–99%
mean utilization in30–40s samples, with about48.5GiB device memory in use.
Large-view time rose from about47.5 to52.0s in a short comparison that was
not isolated enough to establish causality. PPGN++ averaged54.6% in a30s
sample, with a sampled maximum of69.25GiB. These samples are not full-run
peak measurements. Two large workers still cannot safely overlap on one
80GB device. Retain two useful rentals and compare completed throughput,
not instantaneous utilization alone.

At19:20UTC the full root control was split into disjoint ranges:0-379 on
46836, retaining its existing output and completed cells, and380-399 on
50639 in `/root/autodl-tmp/native-root-tail-seed100`. Pair399 was first run
as a22s bounded companion check, then reused. Its own control passed and
its negative decision agrees with the depth certificate. The full native
root worker was resumed with the reduced range and its original deadline;
one unfinished cell may repeat. The r3 workers were not restarted by this
scheduling change. A30s sample during the tail control measured71.9% mean
PPGN++ GPU utilization and69.83GiB maximum device use. This is a short
scheduling measurement, not a guaranteed sustained improvement.

Collect and verify the root results from BOTH output directories. The union
must contain exactly one completed record for each ID0-399, with matching
source/configuration bindings and each pair's own control. Do not interpret
the0-379 worker's termination alone as full400 completion. Back up the root
directories separately before acknowledging their host's r3 archive: the
r3 supervisor archives only its configured r3 output. All directories are
on the documented persistent data disk; the finite root worker timeouts
prevent indefinite companion runs.

This initial split was revised at19:44UTC after isolating native throughput.
With the G2 diagnostic finished and the root companion briefly suspended,
the same running native worker completed two full view intervals in42.0716
and42.4193s (mean42.2454s), matching the historical42.1964s four-view forward
probe. The source manifests, runtime and optimization flags match; reported
GPU SM clock was its maximum1410MHz. The root worker resumed automatically
after this measurement. It was then stopped after completed pair329, keeping
all completed results. Only the49 unfinished IDs330-379 excluding345 moved
to50639's existing `native-root-tail-seed100` output. The current union is
0-329 plus345 on46836 and330-399 excluding345 on50639. No r3 worker restarted.
Timing evidence is in `native/contention/` in the local evidence directory.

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
remaining cells, and launches one pair per subprocess. A finite nonseparation
with a passing own control is completed evidence: retain it, report it in
`nonseparated`, and continue. It must not trigger shutdown or a rerun.
An own-control failure, exception, STOP marker or original deadline stops
the queue and preserves its evidence. A stop before the deadline requires
diagnosis; only completion or the original cost deadline permits automatic
closure. The controller keeps completed files and reuses only compatible
cells. A STOP file in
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
Only then may a completed or deadline-expired experiment shut down, after
fresh identity and idle checks. A stopped queue before its deadline remains
available for diagnosis. The marker is archive-specific; never acknowledge
a partial copy.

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

## AutoDL shutdown compatibility

On both live instances `/usr/bin/shutdown` is a205-byte executable shell
script without a shebang. Python's direct subprocess launch raises ENOEXEC.
The controller now retries only that error through `/bin/bash`; permission
and other execution errors still fail closed. Tests use a harmless local
script and never invoke a real shutdown.

The already-running supervisors retain their loaded code. To fix their
closure without restarting the costly evaluations, `/usr/local/bin/shutdown`
was installed on both verified instances with these exact contents:

```bash
#!/bin/bash
exec /bin/bash /usr/bin/shutdown "$@"
```

That path did not previously exist and precedes `/usr/bin` in both supervisor
environments. The provider file was preserved; both files passed `bash -n`.
The wrapper SHA256 is
`73ba7482f349157862878c3d8eb422bbb32ca3a7689ba374cd1218236c91dfc4`.
Receipts are `/root/autodl-tmp/shutdown-wrapper-receipt.json` on each instance.
The actual shutdown remains deferred until evidence is archived and the
controller's identity and idle checks pass.

At19:32UTC the wrappers were extended to call `shutdown_permitted` from the
updated supervisor before reaching the provider script. This prevents the
already-loaded supervisors from closing a rental merely after a failed cell,
without restarting their active r3 workers. Receipts are now also recorded
in `/root/autodl-tmp/shutdown-policy-receipt.json`. The updated supervisor
source is deployed on both instances; if an old supervisor stops after a
valid negative, resume its same configuration after that worker has exited.
The updated version reuses the completed negative and continues. Review any
own-control or numerical failure separately. Preserve the original deadline.

The G2 eight-view conditioning pilot was inconclusive, not proof that the
remaining benchmark was infeasible. Its shutdown decision was premature.
Diagnosis resumed on46836 with an eight-minute,24GB-capped diagnostic alongside
the unchanged native workers. The first target is G2's CUDA `index_add_`
aggregation: enable strict deterministic algorithms and a deterministic
cuBLAS workspace, then compare two executions of the same saved view/weights.
Reproducibility and invariance across relabelings must be tested separately;
neither a same-view check nor an eight-view pilot is a full BREC score.
