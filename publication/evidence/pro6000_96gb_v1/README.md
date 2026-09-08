# RTX PRO 6000 96 GB probe receipts — paused

The user paused the run on 2026-09-08. All probe queues were stopped, the final
archive was copied back and its SHA-256 verified, and AutoDL's
`/usr/bin/shutdown` returned successfully. A subsequent SSH connection was
refused. No billing-dashboard state was inspected.

- `initial/` contains the early warmed cost study, subsequent cost probes,
  environment, GPU samples, test logs and superseded queue records.
- `current/` contains the FP64-loss cost/training probes, queue plans, completed
  receipts and explicit user-pause record. Queue status `monitor_error` on the
  last r2 control records the requested termination, not a model failure.
- `exploratory/` contains an independent CPU FP64 initialization diagnostic,
  not a trained result. To rerun its unchanged script, place it at its original
  `results/pro96-local/ppgn_forward_depth_diagnostic.py` path in the repository.
- `source_verification.json` resolves the retained source manifests to commits.
  The initial warmed study used a replay-only working snapshot: apply
  `baseline-replay-only.patch` to commit `52a07aa` to recover its two changed
  runner files. All other manifested files match that commit.
- `manifest.json` binds the retained files and seven trained checkpoint hashes.
  Checkpoints remain in the local `results/pro96-final/` backup, rather than git.

Final downloaded archive SHA-256:
`1a5f646159b4f51edcd81879e5d3710530e27600d6304dd7cfe3f60028210864`.
The complete local backup is `results/pro96-final/`; it excludes reproducible
large graph-plan caches. Its original compressed archive is also retained at
`results/pro96-final/pro96-final-results.tar.gz`.

Before resuming

1. Read `docs/PRO6000_PROBING_2026-09-08.md`. Fixed r=3 on all 400 pairs remains
   infeasible with the current complete pair-state representation. The seven
   completed pair-333 training controls produced no learned separation.
2. The r2 PPGN++ control was interrupted; the r2 G²N²/joint controls, the larger
   joint tile on pair 343, and the conventional width-8 capacity probe on pair
   345 were never completed. Their original arguments are retained in
   `current/plan-v4.json`, `plan-v5.json` and `plan-v6.json`.
3. Use fresh result/log destinations when resuming. Do not rerun completed cells
   simply to reconstruct queue order, and do not count interrupted/scheduled
   cells as memory fits, failures to separate, or BREC results.
4. Width 5 was a boundary measurement, not a proposed experimental width.
   Resolve the training signal and graph-plan representation/cache limitations
   before renting a machine for a long benchmark sweep.
