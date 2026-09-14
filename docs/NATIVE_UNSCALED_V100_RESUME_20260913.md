# Unscaled native ILG: finish the feasible V100 cohort

**Final outcome, September 14:** all 37 V100 pairs completed and passed their
own controls, with no skips. Together with A800 pairs 345 and 352, the unscaled
native depth-three run is 39/39. See the
[final evidence and reproduction note](NATIVE_UNSCALED_R3_FINAL_20260914.md).

The original unscaled seed-100 run completed pairs 320–323 with valid main and
own controls, then rejected pair 324's conservative 32.14 GB estimate against
its 30 GB allocator budget. Its shell wrapper retried and unconditionally shut
down at 12:05 London on September 13, 2026. This was not an observed CUDA OOM.

The user authorized attempting every remaining feasible pair, skipping failures
and continuing. The new controller is `experiments.neural.resume_feasible_fourier`.
It schedules the full 37-pair V100 cohort; pairs 345 and 352 remain assigned to
the separate A800 run, and pair 354 is outside the depth-three cohort.

- Original results remain under `/root/autodl-tmp/r3-native-unscaled/all37`.
- New results use `/root/autodl-tmp/r3-native-unscaled-resume-20260913/remaining33`.
- Configuration and controller log are in the latter directory's parent.
- Status is `remaining33/supervision/status.json`, including completed, skipped,
  nonseparated, current pair, live graph progress, and an approximate ETA.

The frozen runner and model are unchanged: untrained, seed 100, FP64, sin(5x),
width 16, five layers, 32 main comparisons and 32 independently evaluated own
comparisons. The only evaluation-policy change is
`--allow-estimate-over-budget`. It bypasses the conservative model preflight;
the 30 **decimal GB** CUDA allocator cap and observed-peak check remain active.
Backend and CPU guards remain active as well. The override is part of the
saved binding, so original and continuation results retain separate bindings.

Each remaining pair runs in its own process. A failure releases GPU memory,
is recorded with its error, and does not prevent later pairs from running.
Actual OOM, resource-guard rejection, disk failure, own-control failure and
other execution errors remain distinguishable. Valid nonseparations count as
completed results. Failed reliability controls never count as separations.
Completed results are hash-checked and retained on resume; recorded failures
are not silently retried. There is no pair-count or elapsed-time cutoff.

Each attempt has a dedicated, disposable cache; only that attempt's
regenerable plans are deleted after its process ends. Logs, weights,
embeddings and cohort receipts remain. After every scheduled pair has an
outcome, both old and new result directories are copied to
`/root/autodl-tmp/r3-native-unscaled-resume-archives-20260913` with checksum
verification. Shutdown then requires matching machine/GPU identity and no
other GPU or neural worker. STOP interrupts the queue and prevents shutdown.

Six focused mocked tests cover prior-result preservation, failure continuation,
valid nonseparation, failed own controls, resuming failure receipts and STOP
handling. The initial ETA uses the four measured V100/A800 timing ratios and
the remaining A800 reference durations; it is an estimate, never a deadline.
