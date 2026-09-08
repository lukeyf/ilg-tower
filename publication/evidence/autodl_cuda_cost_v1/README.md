These are measured two-graph adapter training-step costs on one NVIDIA A800
80GB PCIe, not learned BREC scores or a full benchmark run. Values retain the
original content hashes, configuration, source manifest, and CUDA allocator peaks.

Pair333 uses width32, four layers, one warmup and two measured repetitions.
It compares dense and orbital execution of each backbone with matched weights.
The process used the server default CPU thread count; its timings must not be
silently pooled with the single-threaded large-pair probes.

Pair324 uses the Fourier backend, four layers, zero warmups and one measured
repetition per configuration. The step includes forward, backward, Adam-state
initialization and an optimizer update. The large-pair job receipts contain
5-second samples of total device use; these are sampled lower bounds on the
true device peak, whereas CUDA allocated/reserved peaks are allocator counters.

These peak values are observations for two canonical graphs, one initialization
and one training step. They do not guarantee peaks for every relabeling, seed,
later trained weight state, or other BREC pair. Preprocessing is reported
separately and is not a 128-relabeling-cohort preparation measurement.

Original files and logs remain in results/autodl on the local workspace and in
/root/autodl-tmp/ilg-validation-20260908/results/autodl on the authorized server.
See docs/AUTODL_VALIDATION_2026-09-08.md for commands and interpretation.
