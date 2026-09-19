# Untrained BREC controls and lower line depths

`experiments/neural/run_untrained_lower.py` evaluates initialized models without
constructing an optimizer. It is separate from the frozen trained and r3 runners.

| Model | Full control | Additional depth 1 | Additional depth 2 | Cells per seed |
|---|---|---|---|---:|
| Native ILG | All 400 pairs at depth 1 | Included in control | DR pair 380 | 401 |
| PPGN++ | All 400 pairs at depth 0 | 89 oracle-assigned pairs | DR pair 380 | 490 |
| G²N² | All 400 pairs at depth 0 | 89 oracle-assigned pairs | DR pair 380 | 490 |

The ten fixed seeds are 100, 200, …, 1000: 13,810 cells in 80 model/depth/seed
jobs. The depth-1 external cohort is SRG 110–159, four-vertex 360–379 and DR
381–399, verified against the pinned exact-depth ledger. Negative model outcomes
never expand or shrink this assignment. Cumulative scores must use observed
passes with their own controls; no oracle-only successes are imputed.

All models use width 16, five layers, 16 output coordinates, FP64 and sin(5x),
with the existing r3 encoder construction. Native ILG has no hidden
normalization and applies parameter-free output LayerNorm (epsilon 1e-5).
PPGN++ and G²N² retain hidden LayerNorm and have no output normalization.
Native initialization uses the fixed carrier-order reference 1024 from the
initial depth-three profile; it leaves parameters unchanged when the carrier
has at most 1024 vertices. The final reported depth-three native cohort instead
uses unscaled initialization, as documented in
[the final result note](NATIVE_UNSCALED_R3_FINAL_20260914.md).
External initialization remains unscaled at every depth.

The line adaptor extracts only the depth-selected carrier. Native ILG uses the
existing sine-factorized dense executor and ordinary sums; external models call
their existing dense forward methods directly. Native inference groups at most
two same-order graphs; external inference uses one graph at a time. All stored
graphs still receive independent forwards. This preserves the real model
equations and is not a claim of bitwise agreement with Fourier execution. The
full source manifest, runtime versions, numerical flags, device, thread count
and memory limits are bound into every result. In particular, V100/PyTorch 2.5
and A800/PyTorch 2.12 results are distinguishable in the records.

Each cell evaluates all 64 stored main views and the corresponding 64 stored
own-control views, in their official order. The entire official data artifact is
SHA256-checked before loading. Raw RPC scores retain the existing GPU
`meanᵀ pinv(covariance) mean` formula and threshold 72.34, including the zero
covariance behavior. Separation also requires the main and control scores not
to be close under the existing tolerances. A result passes only with its own
control below threshold. Finite nonseparations are saved and reused; an own
control failure pauses after saving the evidence.

Only the current cell's int8 carrier matrices remain in host memory. No
embedding is shared between relabelings and no carrier disk cache is created.
Progress writes are throttled to one second to keep small-graph inference from
being dominated by filesystem synchronization.

Example (one grouped seed job):

```bash
PYTHONPATH=src:. python -m experiments.neural.run_untrained_lower \
  --model ppgnpp --depth 1 --seed 100 \
  --data /root/autodl-tmp/brec-canonical/data/brec_v3.npy \
  --out /root/autodl-tmp/untrained-lower/ppgnpp/r1/seed100 \
  --micro-batch 2 --hard-device-gb 30 --cpu-plan-gb 8
```

Omitting `--pairs` selects the full predefined job. A subset selects a shard;
pair-index initialization consumes the preceding models exactly as in the
canonical harness, so a shard and a full run initialize a pair identically.
Each output directory is locked while active. Completed cells contain
`result.json`, `weights.pt`, `embeddings.npz` and `cohorts.json`, with all artifact
hashes verified before resume. A matching completed negative is also skipped.
An interrupted unfinished cell repeats only that cell's evaluation. The output
schema is compatible with `supervise_fourier.checked_result(require_pass=False)`.

Validation: 15 CPU tests exercise all 128 independent forwards, canonical
encoder parity, absence of optimizer/gradient work, carrier depth and own cohort
indices, fixed assignments, seed/shard identity, negative-result resume and
rejection of changed bindings or damaged artifacts. GPU performance and memory
must be recorded by the deployment pilot.
