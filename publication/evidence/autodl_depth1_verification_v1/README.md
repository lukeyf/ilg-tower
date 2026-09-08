# Depth-one neural verification on AutoDL, 8 September 2026

These are 19 selected training cells and 19 saved-weight numerical audits, not a
400-pair neural benchmark score. The full four-layer queue was stopped after
three completed cells when an exact finite-layer obstruction was established.
The replacement block completed all 16 prescribed controls: pairs 275, 280, 282
and 298, both PPGN++ and G2N2, four and five layers.

Both pair-118 selected runs pass raw BREC RPC and retain a stable float64 gap.
Pair 125 and all 16 layer controls fail raw RPC; their float64 gaps are at
rounding scale. Four layers have a proven true-separation ceiling of at most
355/400 at line depth one. Five layers remove that specific obstruction but
have not learned a distinction in these controls.

CUDA training used the frozen source commit
`539eba60c9025a181974edbca7f94d09e4a13ca7` on the same A800 80 GB instance as
the earlier pilots. Each cell used width 32, line depth one, general root-plus-top
adapter, seed 100, float32, and the canonical 32-relabeling, at-most-20-epoch
BREC schedule. No model, runner or numerical-auditor source was changed during
these controls. The receipts retain configurations, source manifests, dataset
identities, runtime versions and checkpoint SHA-256 values.

Fifteen audits ran locally on CPU float64 with a 2 GB conservative memory
guard. The four pair-280 audits ran on the server CPU in float64 with an 8 GB
guard. All used the same saved weights and four fresh relabelings per side.
Raw RPC and the float64 diagnostic are separate observations; ridge statistics
do not replace the raw BREC decision.

The two original result-directory layouts are preserved, so the joined summary
can be regenerated from this archive without training or loading checkpoints:

```sh
PYTHONPATH=src python -m experiments.neural.join_depth1_verification \
  --results-root publication/evidence/autodl_depth1_verification_v1 \
  --output /tmp/ilg-depth1-verification-join.json
```

Choose an output path that does not already exist. The original checkpoints
remain in the matching `results/autodl` directories on the local workstation
and the server; binary weights are not committed. Their hashes are bound by the
training and audit receipts. The controller copies preserve the original
machine-specific commands and bounded scheduling; commands in `jobs.json` also
record each actual invocation.

The server's independently regenerated exact-round receipt is included. It
matches the primary exact-round receipt in every field except elapsed times
and the resulting content hash. The primary receipt and proof are outside
this directory at `../brec_depth1_four_layer_obstructions_v1.json` and
`../../../docs/DEPTH1_FOUR_LAYER_CEILING.md`. The older paper's receipt-only audit
is `../previous_ilg359_provenance_audit_v1.json`; it is not an old-model rerun.

See `../../../docs/ILG3_359_VERIFICATION_2026-09-08.md` for the complete result
and protocol comparison. The GPU was idle after all controls and audits ended.
