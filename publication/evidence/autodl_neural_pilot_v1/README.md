This archive retains eleven completed training cells and their eleven independent
saved-model numerical audits from the September 8, 2026 AutoDL pilot. It is a
partial, preselected, single-seed diagnostic pilot, not a result on all 400 BREC
pairs. No missing cell is assigned a pass or failure, and no mean across seeds
is available.

The models are PPGN++ and G2N2 with the shared root-and-top line adapter, width 32,
four layers, LayerNorm, sixteen output coordinates, float32 CUDA execution, and
seed 100. Each retained training cell uses the declared canonical schedule:
32 relabelings, at most 20 epochs with the declared early stopping rule, batch
size 32, learning rate 1e-4, and weight decay 1e-4. This matches the runner's
canonical schedule and RPC shape; it is not bitwise reproduction of the official
implementation. All eleven cells used dense execution. Resource experiments
with other backends are separate evidence.

| Pair | Depth | Retained models | Raw RPC outcome |
| --- | ---: | --- | --- |
| 000 | 0 | PPGN++, G2N2 | Both pass |
| 110 | 0 | PPGN++, G2N2 | Both fail |
| 110 | 1 | PPGN++, G2N2 | Both pass |
| 333 | 0 | PPGN++, G2N2 | Both fail |
| 333 | 1 | PPGN++, G2N2 | Both fail |
| 333 | 2 | PPGN++ | Fail |

The exact minimum line depths in the independently retained ledger are 0, 1,
and 3 for pairs 000, 110, and 333 respectively. The positive line-depth result
here is pair 110: both models fail raw RPC at depth 0 and pass at depth 1.
The partial pilot provides no neural result for pair 333 at depth 3, and no G2N2
result for that pair at depth 2. Its negative controls agree with the exact
minimum-depth ledger.

Every completed checkpoint was replayed without training in CPU float64 using
fresh independent permutation streams, four permutations per graph, and a new
dense input construction. The predeclared relative gap threshold is 1e-8 and
the relabeling tolerance is 1e-10. Pair 110 at depth 1 has relative mean gaps
0.0001263348078985088 (PPGN++) and 0.06590451822309017 (G2N2), with within-graph
variation below 3.25e-16. Every below-minimum control has a relative gap below
2.60e-16. No retained audit raises a numerical false-positive alarm. These audits
are numerical diagnostics, not formal proofs or additional BREC scores. The
uncalibrated ridge diagnostic remains separately labelled inside each training
receipt and is not substituted for raw RPC.

The directory contains:

- `training/`: eleven original training JSON receipts, copied byte for byte.
- `audits/`: eleven original float64 audit JSON receipts, copied byte for byte.
- `jobs.json` and `queue-stopped.json`: original scheduler snapshots. The queue
  was stopped when the user prioritized the all-400 depth-3 memory investigation;
  its current PPGN++ pair333/depth2 cell was allowed to finish. The scheduler
  snapshots therefore still label that last cell `running`; its completed
  training receipt and saved-model audit record the later outcome.
- `manifest.json`: checksums for every retained file and bindings between the
  training receipts, audit receipts, and checkpoint hashes.

All receipt JSON and source manifests are preserved unchanged. Each training
receipt binds its root orders and graph digests to the pinned BREC binary, and
binds the saved checkpoint by SHA-256. Each audit independently verifies those
identities, the exact minimum-depth ledger receipt, and the current model/factory
source hashes before loading the same weights. The manifest's file SHA-256 values
also bind the scheduler snapshots, which originally have no self-content digest.

Model weights are deliberately not duplicated in this compact archive. The
eleven `.pt` files remain alongside their original JSON records at repository
path `results/autodl/pilot-v2/canonical/`, and on the AutoDL worker at
`/root/autodl-tmp/ilg-validation-20260908/results/autodl/pilot-v2/canonical/`.
These directories are excluded from version control. Checkpoint filenames and
checksums are retained here, so replay requires retrieving the matching `.pt`
files and installing the pinned official BREC dataset. The archive alone is
sufficient to inspect receipt consistency; it does not contain weights or data
needed to repeat inference. No remote connection details or credentials are
required by the archive.

For example, from the repository root, replay one retained checkpoint with:

```sh
PYTHONPATH=src python -m experiments.neural.audit_trained_pair \
  publication/evidence/autodl_neural_pilot_v1/training/ppgnpp-general-r1-s100-p110.json \
  --checkpoint results/autodl/pilot-v2/canonical/ppgnpp-general-r1-s100-p110.pt \
  --output /tmp/ppgnpp-p110-r1-audit.json
```

Use the source versions recorded in the receipts. The audit rejects changed
model or factory sources. Retaining this evidence does not claim that the
other 397 pairs have been trained, that all depths fit the available memory,
or that a fixed trained network realizes the full theoretical model family.
