# Sine transfer: a candidate signal, not a BREC result

The previous SIN setup is a useful lead. In a controlled initialization test on
BREC pair 333 at r=3, replacing ReLU with sin(5x) creates a large graph-output
difference while keeping the weights fixed. The stronger activation also
amplifies numerical sensitivity. These CPU FP64 diagnostics are untrained,
one-seed observations; they do not establish recovered BREC performance.

## What the previous setup actually uses

The previous `ilg-wl` sine module computes `sin(frequency*x)`. Its BREC profile
sets frequency 5, width 32 and five interaction layers, with sine inside every
MLP, no hidden LayerNorm, sum aggregation, no residual updates, and nonlinear
readouts of initialization and every layer. The final 16-dimensional embedding
uses affine-free LayerNorm with epsilon 1e-5.

The paper-facing untrained runner uses FP64 and value-sorted sums, including
replacement and graph-readout reductions. The optional pair-trained profile is
a separate protocol: exact-color-quotient execution, FP64, zero weight decay
and no scheduler. They must not be merged into one claimed historical run.
The existing working-tree CUDA support retains FP64; it is not evidence that
the earlier cancelled 359/400 reproduction completed.

Sources are `ilg-wl/ilg_wl/models/layers.py`, `classifiers.py`, and
`experiments/neural_expressivity/{brec_profiles,run_untrained_ilg3_brec}.py`.
The retained receipts hash the source files used. No previous-paper run was
restarted and no production backbone was changed by these diagnostics.

## Controlled modified-PPGN++ comparison

Each width uses the same parameter tensors, four layers and the current hidden
LayerNorm setting. Only the 25 ReLU modules are replaced; sine variants are
modified backbones, not the unchanged published PPGN++ baseline. The general
adapter has total output dimension 16. The relative gap divides the graph
output difference by the larger output norm.

| Activation | Width 4 initial gap | Width 32 initial gap |
| --- | ---: | ---: |
| ReLU | 0 | 1.8e-16 |
| sin(x) | 3.9e-11 | 5.2e-10 |
| sin(5x) | 0.675 | 0.844 |

For sine 5, four fresh permutations per graph give maximum relative within-graph
variation of **3.5e-6** at width 4 and **3.0e-5** at width 32. Both exceed the
predeclared 1e-10 FP64 stability tolerance. The cross-graph gap is substantially
larger than the measured relabeling variation, making this a useful candidate
signal, but neither a formal distinction certificate nor a trained/raw-RPC pass.
Below-depth-three sine controls were not run.

A separate approximate-state diagnostic helps motivate this test. At 1e-10
quantization resolution, one width-32 ReLU initialization retains 84 bins for
84 coarsening classes at layer 1 and 1,694 for 1,694 at layer 2, but only 2,393
bins for 5,151 classes at layer 3 and 2,367 for 6,744 at layer 4. Later MLPs use
few ReLU activation patterns. These are numerical near-collisions, not exact
state-equality proofs or a refutation of the architecture family's expressivity.
The retained coarsening certificate establishes separation by round four,
not necessarily the first exact WL separating round.

## Native joint encoder

The tower's `JointILG3Encoder` already supports sine throughout its MLPs through
`activation_name="sine", activation_frequency=5.0`; the current BREC training
configuration does not yet expose these options. With width 32, five layers,
no hidden LayerNorm and all-layer readout, the initial full-adapter gap is
**0.908**; applying affine-free output LayerNorm gives **0.915**.

This native check reached its 180-second CPU guard during the final requested
fresh-permutation forward. Five forwards completed, but the combined permutation
audit was not completed. Its `initial_metrics` contain one sample per graph:
the zero within-graph variation and `permutation_stable` flag in that block are
vacuous and must not be cited as a successful invariance audit. The receipt's
terminal status is failed/time-limited, with `permutation_audit: null`.

The native candidate changes activation, hidden normalization and neural depth
relative to the earlier trained joint pilot, so it is not an activation-only
ablation. It also retains eight output coordinates per carrier under the
16-dimensional general adapter; matching the old sixteen per carrier would
require total output dimension 32. Relation/object feature widths and readout
biases differ from the historical implementation. This is a transfer experiment,
not a literal reproduction of that model.

## Next controlled experiment

First finish native-joint relabeling checks and r=2 negative controls under
sine 5. Compare ReLU and sine 5 with otherwise matched architecture settings,
then isolate hidden normalization and frequency. Stabilize the reductions and
compare FP64 with FP32 before a trained BREC comparison. The old stable policy
sorts the entire replacement multiset per channel; sorting separately inside
replacement chunks is not equivalent to that policy.

This is a more targeted next step than increasing width alone. It does not
resolve the full-state storage bound or certify that full FP64 execution fits
the hard cases on a 96 GB card. Both width-eight FP32 capacity attempts in the
[resumed GPU probes](PRO6000_RESUMED_PROBES_2026-09-08.md) failed, and the rented
instance was shut down after those results were backed up. All sine diagnostics
ran locally on CPU.

The [retained diagnostic archive](../publication/evidence/sine_transfer_v1/)
contains unchanged scripts, receipts, failed guards and content hashes. Restore
the scripts to their recorded `results/pro96-local/` paths to rerun them;
choose fresh output locations rather than overwriting retained evidence.
