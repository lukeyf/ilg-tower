# Four-relabeling BREC run

This records the user's revised experimental scope on 9 September 2026.
It supersedes the sample count, seed count and redundant root-level runs in
the original [execution plan](EXPERIMENT_EXECUTION_PLAN.md). The frozen neural
implementation, dataset and reliability decision are unchanged.

## Scope and training

- Seed: 100 only; no across-seed standard deviation.
- Four relabelings per main side and per same-graph reliability side.
- Eight graphs per logical batch: four paired comparisons, one Adam update
  per epoch, at most 20 epochs with the existing early stopping rule.
- Width 16, five layers, FP64, sin(5x), LayerNorm and optimizer settings remain
  as specified in the original plan.
- Start fresh plans and weights. Do not reuse 32-relabeling checkpoints or
  results as four-relabeling measurements.

| Measured group | Pairs per backbone | Three-backbone cells |
| --- | ---: | ---: |
| Native r=0 baseline | 400 | 1,200 |
| Assigned r=1 | 89 | 267 |
| Assigned r=2 | 1 | 3 |
| Assigned r=3 | 39 | 117 |
| Total new measurements | | 1,587 |

## Reusing the root control

Define a **depth-routed backbone + ILG** evaluation in advance of observing
outcomes. For the 270 pairs whose certified minimum depth is zero, use their
own new native baseline measurements. For the 129 pairs assigned positive
depth, use their own general root-and-top adapter measurements. Thus there is
no separate 810-cell assigned-r=0 training queue.

This is a declared routing rule, not an equivalence between the two heads.
The native backbone has a learned 16-output head. The general adapter has a
shared eight-output head on each branch; its unchanged r=0 implementation
would duplicate an eight-vector. Do not describe reused native results as
measurements of that general r=0 configuration.

Report the routed comparison on the common 399 eligible pairs. If displaying
a conservative score out of 400, explicitly leave pair 354 unmeasured for the
routed evaluation; its native baseline is still measured. Do not select the
better baseline/augmented outcome per pair. Preserve positive-depth losses
as well as recoveries. The route is fixed by the certificate schedule, not
by the observed neural outcome.

## Reliability and interpretation

Every credited result must pass its own same-checkpoint reliability control,
including each reused root measurement. Preserve cohort provenance, main and
control statistics, failures, and covariance diagnostics.

Four samples give a covariance rank of at most three, even with 16 output
coordinates. The existing pseudoinverse statistic remains executable, but
retaining threshold 72.34 does not establish calibration for this sample
count. Label these **reduced-relabeling exploratory BREC results**, not
canonical 32-relabeling BREC scores. The sampled controls do not guarantee
zero false positives. Do not introduce covariance noise, a ridge-based score,
or a changed threshold to obtain separation credit.

## Execution and reporting

The three native baseline backbones may run in independent processes, with
separate output directories. Wait for all three to exit before starting the
positive-depth queue, which runs sequentially. The largest root graph has
198 vertices; baseline concurrency does not authorize concurrent large
line-graph jobs. Allocator caps apply per process, not across the GPU.

Report completion against 1,587 cells and ETA separately for the 1,200-cell
baseline and positive-depth groups. The 270 root assignments reuse measured
baseline results and have no additional queue. Keep old runs separate and
validate manifest coverage, original result bindings, and checkpoint hashes
when aggregating. No model implementation changes are required for this run.
