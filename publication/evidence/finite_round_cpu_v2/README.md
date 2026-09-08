# Exact first-layer execution across BREC

Both sides of all 400 pinned BREC pairs compile at r=3. The receipts contain
**2,400 first-layer forward/backward checks**: all three models on all 800
graph sides, at width 32 in FP64 with LayerNorm and sine5. All returned states
and active parameter gradients are finite.

The models have five configured interaction layers; these censuses execute
**only the first layer**. They do not run later layers, the graph head,
contrastive training, an optimizer or a BREC decision. They establish neither
complete five-layer feasibility nor separation performance.

| File | Scope |
| --- | --- |
| `regular_sine5_brec.json` | 288 regular sides, using scalar analytic pattern counts |
| `irregular_sine5_brec.json.gz` | 512 irregular sides, using degree-conditioned counts |
| `validation.json` | 422 passing CPU tests; 3 CUDA checks skipped; source/test hashes |
| `manifest.json` | SHA-256 hashes of this directory's other files |

The compressed JSON retains full class weights and transition counts; it is
not a summary-only replacement. The largest first-round plan contains 4,949
classes and requires 1,159,288 bytes of runtime integer tensors. The largest
returned width-32 FP64 pair/node arrays total 1,274,368 bytes. These feature
arrays exclude intermediate activations, parameters and other workspace.

The largest compiler NumPy payload estimate is 35,813,016 bytes. The regular
and irregular runner process-lifetime RSS high-water marks through their
censuses are 344,211,456 and 723,435,520 bytes respectively. Those include Torch,
the dataset and accumulated result records; they exclude subsequent result
serialization and are not isolated compiler peaks or GPU estimates.

For PPGN++ and G²N², the sine5 profile explicitly replaces their ReLU modules.
The joint model uses its existing sine option. Parity tests compare the same
weights and actual activations in dense and compressed execution. No claim is
made that switching a trained ReLU model to sine preserves its predictions.

The focused tests additionally compare complete multi-layer small-graph
encoders and all parameter gradients. They validate the bounded regular
two-round compiler, which streams all target queries without a top pair-color
matrix. That compiler still requires N² target queries and refuses oversized
requests. It does not solve efficient complete later-round preparation.

The retained source hashes identify the implemented working-tree content;
`parent_commit` is its base. The two censuses ran concurrently on this CPU
host, so timing fields are diagnostic observations rather than isolated
performance benchmarks. The BREC loader verifies its pinned artifact hash.

Reproduce the tests using the command in `validation.json`, then run:

```sh
PYTHONPATH=src python -m experiments.neural.probe_finite_round_cpu \
  --all-regular --sine-backbones --output results/finite_round_cpu/regular_sine5_brec.json

PYTHONPATH=src python -m experiments.neural.probe_irregular_prefix_cpu \
  --all-irregular --output results/finite_round_cpu/irregular_sine5_brec.json.gz
```

No rental machine was started. The [execution report](../../../docs/FINITE_ROUND_CPU_EXECUTION.md)
connects the implementation, derivations and remaining limits.
