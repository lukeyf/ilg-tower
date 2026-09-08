# Finite-round CPU execution evidence

This receipt covers the CPU implementation described in
[the execution report](../../../docs/FINITE_ROUND_CPU_EXECUTION.md). It contains
no CUDA measurement, complete large-carrier training run, or BREC score.

- `regular_prefix_brec.json`: both sides of all 400 pinned BREC pairs; 288
  regular sides compiled analytically and 512 irregular sides explicitly
  outside this compiler. Each compiled side has first-layer forward/backward
  checks for PPGN++, G²N² and native joint sine5 at width 32 in FP64.
- `validation.json`: the focused CPU validation result, source/test hashes,
  commands and census summary. **292 passed; 3 CUDA checks skipped** because
  this host has no CUDA device.
- `manifest.json`: SHA-256 hashes of this receipt's other files.

The models in the census have five configured interaction layers, but only
their first layer is executed. The separate small-graph tests compare entire
multi-layer outputs and parameter gradients with the dense implementations.
Neither scope establishes full fixed-r3 feasibility.

The largest analytic carrier has 1,562,085 vertices. Its first-round runtime
plan requires at most 1,928 bytes across this census; the largest compiler
NumPy payload estimate is 14,809,104 bytes. These quantities exclude learned
activations and runtime overhead. The measured process-lifetime RSS high-water
mark rises from 271,024,128 bytes before the census to 347,930,624 bytes through
the census; it includes Torch, the dataset and accumulated result records.
It is not an isolated tensor-allocation peak or a GPU estimate.

On this particular CPU host, the sum of compiler timings is 16.34 seconds;
the sum of the 864 first-layer forward/backward timings is 1.06 seconds.
These measurements exclude imports, dataset loading, model construction and
other runner overhead, and are not projections for later layers or training.

Source files are hashed before preparation and checked again before the
receipt is written. The source hashes identify the implemented working-tree
content; `parent_commit` in the validation receipt identifies its base, not a
claim that the parent commit already contains these additions.

Reproduce the CPU checks with the commands in `validation.json`, then run:

```sh
PYTHONPATH=src python -m experiments.neural.probe_finite_round_cpu \
  --all-regular --output results/finite_round_cpu/regular_prefix_brec.json
```

The pinned BREC artifact must already be present at the location used by the
existing BREC loader. Its SHA-256 is verified before loading. No machine is
rented or started by these checks.
