# Executor formulation evidence

This archive contains a small CPU algebra audit supporting
[`SPACE_EFFICIENT_EXECUTOR_DESIGN.md`](../../../docs/SPACE_EFFICIENT_EXECUTOR_DESIGN.md).
It is not a production executor, BREC result, GPU-memory measurement or
complete training test.

- `audit_sine_identity.py` compares the literal native single-hidden-layer
  sine message, existing affine factorization and the new two-matrix-product
  identity with identical parameters.
- `sine_identity_cpu.json` retains 24 cases, output discrepancies, all-input
  and parameter-gradient discrepancies, and the Torch version.
- `audit_line_prefix.py` and `line_prefix_cpu.json` independently enumerate
  small graph patterns to check the regular-line first-round formulas and
  their lift to four-edge patterns in an earlier carrier. The receipt includes
  per-graph results and source/content hashes.
- `verification_plan.json` defines the remaining CPU and eventual GPU gates.
- `manifest.json` records SHA-256 hashes of the archive's other files.

Run from the repository root with its neural dependencies installed:

```sh
PYTHONPATH=src python publication/evidence/executor_formulation_v1/audit_sine_identity.py
```

Cases use orders 1/3/7 paired with state widths 4/8/32, message widths 3/5/16
and object widths 1/3/2, crossed with FP32/FP64, frequencies 1/5 and residual
off/on. Deliberately asymmetric relation codes and pair states stress route
orientation; these tensor inputs include cases beyond simple undirected
graphs. Both implementations are compared against a literal message MLP,
including its once-per-replacement second-affine bias.

Assertions use absolute and relative tolerances 1e-9 for FP64 and 5e-4 for
FP32; actual errors are retained, including bitwise-equality flags. No result
is interpreted as bitwise equivalence or as reproduction of globally sorted
historical floating-point sums. The code runs on CPU and starts no rentals.
