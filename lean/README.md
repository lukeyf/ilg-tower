# Lean formalization

Lean 4 proofs for *3-WL in Depth: Universal Graph Identification via Iterated
Line Graph Transformation*. Import `ILGTower` for the paper results.

```sh
cd lean
lake exe cache get
lake build --wfail
```

The toolchain is Lean `v4.32.0`; `lake-manifest.json` pins mathlib and its
dependencies. The default build includes theorem-level axiom checks. For
independent proof replay, run `bash scripts/leanchecker-sequential.sh`.

## Contents

- `ILGTower/Graph`, `Algebra`, `WL`, `Combinatorics`: graph constructions,
  coherent matrix operations, and refinement proofs.
- `ILGTower/Theorem`: high-degree identification, endpoint sufficiency,
  graph-component assembly, strict hierarchy, and hard prefixes.
- `ILGTower/Logic`: finite-variable counting logic, tagged copies, and the
  concrete line-history interpretation.
- `ILGTower/Complexity`: degree growth, direct enumeration counts, and
  worst-case size at the first separating depth.
- `ILGTower/Neural`: adapter-family guarantees and exact weighted execution.
- `ILGTower/Paper.lean`: paper-facing imports.
- `ILGProof`: the published one-step ILG–WL proof foundation.

[Theorem map](TOWER_THEOREM_INDEX.md) lists the exact declarations and scope.
[Provenance](VENDORED_PROVENANCE.md) identifies the reused source revisions.

## Verification scope

High-degree identification, all-graph endpoint sufficiency, and both root/top
and connected order/top adapters are proved without external graph-theoretic
premises. The
model theorem assumes that the encoder family is 3-WL-equivalent; it does not
claim that every parameter choice separates every eligible pair.

Unrestricted identification takes Hartke–Higgins growth and Whitney
reconstruction as explicit published inputs. Hard prefixes and strictness
are proved from the published general interpretation theorem, the 3-WL/counting
correspondence, and root CFI hardness. Line-history coding, finite tagged-copy
preservation, empty-domain cases, and the deduction of line-depth hardness
are proved internally. Strictness on regular graphs needs Whitney but no
external growth premise.

The cost proofs cover exact degree and order recurrences, degree moments,
direct tuple/replacement counts, the counting-variable upper bound, and the
worst-case literal size at first separation. These are mathematical counts,
not wall-clock or GPU memory guarantees.

Training, full neural interpolation, Fourier execution, Python/CUDA, and
floating-point correctness are outside this verification scope. Coherent-term
realization is noncomputable and supplies no algorithmic term-size bound.
No custom axioms or proof placeholders are used. The theorem map distinguishes
checked deductions from their explicit published inputs.
