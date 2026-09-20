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
  graph-component assembly, and hierarchy implications.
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

Unrestricted identification still takes Hartke–Higgins growth and Whitney
reconstruction as explicit hypotheses. Strict hierarchy additionally needs
finite-depth hard pairs; the counting-logic pullback and CFI construction are
not formalized. On the connected regular domain, growth is proved internally,
so only Whitney and the hard-pair witnesses remain external.

The formalization does not cover the full neural interpolation argument,
Python or CUDA implementation, floating-point arithmetic, or the complexity
comparisons. Coherent-term realization is noncomputable and supplies no
algorithmic term-size bound. No custom axioms or proof placeholders are used.
