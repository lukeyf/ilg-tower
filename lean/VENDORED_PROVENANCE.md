# Vendored proof provenance

`ILGProof/`, `ILGProof.lean`, `ILGProofAudit.lean`, `THEOREM_INDEX.md`, and
the sequential LeanChecker script were copied without mathematical changes
from:

- repository: `lukeyf/ilg-wl` (private);
- commit: `6438a67` (`Prepare submission artifact and synchronize verification`);
- source directory: `verification/`;
- copied on: 2026-08-10.

The source is vendored because a private Git dependency would require a
GitHub credential in every checkout and CI job.  Keeping the checked sources
here makes the new repository self-contained.  The toolchain and dependency
pins remain exactly those used by the source development: Lean `v4.32.0` and
mathlib commit `81a5d257c8e410db227a6665ed08f64fea08e997`.

New tower-specific modules live under `ILGTower/` and import the vendored
proof as a library.  In particular, the checked one-step backward-transfer
theorem is reused rather than restated or copied into a second proof.

## Companion completion modules added 2026-09-05

The following files were copied verbatim from `ilg-wl/verification` at commit
`da9411000217794142058583d9d4c67179971faf`. They supply the finalized
connected completion and component reassembly used by the all-graph
one-step theorem. Existing vendored sources were not replaced.

| Path under `ILGProof/` | SHA-256 |
| --- | --- |
| `BackwardTransfer/ConnectedCompletion.lean` | `7242f81fa2d822158ff96bd4e43dfe519d5c1da66f11d77038969b90d427366c` |
| `PairRefinement/ComponentwiseCongruence.lean` | `ab069af04edc0667ef8b358518d10b6461577f9b6171f65c915f60786f55d5d6` |
| `PairRefinement/ComponentwiseReassembly.lean` | `eaa2d9defb0af5ac54a23613f6f50cc501ce06d80e3f1dff6debaaefa1f4513a` |
