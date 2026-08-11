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
