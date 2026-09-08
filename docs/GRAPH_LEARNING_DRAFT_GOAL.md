# Graph-learning draft delivery, 8 September 2026

The requested first-draft deliverable is a nine-page ICLR main text centered
on complete graph-encoder families and a universal iterated-line adapter,
with detailed theory, architecture and numerical protocols in the appendices.
Neural BREC scores and measured CUDA costs are explicitly unmeasured.

## Delivered scope

- General root-plus-final adapter with shared weights; connected final-plus-order
  adapter. The scalar handles disappearing paths and both Whitney exceptions.
  Pure final encoding has its separately proved, narrower domain.
- PPGN++ and G²N² paper-equation implementations, dense reference execution,
  exact weighted orbital execution and an optional real Fourier backend.
- Layer checkpointing, bounded custom first-order backward, cache checksums,
  source-bound training checkpoints, BREC training, cost and reporting commands.
- BREC exact profile 270,359,360,399,399,399,400 and the retained depth-six
  minimum certificate for pair354. No full billion-vertex carrier is refined.
- A nine-page main narrative with three TikZ figures, backbone/cost tables,
  clear encoder-family quantifiers and complete supplementary proof routes.
- Lean adapter and weighted-execution audits; a checked normalization decoder
  supports the separate finite-network simulation proof.

## Practical and formal boundaries

The preferred device budget is 40 decimal GB and the hard budget is 80 GB.
For difficult pair324 at depth three, Fourier width eight is an estimated
71.31 GB activation candidate with roughly 8.6 GB of CPU plans. No measured
CUDA fit or learned separation is asserted. Explicit line-depth preparation
still fails on part of the hard cohort under default limits; permutation-plan
construction and disk I/O remain practical costs.

The high-degree coordinate construction and all-graph endpoint criterion are
Lean-checked. Unrestricted assembly retains cited eventual growth and connected
Whitney reconstruction as explicit premises. The counting-logic/CFI lower
bound and the full normalization-network interpolation proof are paper proofs,
not unconditional Lean exports.

The exact certificate validators and focused neural/package checks pass.
The unrestricted repository test suite also includes older experiments with
missing private artifacts, stale native source receipts and strict process
memory assumptions. Their baseline failures are recorded explicitly in
[the release validation record](RELEASE_VALIDATION_2026-09-08.md).

## Reproduction

Use [the CUDA/BREC runbook](BREC_NEURAL_RUNBOOK.md),
[backbone audit](BACKBONE_IMPLEMENTATIONS.md),
[Fourier execution analysis](FOURIER_NEURAL_EXECUTION.md) and
[theorem audit](THEOREM_AUDIT_2026-09-08.md).
The manuscript repository is `../ilg-tower-iclr-paper`.

This revision starts from code commit7467cd4 and manuscript commit68b6aa1.
Unrelated preexisting native/delta experiments and exploratory Lean files
remain outside this release change; their working files are preserved.
