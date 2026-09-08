# First graph-learning draft: validation record

The release contains the graph-learning manuscript, universal adapters,
PPGN++/G²N² implementations, exact executors and reproducible BREC/CUDA
training, cost and reporting tools. Full learned benchmark scores and CUDA
measurements remain unmeasured. Local Python validation used Python3.12.4,
PyTorch2.12.1 on an Apple M2 CPU; four GPU parity tests were skipped.

## Passing release checks

A clean export of the selected Git index, without ignored local experiment
results, passed the following focused suite: **260 passed, four CUDA skips**.

```sh
python -m pytest -q tests/test_neural*.py tests/test_matrix_backend.py \
  tests/test_universal_adapter.py tests/test_line_adapter.py \
  tests/test_quotient_endpoint.py tests/test_train_brec.py \
  tests/test_brec_rpc.py tests/test_benchmark_backbones.py \
  tests/test_fourier_backend.py tests/test_summarize_brec.py \
  tests/test_publication_evidence.py
```

This includes independent dense equations, outputs and parameter gradients;
nonfree Fourier actions and asymmetric states; checkpointed backward;
root/line provenance; empty/disappearing/disconnected graphs; resource/cache
failure handling; real tiny optimization; raw/ridge statistics; result
integrity, missing-cell reporting and retained exact-certificate validation.
The depth-six certificate's live source checks pass from the clean export.

Additional passing checks:

- Ruff lint and formatting on the selected release tree.
- Source distribution and wheel builds; both distribution tests pass, including
  presence of publication data, experiment sources and the default BREC ledger.
- Clean wheel installation without Torch, dependency check and core CLI smoke.
- Full strict Lean build: 3109 jobs, followed by guarded
  `NeuralAdapterAudit.lean` and `LayerNormalizationAudit.lean` checks.
- Reduced pinned BREC training on both backbones using dense and Fourier
  execution. Fourier training and cost smoke use pair320 at depth1; these
  small CPU runs validate execution, not benchmark accuracy or GPU throughput.
- Actual-cell report validation checks both official graph digests and keeps
  the missing depth-zero cumulative observation pending.
- Manuscript compilation with the official ICLR2027 files: nine main-text
  pages, 59 pages including references and appendices, no unresolved
  references or overfull/underfull boxes after layout correction. All main
  pages and revised supplementary pages were visually inspected.

## Older full-suite failures are not concealed

The same clean export's unrestricted `python -m pytest -q` reported
**823 passed, 32 skipped, 38 failed and eight setup errors**. All failures
occurred in older exact-experiment tests; the focused neural release suite
above passes. The full-suite failure families were:

| Family | Observed reason |
|---|---|
| Three CFI reference-trace cases | An ignored pair333 positive-scan JSON is absent from a clean checkout. |
| PHC native profile cases | An archived audit rejects the tracked native wrapper's source digest. |
| Two right-root production-input cases | An older retained PHC result fails terminal source revalidation. |
| Second-round/theta process tests | Their 512MiB/1GiB parent-plus-child envelopes are exceeded in the combined process, which has imported Torch. |
| Two H26 witness cases | A historical temporary-directory proof-source file is unavailable. |

An independent export of starting commit
`7467cd42e745b70668075b8452c18d0f43b8d516` reproduced six representative
failures with the same messages: the native profile, pair333 reference trace,
both right-root production-input tests and both H26 tests. This establishes
that those failures predate the revision; it is not a claim that every
resource-sensitive case was independently reproduced at the baseline.

These exploratory tests and their guards were not weakened, hidden, or removed.
The full-suite CI job may therefore still report their existing failures.
Repairing their artifact distribution/source receipts is a separate task;
unrelated preexisting native/delta work remains uncommitted and preserved.
The new neural CI job exercises the relevant release suite explicitly.

## Remaining measurements

Run the CUDA smoke on the intended server before launching the full grid.
Memory estimates exclude CUDA context/fragmentation and are not measurements.
Fourier pair324 at width8 is an 80GB candidate, not an established fit. Its
large per-permutation plans may consume substantial CPU/disk resources.
Full 399-pair depth-three neural coverage is not established. See
[the runbook](BREC_NEURAL_RUNBOOK.md) and
[Fourier resource analysis](FOURIER_NEURAL_EXECUTION.md).
