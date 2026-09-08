# Four-model integration validation

The final local validation for the category reporter, CoSp-PPGN++ and the
joint-message ILG^r-3-GNN integration passed **313 tests**, with **six CUDA
tests skipped**, in 8.31 seconds. Lint passed for every added or changed
implementation and test file. The test command was:

```sh
PYTHONPATH=src python -m pytest -q \
  tests/test_neural.py tests/test_neural_backbones.py \
  tests/test_matrix_backend.py tests/test_fourier_backend.py \
  tests/test_universal_adapter.py tests/test_line_adapter.py \
  tests/test_brec_rpc.py tests/test_train_brec.py \
  tests/test_benchmark_backbones.py tests/test_audit_trained_pair.py \
  tests/test_summarize_brec.py tests/test_report_brec_categories.py \
  tests/test_cosparsify.py tests/test_cosparsify_topology_audit.py \
  tests/test_joint_ilg3.py tests/test_joint_ilg3_runners.py
```

The six explicit skips are PPGN++, G²N², dense/orbital, Fourier, CoSp-PPGN++
and joint-message CUDA parity checks. The saved A800 SSH endpoint refused
the connection on September 8, so **the two new models have not been
validated on that GPU**. Existing retained A800 measurements concern the
earlier PPGN++/G²N² implementation and remain bound to their own sources.
No new BREC training or GPU cost measurement was launched in this revision.

The checks cover independent literal joint messages, sparse neighborhoods,
every parameter/input gradient, nested checkpointing, permutation invariance,
empty/disconnected graphs, graph/depth provenance, resource refusal before
learned allocation, synthetic training/cost integration, and strict float64
saved-weight replay. Independent Co-Sparsify review also compared all 209
graph-atlas inputs through order six against a separate NumPy contraction
and NetworkX topology decomposition. These are implementation checks, not
a formalization of every architecture-family expressivity claim.

The category report was regenerated from the eleven published pilot
receipts and the exact depth ledger. All learned headline cells remain
unmeasured/ineligible; no partial pilot has become a full category mean.
The code emits all twelve subcategories, four paper groups, exact depth
profiles, and adjacent-depth paired gains **and** losses.

The paper's main table now reserves fixed-depth rows for PPGN++, G²N²,
CoSp-PPGN++ and ILG^r-3-GNN, with stable exact reference rows kept separate.
The [study protocol](BREC_FOUR_MODEL_STUDY.md) describes the representative
set and the current 80-GB coverage limitation. The new variants use dense
storage and explicitly reject unsupported compressed executors.
