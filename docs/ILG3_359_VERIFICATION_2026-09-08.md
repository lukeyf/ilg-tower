# Verifying the depth-one 3-WL result with finite GNNs

The exact **359/400** result concerns stable 3-WL expressivity through one line
transformation. It is not a trained score for the current four-layer networks.
The current PPGN++ and G2N2 implementations have a stronger finite-layer
restriction: **at most 355/400 true separations with four layers**, irrespective
of width or learned weights. All 16 new GPU controls have completed. Neither
four nor five layers produced a robust learned distinction on the four selected
delayed-round pairs. The current setting therefore does not reproduce 359;
adding a fifth layer alone
did not resolve these controls.

## What the previous receipts establish

The [historical provenance audit](../publication/evidence/previous_ilg359_provenance_audit_v1.json)
checks all 400 retained deterministic receipts: 359 positives and 41
negatives, agreeing with the current exact-depth ledger. The locally retained
neural v3 summary is partial: 337 observed pairs comprise 315 deterministic
positives and 22 negatives. All 315 saved positive cluster margins were
independently recomputed and validated; 44 positive and 19 negative cases have
no retained v3 observation in this audited set. Missing neural outcomes are not
filled using the deterministic decisions.

That previous neural experiment used an **untrained** joint-message sine MLP,
width 32, five layers, seed-500-derived weights, CPU float64 sorted reductions
and a four-copy cluster-margin rule. It was not canonical BREC RPC. The current
trained PPGN++/G2N2 experiment uses ReLU, seed 100 and raw BREC RPC, so its
observations must be reported separately. This audit describes the locally
retained evidence; it makes no claim about other, unexamined runs.
It checks historical receipts and recomputes saved margins, without rerunning
the old refinement or neural model. Some historical source hashes differ from
the current old-repository checkout; those differences are retained in the audit.

## Exact result and finite-layer restriction

The pinned exact-depth ledger records 270 pairs first separated at the root,
89 first separated at line depth one, one at depth two, 39 at depth three and
one at depth six. The general root-plus-line adapter preserves the root branch,
so the stable depth-one target comprises 270 + 89 = 359 pairs. The other 41
pairs remain negative controls at line depth one for these 3-WL-bounded models.

Pairs **275, 280, 282 and 298** impose an additional restriction. On both the
root and its first line graph, their joint 2-FWL color histograms agree through
four refinement rounds and first differ at round five. In these implementations,
the pair and node states after layer `i` depend only on the corresponding
round-`i` colors. The invariant readouts therefore agree at four layers on both
adapter branches. LayerNorm and additional channels do not remove this
restriction. These four pairs are among the stable positives, giving
359 − 4 = **355** as an upper bound, not an achieved score.

The [independently regenerated exact-round receipt](../publication/evidence/brec_depth1_four_layer_obstructions_v1.json)
retains the complete histograms at rounds zero through five. Its content SHA-256 is
`18473b5a6313f7e02d4eae8d26271b4d0c733c8316fd4dbfb03d3822a0a282cf`.
See the [ceiling proof and regeneration command](DEPTH1_FOUR_LAYER_CEILING.md)
and [finite-round neural execution](FINITE_ROUND_NEURAL_EXECUTION.md).
An independent [CPU regeneration on the training server](../publication/evidence/autodl_depth1_verification_v1/server-exact-round-certificate.json)
matched every field except elapsed timings and the resulting content hash.
Five layers remove this particular obstruction; they do not guarantee
separation of these four pairs or attainment of all 359 stable positives.

## Declared GPU controls

The original full-depth-one queue contained 800 cells: 400 pairs, two backbones
and seed 100. It was stopped after three cells completed: pair 118 with both
backbones and pair 125 with PPGN++. This is a partial run, not a completed
400-pair result. Identity validation and float64 replay have completed for all
three cells:

| Pair | Backbone | Raw RPC | Float64 relative gap | Relative permutation variation |
|---:|---|---|---:|---:|
| 118 | PPGN++ | Pass | 5.03914e-7 | 1.95684e-16 |
| 118 | G2N2 | Pass | 1.65943e-4 | 3.34345e-16 |
| 125 | PPGN++ | Fail | 3.28733e-16 | 4.30905e-16 |

Both pair-118 passes survive float64 replay. Pair 125 has no robust gap in this
retained model; that observation alone does not prove architectural incapacity.

The replacement control block contains **16 cells**: pairs 298, 282, 275 and
280 × PPGN++/G2N2 × four/five layers. Every cell uses line depth one, the general
adapter, width 32, float32, LayerNorm, checkpointing, seed 100 and the canonical
schedule: 32 relabelings, at most 20 epochs and 32 graphs per optimizer step.
Layer count is the declared comparison. Training and evaluation receipts remain
separate for the two layer counts.

| Pair | Backbone | L4 raw RPC | L4 float64 gap | L5 raw RPC | L5 float64 gap |
|---:|---|---|---:|---|---:|
| 275 | PPGN++ | Fail | 1.95709e-16 | Fail | 9.24328e-17 |
| 275 | G2N2 | Fail | 1.81776e-16 | Fail | 2.86964e-16 |
| 280 | PPGN++ | Fail | 1.04196e-16 | Fail | 2.42098e-16 |
| 280 | G2N2 | Fail | 4.22099e-16 | Fail | 1.62333e-16 |
| 282 | PPGN++ | Fail | 1.06049e-16 | Fail | 1.55072e-16 |
| 282 | G2N2 | Fail | 2.11152e-16 | Fail | 2.84538e-16 |
| 298 | PPGN++ | Fail | 3.32683e-16 | Fail | 1.82113e-16 |
| 298 | G2N2 | Fail | 2.72744e-16 | Fail | 1.35646e-16 |

All 16 controls completed and failed raw RPC; every same-graph reliability
check passed. Their float64 gaps are at most 4.22099e-16, with relative
permutation variation at most 5.59913e-16. The four-layer results agree with
the exact obstruction. Five layers did not produce a learned witness in these
cells; this does not establish a five-layer impossibility.

These 16 completed controls and the three initial cells are the full scope
of this selected experiment, not a 400-pair benchmark. The earlier eleven-cell
pilot remains separate; see the [AutoDL validation report](AUTODL_VALIDATION_2026-09-08.md).
The two queue controllers record 1,139.22 seconds, approximately 19 minutes,
across these 19 training cells. This is measured cell time for the selected
small cases, excluding the later float64 audits; it is not a full-grid forecast.

## Saved-weight verification and interpretation

Identity validation and CPU float64 replay completed for **all 19 selected
models**, using their exact saved weights and four fresh relabelings per side.
Fifteen local audits used a 2 GB guard; the four pair-280 audits used an
explicit 8 GB guard on the server. The helper conservatively estimates about
3.37 GB for pair 280 at four layers and 4.04 GB at five; these are guard
estimates, not measured peaks. Every audit checked its training receipt,
indexed roots, source manifest and checkpoint hash before execution. None
performed retraining. Output files remain separate for the two layer counts.

Raw RPC, its independent same-graph reliability decision, relative cross-graph
gap and relative permutation variation are reported separately. Ridge
diagnostics do not replace raw RPC. The existing audit's `below_exact_minimum`
flag concerns **line depth**, so it does not identify these four finite-layer
obstructions: their exact minimum line depth is zero. Interpretation must join
the audit to the exact-round evidence and the actual saved layer count.

In particular, any raw RPC pass on one of these four pairs with four layers is
inconsistent with true separation in exact arithmetic. It must be reported as
a numerical false positive or an implementation/evidence inconsistency to
investigate, rather than as an expressivity gain. A small float64 gap supports
the numerical explanation; replay alone does not replace the exact argument.
A five-layer pass with a robust gap and small permutation variation is a
learned witness for that cell. Failure to obtain such a gap does not prove that
no five-layer parameter setting can distinguish the pair.

The [retained verification archive](../publication/evidence/autodl_depth1_verification_v1/README.md)
contains all 19 training receipts and audits, both queue controllers, the
joined summary and a file manifest. It preserves the two original run-directory
layouts. Checkpoints remain outside Git under the corresponding local/server
`results/autodl` directories, bound by hashes in the retained receipts. No
unobserved cell is included in a learned-success count.

The machine-readable join preserves the original training and audit decisions
and adds the finite-layer interpretation, bound to the exact-round receipt.
Rebuild the join directly from the retained archive with:

```sh
PYTHONPATH=src python -m experiments.neural.join_depth1_verification \
  --results-root publication/evidence/autodl_depth1_verification_v1 \
  --output results/autodl/depth1-layer-controls-v1/joined-selected-audits-rebuilt.json
```

The output path must be new. The generator validates content hashes, roots,
saved configurations, checkpoint bindings and both exact carrier traces; it
does not rerun training, numerical inference or exact refinement.
