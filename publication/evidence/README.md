# Retained experiment evidence

Publication-facing numerical claims must point to a content-addressed JSON
record in this directory.  The external BREC array and generated model
checkpoints are not vendored; records retain its pinned SHA-256 together with
the configuration and source manifest used by the runner.

Each report is regenerated from a clean checkout before release.  The
repository does not treat unretained development timings as evidence.

## Completed manuscript experiments

- [completed_r3_backbones_20260914/](completed_r3_backbones_20260914/README.md):
  PPGN++ 39/39 and G²N² 24/39 at depth three, seed 100, with every main/control
  embedding retained. Its lower-depth summary records 13,810 completed cells
  across 80 model/depth/seed groups; it is a summary, not the complete raw
  lower-depth archive.
- [native_ilg_unscaled_r3_20260914/results.json](native_ilg_unscaled_r3_20260914/results.json):
  the complete unscaled native ILG rerun, 39/39 at depth three, seed 100;
  configuration and reproduction instructions are in the
  [final native result note](../../docs/NATIVE_UNSCALED_R3_FINAL_20260914.md).
- [feng22_incomparability_v1.json](feng22_incomparability_v1.json): the opposing
  ILG/Feng witnesses, exact lower-parameter checks and clique-count certificate.
- [sts_local_cost_v1.json](sts_local_cost_v1.json) and
  [adverse_local_cost_v1.json](adverse_local_cost_v1.json): local timings and
  memory for the three exact refinements, including cases favoring ILG and
  cases favoring the root methods. See the
  [cost experiment protocol](../../experiments/complexity_tradeoff/README.md).

The [readiness record](../../docs/EXPERIMENT_EVIDENCE_READINESS_20260919.md)
distinguishes Git evidence, locally retained artifacts and optional
lower-depth checkpoint retrieval. Reproduction uses the pinned runners,
configurations and seed streams. It also records the scope of the independent
CPU check of depth-three embeddings.

## Earlier probes and exact certificates

- `finite_round_cpu_v2/`: first-layer structural and sine5 forward/backward
  checks for all three models on all 800 BREC sides, plus complete CPU
  validation of the bounded two-round compiler. Width 32, FP64, LayerNorm;
  2,400 first-layer checks. This is not a five-layer training or GPU-fit result.
- `regular_second_query_v1/`: a combinatorial second-round query checked
  against 21,361 literal target queries on all 27 regular NetworkX atlas
  graphs through seven vertices. No replacement-carrier enumeration is used
  inside the query. Global class counting and large-carrier feasibility remain
  outside this receipt.
- `finite_round_cpu_v1/`: exact finite-round CPU execution, dense output and
  gradient parity tests, and an analytic first-layer census over all 800 BREC
  graph sides. Compiles the 288 regular sides; the 512 irregular sides are
  explicitly outside this prefix compiler. Width-32 first-layer checks do not
  establish full-model GPU fit, training reliability or a BREC score.
- `executor_formulation_v1/`: CPU algebra and combinatorial checks for the
  proposed exact executor. Includes the 24-case sine message/gradient audit,
  regular-line first-round and graphlet-lift checks, and future verification
  gates. No production executor, GPU fit or BREC score is claimed.
- `sine_transfer_v1/`: local, untrained FP64 diagnostics motivated by the
  previous sine-5 setup. Includes modified-PPGN++ activation comparisons,
  numerical near-collision analysis and a native-joint forward check with an
  incomplete permutation audit. These are candidate signals, not BREC scores.
- `pro6000_96gb_resume_v1/`: completed follow-up on a replacement instance:
  two width-eight OOMs, one larger joint-tile timeout and three successful
  negative controls. Includes the separate backup and shutdown receipt.
- `pro6000_96gb_v1/`: the first RTX PRO 6000 run, paused and shut down on
  8 September 2026. Contains guarded large-carrier cost probes, seven failed
  pair-333 training/separation controls, source resolution, checkpoint hashes,
  and explicit interrupted/unstarted queue accounting. Subsequent resumed
  measurements are separate; this is not a full BREC result.
- `autodl_neural_pilot_v1/`: eleven one-seed CUDA training cells and independent
  float64 replays of their retained weights. Both backbones pass pair 110 after
  one line transformation; the partial pilot is not a full BREC score.
- `autodl_cuda_cost_v1/`: measured dense/orbital costs on pair 333 and Fourier
  training-step peaks on pair 324 at depth three, with widths four and eight.
- `autodl_r3_orbital_lower_bounds_v1.json`: exact group-order and storage bounds
  showing that the current complete orbital-state representation cannot fit
  all 400 pairs at fixed depth three within 80 GB.
- `brec_growth_v1.json`: exact analytic orders through depth three for all
  800 main BREC graphs and the structural `r`-versus-`k` proxy table;
- `brec_kernel_parity_v1.json`: 24 pinned BREC pairs at depths 0, 1, and 2
  under forced and alternating exact-kernel schedules;
- `coherent_scaling_v1.json`: a hardware-specific exact count/multiset
  crossover grid. It is calibration evidence, not a portable complexity
  theorem.
- `brec_pair354_exact_minimum_v1.json`: the exact minimum line depth six for
  BREC pair 354.  It binds the complete retained depth-five Duplicator
  strategy, the universal depth-six ancestry catalogue, the coherent macro
  separator, the BREC-to-CFI backbone isomorphisms, the proof documents, and
  the Lean sources.  Its terminal policy treats positive-scan equality as
  inconclusive and uses only the round-three mismatch as upper-bound evidence.

The embedded source manifest is the authority for the exact checkpoint each
record covers. A later source commit does not retroactively update a report;
rerun its named experiment before making a release claim about changed code.
