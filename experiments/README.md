# Reproducing the experiments

Install the project from the repository root with `pip install -r requirements.txt`.
Run the commands below from that directory.

## Data

Obtain the official [BREC files](https://github.com/GraphPKU/BREC) and place:

- `Non-GNNs/brec_nonGNN.npy` at `.cache/brec/brec_nonGNN.npy` for exact tests and structural preparation.
- Extract `brec_v3.npy` from the repository's `BREC_data_all.zip` to
  `.cache/brec/brec_v3.npy` for stored neural comparisons.

```sh
git clone https://github.com/GraphPKU/BREC.git .cache/BREC
mkdir -p .cache/brec
cp .cache/BREC/Non-GNNs/brec_nonGNN.npy .cache/brec/
unzip -p .cache/BREC/BREC_data_all.zip brec_v3.npy > .cache/brec/brec_v3.npy
```

The runners check the official dataset identity. The neural file must contain all
400 main pairs and their own reliability controls, with 32 stored comparisons each.

## BREC neural results

Run every lower-depth model/seed group:

```sh
python -m experiments.neural.run_paper --stage lower
```

Run one depth-three model on an 80 GB CUDA GPU:

```sh
python -m experiments.neural.run_paper --stage r3 --models ppgnpp
python -m experiments.neural.run_paper --stage r3 --models g2n2
python -m experiments.neural.run_paper --stage r3 --models jointilg3
```

The final profile uses **untrained** models with width 16, five layers, 16 outputs,
FP64 and sin(5x). Native ILG uses no hidden normalization and parameter-free output
LayerNorm; the other backbones use hidden LayerNorm. Native initialization is
configured with reference order 1024 through depth two, where every carrier is
smaller, so the scale factor is one; depth three is unscaled. A superseded scaled
depth-three run is summarized in `publication/evidence`. The adapter encodes the
selected final graph only. These are BREC evaluation runs, not the
benchmark's original training recipe.

Recorded runs used PyTorch 2.5.1+cu124 on the V100 and 2.12.1+cu130 on the
A800, with NumPy 2.4.6 and NetworkX 3.6.1. The requirements allow compatible
versions; use these recorded versions for the closest numerical reproduction.

| Model | Full control | Further cohorts | Seeds |
|---|---|---|---|
| PPGN++ / G²N² | 400 pairs at depth 0 | 89 at depth 1; pair 380 at depth 2 | 100, 200, …, 1000 |
| Native ILG | 400 pairs at depth 1 | Pair 380 at depth 2 | 100, 200, …, 1000 |
| All three | — | 320–359 except 354 at depth 3 | 100 |

Every cell executes 64 main and 64 own-control graph inputs independently. A pass
requires finite statistics, main T² > 72.34, own T² < 72.34, and main/own statistics
not close with `atol=1e-6, rtol=1e-5`. The statistic is
`mean.T @ pinv(sample_covariance) @ mean`, without a sample-count factor or ridge.
Valid nonseparations remain in the results. Exact WL outcomes never count as neural passes.

Outputs go to `runs/brec/MODEL/rDEPTH/seedSEED/pairNNN/`. Repeat the command to resume;
completed cells are reused and an interrupted cell is evaluated again. The seed
stream is identical for complete runs, shards and resumed runs. Use a **new `--out`
directory when changing a model or numerical implementation** to recompute its results.
Source edits are allowed; resume does not require identical source files or hardware.

Options include `--models`, `--seeds`, `--pairs` for disjoint shards, `--out`, `--cache`,
`--hard-device-gb`, `--cpu-plan-gb`, and `--dry-run`. Separate processes must use
separate output/cache directories. Lower-depth defaults are 30 GB GPU and 8 GB
host-plan budgets; depth three defaults to 80 GB and 64 GB. Fourier plans are cached
on disk. The lower-level runners expose row/channel tiling options.

Audit the retained results on CPU, or summarize a new run:

```sh
python -m experiments.neural.audit_completed_evidence --output runs/evidence_audit.json
python -m experiments.neural.report_results
python -m experiments.neural.report_results --results runs/brec --output runs/summary.json
```

The report gives category counts, incomplete groups and measured GPU time/memory.
It does not extrapolate timings across devices. Retained results are described in
[`publication/evidence/README.md`](../publication/evidence/README.md).

## Root numerical ablation

The appendix reports trained root-graph controls separately from the untrained
main experiment. Use the same neural dataset and obtain the upstream PPGN source
at the recorded revision (the other two models use the installed package):

```sh
git -C .cache/BREC fetch origin d09e8c349a8bbc0882d2932f7b37b2726f576ce9
git -C .cache/BREC worktree add --detach ../BREC-ppgn d09e8c349a8bbc0882d2932f7b37b2726f576ce9
export BREC_REPO=.cache/BREC-ppgn
export BREC_DATASET=.cache/brec/brec_v3.npy
ablation=publication/evidence/root_numerical_ablation_v1/source

# 3 models × 2 numerical conditions × 10 seeds, each covering all 400 pairs.
for model in ppgn ppgnpp g2n2; do
  for seed in 100 200 300 400 500 600 700 800 900 1000; do
    python "$ablation/brec_canonical.py" --model "$model" --seed "$seed" \
      --pairs $(seq 0 399) --activation relu --frequency 1 --dtype float32 \
      --out "runs/ablation/$model/relu-float32-seed$seed.jsonl"
    python "$ablation/brec_canonical.py" --model "$model" --seed "$seed" \
      --pairs $(seq 0 399) --activation sine --frequency 5 --dtype float64 \
      --out "runs/ablation/$model/sine-float64-seed$seed.jsonl"
  done
done

# PPGN activation × precision control: 20 epochs, without early stopping.
for activation in relu sine; do
  frequency=1
  if [ "$activation" = sine ]; then frequency=5; fi
  for dtype in float32 float64; do
    python "$ablation/ppgn_canonical_es.py" --seed 100 \
      --pairs 266 275 282 300 319 --activation "$activation" \
      --frequency "$frequency" --dtype "$dtype" --loss-threshold -1 \
      --out "runs/ablation/factorial/$activation-$dtype.json"
  done
done
```

Both harnesses accept `--brec-repo` and `--dataset` instead of the environment
variables. Defaults are `.cache/BREC` and `.cache/brec/brec_v3.npy`. The full-cohort
harness resumes per pair; the five-pair factorial command reruns its small group.
Use a new output directory when changing model code. These harnesses preserve their
own initialization stream; they do not reproduce the official DataLoader random
sequence. Original PPGN retains the upstream FP64 pooling behavior used in the
reported runs. Settings, pooling caveat and retained results are documented in the
[ablation record](../publication/evidence/root_numerical_ablation_v1/README.md).

## Exact WL and cost comparisons

```sh
python -m experiments.brec.run_certificates
python -m experiments.brec.audit_growth --config configs/brec_growth.toml
python -m experiments.complexity_tradeoff.reproduce_depth_two_witness
python -m experiments.complexity_tradeoff.benchmark_synthetic_cost --cpu-model 'YOUR CPU' --output runs/cost/synthetic_cost.json
python -m experiments.complexity_tradeoff.plot_synthetic_cost --input runs/cost/synthetic_cost.json
```

Certificate records are written to `runs/certificates/` unless `--out` is given.
Exact stages can be selected with `--stage lower`, `r3`, or `pair354`. The lower
stage performs stable refinement through depth two; the depth-three stage supplies
stable depth-two checks and depth-three positive certificates for the 39 CFI pairs. Pair 354 uses the separate depth-five
nonseparation and depth-six positive certificate. Resource limits remain explicit;
an unfinished or resource-limited computation does not certify nonseparation.
These exact computations can be much larger than the small cost study.
`experiments.brec.audit_exact_aligned_stability` is an optional exact verifier for
a stable symmetry-compressed partition; the reported certificates do not need it.

The growth audit records line-graph sizes and structural resource requirements
for the BREC cohorts; it does not evaluate neural models.

The depth-two witness command checks the 28-vertex CFI pair in the graph theory
appendix without a BREC download. See the [cost protocol](complexity_tradeoff/README.md)
for the controlled graph families and measurement settings.
