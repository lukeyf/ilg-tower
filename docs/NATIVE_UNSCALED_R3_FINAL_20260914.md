# Final unscaled native ILG depth-three results

The complete seed-100 cohort separates **39/39** pairs, with **39/39 valid own
controls**. The V100 completed its 37 assigned pairs on September 14, 2026,
at 05:37 London; the A800 completed pairs 345 and 352 separately. No V100 pair
was skipped. The cohort is 320–359 excluding 354, whose certified first
separating depth is six.

| Previously missed pair | Main statistic | Own-control statistic | Result |
|---|---:|---:|---|
| 337 | 2.023174210014455e15 | 0.9466796433103468 | Pass |
| 340 | 5.108031662922245e16 | 1.0961527167771123 | Pass |

This is a complete rerun with **unscaled initialization**, not a replacement
of two records in the original scaled 37/39 cohort. Both results remain valid
records of their respective configurations. Combining these 39 newly recovered
pairs with the previous lower-depth coverage gives 399/400 cumulatively, but
that comparison must disclose the depth-specific initialization: the earlier
native lower-depth profile used reference scaling. Depth three has one seed;
the lower-depth evaluation has ten. No ten-seed depth-three claim is made.

## Working configuration

- Native `jointilg3`, untrained, seed 100; width 16, five layers, 16 outputs.
- FP64, sin(5x), no hidden normalization, parameter-free output LayerNorm.
- No `--scale-reference-order` argument; the recorded value is null.
- Atomic first-layer evaluation and cached joint operands enabled.
- 262144 pair rows per tile, one evaluation channel per tile.
- 32 non-isomorphic comparisons and 32 independent isomorphic comparisons:
  every cell executes all 64 + 64 stored graph views with fixed parameters.
- The BREC decision uses the runner's raw covariance-pseudoinverse statistic,
  main > 72.34, own < 72.34, and the existing main/own closeness check. No
  numerical floor, statistic multiplier, or alternative reliability rule.

The file name `run_canonical_fourier` refers to the official stored BREC cohorts
and runner. These are **untrained architecture-specific experiments**, not the
canonical BREC training recipe; the records retain `canonical_protocol: false`.

All 61 recorded runtime source files byte-match commit `9a3640e`. The A800
manifest additionally contains a macOS `._streaming_extra_layers.py` sidecar,
which is absent from Git; there is no mismatch among the runtime source files.
No model or execution change is needed to reproduce this completed run.

## Reproduce on an A800 80 GB

From the repository root, after installing the documented dependencies and
providing the two hash-matched BREC data files:

```sh
PYTHONPATH=src:. python -m experiments.neural.run_canonical_fourier \
  --model jointilg3 --seed 100 --untrained --relabelings 32 \
  --data /path/to/brec_v3.npy \
  --artifact /path/to/brec_nonGNN.npy \
  --out runs/native-unscaled-r3 \
  --cache .cache/native-unscaled-r3 \
  --row-chunk-size 262144 \
  --evaluation-row-chunk-size 262144 \
  --evaluation-channel-chunk-size 1 \
  --evaluation-atomic-first-layer \
  --evaluation-cache-joint-operands \
  --hard-device-gb 72 --allow-estimate-over-budget
```

Omitting `--pairs` selects exactly the 39 certified depth-three pairs. To resume,
repeat the same command and preserve its output directory and binding. Do not
reuse an output directory from the scaled profile. Each cell retains the
runner's preceding-model-construction seed policy rather than reseeding to the
same weights independently for every pair.

The preflight override bypasses a conservative training-memory estimate;
allocator, observed-peak, CPU, and backend guards remain active. The largest
observed V100 reserved allocation was 23.972544512 decimal GB (22.33 GiB), on
pair 341. Pair 345 reserved 50.669289472 decimal GB (47.19 GiB) on the A800.
These are inference measurements. They do not establish training capacity.

For the 32 GiB V100, use a 30 decimal GB budget and exclude 345 and 352.
The existing `experiments.neural.resume_feasible_fourier` controller handles
per-pair isolation, verified resume, resource failures, and guarded closure;
its recorded deployment is described in
[the V100 resume note](NATIVE_UNSCALED_V100_RESUME_20260913.md).

## Retained evidence

[results.json](../publication/evidence/native_ilg_unscaled_r3_20260914/results.json)
contains all 39 GPU result records, deduplicated complete bindings, source and
data hashes, original artifact hashes, both 64-by-16 embedding arrays for every
pair, and independent CPU recomputation of the pass/fail decision. All original
weights, embeddings, cohort receipts, logs, and results were also copied and
hash-verified locally before machine closure. Four execution bindings preserve
the different machine budgets and the original first-four-pair preflight setting.

The CPU recomputation agrees on all 39 decisions; its numerical statistics need
not be bitwise identical to the original CUDA values. The saved CUDA statistics
remain the experimental results. No relabeling was fabricated or duplicated.

Local complete archives, retained outside Git:

- `v100-final-20260914.tgz`, SHA256
  `523851e81f587883f8a729fa3ff57efaebe08fb11598ef737edb2ad88b43b060`.
- `a800-final-20260913-1939.tgz`, SHA256
  `12f24eecec73047844fa8e084f4ec4b15fe0b8e91d63d069e2bb5a9473732636`.
