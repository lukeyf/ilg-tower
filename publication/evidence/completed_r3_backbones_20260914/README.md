# Completed depth-three backbone evidence

These files preserve the complete, single-seed depth-three CFI cohorts:

The separate [native ILG result](../native_ilg_unscaled_r3_20260914/results.json)
is 39/39 under the final unscaled initialization; its
[reproduction note](../../../docs/NATIVE_UNSCALED_R3_FINAL_20260914.md)
records the exact configuration and machine limits.

| Backbone | Passed | Nonseparated | Failed own controls |
| --- | ---: | ---: | ---: |
| PPGN++ | 39/39 | 0 | 0 |
| G²N² | 24/39 | 15 | 0 |

The cohort is pairs 320–359 except pair 354, which is not certified separable
at depth three. Both runs use seed 100, untrained width-16, five-layer models
in FP64 with sin(5x), and 32 relabeling comparisons in each of the main and
independent isomorphic-control cohorts. This is the paper's untrained protocol
with BREC-style evaluation, not the canonical BREC training protocol.
The complete configuration, runtime versions, source manifest, and data hashes
are retained in each file's `bindings` dictionary. Each record references its
binding by SHA-256; reconstruct the original binding by adding its pair number.

## Validation and retained evidence

Before export, every source cell passed
`experiments.neural.supervise_fourier.checked_result(..., require_pass=False)`.
This checks the completed status and binding, checksums of the original
`weights.pt`, `embeddings.npz`, and `cohorts.json`, both finite 64-by-16 embedding
arrays, and the exact raw indices for all 64 main and 64 control graphs. It also
checks the recorded separation and reliability flags against the stored raw
statistics. All expected pairs are present exactly once. Valid nonseparations
are retained; they are not discarded or replaced by another seed.

Each JSON contains the original result fields (with the binding deduplicated),
the original result-file SHA-256, the two complete embedding arrays, and the raw
cohort indices. JSON serialization was checked to reproduce every original
FP64 embedding value exactly when loaded. Source weights and full relabeling
maps remain in the separately preserved archives; their checksums are included
here. These compact files are sufficient to recompute the separation decisions
without a GPU run or access to the graph data.

For an embedding array `H` in its stored order, let
`D = (H[0::2] - H[1::2]).T`, `m = mean(D, axis=1)`, and `C` be the sample
covariance of `D`. The recorded statistic is `m.T @ pinv(C) @ m`, without an
additional sample-count factor. A cell passes when main T² exceeds 72.34,
control T² is below 72.34, and their difference exceeds
`1e-6 + 1e-5 * abs(control T²)`. Singular covariance is handled by the ordinary
pseudoinverse, with no special replacement rule.

An independent CPU FP64 recomputation from the exported arrays agrees with
every recorded pass/nonseparation decision. Its statistics are stored under
`verification_cpu_statistics`; the original GPU statistics remain in `result`.
Small numerical differences between runtime backends are expected, so this
verification does not assert bitwise equality of the statistics.

G²N²'s 15 nonseparations remain explicit in `nonseparated_pairs`. These are
completed evaluations with valid own controls, not execution failures. Neither
file establishes ten-seed performance at depth three or a result for pair 354.

`lower_depth_10seeds_summary.json` separately preserves the completed supervisor
summary for all 13,810 lower-depth cells and 80 model/depth/seed groups. PPGN++
and G²N² have cumulative counts 270 → 359 → 360 in each of ten seeds; native
ILG has 359 → 360. This is a supervisor summary, not another export of all
lower-depth embeddings. Its source-status hash and persistent archive manifest
hash are retained. Native lower-depth initialization used reference scaling;
the final depth-three native profile is unscaled.
