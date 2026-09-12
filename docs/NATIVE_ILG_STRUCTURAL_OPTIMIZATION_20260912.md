# Native ILG: direct first-layer counts and reusable sine operands

This bounded A800 optimization pass preserves width 16, five layers, FP64,
sin(5x), all trainable parameters, normalization and readouts. It does not
complete the 39-pair BREC experiment. The code is committed at 520d317;
measurements use the retained frozen sources v8–v12. The
[measurement summary](../publication/evidence/native_ilg_structural_optimization_20260912/summary.json)
retains every timing alternative and both scored development cells.

## Retained changes

The native initial pair state depends only on equality, adjacency or distinct
nonadjacency. Its first joint message therefore takes only nine values.
For relation matrices R₀=I, R₁=A and R₂=J−I−A, the replacement multiplicities
are C_ab(x,y)=(R_a R_b)[x,y]. We evaluate the nine learned messages and weight
them by these exact integer counts. No extra input feature or learned parameter
is introduced.

On a line graph, the nine counts follow from equality, adjacency, endpoint
degrees and common-neighbor counts. For two distinct parent edges sharing u,
the common-neighbor count is degree(u)−2 plus the edge indicator between their
other endpoints. For disjoint parent edges it is the number of cross edges
between their endpoint sets. Integer calculations run on GPU row tiles, using
the actual relabeling's coordinates and compact endpoint/quotient metadata.
The resulting relation codes fill the existing bounded one-byte-per-state
cache. This avoids both the first layer's Fourier products and its initial
full hidden-state array. Initial and later readouts are preserved.

Later layers project the three relation embeddings once per layer execution.
The optional sine-operand cache additionally evaluates each route once for
both sine and cosine. It retains two additional channel stripes during the
first product, then releases them. Neither cache survives the current forward.

Relation-table projection also accelerates the ordinary replay path. Direct
atomic evaluation and sine-operand caching are explicitly inference-only and
reject gradient-enabled execution. Training uses the existing first-order
replay with every original parameter gradient.

## Largest-case measurements

Pair 345 has 109,156 vertices at depth three. All rows use the same A800 80GB,
seed 100 performance initialization, reference-order 1024 conditioning and
524,288-row tiles. These are single independently executed graph forwards;
shared structural preparation is outside the timed interval. GB means bytes/1e9.

| Native execution | Channel tile | Seconds/view | Peak reserved GB |
|---|---:|---:|---:|
| Previous best schedule, measured again |4|81.0|66.15|
| Projected relation tables |4|72.8|66.15|
| CPU atomic counts, rejected for speed |4|121.3|66.15|
| GPU atomic counts and relation tables |4|55.8|66.16|
| GPU atomic counts and relation tables |1|44.9|47.79|
| Above plus reusable sine operands |4|52.0|75.80|
| Above plus reusable sine operands |1|41.3|50.20|

The selected fast schedule nearly halves runtime relative to the previous best
native schedule and lowers peak memory by about 24%. The uncached one-channel
schedule offers lower memory with a small time penalty. Wider channels are
not faster for this optimized implementation.

Profiling attributes 46.3s of the old forward to Fourier products and 22.6s to
operand construction. GPU atomic initialization/first-layer evaluation takes
2.06s, versus 62.45s for the rejected CPU count implementation. That rejected
attempt is preserved rather than omitted from the ablation.

The existing compressed-work scenarios project all 39 pairs, one untrained
seed and 128 independent graph views per pair, to about 6.0–8.0 GPU-hours for
the fast schedule, or 6.5–8.7h for lower memory. Preparation, relabel transport
and artifacts are additional; these are extrapolations, not measured full-run
times or guaranteed completion bounds. They do not establish 39/39 recovery.

Earlier same-GPU largest-case measurements were 50.4s/48.54GB for G²N² and
104.9s/69.07GB for PPGN++. Native ILG now has competitive measured speed and
memory. These isolated measurements do not establish a universal efficiency
ranking or a completed equal-separation cost comparison.

## Correctness and numerical scope

The final A800 gate passed 161 tests, including exact integer counts at
depths 1/2/3, nontrivial relabel gauges, full dense/compressed output and parameter
gradient checks, inference-only guards, and checks that the runner retains 128 independent
main/own evaluation calls. Tests cover empty/disconnected examples, absent
bias, residuals, normalization, all/last readouts and unequal internal widths.

The nine-count formula preserves real-valued equations but groups sums and
uses smaller matrix operations, so bitwise identity with the previous executor
is not promised. Relation-table-only execution happened to preserve the
largest-case output bitwise in this probe. Sine-operand reuse was bitwise equal
to its uncached counterpart on the measured largest view at both channel sizes;
its tests also verify the shortened buffer lifetime and halved route count.

Both completed pair 320 development cells retained all 64 main and 64 own-control
FP64 embeddings. The first atomic/channel 4 cell passed with main T² 7.856e13 and
own T² 1.6503. The selected cached/channel 1 cell passed with main T² 2.565e13 and
own T² 0.9841. The official raw statistic and 72.34 threshold are unchanged.

The preliminary four-view largest-pair channel 4 diagnostic had main difference
norm 0.003449 versus 9.54e−10 for its isomorphic control. This is one main and one
own comparison, not the complete largest-pair BREC test. Full 39 separation and
largest-case training capacity remain unverified. A small pair 320 two-graph
forward/backward/Adam step completed in 18.01s with 82 finite parameter gradients;
the atomic shortcut and operand cache were disabled for that training probe.

The final selected schedule independently executed four largest-pair views in
168.79s (42.20s/view), reserving 50.20GB. Its main difference norm was 0.01163,
versus 9.64e−10 for the isomorphic relabeling control. This remains a four-view
numerical diagnostic, not a complete largest-pair BREC score. Using this mean
instead of the single timing gives 6.1–8.1h in the same all 39 evaluation scenarios.

The local preservation audit verified 394 remote files and all recorded source
bindings, weights, gradients and embeddings. The archive SHA256 is
`4b22e68e9c2e1c05d0d3d7f981dba7e570e8d1da409198e5f0fa9684a62a69f3`.
The archived inventory includes two inert Mac metadata files that the source
scanner had hashed; their original bytes are retained. A documentation-only
version difference was verified against the earlier source snapshot. Neither
issue changed executed Python or experimental results.

## Running the selected profile

The flags below are explicit; no training or completed benchmark starts
automatically. Use a fresh output directory because execution options and
source identities are bound to results. Existing structural plans remain
compatible because their compiler files are unchanged.

```bash
python -m experiments.neural.run_canonical_fourier \
  --model jointilg3 --pairs 320 --seed 100 --untrained \
  --data /root/autodl-tmp/brec-data/brec_v3.npy \
  --artifact /root/autodl-tmp/brec-data/brec_nonGNN.npy \
  --cache /root/autodl-tmp/ilg-final-code-20260912-v3/.cache/runtime-v3 \
  --out results/native-atomic-sinecache-320 \
  --row-chunk-size 524288 --evaluation-row-chunk-size 524288 \
  --evaluation-channel-chunk-size 1 --evaluation-atomic-first-layer \
  --evaluation-cache-joint-operands --scale-reference-order 1024 \
  --allow-estimate-over-budget
```

Omit `--evaluation-cache-joint-operands` for the lower-memory schedule.
Reference-order conditioning is a separately declared initialization profile,
not an algebraically equivalent change to unscaled initialized weights.
