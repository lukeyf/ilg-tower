# BREC category and depth reporting

`experiments/neural/report_brec_categories.py` reads existing training receipts
and the checked minimum-depth ledger. It runs no model and changes no training
configuration. Its JSON keeps partial observations; its LaTeX tables admit only
complete, eligible learned scores.

The [pinned official BREC README](https://github.com/GraphPKU/BREC/blob/d09e8c349a8bbc0882d2932f7b37b2726f576ce9/README.md)
defines four research categories and explains the six segments used to store
them. The paper view is:

| Category | Pairs | Pinned main-pair indices |
|---|---:|---|
| Basic | 60 | 0–59 |
| Regular | 140 | 60–159 and 360–399 |
| Extension | 100 | 160–259 |
| CFI | 100 | 260–359 |

The reporter preserves the existing six-segment metadata API and separately
reports all twelve subcategories. In particular, 4-vertex-condition and
distance-regular pairs belong to **Regular**, rather than extra main groups.

From the repository root:

```bash
PYTHONPATH=src:. python -m experiments.neural.report_brec_categories \
  publication/evidence/autodl_neural_pilot_v1/training \
  --ledger results/brec_min_depth_ledger.json \
  --output results/neural/category-report-v1.json \
  --compact-main \
  --main-latex publication/tables/brec_category_main.tex \
  --appendix-latex publication/tables/brec_category_appendix.tex
```

The default study scope is all 400 pairs, seeds 100, 200, …, 1000, and learned
depths 0–3. Exact profiles use depths 0–6. `--pair-indices`, `--seeds`, `--depths`,
and `--exact-depths` change the declared scope, which is recorded in the JSON.
Declaring a subset never shrinks a category's benchmark denominator. Use
`--config` or `--source-sha256` to require one expected configuration or source
version; otherwise each distinct configuration, source manifest, resource
budget and recorded Torch/CUDA runtime remains a separate group.

The manuscript's compact main table has one row per model and depth, with the
model name shown only on its first row. The columns are Basic, Regular,
Extension, CFI and Total: four depth rows per observed model group. Category
cells show mean counts; Total includes sample standard deviation. Exact
reference rows and paired transitions are omitted from this compact display,
while their evidence remains in the JSON. The appendix gives all twelve
subcategories against depth, with mean and sample SD for each model group,
and the exact profile through depth six. Group IDs, full configuration/source/
runtime/budget identities and declared seeds appear in compact-table comments
and in the JSON. PPGN++, G2N2, CoSp-PPGN++ and ILG^r-3-GNN labels are recognized;
supplying a CoSp receipt does not merge it with the primary PPGN++ model.

Omit `--compact-main` to retain the detailed main table, which expands Regular
and CFI into subgroups and includes the exact reference and paired gains/losses.
Both layouts use identical score eligibility checks; choosing a compact layout
does not convert partial observations into results or change the appendix.

A learned category score requires every pair in that category to have a
completed cell for the same seed and protocol, both canonical protocol flags
to be true, and no failed raw-RPC reliability check. A mean is emitted only
when **all declared seeds** meet those conditions. A Total score requires
all 400 pairs per seed. One declared seed has no sample SD; ten declared seeds
with only one completed seed have no headline mean. The released pilot is
therefore represented by dashes throughout the learned table. A dash is not a
zero or a measured failure.

JSON `status_counts` separates completed, missing, running, resource-limited,
failed, and not-scheduled cells. `observed_raw_not_passed_count` counts only
completed raw-RPC nonpasses. `raw_score_count` and aggregate `raw_mean_count`
are null when their coverage or eligibility conditions are unmet. Reliability
failures and noncanonical completions remain visible as diagnostics. Ridge
statistics never enter these scores.

For each seed and category at depth `r > 0`, `paired_previous_depth` compares
only jointly completed cells at `r-1` and `r`. It records gained, lost,
retained and neither-passing pairs, with the unpaired denominator explicit.
Missing baselines cannot become gains. An unscheduled `r-1` is not replaced
by an earlier requested depth. Complete gain/loss means require both depths
to satisfy the same category and seed eligibility rules. These are paired
experimental comparisons; the reporter assumes no monotonicity of learned
models across depth or optimization runs.

The exact profile is independent of learned scores. A certified upper bound
at most `r` contributes to `certified_available_count`; a lower bound above
`r` contributes to `certified_unavailable_count`; other rows remain unknown.
`exact_newly_accessible_count` counts exact minimum depths equal to `r`.
Unresolved availability or transition counts render as lower bounds, using
`≥`. Exact availability describes the full expressivity family, not a fixed
network's finite layer count, width, or optimization success. For example,
the [four-layer ceiling](DEPTH1_FOUR_LAYER_CEILING.md) still applies to the
current four-layer PPGN++ and G²N² despite the larger stable-family count.

Input content hashes, source-manifest hashes, duplicate coordinates, dataset
identity, statuses and decision consistency are checked through the existing
summarizer. The reporting layer checks exact bound consistency and detects
input changes between its two reads. Ledger proof sources are not rerun here;
regenerate the ledger through its own audited pipeline when proof evidence
changes. JSON records retain the ledger digest and each selected receipt's
digest. Output files cannot replace selected receipts, the ledger, or the
declared configuration.
