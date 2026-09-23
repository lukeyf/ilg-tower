# Result summary

Regenerate `brec_summary.json` with:

```sh
python -m experiments.neural.report_results --output publication/tables/brec_summary.json
```

It includes per-seed/category separation counts and depth-three measured GPU time
and peak reserved memory, separated by model and device.
