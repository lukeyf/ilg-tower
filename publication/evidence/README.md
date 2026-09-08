# Retained experiment evidence

Publication-facing numerical claims must point to a content-addressed JSON
record in this directory.  The external BREC array and generated model
checkpoints are not vendored; records retain its pinned SHA-256 together with
the configuration and source manifest used by the runner.

Each report is regenerated from a clean checkout before release.  The
repository does not treat unretained development timings as evidence.

Current retained records:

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
