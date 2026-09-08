# Regular second-round query audit

The [derivation](../../../docs/REGULAR_SECOND_ROUND_QUERY.md) gives the complete
second-round replacement histogram of a fixed pair in X=L²(K), for regular K,
from at most six selected K coordinates and their adjacency/codegree entries.
It uses at most 118 combinatorial categories.

`audit_regular_second_query.py` constructs small literal line graphs with
NetworkX for an independent comparison. Its query receives no transformed
carrier or pair-color matrix. All 21,361 target queries passed across all 27
regular atlas graphs through seven vertices, including empty carriers.

`cpu_receipt.json` records every graph6 input, class counts, versions, query
counts, a source SHA-256 and a canonical content SHA-256. `manifest.json`
binds the files in this directory.

This is a research-query audit. It does not establish that all target classes
can be discovered or counted efficiently, that later layers remain compact,
or that a complete BREC training run fits in GPU memory. One audited carrier
already grows from eight first-round classes to 128 second-round classes.

Reproduce from the repository root:

```sh
python publication/evidence/regular_second_query_v1/audit_regular_second_query.py
```
