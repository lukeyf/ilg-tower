# Sampled exact second-round classes — 8 September 2026

The eight first-round classes split into **at least 25,542–27,761 second-round classes** on each of the six tested large regular BREC graphs. These are exact lower bounds from sampled signatures. The samples provide neither the full class counts nor upper bounds.

Each larger sample contains 32,768 uniform ordered targets, 128 uniform diagonal targets, and 128 uniform adjacent targets. “Uniform distinct”, “singletons”, and “doubletons” below concern only the uniform stratum; singleton/doubleton counts describe observed signature frequencies, not actual class multiplicities in the graph.

| Pair | Side | All sampled classes, lower bound | Uniform distinct | Uniform singletons | Uniform doubletons | Query time, s |
|---|---:|---:|---:|---:|---:|---:|
| 146 | 0 | 27,746 | 27,626 | 23,752 | 3,011 | 6.412 |
| 146 | 1 | 27,761 | 27,645 | 23,790 | 2,986 | 6.732 |
| 360 | 0 | 25,651 | 25,527 | 20,704 | 3,389 | 6.266 |
| 360 | 1 | 25,732 | 25,605 | 20,865 | 3,306 | 6.247 |
| 363 | 0 | 25,759 | 25,634 | 20,884 | 3,306 | 6.183 |
| 363 | 1 | 25,542 | 25,418 | 20,576 | 3,353 | 6.294 |

Pair 146 has top order 176,715; pairs 360/363 have top order 1,562,085. All six graphs have exactly eight first-round classes. The separately retained 1,024-target baseline has lower bounds 889/891, 885/889, and 889/887 on the corresponding sides. The larger sample shares its first 1,024 targets with that baseline and uses the same frozen source.

The larger sample contains substantial collisions: 5,123–7,350 uniform observations repeat an already observed signature. This corrects the impression from the smaller sample, where 760–765 of 768 uniform targets had distinct signatures. Neither sample implies trillions of classes or establishes that a complete class representation is intractable. It also does not demonstrate an efficient algorithm for compiling all classes.

## Marginals do not determine the joint transition

We tested the first-round color alone and, more strongly, that color together with **both complete marginal histograms** of first-round colors in the replacement table. Every graph supplies counterexamples to both descriptors.

In the larger sample the stronger descriptor yields 430–594 groups. On each graph, 222–378 groups merge distinct exact second-round signatures; a single descriptor group contains 450–524 different sampled joint histograms. The receipts retain explicit target wedges and exact signature pairs with identical first colors and identical left/right marginals but different joint counts. Thus these descriptors cannot serve as exact second-round partition keys. This does not assert that every fixed-width neural model or every parameter setting separates those targets.

## Method and limits

Because K=L(root) is regular, a uniform K vertex and two uniformly chosen distinct neighbors give a uniform top vertex. The adjacent sampler then chooses uniformly among that top vertex's neighbors. Sampling is with replacement. The first 1,024 targets interleave six uniform, one diagonal, and one adjacent target per eight queries; the larger run then appends 32,000 uniform targets. No top vertices, top edges, or top pair table are constructed.

Exact query time in the larger CPU run was 6.18–6.73 seconds per graph for 33,024 queries, excluding preparation. These inexpensive sampled queries do not remove the all-target aggregation problem: the full target sets have 31,228,191,225 and 2,440,109,547,225 ordered pairs. Neither was enumerated. There is no full-run ETA, memory-fit, GPU, learned-model, or BREC separation claim.

## Reproduction and evidence

Run from the repository root:

```sh
PYTHONPATH=src:. python publication/evidence/second_round_samples_v1/sample_second_round.py
PYTHONPATH=src:. python publication/evidence/second_round_samples_v1/sample_second_round.py --uniform-targets 32768 --output publication/evidence/second_round_samples_v1/receipt-32768.json
```

The script loads the SHA-256-pinned BREC artifact and calls the production regular-prefix compiler and second-round query without modifying them. Source hashes match across both receipts. Source changes during a run cause refusal to write its receipt. Each receipt records counts, query-time distributions, growth checkpoints, per-stratum frequency counts, witness pairs, seeds, and provenance.

The corresponding `*-signatures.json.gz` files contain every distinct exact sampled signature, indexed in discovery order. Their hashes appear in the receipts. Archive uniqueness and equal-marginal/different-joint witnesses were checked directly from the retained files. Signatures are compressed per graph during sampling, so the sampler does not retain all six complete signature sets simultaneously.
