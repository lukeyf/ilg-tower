# Memory feasibility of the BREC depth-three increment

9 September 2026. This is a review of retained evidence, with no new GPU run.

Restricting depth three to pairs not separable through depth two removes the
largest obstructions to the previous all-400-at-depth-three experiment. The
remaining workload has 39 CFI pairs and a known worst representation, pair 345.
A common width-four FP32 setting has encouraging completed-step evidence for
PPGN++ and G²N² on the two largest representations. A common width-32 setting,
full-FP64 sine setting, or all-three-model run is not yet established. The
smaller scope makes the previously formulated whole-layer Fourier schedule a
plausible, bounded optimization target again.

## Which pairs require the third transformation?

The retained [minimum-depth ledger](../results/brec_min_depth_ledger.json)
gives the following exact stable-WL profile. Pair indices are zero-based.

| Family | Pairs | Minimum r=0 | r=1 | r=2 | r=3 | r=6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strongly regular | 50 | 0 | 50 | 0 | 0 | 0 |
| Distance regular | 20 | 0 | 19 | 1 | 0 | 0 |
| 4-vertex condition | 20 | 0 | 20 | 0 | 0 | 0 |
| CFI_3WL | 20 | 0 | 0 | 0 | 20 | 0 |
| CFI_4WL | 20 | 0 | 0 | 0 | 19 | 1 |
| All BREC | 400 | 270 | 89 | 1 | 39 | 1 |

The depth-three increment is **320–353 and 355–359**. Pair 354 is the sole
depth-six case. Pair 380 is the sole minimum-depth-two case. The stable oracle
therefore grows from **360 through depth two to 399 through depth three**.
All 39 retained positive depth-three certificates separate by refinement
round four. That supports investigating four neural layers, without implying
that a particular finite width or trained parameter setting achieves the
oracle.

In particular, pair 146 and all pairs 360–379 are already separated at depth
one. The 1,562,085-vertex depth-three carriers that obstructed the all-400
experiment need not be executed at depth three in this experiment.

## Complete representation-size coverage

The [39-row cohort CSV](../publication/evidence/r3_increment_capacity_v1/cohort.csv)
records both graph sizes at depths two and three, both representation sizes,
one-feature-state storage, and the source of every size. Its
[provenance record](../publication/evidence/r3_increment_capacity_v1/provenance.json)
pins the inputs and output by hash.

Twenty pairs have completed full-root orbital CPU preparation. The other 19
have retained cycle-Fourier preflights. Selecting these existing representations
covers all 39; it is not a claim of minimum possible storage or best throughput.
Write q for the number of stored pair coordinates per feature channel, taking
the larger side of each pair below.

| Portion of the increment | Pair indices | Depth-three vertices per graph | q per graph |
| --- | --- | ---: | ---: |
| 30 more compact pairs | Remaining cohort members | 364–35,280 | 5,206–8,664,372 |
| 7 larger pairs | 324, 332, 337, 341, 342, 347, 353 | 44,136–60,890 | 56,755,970–71,516,542 |
| 2 largest pairs | 345, 352 | 109,156; 93,478 | 150,770,480; 127,075,098 |

Pair 345 also has the largest recorded Fourier cubic-work count among the
selected Fourier plans: 276,402,613,012, with largest character block 4,180.
Thus it is a justified first stress test for this cohort. Shape-dependent
workspace and the other execution backends still require verification before
claiming every pair fits.

The representation exploits graph symmetries exactly: root automorphisms lift
through line transformations, and the canonical equivariant pair states remain
constant on the resulting pair orbits. Fourier blocks accelerate multiplication
inside that invariant space. This preserves the model over real arithmetic;
it does not approximate the graph or impose a low-rank learned state. Finite
precision can still affect numerical separation. On small graphs, dense
execution may be much faster even when orbital storage is smaller.

## What has actually fit on a GPU?

These are completed forward/backward/Adam steps on one graph-pair loss, using
four layers, FP32 graph states, ReLU/LayerNorm, and the root/top adapter at r=3.
Some losses promote only the small output vectors to FP64. All memory values
are decimal GB. Reservation includes allocator caching and excludes unrelated
device/context allocations.

| Pair | Width | PPGN++ allocated / reserved GB | G²N² allocated / reserved GB |
| ---: | ---: | ---: | ---: |
| 324 | 8 | 54.93 / 63.76 | 54.52 / 62.14 |
| 345 | 4 | 64.45 / 77.24 | 65.81 / 76.03 |
| 352 | 4 | 54.34 / 63.45 | 55.48 / 64.08 |

Sources: [A800 measurements](AUTODL_VALIDATION_2026-09-08.md),
[96 GB measurements](PRO6000_PROBING_2026-09-08.md).
The pair-345 width-eight PPGN++ probe
[failed twice under the 96 GB allocator cap](PRO6000_RESUMED_PROBES_2026-09-08.md).
Removing the large depth-one families therefore does not, by itself, make the
existing wide executor fit. The pair-345 width-four steps took approximately
180 seconds for PPGN++ and 255 seconds for G²N²; these are not matched throughput
measurements or full BREC optimizer batches. Long-run throughput remains an
issue even when memory fits.

The existing runner also duplicates structural plans across relabelings. The
[retained protocol analysis](PRO6000_PROBING_2026-09-08.md) derives at least
547.9 GB of cached plan payload and 11.51 TB of logical plan reads for pair 345
per seed under the full schedule. Those are derived volumes, not measured disk
traffic; operating-system caching can serve some reads. Reusing structural
plans under known permutations is a separate practical improvement needed
before treating a resident-plan GPU cost probe as full-run feasibility.

The joint ILG^r-3-GNN currently has no neural Fourier backend. Its small dense
probes do not establish feasibility on these large cases. No retained hard-case
measurement establishes a full-FP64 sin(5x) fit for all three models.

## The simpler optimization to pursue under this scope

The existing [whole-layer scheduling formulation](EXECUTOR_SCHEDULING_ANALYSIS.md)
streams product channels through their consumers, regenerates intermediate
values during backward, and replays layer prefixes instead of retaining all
layer inputs. It preserves the fixed model equations, including an already
chosen activation. It has not been implemented as a complete neural executor.

For the PPGN++ schedule, let S=qhd be one hidden state and sigma=qcd one
channel stripe, where h is width, d bytes per scalar, and c stripe width. With
no additional resident layer checkpoints, its active reverse arrays require
3S+4sigma. On pair 345 with c=1:

| Hidden width | FP32 active arrays, GB | FP64 active arrays, GB |
| ---: | ---: | ---: |
| 8 | 16.89 | 33.77 |
| 16 | 31.36 | 62.72 |
| 32 | 60.31 | 120.62 |

These are designed buffer counts, not achieved training peaks. They exclude
metadata, tiles, library workspace, allocator behavior and any extra resident
checkpoints. G²N² also needs its node-state arrays; the joint model needs a
separate Fourier implementation and allocation audit. Recomputing layer prefixes
and producer hidden features costs time. Using wider stripes trades memory
for less recomputation and can be tuned after a correct implementation exists.

Nevertheless, **width 32 FP32 or width 16 FP64 on one 96 GB device is now a
plausible engineering target**. Width 32 FP64 exceeds that budget in this
all-device schedule. Offloading one old state gives an 82.02 GB active term
before extras, with substantial host-memory and transfer costs; actual state
sharding over two devices is another possible route. Ordinary data parallelism
does not split one graph's working state. These alternatives are not implemented
or measured here and are not needed to establish the narrower FP32 target.

Changing width changes model capacity. Changing precision preserves the real
equations but can affect numerical discrimination. Exact executor scheduling
preserves the selected architecture. The previous pair-333 ReLU training runs
failed separation even at width 32, so there is no evidence that width reduction
alone explains the failures or that memory feasibility guarantees useful scores.

## Experimental interpretation and next decision

For the paper, report cumulative learned separation through r=0,1,2,3, with
the 39-pair oracle increment as a separate diagnostic cohort. In an adaptive
learned experiment, advance pairs that fail the previous learned separation
and reliability tests. A model may fail on theoretically easier pairs, so its
actual depth-three workload can exceed 39. Using the exact oracle to restrict
the cohort is useful, but must be described as an oracle-selected experiment.
It does not supply missing fixed-depth results or an automatic learned baseline
of 360. In particular, the
[depth-one four-round ceiling](DEPTH1_FOUR_LAYER_CEILING.md) matters for earlier
pairs even though all 39 new depth-three positives separate by round four.

The efficient next scope is to validate separation on the small depth-three
positive pair 333, then implement the bounded Fourier scheduling change and
stress-test pair 345 at the chosen width/precision. Follow with 352, the other
seven large cases, and the rest of the cohort. For the joint sine model, port
the already derived exact two-product identity to Fourier before treating it
as covered. This is a much narrower task than solving a universal compact
executor for every BREC graph at fixed depth three.

Provenance qualification: this analysis uses retained certified profiles. The
ledger and dataset hashes validate, and inspected lower/upper evidence binds
consistently to its recorded historical source/backbone identities. Current
source files and the current backbone manifest differ from those historical
identities. This review did not recompute the WL certificates or rebuild the
ledger against the newer manifest.
