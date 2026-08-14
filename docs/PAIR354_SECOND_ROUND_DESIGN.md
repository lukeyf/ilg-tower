# Pair 354: an exact sparse identity for round two

This note designs the next canonical pair-refinement screen on
`L^4(G)=L(H)`, where `H=L^3(G)`.  It does not report a new BREC evaluation.
All pair-354 counts below were recomputed from the already pinned L3 endpoint
tables and full-automorphism point partitions.

## Literal reduction

For line-graph vertices `e,g in E(H)`, define

```text
c1(e,g) = (atomic(e,g), d(e), d(g), kappa(e,g)),
F_e(g)  = (atomic(e,g),       d(g), kappa(e,g)),
B(g)    = (nonedge,           d(g), 0),
```

where `d` is degree in `L(H)` and `kappa` is the number of common neighbours
in `L(H)`.  The complete literal second-round signature is

```text
(c1(e,f), multiset_g (c1(g,f), c1(e,g))).
```

Because the two fixed anchor degrees can be restored, its message multiset is
exactly the contingency table of `F_f` and `F_e`.  Moreover,

```text
D_e = {g : F_e(g) != B(g)} = closed_ball_L(H)(e, 2).
```

The equality follows directly from the three cases: `g=e`, `g` adjacent to
`e`, or a nonadjacent pair with a common neighbour.  Thus the contingency
table starts with one baseline cell per degree class and changes only on
`D_e union D_f`.  This is a collision-free identity, not a heuristic.  The
reference implementation in `src/ilg_tower/line_pair_second_round.py` is
checked against literal second-round 2-FWL on randomized small line graphs.
It is a scalar control and preflight implementation, not a production-capable
pair-354 evaluator.  The C++20 declaration in
`experiments/benchmarks/line_pair_second_moment_native_api.hpp` fixes the
native widths, resource caps, schedule, and result semantics.  The isolated
production evaluator in `line_pair_second_moment_native.cpp` implements one
or three fused public channels together with the complete first-channel
histogram; it must pass independent audit before any BREC run.

## What the full-group quotient does and does not save

Pair 354 has 400,110 L4 vertices and 1,061 full-group point orbits.  Evaluating
one complete target row per point-orbit representative therefore has a direct
row footprint of

```text
1,061 * 400,110 = 424,516,710 target states per mate.
```

This is the same exact row compression used by the first-round engine.  It is
a lower bound for that direct representative-row schedule, not a lower bound
for every conceivable structured algorithm.

Materializing the full orbital algebra is worse.  The measured dimensions are
100,668,625 ordered-pair orbitals and 17,952,289,299,350 ordered-triple
orbits.  A generic multiplication-table construction therefore abandons the
line-graph structure and exposes the wrong state/work scale.  Even one
32-byte key, locator, and weight record per representative-row target would
spill 13,584,534,720 bytes per mate before external-sort workspace.

The sparse identity gives the following exact pair-354 counts on both mates:

| quantity | exact value |
|---|---:|
| degree classes in L4 | 27 |
| weighted mean `|D_e|` over all L4 vertices | 1,905.3601409612356 |
| `sum |D_e|` over the 1,061 row representatives | 1,809,046 |
| nested corrections `sum_e sum_{g in D_e} |D_g|` over representatives | 3,469,155,678 |
| weighted nested corrections over every L4 row | 1,508,369,352,330 |
| representative-row targets within radius four | 69,240,429 |
| weighted ordered targets within radius four | 29,381,477,814 |
| maximum `|D_e|` among representatives | 2,603 |
| maximum radius-four ball among representatives | 100,997 |

Only the unweighted representative counts are executed; point-orbit weights
are applied after each row reduction.  The weighted counts document the
literal graph-wide quantity represented by that compression.

## Bounded public fingerprint screens

The first production stage should avoid key spill entirely.  Fix public
deterministic token maps `tau_old` and `tau_msg` and a public modulus `p`, and
compute

```text
h(e,f) = tau_old(c1(e,f))
       + sum_g tau_msg(c1(g,f), c1(e,g)) mod p.

M_j = sum_[point-orbit reps e] |Orb(e)| sum_f h(e,f)^j mod p.
```

`h` is a deterministic function of the complete literal second-round
signature.  Retain the complete dense pushforward histogram

```text
H_p[t] = number of ordered states (e,f) with h(e,f)=t,  0 <= t < p.
```

Then equality of canonical second-round histograms implies equality of
`H_p`, and `H_p` determines every `M_j`.  Consequently, a mismatch of either
the dense public histogram or a public moment is a rigorous 2-FWL separation
certificate.  This is the contrapositive of a deterministic map; no
collision-resistance assumption is used.  Equality remains equality only
after deterministic coarsening and is inconclusive.

The implementation fixes the three public moduli 524,287, 131,071, and
65,521, four moment orders `1,2,3,4`, and portable SplitMix-derived token
maps.  Channel and old/left/right roles are independently domain separated.
The message token is a product of its left and right color tokens, which
makes native lookup compact without changing the one-way exactness
guarantee.  The default stage evaluates the first channel and its complete
524,287-bin histogram.  After equality, all three channels can be evaluated
in one fused support traversal.  These are fixed public functions, not
randomized evidence, and never justify an equality claim.

## Native correction schedule

For a fixed representative `e`, put

```text
b_e(g) = (nonedge, d(e), d(g), 0).
```

Let `base_msg[d(e), point_orbit(f)]` be the left-exact/right-baseline sum

```text
base_msg[d(e), point_orbit(f)] = sum_g tau_msg(c1(g,f), b_e(g)).
```

It depends only on the anchor degree and target point orbit.  The accumulator
then separates exactly as

```text
h(e,f) = tau_old(b_e(f)) + base_msg[d(e), point_orbit(f)]
       + 1_[f in D_e] (tau_old(c1(e,f)) - tau_old(b_e(f)))
       + sum_[g in D_e]
           (tau_msg(c1(g,f),c1(e,g)) - tau_msg(c1(g,f),b_e(g))).
```

The old-color delta is essential: `c1(e,f)` is not determined by
`(d(e), point_orbit(f))`.  The message base table has only `27 * 1,061`
uint32 entries per channel—114,588 bytes for one channel—and is shared.
Split each correction again at the baseline color of `(g,f)`.  Its dense part
depends only on `d(f)` and is applied by one vectorized 27-bin lookup across
the target row.  Its residual is nonzero only for `f in D_g`.  This produces
exactly 3,469,155,678 innermost correction updates per mate and channel,
rather than scanning 400,110 targets for every `g in D_e`.

There is no need to scan 400,110 targets after those corrections.  For fixed
`e`, the remaining baseline value is constant on each pair
`(degree-bin(f), point-orbit(f))`.  Initialize the four row moments by adding
that value with the exact target-orbit weight, and initialize the dense
first-channel histogram in the same way.  A generation-stamped queue records
the unique touched set

```text
T_e = D_e union union_[g in D_e] D_g,  with T_e contained in B_4(e).
```

For each `f in T_e`, subtract one copy of the orbit baseline and add the
literal corrected value.  This is an exact replacement identity: it neither
assumes that all vertices in an orbit stay equal after anchoring at `e` nor
uses a probabilistic sparse approximation.  The exact preflight bound is
`sum_e |B_4(e)| = 69,240,429`; the evaluator additionally reports the smaller
observed `sum_e |T_e|` from the executed loops.

Concretely, if `e` represents an orbit of weight `W_e` and target orbit `O`
has weight `W_O`, its baseline histogram bin receives `W_e W_O`.  Every
unique touched vertex `f in O` then subtracts `W_e` from that baseline bin and
adds `W_e` to the bin of its literal corrected fingerprint.  Thus the final
histogram total is exactly `|E(H)|^2`, including compressed row and target
orbits.

A bounded C++ implementation should use this schedule:

1. Build a shared L3 incidence CSR, L4 degrees, point-orbit labels, and the
   `|D_e|` table.  Generate radius-two supports with generation-stamped arrays;
   never retain all 762,353,646 graph-wide deviation entries.
2. Evaluate either the first channel or all three fixed channels.  Cache the
   three domain-separated tokens for every observed first-round color, retain
   one `27 * 1,061` base table per active channel, and fuse the irregular
   support traversal across channels.  No quadratic color-pair token table is
   needed.
3. Partition the 1,061 representatives by a deterministic cost combining
   nested updates, radius-four replacements, orbit baselines, and dense-bin
   work.  Each worker owns modular correction lanes, independent generation
   stamps for support construction and correction deduplication, a bounded
   touched-target queue, and a dense channel-one histogram.  There are no
   atomics.
4. Aggregate baseline moments and histogram bins over the 1,061 target
   orbits, then replace only the generation-stamped touched targets.  The
   irregular `D_g` corrections share one contiguous support traversal across
   active channels.
5. Reduce each completed row immediately and multiply by its exact point-orbit
   size.  Retain four unweighted row residues per active channel in canonical
   representative order, increment observed row/replacement counters inside
   the executed loops, and merge worker residues and histograms in fixed
   worker order.

Every accepted common-neighbour count is uint32; the implementation does not
silently inherit the bound four that applies only to nonadjacent line-graph
pairs.  The native plan inventories both independent edge-stamp arrays, one
modular correction lane per channel, all dense uint64 and uint32 degree-bin
arrays, the fixed-width moment stack, per-worker histograms, result/caller
copies, and canonical row evidence.  Vector/container/allocator overhead is
covered separately by the stricter recursive live-RSS watchdog.

For the pinned pair-354 dimensions and four workers, the exact conservative
numeric plans are:

| active channels | input bytes | shared bytes | bytes per worker | peak bytes |
|---:|---:|---:|---:|---:|
| 1 | 4,814,052 | 154,696,984 | 9,781,420 | 198,636,716 |
| 3 fused | 4,814,052 | 241,846,088 | 12,983,164 | 298,592,796 |

The one-channel shared figure includes the 101,326,988-byte conservative
palette/token upper bound, the 11,643,588-byte direct color lookup, all
1,809,046 retained representative deviations at 12 bytes each, the
114,588-byte base table, two full histogram buffers, deterministic schedule
and reduction arrays, and both result/caller row-evidence copies.  Each
worker has its own 4,194,296-byte histogram.  The three-channel plan enlarges
the token/base/correction/dense/row-evidence lanes but shares support
generation and still remains below 0.3 GB of numeric payload.  The production
runner independently enforces parent plus recursive child RSS strictly below
one GiB.

The raw receipt persists all 1,061 unweighted four-residue rows per active
channel in pinned representative order.  On both fresh and cached validation,
Python recomputes their evidence digest and every weighted aggregate from the
physically validated point-orbit sizes.  It separately reopens an exact
4,194,296-byte little-endian uint64 histogram, checks all 524,287 bins, checks
the total `400,110^2 = 160,088,012,100`, and recomputes a descriptor bound to
the endpoint order, point-orbit payload, public token domains, modulus, and
native configuration.  The validator also recomputes the first four moments
directly from those physical bins, so the row evidence and histogram cannot
drift independently.  Aggregate, content, and file hashes cannot substitute
for either independent reduction.  Hashes provide provenance rather than an
authenticated proof against a party able to coherently forge every artifact.
Raw, histogram, side, build, and terminal receipts use exact schemas and
content-addressed filenames; runtime fields are finite and type checked.
Before the build document itself is promoted, it is rewritten and resealed
to embed the exact content-addressed `native_binaries` receipt.  Cache replay
therefore requires that persistent binary/document pair to agree exactly and
never depends on a nonce `.build_workers` path.
Every spawned build or side process establishes a fresh session, and the
parent proves recursive cleanup on success, child error, nonzero exit,
timeout, RSS rejection, and handshake failure.

On the pair-shaped synthetic host (19,926 root vertices, 400,110 line
vertices, and 1,061 exact point orbits), orbit aggregation plus sparse
replacement evaluates 1,125,721 orbit baselines and 391,028 literal target
replacements instead of 424,516,710 row targets: 99.64% fewer target-value
evaluations.  It executes 1,882,584,992 nested support updates.  Four workers
took 4.816 seconds for one channel and 9.733 seconds for three fused channels,
so three channels cost 2.02 times one channel rather than three separate
traversals.  Reported process high-water RSS was 325,959,680 and 345,276,416
bytes.  Scaling
by the native scheduler's exact nested/dense weights and the conservative
pair-354 radius-four replacement bound projects 9.85 and 19.91 seconds per
mate, respectively.  These are synthetic engineering projections, not BREC
measurements.  The first channel should run on both mates and stop on a dense
histogram or moment mismatch; fused extra channels are useful only after
equality.

The production runner gives one- and three-channel stages separate
content-addressed roots (`channels_1` and `channels_3`) under a new v2 output
directory.  Thus a later three-channel preflight cannot overwrite or be
mistaken for the admitted one-channel evidence.

## Cross-mate reuse

The pinned mates have pointwise-identical L3 degree vectors, aligned L4 orbit
representatives and weights, and 396,526 of 400,110 L3 endpoint edges in
common.  Hence degree baselines, degree-bin vector passes, public token tables,
and row-weight schedules can be shared.  A fused two-mate kernel can keep two
small modular row accumulators and subtract moment residues directly.

The safe first implementation should nevertheless retain the sequential-side
RSS gate.  Skipping corrections merely because an endpoint edge is shared is
not yet justified: a symmetric-difference edge can change common-neighbour
features in a radius-two support.  A delta-only kernel needs a separate proof
that identifies the complete affected support before it may replace either
literal side.

## Exact fallback after equal public screens

Equal public histograms and moments do not establish second-round
nonseparation.  The lossless fallback is a streamed collision-resolution
pass:

1. route target states by fixed fingerprint into bounded external partitions;
2. aggregate unequal fingerprints immediately (they can never denote equal
   literal signatures);
3. regenerate the sparse literal contingency table only within equal-key
   buckets; and
4. assign colors in one joint namespace and compare exact weighted
   multiplicities.

The three public residues form a compact 52-bit joint routing key.  Peak
memory can remain below one GiB, but literal collision fibers have no useful
a priori size bound and still require exact resolution.  Thus this fallback
has no defensible sub-ten-minute guarantee before measurement.  If the
bounded screens do not separate pair 354, the exact joint-fiber route or a
full little-group/external-orbital representation remains necessary.
