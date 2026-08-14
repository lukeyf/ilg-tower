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
production evaluator in `line_pair_second_moment_native.cpp` implements the
first public channel; it must pass independent audit before any BREC run.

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

## Bounded public-moment screen

The first production stage should avoid key spill entirely.  Fix public
deterministic token maps `tau_old` and `tau_msg` and a public modulus `p`, and
compute

```text
h(e,f) = tau_old(c1(e,f))
       + sum_g tau_msg(c1(g,f), c1(e,g)) mod p.

M_j = sum_[point-orbit reps e] |Orb(e)| sum_f h(e,f)^j mod p.
```

`h` is a deterministic function of the complete literal second-round
signature.  Therefore equality of canonical second-round histograms implies
equality of every `M_j`, and a mismatch of any public moment is a rigorous
2-FWL separation certificate.  No assumption about collision resistance is
used in that implication.  Equal moments are only equality after a
deterministic coarsening and remain inconclusive.

The implemented reference fixes the three public moduli 524,287, 131,071,
and 65,521, four moment orders `1,2,3,4`, and portable SplitMix-derived token
maps.  The message token is a product of independently domain-separated
tokens for its two first-round colors.  This makes native lookup compact
without changing the one-way exactness guarantee.  These choices may be
staged one channel at a time.  They are public functions, not randomized
evidence and never justify an equality claim.

## Native correction schedule

For a fixed representative `e`, put

```text
b_e(g) = (nonedge, d(e), d(g), 0).
```

Let `base_msg[d(e), point_orbit(f)]` contain only the all-nonedge *message*
sum.  The accumulator separates exactly as

```text
h(e,f) = tau_old(b_e(f)) + base_msg[d(e), point_orbit(f)]
       + 1_[f in D_e] (tau_old(c1(e,f)) - tau_old(b_e(f)))
       + sum_[g in D_e]
           (tau_msg(c1(g,f),c1(e,g)) - tau_msg(c1(g,f),b_e(g))).
```

The old-color delta is essential: `c1(e,f)` is not determined by
`(d(e), point_orbit(f))`.  The message base table has only `27 * 1,061`
uint32 entries per channel—exactly 114,588 bytes—and is shared.  Split
each correction again at the baseline color of `(g,f)`.  Its dense part
depends only on `d(f)` and is applied by one vectorized 27-bin lookup across
the target row.  Its residual is nonzero only for `f in D_g`.  This produces
exactly 3,469,155,678 innermost correction updates per mate and channel,
rather than scanning 400,110 targets for every `g in D_e`.

A bounded C++ implementation should use this schedule:

1. Build a shared L3 incidence CSR, L4 degrees, point-orbit labels, and the
   `|D_e|` table.  Generate radius-two supports with generation-stamped arrays;
   never retain all 762,353,646 graph-wide deviation entries.
2. Evaluate moduli sequentially.  Cache the two scalar tokens for each
   observed first-round color (or compute them directly from its four
   coordinates), retain the `27 * 1,061` base table, and release channel-local
   state before the next channel.  No quadratic color-pair token table is
   needed.
3. Partition the 1,061 representatives by the measured nested-update counts.
   Each worker owns one 400,110-entry modular accumulator, edge stamps,
   common-neighbour counters, and a touched-edge queue.  There are no atomics
   in the correction loop.
4. Vectorize row initialization, degree-bin corrections, old-color insertion,
   modular reduction, and moment powers.  The irregular `D_g` corrections are
   contiguous-list gathers followed by a thread-private scatter.
5. Reduce each completed row immediately and multiply by its exact point-orbit
   size.  Retain only the four unweighted row residues in canonical
   representative order, increment an observed-row counter inside the actual
   evaluation loop, and merge worker residues in fixed range order.

With four workers, the generic conservative numeric payload is 40,674,104
bytes for the pinned pair-354 dimensions, including both immutable input and
per-worker scratch.  The generic estimate uses a uint32 common-neighbour lane
because adjacent and diagonal counts are not bounded by four.  A specialized
native implementation also uses uint32 for every accepted graph and reports
its own payload, including the 114,588-byte shared message-base table,
per-worker dense degree bins, deterministic reduction buffers, and output.
The persistent first-channel evidence is 21,236 bytes: 16 aggregate bytes,
4,244 representative-ID bytes, and 16,976 unweighted row-residue bytes.  At
the C-ABI copy boundary both the native result and caller's ID/row arrays are
live; the native worker buffer is moved into the result rather than copied.
The process runner must still add interpreter, allocator, and native-library
headroom and enforce the existing strict RSS watchdog.

For the pinned dimensions, the implemented first-channel native preflight's
conservative inventory is 4,814,052 input bytes, 146,308,352 shared working
bytes, and 5,182,856 bytes per worker.  Four workers therefore admit
171,853,828 numeric bytes.  The shared figure includes a 101,326,988-byte
upper bound for all palette/token storage (the runtime palette is smaller),
the 11,643,588-byte direct color lookup, all 1,809,046 retained
representative deviations at 12 bytes each, the 114,588-byte base table, and
42,728 bytes of schedule, independently counted row evidence, C-ABI output,
and reduction storage.  This last figure includes one evaluated-row counter
per worker, so the terminal completeness field is observed rather than
assigned from the requested orbit count.  Container and allocator
overhead is intentionally governed by the stricter recursive live-RSS gate,
not hidden in this numeric estimate.

The raw receipt persists all 1,061 unweighted four-residue rows in the pinned
representative order.  On both fresh and cached validation, Python recomputes
their public evidence digest and then recomputes each weighted aggregate from
the physically validated point-orbit sizes.  Aggregate, content, and file
hashes therefore cannot substitute for this independent reduction.  Raw,
side, build, and terminal receipts have exact schemas and content-addressed
filenames; runtime fields are finite and type checked.  Every spawned build
or side process establishes a fresh session, and the parent proves recursive
group cleanup on success, child error, nonzero exit, timeout, RSS rejection,
and handshake failure.

Using deliberately conservative planning throughputs of 250 million nested
updates/s and 150 million row-state passes/s gives 28.0 seconds per mate for
one channel and 84.1 seconds per mate for all three channels.  These are
arithmetic projections, not measurements.  The first channel should run on
both mates and stop immediately on a mismatch; additional channels are useful
only after equality.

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

## Exact fallback after equal moments

Equal public moments do not establish second-round nonseparation.  The
lossless fallback is a streamed collision-resolution pass:

1. route target states by fixed fingerprint into bounded external partitions;
2. aggregate unequal fingerprints immediately (they can never denote equal
   literal signatures);
3. regenerate the sparse literal contingency table only within equal-key
   buckets; and
4. assign colors in one joint namespace and compare exact weighted
   multiplicities.

Peak memory can remain below one GiB, but the worst-case key stream is 13.58 GB
per mate and literal collision buckets have no useful a priori size bound.
Thus this fallback has no defensible sub-ten-minute guarantee.  If the bounded
moments do not separate pair 354, the current targeted rooted/rerooted witness
banks remain preferable; the full little-group representation or external
orbital stream is the final lossless route.
