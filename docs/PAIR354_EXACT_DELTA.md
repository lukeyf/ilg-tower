# Pair 354: exact cross-mate delta and canonical routing

## Status

The exact cross-mate delta route and its collision-free terminal comparison
are complete.  Pair 354 has **equal complete literal second-round signature
histograms** on this carrier.  This is exact `c2`-histogram equality, not a
missed fingerprint screen.  It is not stable-colour equality: a later
refinement round on the same carrier may still distinguish the pair, so this
result alone does not prove `r=4` nonseparation.

The sparse cancellation reduced the terminal comparison from all
`424,516,710` representative-row states per side to exactly `374,396` states
per side.  Every omitted state was proved literally equal under the aligned
coordinate map and has the same orbit weight.

Two exact graph-invariant screens have tied:

- the complete first-round histogram already recorded elsewhere; and
- the aggregate literal round-two message histogram introduced below.

The `374,396` aligned disagreements were **routing candidates**, not by
themselves a separation certificate: complete keys can permute between
coordinates.  The terminal computation therefore compared their full
weighted literal-key histograms canonically and found exact equality.

## Sparse first-colour identity

Let the aligned depth-four carriers be

```text
G_L = L(H_L),    G_R = L(H_R),    E = A_L - A_R,
```

where `A_L,A_R` are the line-graph adjacency matrices.  The pinned coordinate
map has pointwise-equal root and line degrees.  The atomic part of the literal
first colour differs on `supp(E)`, and its common-neighbour part differs on

```text
supp(A_L^2 - A_R^2) = supp(A_L E + E A_R).
```

Therefore the complete first-colour delta support is exactly

```text
Delta = supp(E) union supp(A_L E + E A_R).
```

The implementation in `src/ilg_tower/line_pair_exact_delta.py` evaluates this
signed sparse product literally.  It removes zero coefficients after integer
addition; no modular hash decides support or equality.  Exhaustive small-graph
tests compare every reported entry against dense literal first colours.

### Pinned measurements

| quantity | exact value |
|---|---:|
| changed aligned endpoint rows | 3,584 |
| directed nonzeros of `E` | 562,520 |
| active rows of `E` | 42,283 |
| candidate rows of `A_L E + E A_R` | 121,560 |
| signed sparse-product scalar updates | 94,622,144 |
| directed nonzeros of `Delta` | 27,169,900 |
| active rows of `Delta` | 121,397 |
| maximum `Delta` row size | 2,594 |
| first-colour delta entries on all 1,061 representatives | **0** |
| fixed-array profile payload | 40,260,376 B |
| fixed-array payload with retained `Delta` CSR | 152,140,864 B |

The last zero is the important structural fact: for every point-orbit
representative `e` and every aligned middle vertex `g`,

```text
c1_L(e,g) = c1_R(e,g).
```

## Exact degree-baseline factorisation

For an aligned state `(e,f)`, a round-two message at `g` can differ only if
`g` belongs to `Delta(e) union Delta(f)`.  Since every representative row has
empty delta, only `Delta(f)` remains.

For fixed `e`, write

```text
B_e(g) = (nonedge, degree(e), degree(g), 0).
```

Start by aggregating every changed first colour against this degree baseline.
The result is independent of the representative except for an injective
degree tag.  Then, only for `g` in the radius-two deviation support `D_e`,
replace `B_e(g)` by the exact shared colour `c1(e,g)`.  This is a literal
remove/add identity, not a fingerprint.

On pair 354 the representative deviation supports contain `1,809,046` entries
in total and at most `2,603` in one row.  They intersect only 340 changed
first-colour rows and only 5,200 `(g,f)` delta entries.  Hence the factorised
route performs

```text
27,169,900 + 5,200 = 27,175,100
```

message updates, versus the direct aligned-union upper bound

```text
1,061 * 27,169,900 = 28,827,263,900.
```

This is a `1,060.8x` reduction in the charged message updates.

### Exact aligned routing result

The literal symbolic comparison returned:

| quantity | exact value |
|---|---:|
| aligned representative-target states | 424,516,710 |
| literally equal aligned states | 424,142,314 |
| noncancelling aligned states | **374,396** |
| degree-baseline-changed targets | 352 |
| row-specific correction states | 2,584 |
| correction updates | 5,200 |
| correction status flips | 924, all `equal -> noncancelling` |
| routed targets after corrections | 804 |
| two uint32 reference arrays | 2,995,168 B |
| atomic two-level reference peak | 5,990,336 B |

Thus the routed set is exactly all `1,061 * 352 = 373,472` baseline states
plus 924 exception-only states.  There are no corrections that restore
equality.

The diagnostic routing arrays are stored in

```text
results/brec_pair354_exact_delta_routing/routing_v1.npz
```

with SHA-256

```text
ab4f750efdc4eae720a6fc55f29a4dab12a75c344849bd1beb171cc846831b29.
```

It contains sorted uint32 state references encoded as
`orbit_index * 400110 + target`, the 352 base target identifiers, and the 924
correction exceptions.  The adjacent JSON binds the two full-automorphism
orbit artifacts and labels the result as routing-only.

## Canonical aggregate message screen

Before routing full keys, the implementation checks a cheap exact projection.
For every literal first colour `c1`, define

```text
R_z[a] = |{y : c1(z,y)=a}|,
C_z[b] = |{x : c1(x,z)=b}|,
H_G[a,b] = sum_z R_z[a] C_z[b].
```

`H_G[a,b]` is exactly the total multiplicity of the round-two message `(a,b)`
over every ordered state.  Therefore `H_L != H_R` would prove that the literal
second-round signature histograms differ.  Point-orbit compression is exact:
evaluate one row `z`, multiply its outer product by `|Orb(z)|`, and add.

The pinned computation used 50,225 nonzero row-colour entries per side, at
most 77 colours in one representative row, and 2,439,873 sparse outer-product
updates per side.  Both totals represented exactly

```text
400110^3 = 64,052,814,521,331,000
```

messages.  The signed canonical histogram delta was empty.  This is an exact
miss for the projection and remains inconclusive.

## Three-residue routing histogram

The complete three-residue second-round fingerprint was emitted for every
routed state.  All `374,396` aligned states had different left and right
fingerprints pointwise, but the exact weighted **joint** histogram had zero
delta bins: the values permuted globally.  Each side had 1,024 joint keys; the
largest one-side fibre had 6,708 states, and no fibre was a singleton.  This
confirms why aligned mismatch is not a graph-level certificate.

The raw arrays are in

```text
results/brec_pair354_exact_delta_routing/selected_joint_keys_v1.npz
```

with SHA-256

```text
4db78b1338f186ac4fa90817151aa7d80d5f8f0eb77e91ee987041ca4a55a5bd.
```

An independent reusable production evaluator reproduced all selected joint
keys on both sides.  Within every joint-key fibre, the old first colour and
the complete projected baseline histogram were also uniform and matched
cross-side.  Only the literal correction remained to compare.

## Collision-free terminal comparison

For a literal message `(a,b)`, define

```text
pi(a,b) = (a, (nonedge, degree_left(b), degree_right(b), 0)).
```

For message multiset `M`, the canonical key stores the old colour, `pi(M)`,
and the signed correction `M-pi(M)`.  This transform is injective because
`M = pi(M) + (M-pi(M))`.  The `L2K2` byte encoding uses graph-independent
uint32 colour coordinates, minimal unsigned varints, explicit record counts,
and a uint64 total-length prefix.  It is collision-free and prefix-free.

The isolated evaluator recomputed every supplied joint fingerprint from the
literal data, processed one fingerprint fibre at a time, attached the exact
point-orbit weight, sorted complete keys by their bytes, and run-length summed
the signed weights.  Fingerprints only partitioned the work; byte equality
decided every terminal bucket.

The current fail-closed path never treats caller-supplied routing data as a
positive witness.  A cross-side fingerprint-route or routed-mass mismatch is
rejected.  Within matching fibres the evaluator records the first nonzero
literal run, but still regenerates every remaining key and completes every
fibre before returning a positive result.  Partially launched worker pools are
joined during exception unwinding, and retained witness storage is included in
the live-memory charge.

### Terminal measurements

| quantity | exact value |
|---|---:|
| fingerprint fibres completed | 1,024 / 1,024 |
| routed references per side | 374,396 |
| routed weighted mass per side | 141,069,504 |
| literally cancelled complement states | 424,142,314 |
| literally cancelled complement weighted mass | 159,946,942,596 |
| complete weighted mass per side | `400110^2 = 160,088,012,100` |
| correction lookups per side | 638,572,092 |
| admitted correction lookups, both sides | 1,277,144,184 |
| literal key bytes generated per side | 215,692,714 B |
| maximum literal key | 953 B |
| maximum combined fibre | 13,416 states |
| maximum live literal-key bytes | 6,117,696 B |
| base charged numeric payload | 456,489,896 B |
| native literal comparison | 8.891 s |
| route recomputation | 79.341 s |
| worker total | 91.791 s |
| monitored parent elapsed | 92.150 s |
| peak child-tree RSS | 466,894,848 B |
| peak parent-plus-child RSS | 484,851,712 B |
| exact nonzero literal-key runs | **0** |

The strict monitored cap was 960 MiB for parent plus recursive children.
Native admission gates cached deviations, total correction work, per-key
bytes, live fibre bytes, and charged numeric memory.  The runner additionally
samples the complete process tree during construction and evaluation and
terminates it at the cap; this is an explicit sampled watchdog, not a claim of
a kernel-enforced RSS limit.

The terminal receipt is

```text
results/brec_pair354_exact_delta_literal/pair_000354.json
```

with content SHA-256

```text
56b3d6e0fbcfe9aaf9f4f45ad35a1326bb23a81ee94354e6b66cf1625e25fd28.
```

It binds the pinned full-automorphism inputs, routing and joint-key arrays,
all direct source dependencies, compiler and binary hashes, strict-warning
build, static-analyzer plist, monitored execution, and complete coverage
arithmetic.

This receipt was regenerated after the fail-closed and runner hardening.  It
binds source manifest
`69c74362280ae4cf8ce56be643a5a2db4bd1ca3ce8a741c1004961dd72c2b4dd`,
the archived literal translation unit with SHA-256
`7cca6771dfbf12c0fe582ba5aab9fcc85092cc727d2fc8999ccf5f0520634512`,
and private run `pair354-literal-wkt66qh4`.  Independent post-run validation
recomputed the receipt, request, worker, source, binary, and input hashes and
checked the complete reference and weighted-mass arithmetic.

### Whole-histogram conclusion

The routed and omitted parts are a disjoint exhaustive partition:

```text
374,396 + 424,142,314 = 424,516,710
141,069,504 + 159,946,942,596 = 160,088,012,100.
```

All routed weighted literal keys cancel after canonical byte comparison.  On
the complement, the factorised symbolic route proves the aligned literal keys
identical, and the two point-orbit weights are identical.  Therefore the
complete literal second-round histograms are equal.  No other fibre or omitted
state can hide a residual difference.

## Can the canonical `c2` IDs drive an exact `c3` route?

Only a small part can be reused immediately.  The literal comparator can
assign one canonical uint32 `c2` ID to each routed key while it sorts a fibre.
Retaining the sorted reference and the two side-specific ID lanes costs only

```text
374,396 * (4 + 4 + 4) = 4,492,752 bytes.
```

That does **not** constitute an exact third-round table.  A third-round message
at `(x,y)` needs the coordinate-coherent pair

```text
(c2(z,y), c2(x,z))
```

for every middle vertex `z`.  If `t_z^S` transports the representative of
`z`'s point orbit to `z` on side `S`, then the first component is queried as

```text
c2_S(z,y) = R_S[orbit(z), (t_z^S)^(-1)(y)].
```

Thus equal weighted `c2` histograms, or even aligned equality outside the
`374,396` routed representative states, do not supply the transporters or the
pair-colour intersection numbers.  Under the pinned coordinate alignment the
two full-automorphism artifacts have 6,106 different point-orbit labels.
Recomputing the lift from their content-addressed L3 actions and L4 endpoint
maps shows that the 12 lifted generator actions differ on 241,350 of 4,801,320
cells, and only one generator row is identical.  The preflight test binds and
recomputes these observed diagnostics from artifacts `d31198...npz` (left) and
`14ea70...npz` (right).  This does not rule out some new coherent cross-side
conjugacy, but it rules out silently reusing the present coordinate alignment
as such a certificate.

### Memory inventory

The exact source-only preflight is implemented in
`src/ilg_tower/line_pair_exact_c3.py`.  Its important numeric lower envelopes
are:

| representation | bytes |
|---|---:|
| routed references plus both canonical-ID lanes | 4,492,752 |
| dense representative-state IDs, one side | 1,698,066,840 |
| pair-orbital IDs, both sides | 805,349,000 |
| pair-orbital IDs plus the literal evaluator | 1,261,838,896 |
| optimistic shared baseline/touched table plus routed overrides | 562,927,564 |
| that table plus both action/label/transporter lanes | 610,940,764 |
| query payload plus the literal evaluator | 1,067,430,660 |

The optimistic sparse table uses one uint32 baseline ID for every ordered
point-orbit pair and one `(target, ID)` uint32 pair for each of the 69,240,429
radius-four candidates on one side, then applies the routed right-side
overrides.  It excludes containers, dictionaries, sorting, the `c3` output
histogram, allocator overhead, and the monitoring parent.  Although the last
line is 6,311,164 bytes below 1 GiB numerically, it is 60,797,700 bytes above
the strict 960 MiB native cap before any excluded memory.  It is therefore not
an admissible in-core build.  A staged memory-mapped build could keep the query
phase below the cap, but fitting a lower envelope is not a correctness or work
admission.

### Work inventory and decision

Canonicalizing every radius-four candidate has the conservative one-side
bound

```text
69,240,429 * 2,603 = 180,232,836,687
```

first-colour correction lookups.

Even restricting attention to the exact `374,396` aligned `c2` support gives
the sharper two-sided fanout inventory

```text
374,396 * 400,110     = 149,799,583,560   outgoing,
1,061 * 141,069,504   = 149,674,743,744   incoming,
total before overlap = 299,474,327,304.
```

This is an upper bound on affected representative-message incidences before
deduplicating overlaps; it is not a claim that all of them differ.  The more
general sparse and orbital routes still have:

```text
31,173,747,960,654   direct correction updates,
 6,993,075,607,713   orbit-factored cross updates for one lane, and
17,952,289,299,350   ordered-triple orbits for the orbital route.
```

These are conservative upper bounds, not runtime lower bounds.  They show that
the current construction has no admitted exact terminal route; they do not
prove that a future algebraic compression is impossible.  The bounded decision
is therefore:

- retaining canonical IDs for the routed `c2` states is feasible and useful;
- those IDs alone are insufficient for exact `c3`;
- a complete in-core exact `c3` implementation is not admitted under the
  current sub-1-GiB contract; and
- no large exact `c3` run should start until a coherent transporter/intersection
  certificate or a substantially smaller observed exact work profile is
  proved.

## Correctness boundary

- A nonzero first-colour delta is coordinate-dependent and is not a graph
  separation certificate.
- A nonzero aligned second-signature delta is also only a routing event;
  signatures can permute globally.
- A nonzero canonical aggregate-message histogram delta is a valid positive
  certificate.  Pair 354 tied on this screen.
- A nonzero complete joint-fingerprint histogram delta is a valid positive
  certificate despite possible collisions.  Equality is inconclusive.
- Only a differing literal-key histogram proves separation after all public
  images tie.  Pair 354 completed the required exact route and instead proved
  literal histogram equality; that conclusion is not inferred from any empty
  modular or hashed screen.
- Literal `c2`-histogram equality is not stable equality and does not imply
  literal `c3`-histogram equality.
