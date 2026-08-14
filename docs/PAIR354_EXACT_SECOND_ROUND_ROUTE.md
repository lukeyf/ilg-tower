# Pair 354: a bounded exact route after equal public moments

The first public second-round channel returned equal aggregate and row moments
on pair 354.  This does not establish equality.  The next route should remain
mathematically exact while avoiding a full spill of 424,516,710 literal keys
per mate.

## One-way exact screens

For a literal second-round signature `S`, let `phi(S)` be any fixed public
deterministic fingerprint.  Define its exact weighted image histogram

```text
H_G[z] = sum_[point-orbit representatives e] |Orb(e)|
         * |{f : phi(S_G(e,f)) = z}|.
```

Literal histogram equality implies `H_left = H_right` for every deterministic
`phi`.  Therefore a differing bin is a collision-independent separation
certificate.  Equal image histograms remain inconclusive.

The first production stage should retain the complete histogram for the
existing `p=524287` channel, not only four moments.  It needs 524,287 uint64
counts, or 4,194,296 bytes per side, and its counts must sum to
`400110^2 = 160,088,012,100`.  The orbit-baseline implementation may add
`|Orb(e)| |Orb(f)|` to an untouched target-orbit bin, then subtract and replace
`|Orb(e)|` for every unique target touched by
`union_[g in D_e] D_g`.  This union already contains `D_e` because `e in D_e`.

## Compact joint routing

If the dense channel is equal, combine the three fixed residues

```text
(h_524287, h_131071, h_65521).
```

Their product is 4,502,525,895,442,417, so the tuple has an injective mixed
radix encoding in 52 bits.  For aligned state `(e,f)`, equal joint keys cancel
exactly when comparing the *joint-key histogram*, even if two unequal literal
signatures collide.  When the keys differ, emit one reference for each side.

There are 1,061 representative rows and 400,110 targets, hence

```text
state_id = orbit_index * 400110 + target <= 424,516,709 < 2^32.
```

The orbit weight is recovered from `orbit_index`; a routed record is exactly
one little-endian uint32.  If `C` aligned states have unequal joint keys, one
two-side radix level occupies exactly `8 C` bytes.  The worst case is
3,396,133,680 bytes.  With atomic parent-to-children replacement, the
worst-skew peak is twice one level, 6,792,267,360 bytes.  A 12-bit radix has
4,096 buckets and at most five passes over the 52-bit joint key.

A joint-key histogram mismatch is again an exact literal separation.  Joint
equality is still inconclusive.

## Exact aligned cancellation, and its limit

Before the literal spill, a fused comparator may generate both complete
literal keys for an aligned state.  Equal keys cancel term by term because
the representative rows and their exact orbit weights align.  If exactly
`C_lit` aligned states differ, retaining one uint32 reference per side needs
only `8 C_lit` bytes; atomic replacement peaks at `16 C_lit` bytes.  This is
strictly collision-free.  Equality of public fingerprints cannot be used for
this cancellation.

The worst-case paired scan is not cheap.  Each side performs at most
`4 D_max` remove/add correction updates per state, so comparing both mates at
`D_max=2603` is bounded by 20,824 updates per state, or
8,840,135,969,040 updates over all 424,516,710 aligned states.

Physical edge overlap alone gives no stronger skip rule.  The 396,526 shared
targets account for 420,714,086 representative-row states, while 3,584
targets per side are unmatched.  Even a direct comparator that cancels every
shared middle edge would still inspect 7,168 unmatched middle contributions
for each shared-target state: 3,015,678,568,448 contributions before charging
any changed common-neighbour feature on the shared carrier.  Thus the 99.1%
overlap is useful only with a proved batched delta identity; it does not turn
the exact equality case into a locality computation by itself.

## Collision-free literal resolution

After equal routed histograms, route all states by the joint key and resolve
each matched fiber using the literal signature.  For fixed degrees `d(e)` and
`d(f)`, start from the shared degree baseline

```text
T0 = multiset_g (
       (nonedge,d(g),d(f),0),
       (nonedge,d(e),d(g),0)).
```

Only `g in D_e union D_f` changes.  A canonical key consists of the old first
color and the sorted nonzero message-count delta from `T0`.  Pair 354 has
global `max |D_e| = 2,603`, because the audited representatives cover every
point orbit.  Thus a state changes at most 5,206 middle indices and produces
at most 10,412 pre-aggregation delta entries.  With a fixed 64-bit message-pair
code and signed 32-bit delta, the maximum packed key is 124,952 bytes.  The
degree histogram, color-code span, endpoint/orbit digests, and encoding version
belong to the comparison descriptor.

Each mate's admitted first-color palette upper bound is 3,618,821.  The union
dictionary is therefore bounded by 7,237,642, so every color identifier fits
uint32 and two identifiers fit one 64-bit message-pair code.  The preflight
rejects a joint palette span above `2^32-1`; truncation is never a routing
convention.

Small fibers can materialize and sort these keys.  Oversized fibers use an
exact external prefix trie: regenerate the canonical key, partition by the
next exact byte, compare weighted totals, and recurse.  A differing prefix
weight proves separation.  A leaf whose complete literal key and total weight
agree cancels.  If every leaf cancels, literal second-round histograms are
equal.  Hashes affect routing cost only, never the conclusion.

The trie retains only uint32 references, so its disk-capacity peak remains
6,792,267,360 bytes and RAM remains bounded.  There is nevertheless a genuine
work obstruction: in the adversarial collision case, a reference can be
rewritten once per literal-key byte.  The source-only worst-case write bound is
therefore 424,357,091,717,040 bytes for the literal trie.  Routing the full
reference level into the 52-bit fibers costs at most another 16,980,668,400
bytes, for a complete pessimistic bound of 424,374,072,385,440 bytes.  This is
far too large for a runtime promise.  Production must expose a work/I/O cap and
fail closed if this path is reached; it must not promote equal public
fingerprints to literal equality.

## Why the terminal claims are exact

The point-orbit representatives expand the row sum exactly: an invariant
second-round key occurs equally often in every row in one point orbit, so its
representative contribution is multiplied by the audited orbit size.  The
weights sum to 400,110 and every representative has the same weight on both
mates.

Every public channel is a deterministic function of the literal key.
Therefore unequal weighted image histograms imply unequal literal histograms,
regardless of collisions.  For the fallback, the descriptor fixes one joint
first-colour dictionary, the degree histogram, and the byte encoding.  The
old-colour identifier determines `d(e),d(f)`; adding the sorted signed delta to
their common degree baseline reconstructs the complete message multiset.
Hence the packed key is injective on literal signatures.  A fixed-width count
in its eight-byte header also makes the encoding prefix-free.  Signed weight
at a trie prefix is the sum of literal-histogram differences below it: a
nonzero value proves separation, and zero at every complete-key leaf proves
equality.

Content hashes, byte length, and the histogram sum authenticate a physical
receipt, not its arithmetic.  A fresh native mismatch is decisive after the
source/input/configuration/plan bindings and terminal resource gates pass.  A
cached histogram without independently reducible per-row evidence remains
nondecisional and must be recomputed before it supports a separation claim.
The same rule applies to cached radix or trie summaries: either retain enough
signed leaf evidence to repeat the weighted reduction, or fail closed.

## Pair-354 source-only envelope

The reference preflight in `src/ilg_tower/line_pair_second_exact.py` fixes:

| quantity | value |
|---|---:|
| aligned states per side | 424,516,710 |
| weighted ordered states per side | 160,088,012,100 |
| dense channel histogram | 4,194,296 B |
| one worst-case two-side reference level | 3,396,133,680 B |
| atomic reference-disk peak | 6,792,267,360 B |
| maximum literal delta entries | 10,412 |
| maximum packed literal key | 124,952 B |
| joint first-color palette upper bound | 7,237,642 |
| paired literal-scan update upper bound | 8,840,135,969,040 |
| unmatched-middle scan on shared-target states | 3,015,678,568,448 |

Canonical v2 reports a 192,233,836-byte one-channel envelope and a
292,188,444-byte fused-three-channel envelope.  Both already include their
per-worker, result, and caller histogram buffers, so the 4,194,296-byte dense
histogram must not be added again.  Using the larger fused envelope, a
500,000-state active radix bucket, and a 1,024-state literal group, the
fixed-array numeric peak is 548,114,716 bytes, below the allocated 960 MiB
numeric budget.  This is not a replacement for a process-tree RSS proof: a
production runner must still watch parent plus child recursively and stop
strictly below 1 GiB.  These are source-only bounds; no new pair-354
computation is reported here.
